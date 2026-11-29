"""Teacher-guided groups: this project's RL method, on verl's trainer (configs/rl_guided.yaml).

A question whose n rollouts all fail gives RLOO nothing to learn from: every advantage is zero.
Such a group is replaced by a guided group, built where the student went wrong.

1. Restart point. One failed rollout τ is picked at random among those with a candidate turn.
   The Qwen3-32B teacher scores every token the student generated in τ, on exactly the student's
   context (one prompt-logprobs request), and the steering rule of SFT collection picks the turn
   s* (`selection.py`: per-turn divergence, then drift onset, with the collection config's
   `steering` settings). The restart state h is τ before turn s*: its tokens, chat, turn
   counters and the budgets it used.

2. Group: n = n_s + m·K rollouts from h replace the n failed ones. τ itself is not a member: it
   was picked because it failed, so its reward would bias every baseline.
   - n_s student branches: the student writes turn s* itself and continues.
   - m teacher turns, sampled at h under the teacher's system prompt with the same history, as in
     collection. If a teacher turn calls tools, they run once and K student continuations start
     after its observations. If it answers (or calls a tool after the final step), it ends its
     trajectory, which is judged once.
   A teacher turn that is cut off, whose tools fail, or whose observations overflow the response
   budget is dropped, and its K slots become student branches. So do the K − 1 unused slots of an
   answering teacher turn, and all K when λ = 0 (an answer gives the student nothing to continue).

3. Credit, with rewards R in {0, 1} (the restored prefix is context and is never trained):
   - student branch b      A_b  = R_b  − mean of the other student branches
   - continuation (j, k)   A_jk = R_jk − mean of the other continuations of teacher turn j
   - teacher turn j        w_j  = λ · max(0, Q_j − V_S)
     Q_j is the mean reward after teacher turn j (its continuations, or its own answer) and V_S
     the mean over student branches, so w_j > 0 means "the teacher's move beat the student's own
     at h". w_j is the advantage of teacher turn j's tokens, once per teacher turn, with
     importance weight 1: they are the teacher's tokens, not samples of the student's rollout
     policy. verl's clipped loss compares them with the actor's own old log-probabilities, so the
     first update on them is w_j · ∇ log π_θ (advantage-weighted likelihood). Teacher tokens are
     never pushed down. λ = 0 keeps teacher turns as context only; m = 0 is the no-teacher
     restart control.

Dense on-policy distillation (`alphasteer.opd`, the KD baseline arm, with or without guided
groups) uses the same hooks. Once a question's group is final, the teacher scores every stored
rollout with the request step 1 sends for τ: its log-probability of each token, on the student's
own context. Every student token then gets β·clip(log π_T − log π_old, ±c) added to its
advantage: minus the k1 estimate of the reverse KL D_KL(π_old ‖ π_T), as a dense per-token reward
(β = coef, c = clip). Tool observations, restored prefixes and teacher turns (mask 0) get no term.

verl runs everything else. GuidedAgentLoopWorker holds a question's n rollouts until all are
judged, replaces an all-fail group and gets the OPD scores; AlphaSteerTrainer rewrites the
advantages after verl's own pass. setup_worker (a Ray worker setup hook in the configs) makes
verl use that trainer.
"""

import asyncio
import logging
import os
import random
import time
from pathlib import Path

import httpx
import ray
import torch
import transfer_queue as tq
import verl.trainer.ppo.v1.trainer_base as trainer_base
from tensordict import TensorDict

from data import load_json, save_json, weights_identity
from rl import ROOT, AlphaSteerAgentLoop, restart_state
from selection import sampled_scores, select_turn, turn_divergence
from teacher import logprob_tables
from tools import TOOL_SCHEMAS, InfrastructureError
from verl.experimental.agent_loop.agent_loop import DictConfigWrap, ToolListWrap
from verl.trainer.ppo.v1 import AgentLoopManagerTQ, AgentLoopWorkerTQ, PPOTrainerSync
from verl.trainer.ppo.v1.agent_loop_tq import apply_greedy_sampling_params


logger = logging.getLogger(__name__)
TEACHER_ROLES = ("continuation", "teacher_answer")


def check_settings(config):
    """The guided-group and dense-OPD settings (`alphasteer`), checked against the rest of the config."""
    settings = config.alphasteer
    guided, opd = settings.guided, settings.opd
    reward_model = config.reward.reward_model
    if (guided.enable or opd.enable) and not (reward_model.enable and reward_model.enable_resource_pool):
        raise ValueError("The teacher is the judge's Qwen3-32B server: serve the reward model on its own GPU")
    if opd.enable and not (opd.coef > 0 and opd.clip > 0):
        raise ValueError("Dense OPD needs coef > 0 and clip > 0")
    if not guided.enable:
        return settings
    n_s, m, k = guided.student_branches, guided.teacher_turns, guided.continuations
    if n_s < 2 or m < 0 or (m > 0 and k < 2) or guided.teacher_weight < 0:
        raise ValueError("Guided groups need at least 2 student branches, at least 2 continuations per teacher turn, "
                         "and teacher_weight >= 0")
    if n_s + m * k != config.actor_rollout_ref.rollout.n:
        raise ValueError("student_branches + teacher_turns * continuations must equal rollout.n, the group size")
    if not config.actor_rollout_ref.rollout.calculate_log_probs:
        raise ValueError("Steering needs the student's log-probabilities of its own tokens (rollout.calculate_log_probs)")
    if load_json(ROOT / config.alphasteer.base_config)["steering"]["estimator"] != "sampled":
        raise ValueError("RL rollouts keep only the sampled token's log-probability: use the sampled (k1) estimator")
    return settings


def render_system(tokenizer, content):
    """Tokens of a system message (with our tools), as the chat template renders it first."""
    text = tokenizer.apply_chat_template([{"role": "system", "content": content}], tools=TOOL_SCHEMAS, tokenize=False)
    return tokenizer.encode(text, add_special_tokens=False)


def candidate_turns(output, history, exclude_final_answer_turn):
    """Turns of a finished trajectory that can be restart points (the collection rule).

    Every complete turn is a candidate, except the final answer turn when the steering config
    excludes it. Turns cut off by verl's response cap have no complete record and are skipped.
    """
    turns = history["turns"]
    complete = [i for i, turn in enumerate(turns)
                if "end" in turn and turn["start"] < turn["end"] <= len(output.response_ids)]
    if exclude_final_answer_turn and len(turns) > 1 and not turns[-1].get("tool_call"):
        complete = [i for i in complete if i != len(turns) - 1]
    return complete


# ---------------------------------------------------------------------------
# Rollouts: guided groups in verl's agent-loop worker
# ---------------------------------------------------------------------------

@ray.remote
class GuidedAgentLoopWorker(AgentLoopWorkerTQ.__ray_actor_class__):
    """verl's TransferQueue agent-loop worker; all-fail training groups become guided groups.

    verl's worker stores each trajectory as soon as it is judged. This one judges the n
    trajectories of a training question, then decides: a group with a correct answer is stored
    unchanged; an all-fail group is replaced by its guided group (stored under the same question
    uid, so verl's replay buffer sees an ordinary group). With dense OPD, the teacher then scores
    the group's rollouts. Validation is verl's own path. Every stored training trajectory carries
    `extra_fields["guided"]`, its role for the trainer, and with OPD `extra_fields["opd"]`.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        settings = self.config.alphasteer
        self.guided, self.opd = settings.guided, settings.opd
        collection = load_json(ROOT / settings.base_config)
        self.steering, self.teacher = collection["steering"], collection["teacher"]
        self.generated_budget = collection["inference"]["max_generated_tokens"]
        self.eos_ids = {self.tokenizer.convert_tokens_to_ids(token) for token in ("<|im_end|>", "<|endoftext|>")}
        self.teacher_system = render_system(self.tokenizer, self.teacher["system_prompt"])

    async def _agent_loop_postprocess(self, output, validate, **kwargs):
        """Judge a finished training trajectory and return it to `_run_prompt` instead of storing it."""
        history = output.extra_fields.pop("history", None)
        kwargs.pop("restart", None)
        if validate:
            return await super()._agent_loop_postprocess(output, validate, **kwargs)
        await self._compute_score([output], kwargs=kwargs)
        return {"output": output, "kwargs": kwargs, "history": history}

    async def _run_prompt(self, prompt, sampling_params, trajectory, trace=False):
        """Run the n rollouts of one question, guide the group if they all failed, score it for
        dense OPD, then store it.

        As in verl's worker, the question's status turns "finished" only after every trajectory
        is stored, and any error marks the whole group "failure" (verl's replay buffer drops it).
        """
        if trajectory["validate"]:
            return await super()._run_prompt(prompt, sampling_params, trajectory, trace)
        uid = prompt["uid"]
        await tq.async_kv_put(key=uid, partition_id="train", tag={"status": "running"})
        try:
            n = prompt.pop("__rollout_n__", self.config.actor_rollout_ref.rollout.n)
            params = dict(sampling_params)
            if not prompt.pop("__do_sample__", True):
                apply_greedy_sampling_params(params)
            sessions = await self._sessions(prompt, params, trajectory, trace, [None] * n)
            for session in sessions:
                session["output"].extra_fields["guided"] = {"role": "standard"}
            if self.guided.enable:
                sessions = await self._guide(prompt, sessions, params, trajectory, trace)
            if self.opd.enable:
                await self._opd_scores([session["output"] for session in sessions])
            # verl tags each trajectory with the policy versions that generated it, and its step
            # metrics need them on every trajectory. A teacher's answer or a tool-provider failure
            # generated nothing, so it takes its group's version (this step's policy, as in sync mode).
            known = [session["output"].extra_fields.get("max_global_steps") for session in sessions]
            version = max([value for value in known if value is not None], default=int(trajectory["step"]) - 1)
            for session in sessions:
                extra = session["output"].extra_fields
                for key in ("min_global_steps", "max_global_steps"):
                    if extra.get(key) is None:
                        extra[key] = version
            for session in sessions:
                await super()._agent_loop_postprocess(session["output"], False, **session["kwargs"])
            status = "finished"
        except Exception:
            logger.exception(f"Rollouts of uid={uid} failed")
            status = "failure"
        await tq.async_kv_put(key=uid, partition_id="train", tag={"status": status})

    async def _sessions(self, prompt, params, trajectory, trace, restarts):
        """Run one trajectory per restart state (None: from the question), concurrently.

        Every trajectory finishes before an error is raised, so none writes after its group failed.
        """
        tasks = [asyncio.create_task(self._run_agent_loop(params, trajectory=trajectory, trace=trace, session_id=index,
                                                          restart=restart, **prompt))
                 for index, restart in enumerate(restarts)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return results

    async def _guide(self, prompt, sessions, params, trajectory, trace):
        """Replace an all-fail group by its guided group (module docstring); other groups pass through."""
        outputs = [session["output"] for session in sessions]
        if any(output.reward_score for output in outputs) or any(
                output.extra_fields.get("reward_extra_info", {}).get("judge_error") for output in outputs):
            return sessions
        uid, settings = prompt["uid"], self.guided
        record = {"uid": uid, "question_id": prompt["extra_info"]["question_id"], "step": int(trajectory["step"]),
                  "standard": [{"status": output.extra_fields["status"], "final_answer": output.extra_fields["final_answer"]}
                               for output in outputs]}
        sources = [index for index, session in enumerate(sessions) if session["history"]
                   and candidate_turns(session["output"], session["history"], self.steering["exclude_final_answer_turn"])]
        if not sources:
            return self._skip(sessions, record, "no_candidate_turn")
        record["source"] = random.Random(uid).choice(sources)
        source = sessions[record["source"]]
        try:
            selection = await self._select(source)
            restart = restart_state(source["output"], source["history"], selection["selected_turn"])
            samples = await self._teacher_samples(restart, settings.teacher_turns) if settings.teacher_turns else []
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
            logger.warning(f"Teacher request for uid={uid} failed: {error!r}")
            return self._skip(sessions, {**record, "error": repr(error)}, "teacher_error")
        record["selection"] = selection

        # Members are (restart state, role). Slots that no teacher trajectory fills (dropped turns,
        # the spare slots of an answer) are student branches, so the group keeps its n rollouts.
        turns = await asyncio.gather(*[self._teacher_members(restart, token_ids, finish_reason, j)
                                       for j, (token_ids, finish_reason) in enumerate(samples)])
        record["teacher"] = [entry for entry, _ in turns]
        members = [member for _, added in turns for member in added]
        members = [(restart, {"role": "student"})] * (len(sessions) - len(members)) + members

        guided = await self._sessions(prompt, params, trajectory, trace, [state for state, _ in members])
        record["members"] = []
        for session, (_, role) in zip(guided, members):
            extra = session["output"].extra_fields
            extra["guided"] = {**role, "turn": selection["selected_turn"]}
            record["members"].append({**role, "status": extra["status"], "final_answer": extra["final_answer"],
                                      "reward": session["output"].reward_score,
                                      "judge_error": extra.get("reward_extra_info", {}).get("judge_error")})
        self._save(record)
        return guided

    async def _teacher_members(self, restart, token_ids, finish_reason, j):
        """(record entry, trajectories) of teacher turn j: K continuations, its answer, or none if dropped."""
        settings = self.guided
        entry = {"text": self.tokenizer.decode(token_ids, skip_special_tokens=False), "tokens": len(token_ids)}
        if finish_reason != "stop" or not token_ids or token_ids[-1] not in self.eos_ids:
            return {**entry, "dropped": "cut_off"}, []
        try:
            # Its own agent loop: teacher_turn keeps the trajectory's budgets on the loop object.
            after = await self._agent_loop().teacher_turn(restart, token_ids)
        except InfrastructureError as error:
            return {**entry, "dropped": "tools_failed", "error": str(error)}, []
        if after is None:
            return {**entry, "dropped": "response_budget"}, []
        role = {"teacher": j, "teacher_span": after["teacher_span"]}
        if "finished" not in after:
            return entry, [(after, {"role": "continuation", **role})] * settings.continuations
        entry["finished"] = after["finished"]
        if settings.teacher_weight == 0:
            return {**entry, "dropped": "answered"}, []
        return entry, [(after, {"role": "teacher_answer", **role})]

    def _skip(self, sessions, record, reason):
        """Keep an all-fail group as it is (it trains nothing) and record why it was not guided."""
        for session in sessions:
            session["output"].extra_fields["guided"] = {"role": "standard", "skipped": reason}
        self._save({**record, "skipped": reason})
        return sessions

    def _save(self, record):
        """One JSON per all-fail question and step: the selection, teacher turns and members."""
        if self.guided.record_dir:
            path = Path(self.guided.record_dir) / f"step-{record['step']:05d}" / f"{record['uid']}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_json(path, record)

    def _agent_loop(self):
        """An agent loop built as verl's worker builds one (for AlphaSteerAgentLoop.teacher_turn)."""
        return AlphaSteerAgentLoop(trainer_config=DictConfigWrap(self.config), server_manager=self.llm_client,
                                   tokenizer=self.tokenizer, processor=self.processor, hf_model_type=self.hf_model_type,
                                   dataset_cls=self.dataset_cls, data_config=DictConfigWrap(self.config.data),
                                   tools=ToolListWrap(self.tools))

    async def _teacher_request(self, body):
        """POST to the Qwen3-32B server through verl's reward router, with the teacher's retries."""
        url = f"http://{self.config.alphasteer.teacher_router}/v1/completions"
        for attempt in range(self.teacher["retries"] + 1):
            try:
                async with httpx.AsyncClient(timeout=self.config.alphasteer.teacher_timeout_seconds) as client:
                    response = await client.post(url, json={"model": self.config.reward.reward_model.model_path, **body})
                    response.raise_for_status()
                return response.json()
            except httpx.HTTPError:
                if attempt == self.teacher["retries"]:
                    raise
                await asyncio.sleep(2 ** attempt)

    async def _teacher_logprobs(self, output):
        """The teacher's log-probability of every response token of a trajectory.

        One request returns it for every token (`prompt_logprobs`), on exactly the student's own
        context. Context positions (tool observations, restored prefixes) come back too; callers
        keep the student's generated tokens.
        """
        payload = await self._teacher_request({"prompt": list(output.prompt_ids) + list(output.response_ids),
                                               "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 1})
        tables = logprob_tables(payload["choices"][0]["prompt_logprobs"][len(output.prompt_ids):])
        if len(tables) != len(output.response_ids):
            raise ValueError("The teacher returned log-probabilities for a different number of tokens")
        return [table[token] for token, table in zip(output.response_ids, tables)]

    async def _select(self, source):
        """Score the source trajectory with the teacher and select s* by the steering rule.

        Only the student's generated tokens are scored, turn by turn, against the student's
        rollout log-probabilities (k1).
        """
        output, history, steering = source["output"], source["history"], self.steering
        teacher = await self._teacher_logprobs(output)
        turns = []
        for turn in history["turns"]:
            if "end" not in turn:
                turns.append({"d": 0.0})
                continue
            start, end = turn["start"], min(turn["end"], len(output.response_ids))
            scores = sampled_scores(output.response_logprobs[start:end], teacher[start:end])
            turns.append(turn_divergence(scores, output.response_ids[start:end], steering["action_weight"], steering["trim"]))
        candidates = candidate_turns(output, history, steering["exclude_final_answer_turn"])
        return {**select_turn([turn["d"] for turn in turns], candidates, steering["selection_method"]), "turns": turns}

    async def _teacher_samples(self, restart, count):
        """`count` teacher turns at the restart state: (generated token IDs, finish reason) each.

        The teacher sees its own system prompt, then the student's exact history tokens and
        generation prompt (as in collection, where the teacher's chat is its system message plus
        the student's messages). A turn may use the teacher's per-turn limit, but no more than
        the student's remaining token budget or verl's response cap.
        """
        student_system = render_system(self.tokenizer, restart["messages"][0]["content"])
        if restart["token_ids"][:len(student_system)] != student_system:
            raise ValueError("The trajectory does not start with the rendered student system prompt")
        room = min(self.teacher["max_tokens_per_turn"], self.generated_budget - restart["budget"]["generated_tokens"],
                   self.config.actor_rollout_ref.rollout.response_length - restart["response_length"] - 1)
        if room < 1:
            raise ValueError("No token budget is left for a teacher turn")
        teacher = self.teacher
        payload = await self._teacher_request({
            "prompt": self.teacher_system + restart["token_ids"][len(student_system):], "n": count, "max_tokens": room,
            "temperature": teacher["temperature"], "top_p": teacher["top_p"], "top_k": teacher["top_k"],
            "return_token_ids": True})
        choices = sorted(payload["choices"], key=lambda choice: choice["index"])
        return [(list(choice["token_ids"]), choice["finish_reason"]) for choice in choices]

    async def _opd_scores(self, outputs):
        """Dense OPD: the teacher's log-probabilities for every rollout of a final group.

        The group is final, so the all-fail rollouts a guided group replaces are never scored. A
        teacher's answer or a tool-provider failure has no student tokens and is not sent. Each
        scored rollout gets `extra_fields["opd"]`: the teacher's log-probability of every response
        token, and the group's scoring time. A request that still fails after its retries leaves
        the rollout with its outcome advantage only (`error`, counted by the trainer).
        """
        async def score(output):
            try:
                return {"teacher_logprobs": await self._teacher_logprobs(output)}
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
                logger.warning(f"Teacher scoring for dense OPD failed: {error!r}")
                return {"error": repr(error)}

        scored = [output for output in outputs if any(output.response_mask)]
        start = time.monotonic()
        results = await asyncio.gather(*[score(output) for output in scored])
        seconds = time.monotonic() - start
        for output, result in zip(scored, results):
            output.extra_fields["opd"] = {**result, "seconds": seconds,
                                          "prefill_tokens": len(output.prompt_ids) + len(output.response_ids)}


class GuidedAgentLoopManager(AgentLoopManagerTQ):
    """verl's TransferQueue agent-loop manager with GuidedAgentLoopWorker as its workers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = GuidedAgentLoopWorker


# ---------------------------------------------------------------------------
# Credit: advantages of guided groups in verl's trainer
# ---------------------------------------------------------------------------

def assign_credit(rows, teacher_weight):
    """(advantage of the row's sampled tokens, weight on its teacher tokens) for every row.

    `rows` hold uid, role, reward, valid (judged, no infrastructure failure) and, after a
    teacher turn, the turn's index. Within a question, each row belongs to one baseline set:
    the standard rollouts, the student branches, or the trajectories after one teacher turn.
    A row's advantage is its reward minus the mean of the other valid rows of its set
    (leave-one-out, as RLOO); it is 0 if the row is invalid or alone. Invalid rows (a failed
    tool provider or judge) are no outcome at all, so they are left out of every mean.
    Teacher turn j gets w_j = λ·max(0, Q_j − V_S) on its tokens in its first valid trajectory.
    """
    credit = [(0.0, 0.0)] * len(rows)
    questions = {}
    for index, row in enumerate(rows):
        if row["role"] != "padding":
            questions.setdefault(row["uid"], []).append(index)
    for indices in questions.values():
        sets = {}
        for index in indices:
            row = rows[index]
            sets.setdefault(("teacher", row["teacher"]) if row["role"] in TEACHER_ROLES else row["role"], []).append(index)
        means = {}
        for key, members in sets.items():
            valid = [index for index in members if rows[index]["valid"]]
            total = sum(rows[index]["reward"] for index in valid)
            means[key] = total / len(valid) if valid else None
            if len(valid) > 1:
                for index in valid:
                    credit[index] = (rows[index]["reward"] - (total - rows[index]["reward"]) / (len(valid) - 1), 0.0)
        for key, members in sets.items():
            valid = [index for index in members if rows[index]["valid"]]
            if key[0] == "teacher" and valid and means.get("student") is not None and teacher_weight > 0:
                weight = teacher_weight * max(0.0, means[key] - means["student"])
                credit[valid[0]] = (credit[valid[0]][0], weight)
    return credit


class AlphaSteerTrainer(PPOTrainerSync):
    """verl's synchronous trainer; guided groups get the split credit of the module docstring.

    verl computes everything up to the advantages as usual: rollout and actor log-probabilities,
    the rollout-correction weights (on the student's own sampled tokens), and RLOO by question.
    Then the advantages are replaced: every group gets the leave-one-out credit of
    `assign_credit` (identical to RLOO for a plain group without failed rows), dense OPD adds its
    per-token term on the student's own tokens, and teacher tokens with w_j > 0 join the trained
    tokens.
    """

    def _setup(self):
        self.settings = check_settings(self.config)
        parent = Path(self.config.actor_rollout_ref.model.path).resolve()
        directory = Path(self.config.trainer.default_local_dir)
        directory.mkdir(parents=True, exist_ok=True)
        lineage = {"parent_checkpoint": os.path.relpath(parent, ROOT),
                   "parent_sha256": weights_identity(parent)}
        path = directory / "lineage.json"
        if path.exists() and load_json(path) != lineage:
            raise ValueError("RL output already belongs to a different parent checkpoint")
        save_json(path, lineage)
        super()._setup()
        # Guided groups and dense OPD send teacher requests to the judge's server through verl's
        # reward router. The workers are created after this, from this same config object.
        self.config.alphasteer.teacher_router = self.reward_loop_manager.reward_router_address

    def _compute_advantage(self, batch, metrics):
        batch = super()._compute_advantage(batch, metrics)
        guided, opd = self.settings.guided, self.settings.opd
        importance = bool((self.config.algorithm.get("rollout_correction") or {}).get("rollout_is"))
        fields = ["uid", "rm_scores", "response_mask", "extra_fields"] + (["rollout_is_weights"] if importance else [])
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id,
                               select_fields=fields + (["old_log_probs"] if opd.enable else []))
        masks = data["response_mask"].unbind()
        weights = data["rollout_is_weights"].unbind() if importance else None
        old = data["old_log_probs"].unbind() if opd.enable else None
        rows = []
        # Non-tensor fields come back as a list, a NonTensorStack or an array, depending on the
        # TransferQueue backend; list() reads all three (as verl's own reward step does).
        for index, (uid, extra, scores) in enumerate(zip(list(data["uid"]), list(data["extra_fields"]),
                                                         data["rm_scores"].unbind())):
            padding = batch.tags[index].get("is_padding", False)
            role = {"role": "padding"} if padding else (extra.get("guided") or {"role": "standard"})
            valid = not padding and extra.get("status") != "infrastructure_error" and not (
                extra.get("reward_extra_info") or {}).get("judge_error")
            # A padding row copies a real row's extra fields, OPD scores included: it has none.
            rows.append({"uid": uid, "reward": float(scores.sum()), "valid": valid, **role,
                         "opd": extra.get("opd") if opd.enable and not padding else None})
        credit = assign_credit(rows, guided.teacher_weight if guided.enable else 0.0)

        advantages, new_masks, new_weights, teacher_tokens, gaps = [], [], [], 0, []
        for index, (row, (advantage, teacher)) in enumerate(zip(rows, credit)):
            mask = masks[index].clone() if row["valid"] else torch.zeros_like(masks[index])
            values = advantage * mask.to(torch.float32)
            if row["valid"] and "teacher_logprobs" in (row["opd"] or {}):
                # Dense OPD on the student's generated tokens: the mask before teacher spans join it.
                student = mask.bool()
                gap = torch.tensor(row["opd"]["teacher_logprobs"])[student] - old[index][student]
                values[student] += opd.coef * gap.clamp(-opd.clip, opd.clip)
                gaps.append(gap)
            weight = weights[index].clone() if importance else None
            if teacher > 0:
                start, end = row["teacher_span"][0], min(row["teacher_span"][1], len(mask))
                mask[start:end], values[start:end] = 1, teacher
                if importance:
                    weight[start:end] = 1.0
                teacher_tokens += end - start
            advantages.append(values)
            new_masks.append(mask)
            new_weights.append(weight)

        def nested(tensors):
            return torch.nested.as_nested_tensor(list(tensors), layout=torch.jagged)

        output = {"advantages": nested(advantages), "returns": nested(advantages),
                  "response_mask": nested(new_masks), "loss_mask": nested(new_masks)}
        if importance:
            output["rollout_is_weights"] = nested(new_weights)
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id,
                        fields=TensorDict(output, batch_size=len(batch.keys)))
        metrics.update(guided_metrics(rows, credit, teacher_tokens))
        if opd.enable:
            metrics.update(opd_metrics(rows, gaps, opd.clip))
        return batch


def guided_metrics(rows, credit, teacher_tokens):
    """Per-step counts and means for guided groups, logged under guided/ (details: record_dir)."""
    def mean(values):
        return sum(values) / len(values) if values else 0.0

    guided = {row["uid"] for row in rows if row["role"] == "student"}
    skipped = {row["uid"] for row in rows if row.get("skipped")}
    teachers = {}
    for row, (_, weight) in zip(rows, credit):
        if row["role"] in TEACHER_ROLES and row["valid"]:
            entry = teachers.setdefault((row["uid"], row["teacher"]), {"rewards": [], "weight": 0.0})
            entry["rewards"].append(row["reward"])
            entry["weight"] = max(entry["weight"], weight)
    return {"guided/all_fail_questions": len(guided | skipped), "guided/guided_questions": len(guided),
            "guided/student_reward": mean([row["reward"] for row in rows if row["role"] == "student" and row["valid"]]),
            "guided/teacher_turns": len(teachers),
            "guided/teacher_value": mean([mean(entry["rewards"]) for entry in teachers.values()]),
            "guided/teacher_weight": mean([entry["weight"] for entry in teachers.values()]),
            "guided/teacher_tokens": teacher_tokens}


def opd_metrics(rows, gaps, clip):
    """Per-step dense-OPD counts, logged under opd/.

    `gaps` hold log π_T − log π_old on every student token that got the term. Seconds are the
    teacher's scoring time per question: the delay OPD adds before a group is stored.
    """
    gap = torch.cat(gaps) if gaps else torch.zeros(0)
    tokens = max(gap.numel(), 1)
    scored = [row for row in rows if row["opd"]]
    seconds = list({row["uid"]: row["opd"]["seconds"] for row in scored}.values())
    return {"opd/scored_tokens": gap.numel(),
            "opd/prefill_tokens": sum(row["opd"]["prefill_tokens"] for row in scored),
            "opd/reverse_kl": -gap.sum().item() / tokens,   # k1 estimate per token, before clipping
            "opd/clipped_fraction": (gap.abs() > clip).sum().item() / tokens,
            "opd/teacher_errors": sum("error" in row["opd"] for row in scored),
            "opd/seconds_mean": sum(seconds) / max(len(seconds), 1),
            "opd/seconds_max": max(seconds, default=0.0)}


def setup_worker():
    """Ray worker setup hook (`ray_kwargs.ray_init.runtime_env` in configs/rl_*.yaml).

    verl looks its trainer up by `trainer.v1.trainer_mode` and treats the name "sync" specially
    (its replay buffer, checkpoint and refill rules), so AlphaSteerTrainer, a PPOTrainerSync,
    takes over that registry entry instead of registering a new name. Every verl process runs
    this at start-up; only the task runner, which builds the trainer, uses it.
    """
    trainer_base.TRAINER_REGISTRY["sync"] = AlphaSteerTrainer
