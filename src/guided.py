"""Teacher-guided groups: this project's RL method, on verl's trainer (configs/rl_guided.yaml).

A question whose n rollouts all fail gives RLOO nothing to learn from: every advantage is zero.
Such a group is replaced by a guided group, built where the student went wrong. Only a group of n
real outcomes is guided: a tool-provider failure or a judge error is no outcome, and the question
may well be solvable, so such a group keeps its rollouts (the invalid ones train nothing).

1. Restart point. One failed rollout τ is drawn among those with a candidate turn (a draw seeded
   by the question and step). The Qwen3-32B teacher scores every token the student generated in
   τ, on exactly the student's context (one prompt-logprobs request), and the steering rule of SFT
   collection picks the turn s* (`selection.py`: per-turn divergence, then drift onset, with the
   collection config's `steering` settings). The restart state h is τ before turn s*: its tokens,
   chat, turn counters and the budgets it used.

2. Group: n = n_s + m·K rollouts from h replace the n failed ones (the configs use 4 + 1·4). τ
   itself is not a member: it was picked because it failed, so its reward would bias every baseline.
   - n_s student branches: the student writes turn s* itself and continues.
   - m teacher turns, sampled at h on exactly the student's context (its own system prompt and
     history), as in collection. Restart points are turns with tools still available. A teacher
     turn must pass collection's acceptance rule (`steering.teacher_problem`: a complete, well-formed
     turn whose tool calls are valid and fit the remaining budget); its tools then run once and K
     student continuations start after its observations. A turn that fails the rule is resampled
     once, as in collection; if it fails again, or its tools fail, or its observations overflow the
     response budget, it is dropped and its K slots become student branches.

3. Credit, with rewards R in {0, 1} (the restored prefix and the teacher's turn are context, mask 0):
   - student branch b      A_b  = R_b  − mean of the other student branches
   - continuation (j, k)   A_jk = R_jk − mean of the other continuations of teacher turn j
   - teacher turn j        w_j  = max(0, Q_j − V_S)
     Q_j is the mean reward of teacher turn j's continuations and V_S the mean over the student
     branches: the advantage of the teacher's move over the student's own at h, never negative.
     In all-fail groups the branches rarely succeed, so w_j is mostly Q_j. It is set only when
     every continuation of j and every student branch has an outcome (no provider or judge
     failure): otherwise one success against one failure could give a full weight.

4. Loss. The student's own tokens get verl's clipped RLOO loss (token mean over student tokens).
   Each teacher turn adds SFT's loss on that turn, weighted by w_j:
       β · (1/Q) · Σ_j w_j · (mean over the turn's tokens of −log π_θ(token | context)),
   Q being the questions of one optimizer mini-batch and β = teacher_coef. The teacher's tokens
   were never sampled from the student, so they get a plain likelihood (no importance ratio, no
   clipping), and they stay out of the student loss and its token count: with β = 0 (teacher
   turns as context only) nothing else changes. m = 0 is the student-only restart control.

verl runs everything else. GuidedAgentLoopWorker holds a question's n rollouts until all are
judged and replaces an all-fail group; AlphaSteerTrainer rewrites the advantages after verl's own
pass and writes the teacher weights; alphasteer_ppo_loss adds the imitation term to verl's loss.
setup_worker (a Ray worker setup hook in the configs) installs the trainer and the loss.
"""

import asyncio
import logging
import os
import random
from collections import Counter
from pathlib import Path

import httpx
import ray
import torch
import transfer_queue as tq
import verl.trainer.ppo.v1.trainer_base as trainer_base
from tensordict import TensorDict

from data import load_json, save_json, weights_identity
from rl import ROOT, AlphaSteerAgentLoop, restart_state
from agent import logprob_tables
from selection import eligible_turns, k1_scores, select_turn, turn_divergence
from tools import InfrastructureError
from verl.experimental.agent_loop.agent_loop import DictConfigWrap, ToolListWrap
from verl.trainer.ppo.v1 import AgentLoopManagerTQ, AgentLoopWorkerTQ, PPOTrainerSync
from verl.trainer.ppo.v1.agent_loop_tq import apply_greedy_sampling_params
from verl.utils.metric import AggregationType, Metric
from verl.workers import engine_workers
from verl.workers.utils.losses import ppo_loss
from verl.workers.utils.padding import no_padding_2_padding


logger = logging.getLogger(__name__)
# A dropped teacher turn is resampled once unless its tools failed or its observations overflowed
# the response budget: every other reason is steering.teacher_problem's, which collection resamples.
NOT_RESAMPLED = {"tools_failed", "response_budget"}


def check_settings(config):
    """The guided-group settings (`alphasteer.guided`), checked against the rest of the config."""
    settings = config.alphasteer
    guided = settings.guided
    # AlphaSteerTrainer always replaces verl's advantages with leave-one-out credit (assign_credit),
    # so verl's own pass must be the same estimator; any other name would be silently overridden.
    if config.algorithm.adv_estimator != "rloo":
        raise ValueError("AlphaSteerTrainer's credit is RLOO: set algorithm.adv_estimator to rloo")
    # step_metrics counts every question's first rollouts, which dynamic group filtering would evict.
    if (config.algorithm.get("filter_groups") or {}).get("enable", False):
        raise ValueError("Dynamic group filtering (DAPO) is not part of these runs")
    if not guided.enable:
        return settings
    reward_model = config.reward.reward_model
    if not (reward_model.enable and reward_model.enable_resource_pool):
        raise ValueError("The teacher is the judge's Qwen3-32B server: serve the reward model on its own GPU")
    n_s, m, k = guided.student_branches, guided.teacher_turns, guided.continuations
    if n_s < 2 or m < 0 or (m > 0 and k < 2) or guided.teacher_coef < 0:
        raise ValueError("Guided groups need at least 2 student branches, at least 2 continuations per teacher turn, "
                         "and teacher_coef >= 0")
    if n_s + m * k != config.actor_rollout_ref.rollout.n:
        raise ValueError("student_branches + teacher_turns * continuations must equal rollout.n, the group size")
    if not config.actor_rollout_ref.rollout.calculate_log_probs:
        raise ValueError("Steering needs the student's log-probabilities of its own tokens (rollout.calculate_log_probs)")
    return settings


def restart_points(output, history, max_tool_calls, max_assistant_turns):
    """Turns of a finished trajectory that can be restart points: collection's eligibility rule
    (`selection.eligible_turns`), so tools are always available to the teacher's turn there."""
    turns = [{"token_ids": output.response_ids[turn["start"]:turn["end"]], "tool_calls_before": turn["budget"]["tool_calls"]}
             for turn in history["turns"]]
    return eligible_turns(turns, max_tool_calls, max_assistant_turns)


# ---------------------------------------------------------------------------
# Rollouts: guided groups in verl's agent-loop worker
# ---------------------------------------------------------------------------

@ray.remote
class GuidedAgentLoopWorker(AgentLoopWorkerTQ.__ray_actor_class__):
    """verl's TransferQueue agent-loop worker; all-fail training groups become guided groups.

    verl's worker stores each trajectory as soon as it is judged. This one judges the n
    trajectories of a training question, then decides: a group with a correct answer is stored
    unchanged; an all-fail group is replaced by its guided group (stored under the same question
    uid, so verl's replay buffer sees an ordinary group). Validation is verl's own path. Every
    stored training trajectory carries `extra_fields["guided"]`, its role for the trainer.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        settings = self.config.alphasteer
        self.guided = settings.guided
        collection = load_json(ROOT / settings.base_config)
        self.steering, self.teacher, self.inference = collection["steering"], collection["teacher"], collection["inference"]
        self.seed, self.generated_budget = collection["seed"], self.inference["max_generated_tokens"]

    async def _agent_loop_postprocess(self, output, validate, **kwargs):
        """Judge a finished training trajectory and return it to `_run_prompt` instead of storing it."""
        history = output.extra_fields.pop("history", None)
        kwargs.pop("restart", None)
        if validate:
            return await super()._agent_loop_postprocess(output, validate, **kwargs)
        await self._compute_score([output], kwargs=kwargs)
        return {"output": output, "kwargs": kwargs, "history": history}

    async def _run_prompt(self, prompt, sampling_params, trajectory, trace=False):
        """Run the n rollouts of one question, guide the group if they all failed, then store it.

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
            # verl tags each trajectory with the policy versions that generated it, and its step
            # metrics need them on every trajectory. A tool-provider failure generated nothing, so
            # it takes its group's version (this step's policy, as in sync mode).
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
        if any(output.reward_score for output in outputs):
            return sessions
        uid, settings = prompt["uid"], self.guided
        question_id, step = prompt["extra_info"]["question_id"], int(trajectory["step"])
        record = {"uid": uid, "question_id": question_id, "step": step,
                  "standard": [{"status": output.extra_fields["status"], "final_answer": output.extra_fields["final_answer"]}
                               for output in outputs]}
        if any(output.extra_fields["status"] == "infrastructure_error"
               or output.extra_fields.get("reward_extra_info", {}).get("judge_error") for output in outputs):
            return self._skip(sessions, record, "invalid_rollouts")
        sources = [index for index, session in enumerate(sessions) if session["history"]
                   and restart_points(session["output"], session["history"], self.inference["max_tool_calls"],
                                      self.inference["max_assistant_turns"])]
        if not sources:
            return self._skip(sessions, record, "no_candidate_turn")
        # Seeded by the question and step (verl's uid is new in every run), so a rerun draws the same source.
        record["source"] = random.Random(f"{self.seed}:{question_id}:{step}").choice(sources)
        source = sessions[record["source"]]
        try:
            selection = await self._select(source)
            restart = restart_state(source["output"], source["history"], selection["selected_turn"])
            samples = await self._teacher_samples(restart, settings.teacher_turns) if settings.teacher_turns else []
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
            logger.warning(f"Teacher request for uid={uid} failed: {error!r}")
            return self._skip(sessions, {**record, "error": repr(error)}, "teacher_error")
        record["selection"] = selection

        # Members are (restart state, role). The slots of a dropped teacher turn are student
        # branches, so the group keeps its n rollouts.
        turns = await asyncio.gather(*[self._teacher_members(restart, token_ids, finish_reason, j)
                                       for j, (token_ids, finish_reason) in enumerate(samples)])
        # A teacher turn that collection would reject is resampled once, as in collection.
        retry = [j for j, (entry, _) in enumerate(turns) if entry.get("dropped") and entry["dropped"] not in NOT_RESAMPLED]
        again = []
        if retry:
            try:
                again = await self._teacher_samples(restart, len(retry))
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as error:
                logger.warning(f"Teacher resample for uid={uid} failed: {error!r}")
            redone = await asyncio.gather(*[self._teacher_members(restart, token_ids, finish_reason, j)
                                            for j, (token_ids, finish_reason) in zip(retry, again)])
            for j, (entry, added) in zip(retry, redone):
                turns[j] = ({**entry, "first_attempt": turns[j][0]}, added)
        record["teacher"] = [entry for entry, _ in turns]
        members = [member for _, added in turns for member in added]
        members = [(restart, {"role": "student"})] * (len(sessions) - len(members)) + members

        guided = await self._sessions(prompt, params, trajectory, trace, [state for state, _ in members])
        # The group's accounting for step_metrics, carried by its first member: the replaced roots
        # (the policy's own unassisted rollouts), the teacher's tokens, and why teacher turns dropped.
        output = source["output"]
        accounting = {"roots": [{key: root.extra_fields.get(key) for key in ("status", "tool_calls", "generated_tokens")}
                                for root in outputs],
                      "teacher_prefill": len(output.prompt_ids) + len(output.response_ids),
                      "teacher_generated": sum(len(token_ids) for token_ids, _ in samples + again),
                      "teacher_drops": [entry["dropped"] for entry in record["teacher"] if "dropped" in entry]}
        record.update({key: value for key, value in accounting.items() if key != "roots"})
        record["members"] = []
        for index, (session, (_, role)) in enumerate(zip(guided, members)):
            extra = session["output"].extra_fields
            extra["guided"] = {**role, "turn": selection["selected_turn"], **(accounting if index == 0 else {})}
            record["members"].append({**role, "status": extra["status"], "final_answer": extra["final_answer"],
                                      "reward": session["output"].reward_score,
                                      "judge_error": extra.get("reward_extra_info", {}).get("judge_error")})
        self._save(record)
        return guided

    async def _teacher_members(self, restart, token_ids, finish_reason, j):
        """(record entry, trajectories) of teacher turn j: K continuations, or none if it is dropped."""
        entry = {"text": self.tokenizer.decode(token_ids, skip_special_tokens=False), "tokens": len(token_ids)}
        try:
            # Its own agent loop: teacher_turn keeps the trajectory's budgets on the loop object.
            after = await self._agent_loop().teacher_turn(restart, token_ids, finish_reason)
        except InfrastructureError as error:
            return {**entry, "dropped": "tools_failed", "error": str(error)}, []
        if "dropped" in after:
            return {**entry, **after}, []
        role = {"teacher": j, "teacher_span": after["teacher_span"]}
        return entry, [(after, {"role": "continuation", **role})] * self.guided.continuations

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

        Only the student's generated tokens are scored, turn by turn, against the student's rollout
        log-probabilities. RL samples from the raw policy (temperature 1), so k1 on the sampled
        token is an unbiased estimate of the reverse KL here; collection, which samples at
        temperature 0.6, uses the top-k estimator instead (selection.py).
        """
        output, history, steering = source["output"], source["history"], self.steering
        teacher = await self._teacher_logprobs(output)
        turns = []
        for turn in history["turns"]:
            start, end = turn["start"], turn["end"]  # verl's response cap may cut the last turn short
            student, teacher_turn = output.response_logprobs[start:end], teacher[start:end]
            turns.append(turn_divergence(k1_scores(student, teacher_turn), output.response_ids[start:end],
                                         student, teacher_turn, steering["action_weight"]))
        candidates = restart_points(output, history, self.inference["max_tool_calls"], self.inference["max_assistant_turns"])
        return {**select_turn([turn["d"] for turn in turns], candidates, steering["selection_method"]), "turns": turns}

    async def _teacher_samples(self, restart, count):
        """`count` teacher turns at the restart state: (generated token IDs, finish reason) each.

        The teacher sees exactly the student's tokens: its system prompt, history and generation
        prompt (as in collection). A turn may use the teacher's per-turn limit, but no more than
        the student's remaining token budget or verl's response cap.
        """
        room = min(self.teacher["max_tokens_per_turn"], self.generated_budget - restart["budget"]["generated_tokens"],
                   self.config.actor_rollout_ref.rollout.response_length - restart["response_length"] - 1)
        if room < 1:
            raise ValueError("No token budget is left for a teacher turn")
        teacher = self.teacher
        payload = await self._teacher_request({
            "prompt": restart["token_ids"], "n": count, "max_tokens": room,
            "temperature": teacher["temperature"], "top_p": teacher["top_p"], "top_k": teacher["top_k"],
            "return_token_ids": True})
        choices = sorted(payload["choices"], key=lambda choice: choice["index"])
        return [(list(choice["token_ids"]), choice["finish_reason"]) for choice in choices]


class GuidedAgentLoopManager(AgentLoopManagerTQ):
    """verl's TransferQueue agent-loop manager with GuidedAgentLoopWorker as its workers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = GuidedAgentLoopWorker


# ---------------------------------------------------------------------------
# Credit and loss: guided groups in verl's trainer and actor
# ---------------------------------------------------------------------------

def assign_credit(rows):
    """(advantage of the row's sampled tokens, weight of its teacher turn) for every row.

    `rows` hold uid, role, reward, valid (judged, no infrastructure failure) and, after a
    teacher turn, the turn's index. Within a question, each row belongs to one baseline set:
    the standard rollouts, the student branches, or the trajectories after one teacher turn.
    A row's advantage is its reward minus the mean of the other valid rows of its set
    (leave-one-out, as RLOO); it is 0 if the row is invalid or alone. Invalid rows (a failed
    tool provider or judge) are no outcome at all, so they are left out of every mean.
    Teacher turn j gets w_j = max(0, Q_j − V_S), once, on its first trajectory, and only when
    every trajectory of both sets is valid: imitation weight needs the full comparison.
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
            sets.setdefault(("teacher", row["teacher"]) if row["role"] == "continuation" else row["role"], []).append(index)
        means = {}
        for key, members in sets.items():
            valid = [index for index in members if rows[index]["valid"]]
            total = sum(rows[index]["reward"] for index in valid)
            means[key] = total / len(valid) if valid else None
            if len(valid) > 1:
                for index in valid:
                    credit[index] = (rows[index]["reward"] - (total - rows[index]["reward"]) / (len(valid) - 1), 0.0)
        complete = lambda key: key in sets and all(rows[index]["valid"] for index in sets[key])
        for key, members in sets.items():
            if key[0] == "teacher" and complete(key) and complete("student"):
                credit[members[0]] = (credit[members[0]][0], max(0.0, means[key] - means["student"]))
    return credit


def alphasteer_ppo_loss(config, model_output, data, dp_group=None):
    """verl's PPO loss on the student's tokens, plus the teacher-imitation term (module docstring).

    `teacher_weights` (written by AlphaSteerTrainer, zero outside teacher turns and in every
    arm without them) holds β · w_j / (|turn j| · Q) on the tokens of teacher turn j. Summed over
    a mini-batch's micro-batches, the term is β · (1/Q) · Σ_j w_j · mean NLL of turn j. Teacher
    tokens are not in the response mask, so verl's term and its token count never see them.
    """
    loss, metrics = ppo_loss(config, model_output, data, dp_group)
    log_prob = no_padding_2_padding(model_output["log_probs"], data)
    weights = data.select("teacher_weights").to_padded_tensor()["teacher_weights"]
    # FSDP averages gradients over data-parallel ranks; scale as verl's sft_loss does.
    teacher = -(log_prob * weights).sum() * data["dp_size"]
    metrics["actor/teacher_loss"] = Metric(value=teacher.detach(), aggregation=AggregationType.SUM)
    return loss + teacher, metrics


class AlphaSteerTrainer(PPOTrainerSync):
    """verl's synchronous trainer; guided groups get the split credit of the module docstring.

    verl computes everything up to the advantages as usual: rollout and actor log-probabilities,
    the rollout-correction weights (on the student's own sampled tokens), and RLOO by question.
    Then the advantages are replaced: every group gets the leave-one-out credit of
    `assign_credit` (identical to RLOO for a plain group without failed rows), and the teacher
    turns get their imitation weights (`teacher_weights`, read by alphasteer_ppo_loss).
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
        # Guided groups send teacher requests to the judge's server through verl's reward router.
        # The workers are created after this, from this same config object.
        self.config.alphasteer.teacher_router = self.reward_loop_manager.reward_router_address

    def _compute_advantage(self, batch, metrics):
        batch = super()._compute_advantage(batch, metrics)
        guided = self.settings.guided
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id,
                               select_fields=["uid", "rm_scores", "response_mask", "extra_fields"])
        masks = data["response_mask"].unbind()
        rows = []
        # Non-tensor fields come back as a list, a NonTensorStack or an array, depending on the
        # TransferQueue backend; list() reads all three (as verl's own reward step does).
        for index, (uid, extra, scores) in enumerate(zip(list(data["uid"]), list(data["extra_fields"]),
                                                         data["rm_scores"].unbind())):
            padding = batch.tags[index].get("is_padding", False)
            role = {"role": "padding"} if padding else (extra.get("guided") or {"role": "standard"})
            judge_error = bool((extra.get("reward_extra_info") or {}).get("judge_error"))
            valid = not padding and extra.get("status") != "infrastructure_error" and not judge_error
            rows.append({"uid": uid, "reward": float(scores.sum()), "valid": valid, "status": extra.get("status"),
                         "judge_error": judge_error, "tool_calls": extra.get("tool_calls") or 0,
                         "generated_tokens": extra.get("generated_tokens") or 0,
                         "fresh_tokens": int(masks[index].sum()), **role})
        credit = assign_credit(rows)

        # β · w_j / (|turn j| · Q) on teacher turn j's tokens: see alphasteer_ppo_loss.
        questions = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        scale = guided.teacher_coef / questions if guided.enable else 0.0
        advantages, new_masks, teacher_weights, teacher_tokens = [], [], [], 0
        for index, (row, (advantage, weight)) in enumerate(zip(rows, credit)):
            mask = masks[index].clone() if row["valid"] else torch.zeros_like(masks[index])
            advantages.append(advantage * mask.to(torch.float32))
            new_masks.append(mask)
            turn = torch.zeros(len(mask), dtype=torch.float32)
            if scale * weight > 0:
                start, end = row["teacher_span"][0], min(row["teacher_span"][1], len(mask))
                turn[start:end] = scale * weight / (end - start)
                teacher_tokens += end - start
            teacher_weights.append(turn)

        def nested(tensors):
            return torch.nested.as_nested_tensor(list(tensors), layout=torch.jagged)

        output = {"advantages": nested(advantages), "returns": nested(advantages), "response_mask": nested(new_masks),
                  "loss_mask": nested(new_masks), "teacher_weights": nested(teacher_weights)}
        # Return this write's metadata, as verl's own _compute_advantage does: the actor fetches only
        # the fields the metadata lists (verl's tqbridge), and `teacher_weights` is new here.
        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id,
                                fields=TensorDict(output, batch_size=len(batch.keys)))
        metrics.update(step_metrics(rows, credit, guided.teacher_coef if guided.enable else 0.0,
                                    self.config.actor_rollout_ref.rollout.n, teacher_tokens))
        return batch


def step_metrics(rows, credit, coef, n, teacher_tokens):
    """Per-step metrics of every arm (details per guided group: record_dir).

    The roots are the policy's own first rollouts of this step's questions: the stored rows of
    ordinary groups, and the n rollouts each guided group replaced (its first member carries them).
    alphasteer/ (every arm), over the roots:
      root_accuracy          unassisted accuracy: the valid ordinary rows, plus n failures per guided
                             group (a group is guided only when all n are valid failures)
      answered, response_cap, infrastructure_errors, tool_calls, generated_tokens
                             (response_cap: stopped by verl's response-length cap)
      invalid_rows           over the update's rows instead: the share without a valid outcome
                             (a tool-provider or judge failure), which carry no gradient
    compute/ (every arm): student trajectories and freshly generated student tokens (roots and
      guided members, restored prefixes excluded), judge calls (answered trajectories), and the
      teacher's scoring prefill and generated tokens.
    guided/ (guided arms): all-fail questions (skips for invalid rollouts apart); guided ones;
      skips by reason; teacher turns kept and dropped, by reason; teacher turns whose comparison
      was incomplete (no imitation weight); the mean of Q (continuations) and V (student
      branches); the signed lift Q − V (mean, share above 0); the applied teacher weight β·w;
      trained teacher tokens; cap hits of retries and of continuations; and the share of guided
      groups with an active loss (a nonzero student advantage, or an applied teacher weight).
    """
    def mean(values):
        values = list(values)
        return sum(values) / len(values) if values else 0.0

    groups = {}
    for row, (advantage, weight) in zip(rows, credit):
        if row["role"] != "padding":
            groups.setdefault(row["uid"], []).append((row, advantage, weight))
    guided = [members for members in groups.values() if members[0][0]["role"] in ("student", "continuation")]
    skipped = Counter(members[0][0]["skipped"] for members in groups.values() if members[0][0].get("skipped"))
    stored = [row for members in groups.values() for row, _, _ in members]
    accounting = [next((row for row, _, _ in members if "roots" in row), {}) for members in guided]
    replaced = [root for entry in accounting for root in entry.get("roots", [])]
    roots = [row for row in stored if row["role"] == "standard"] + replaced
    standard = [row for row in stored if row["role"] == "standard" and row["valid"]]
    metrics = {"alphasteer/root_accuracy": sum(row["reward"] for row in standard) / max(len(standard) + n * len(guided), 1),
               "alphasteer/answered": mean(root["status"] == "answered" for root in roots),
               "alphasteer/response_cap": mean(root["status"] == "response_cap" for root in roots),
               "alphasteer/infrastructure_errors": mean(root["status"] == "infrastructure_error" for root in roots),
               "alphasteer/tool_calls": mean(root["tool_calls"] or 0 for root in roots),
               "alphasteer/generated_tokens": mean(root["generated_tokens"] or 0 for root in roots),
               "alphasteer/invalid_rows": mean(not row["valid"] for row in stored),
               "compute/student_trajectories": len(stored) + len(replaced),
               "compute/student_tokens": sum(row["fresh_tokens"] for row in stored) + sum(root["generated_tokens"] or 0 for root in replaced),
               "compute/judge_calls": sum(row["status"] == "answered" for row in stored + replaced),
               "compute/teacher_prefill_tokens": sum(entry.get("teacher_prefill", 0) for entry in accounting),
               "compute/teacher_generated_tokens": sum(entry.get("teacher_generated", 0) for entry in accounting)}
    if not (guided or skipped):
        return metrics
    teachers, retries, lifts, incomplete, active = [], [], [], 0, 0
    for members in guided:
        student = [row for row, _, _ in members if row["role"] == "student"]
        branches = [row["reward"] for row in student if row["valid"]]
        if branches:
            retries.append(mean(branches))
        turns = {}
        for row, _, weight in members:
            if row["role"] == "continuation":
                turns.setdefault(row["teacher"], []).append((row, weight))
        for entries in turns.values():
            rewards = [row["reward"] for row, _ in entries if row["valid"]]
            if not rewards:
                continue
            teachers.append((mean(rewards), coef * max(weight for _, weight in entries)))
            if branches:
                lifts.append(mean(rewards) - mean(branches))
            incomplete += not all(row["valid"] for row in [row for row, _ in entries] + student)
        active += any(advantage != 0 or coef * weight > 0 for _, advantage, weight in members)
    drops = Counter(reason for entry in accounting for reason in entry.get("teacher_drops", []))
    capped = lambda role: mean(row["status"] == "response_cap" for members in guided for row, _, _ in members if row["role"] == role)
    metrics.update({"guided/all_fail_questions": len(guided) + sum(count for reason, count in skipped.items() if reason != "invalid_rollouts"),
                    "guided/guided_questions": len(guided),
                    **{f"guided/skipped_{reason}": count for reason, count in skipped.items()},
                    "guided/teacher_turns": len(teachers), "guided/teacher_dropped": sum(drops.values()),
                    **{f"guided/teacher_dropped_{reason}": count for reason, count in drops.items()},
                    "guided/incomplete_comparisons": incomplete,
                    "guided/teacher_value": mean(value for value, _ in teachers), "guided/retry_value": mean(retries),
                    "guided/lift": mean(lifts), "guided/lift_positive": mean(lift > 0 for lift in lifts),
                    "guided/teacher_weight": mean(weight for _, weight in teachers),
                    "guided/teacher_tokens": teacher_tokens,
                    "guided/response_cap_retries": capped("student"),
                    "guided/response_cap_continuations": capped("continuation"),
                    "guided/groups_with_active_loss": active / len(guided) if guided else 0.0})
    return metrics


def setup_worker():
    """Ray worker setup hook (`ray_kwargs.ray_init.runtime_env` in configs/rl_*.yaml).

    verl looks its trainer up by `trainer.v1.trainer_mode` and treats the name "sync" specially
    (its replay buffer, checkpoint and refill rules), so AlphaSteerTrainer, a PPOTrainerSync,
    takes over that registry entry instead of registering a new name. The actor worker binds its
    loss to `engine_workers.ppo_loss` when it builds its model, so pointing that name at
    alphasteer_ppo_loss adds the teacher term. Every verl process runs this at start-up; only the
    task runner builds the trainer, and only the actor builds the loss.
    """
    trainer_base.TRAINER_REGISTRY["sync"] = AlphaSteerTrainer
    engine_workers.ppo_loss = alphasteer_ppo_loss
