"""Mixed-policy RLOO: this project's RL method, on verl's trainer (configs/rl_mixed_rloo.yaml).

The student makes n on-policy rollouts per question, and every group's credit is leave-one-out
(RLOO). A question whose n rollouts all fail gives RLOO nothing to learn from, so it becomes a
steered group: the teacher writes the one turn where the student went wrong, the student continues
from there, and those steered rollouts join the group. Only a group of n real outcomes is steered:
a tool-provider failure or a judge error is no outcome, so such a group stays as it is (its invalid
rollouts train nothing).

1. Steering point. The largest peak drift selects the source among eligible failed rollouts. The current rollout policy
   supplies its top 20 IDs at each generated position. The teacher scores those exact IDs on the
   same prefix. Collection and RL share the per-turn score and drift-onset ranking.

2. Teacher turn. The teacher writes turn s* on exactly the student's context before it (τ up to s*:
   its system prompt, history and budgets), as in collection. The turn must pass collection's
   acceptance rule (`selection.teacher_problem`: complete, well formed, valid tool calls within the
   remaining budget), and is resampled once if it does not. Its tools then run once. If it is
   dropped (rejected twice, its tools fail, or its observations overflow the response budget), the
   group stays its n failures, which train nothing.

3. Steered rollouts. K student rollouts (`continuations`) continue from after the teacher turn's
   observations and join the group, which then has n + K members.

4. Credit, with rewards R in {0, 1}: every member's advantage is its reward minus the mean reward
   of the group's other valid members (RLOO over the whole group). With all n on-policy rollouts
   failed and c steered rollouts correct, each on-policy rollout gets −c/(n + K − 1) and a correct
   steered rollout 1 − (c − 1)/(n + K − 1): n = 4 and K = 1 give −0.25 and +1.0 for c = 1. Only
   tokens the student sampled get this credit: the steered rollouts' copied prefix and the
   teacher's turn are context (mask 0). τ's own turns before s* are that same prefix, so they are
   context too: the problem began at s*.

5. Loss. The student's tokens get verl's clipped RLOO loss (token mean over student tokens). The
   teacher's turn adds SFT's loss on that turn, weighted by Q, the mean reward of the group's
   steered rollouts:
       β · (1/M) · Σ_groups Q · (mean over the turn's tokens of −log π_θ(token | context)),
   M being the questions of one optimizer mini-batch and β = imitation_coef. The teacher's tokens
   were never sampled from the student, so they get a plain likelihood (no importance ratio, no
   clipping), and they stay out of the student loss and its token count. With β = 0 the teacher's
   turn would only place the student in a better state; nothing else changes.

verl runs everything else. MixedRLOOAgentLoopWorker holds a question's rollouts until all are
judged and steers an all-fail group; AlphaSteerTrainer replaces verl's advantages after its own
pass and writes the imitation weights; alphasteer_ppo_loss adds the imitation term to verl's loss.
setup_worker (a Ray worker setup hook in the config) installs the trainer and the loss.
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
from selection import TOP_K, eligible_turns, scored_turn, select_turn, student_support, support_args, token_roles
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
# the response budget: every other reason is selection.teacher_problem's, which collection resamples.
NOT_RESAMPLED = {"tools_failed", "response_budget"}
TEACHER_ERRORS = (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError)
# Per-trajectory counters of rl.AlphaSteerAgentLoop that step_metrics averages.
COUNTERS = ("tool_calls", "search_queries", "browses", "generated_tokens")
PARTS = ("all", "think", "action")  # token sets of role_sums


def check_settings(config):
    """The method's settings (`alphasteer.mixed_rloo`), checked against the rest of the config."""
    settings = config.alphasteer.mixed_rloo
    # AlphaSteerTrainer replaces verl's advantages with leave-one-out credit over each group
    # (assign_credit), so verl's own pass must be the same estimator.
    if config.algorithm.adv_estimator != "rloo":
        raise ValueError("Mixed-policy RLOO's credit is leave-one-out: set algorithm.adv_estimator to rloo")
    reward_model = config.reward.reward_model
    if not (reward_model.enable and reward_model.enable_resource_pool):
        raise ValueError("The teacher is the judge's Qwen3-32B server: serve the reward model on its own GPU")
    if settings.continuations < 1 or settings.imitation_coef < 0:
        raise ValueError("mixed_rloo needs at least one steered rollout and imitation_coef >= 0")
    if not config.actor_rollout_ref.rollout.calculate_log_probs:
        raise ValueError("Steering needs the student's log-probabilities of its own tokens (rollout.calculate_log_probs)")
    return settings


def turn_kinds(output, history, eos_ids):
    """What the student did at each turn of a trajectory, in collection's terms (the candidates'
    `selection.kinds`): cut_off, answer, tool_after_reasoning or tool_without_reasoning."""
    kinds = []
    for turn in (history or {}).get("turns", []):
        ids = output.response_ids[turn["start"]:turn["end"]]
        kinds.append("cut_off" if not ids or ids[-1] not in eos_ids else "answer" if not turn["tool_call"]
                     else "tool_after_reasoning" if "think" in token_roles(ids) else "tool_without_reasoning")
    return kinds


def restart_points(output, history, max_tool_calls, max_assistant_turns):
    """Turns of a finished trajectory that can be restart points: collection's eligibility rule
    (`selection.eligible_turns`), so tools are always available to the teacher's turn there."""
    turns = [{"token_ids": output.response_ids[turn["start"]:turn["end"]], "tool_calls_before": turn["budget"]["tool_calls"]}
             for turn in history["turns"]]
    return eligible_turns(turns, max_tool_calls, max_assistant_turns)


# ---------------------------------------------------------------------------
# Rollouts: steered groups in verl's agent-loop worker
# ---------------------------------------------------------------------------

@ray.remote
class MixedRLOOAgentLoopWorker(AgentLoopWorkerTQ.__ray_actor_class__):
    """verl's TransferQueue agent-loop worker; all-fail training groups become steered groups.

    verl's worker stores each trajectory as soon as it is judged. This one judges the n on-policy
    trajectories of a training question, then decides: a group with a correct answer is stored as
    it is; an all-fail group is stored with its steered rollouts, under the same question uid.
    verl's replay buffer gathers a group by uid and pads the batch with no-op rows, so groups may
    differ in size. Validation is verl's own path. Every stored training trajectory carries
    `extra_fields["mixed_rloo"]`, its role for the trainer.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings = self.config.alphasteer.mixed_rloo
        collection = load_json(ROOT / self.config.alphasteer.base_config)
        self.steering, self.teacher, self.inference = collection["steering"], collection["teacher"], collection["inference"]
        self.seed, self.generated_budget = collection["seed"], self.inference["max_generated_tokens"]
        self.eos_ids = {self.tokenizer.convert_tokens_to_ids(token) for token in ("<|im_end|>", "<|endoftext|>")}

    async def _agent_loop_postprocess(self, output, validate, **kwargs):
        """Judge a finished training trajectory and return it to `_run_prompt` instead of storing it."""
        history = output.extra_fields.pop("history", None)
        kwargs.pop("restart", None)
        if validate:
            return await super()._agent_loop_postprocess(output, validate, **kwargs)
        await self._compute_score([output], kwargs=kwargs)
        return {"output": output, "kwargs": kwargs, "history": history}

    async def _run_prompt(self, prompt, sampling_params, trajectory, trace=False):
        """Run the n on-policy rollouts of one question, steer the group if they all failed, store it.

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
                session["output"].extra_fields["mixed_rloo"] = {"role": "on_policy"}
            sessions += await self._steer(prompt, sessions, params, trajectory, trace)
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

    async def _sessions(self, prompt, params, trajectory, trace, restarts, first=0):
        """Run one trajectory per restart state (None: from the question), concurrently.

        Session IDs start at `first`: verl stores a trajectory under {uid}_{session}_{index}, so the
        steered rollouts number on from the on-policy ones. Every trajectory finishes before an
        error is raised, so none writes after its group failed.
        """
        tasks = [asyncio.create_task(self._run_agent_loop(params, trajectory=trajectory, trace=trace, session_id=first + index,
                                                          restart=restart, **prompt))
                 for index, restart in enumerate(restarts)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return results

    async def _steer(self, prompt, sessions, params, trajectory, trace):
        """The steered rollouts of an all-fail group (module docstring); none for any other group."""
        outputs = [session["output"] for session in sessions]
        if any(output.reward_score for output in outputs):
            return []
        uid = prompt["uid"]
        question_id, step = prompt["extra_info"]["question_id"], int(trajectory["step"])
        record = {"uid": uid, "question_id": question_id, "step": step,
                  "on_policy": [{"status": session["output"].extra_fields["status"],
                                 "final_answer": session["output"].extra_fields["final_answer"],
                                 "tool_calls": session["output"].extra_fields["tool_calls"],
                                 "turns": turn_kinds(session["output"], session["history"], self.eos_ids)}
                                for session in sessions]}
        if any(output.extra_fields["status"] == "infrastructure_error"
               or output.extra_fields.get("reward_extra_info", {}).get("judge_error") for output in outputs):
            return self._skip(sessions, record, "invalid_rollouts")
        sources = [index for index, session in enumerate(sessions) if session["history"]
                   and restart_points(session["output"], session["history"], self.inference["max_tool_calls"],
                                      self.inference["max_assistant_turns"])]
        if not sources:
            return self._skip(sessions, record, "no_candidate_turn")
        # Shuffle once to break exact ties reproducibly. Compare each rollout at its own
        # best eligible turn; the peak drift is a heuristic for intervention opportunity.
        random.Random(f"{self.seed}:{question_id}:{step}").shuffle(sources)
        best = (-1.0, -1.0)
        prefill = 0
        record["source_scores"] = []
        try:
            for index in sources:
                ranked = await self._select(sessions[index])
                prefill += ranked["prefill_per_model"]
                turn = ranked["selected_turn"]
                score = (ranked["sigma"][turn], ranked["d"][turn])
                record["source_scores"].append({"rollout": index, "turn": turn, "sigma": score[0], "d": score[1]})
                if score > best:
                    best, selection, record["source"] = score, ranked, index
            source = sessions[record["source"]]
            restart = restart_state(source["output"], source["history"], selection["selected_turn"])
            token_ids, finish_reason = await self._teacher_sample(restart)
        except TEACHER_ERRORS as error:
            logger.warning(f"Teacher request for uid={uid} failed: {error!r}")
            return self._skip(sessions, {**record, "error": repr(error)}, "teacher_error")
        record["selection"] = selection
        span = source["history"]["turns"][selection["selected_turn"]]
        record["student_turn"] = self.tokenizer.decode(source["output"].response_ids[span["start"]:span["end"]],
                                                       skip_special_tokens=False)
        generated = len(token_ids)
        entry, after = await self._teacher_turn(restart, token_ids, finish_reason)
        drops = [entry["dropped"]] if after is None else []
        if after is None and entry["dropped"] not in NOT_RESAMPLED:
            # A teacher turn that collection would reject is resampled once, as in collection.
            try:
                token_ids, finish_reason = await self._teacher_sample(restart)
            except TEACHER_ERRORS as error:
                logger.warning(f"Teacher resample for uid={uid} failed: {error!r}")
            else:
                generated += len(token_ids)
                second, after = await self._teacher_turn(restart, token_ids, finish_reason)
                entry = {**second, "first_attempt": entry}
                drops += [second["dropped"]] if after is None else []
        record["teacher"] = entry
        # The group's accounting for step_metrics, carried by its first on-policy rollout.
        accounting = {"teacher_prefill": prefill,
                      "student_prefill": prefill, "teacher_generated": generated, "teacher_drops": drops}
        if after is None:
            return self._skip(sessions, {**record, **accounting}, "teacher_dropped", accounting)
        steered = await self._sessions(prompt, params, trajectory, trace, [after] * self.settings.continuations,
                                       first=len(sessions))
        turn = selection["selected_turn"]
        # τ's turns before s*: the prefix its steered rollouts continued from (no credit, see 4.).
        source["output"].extra_fields["mixed_rloo"]["steered_from"] = source["history"]["turns"][turn]["start"]
        sessions[0]["output"].extra_fields["mixed_rloo"]["group"] = {"all_fail": True, **accounting}
        record.update(accounting)
        record["steered"] = []
        for session in steered:
            extra = session["output"].extra_fields
            extra["mixed_rloo"] = {"role": "steered", "turn": turn, "teacher_span": after["teacher_span"]}
            record["steered"].append({"splice_check": extra.get("splice_check", {"reason": "no_student_turn"}),
                                      "status": extra["status"], "final_answer": extra["final_answer"],
                                      "reward": session["output"].reward_score,
                                      "judge_error": extra.get("reward_extra_info", {}).get("judge_error"),
                                      "tool_calls": extra["tool_calls"],
                                      "turns": turn_kinds(session["output"], session["history"], self.eos_ids)})
        self._save(record)
        return steered

    async def _teacher_turn(self, restart, token_ids, finish_reason):
        """(record entry, the state after the teacher's turn and its observations, or None if dropped)."""
        entry = {"text": self.tokenizer.decode(token_ids, skip_special_tokens=False), "tokens": len(token_ids)}
        try:
            # Its own agent loop: teacher_turn keeps the trajectory's budgets on the loop object.
            after = await self._agent_loop().teacher_turn(restart, token_ids, finish_reason)
        except InfrastructureError as error:
            return {**entry, "dropped": "tools_failed", "error": str(error)}, None
        if "dropped" in after:
            return {**entry, **after}, None
        return entry, after

    def _skip(self, sessions, record, reason, accounting=None):
        """Store an all-fail group as it is (it trains nothing), recording why it was not steered."""
        sessions[0]["output"].extra_fields["mixed_rloo"]["group"] = {"all_fail": True, "skipped": reason, **(accounting or {})}
        self._save({**record, "skipped": reason})
        return []

    def _save(self, record):
        """One JSON per all-fail question and step: the selection, the teacher turn and the steered rollouts."""
        if self.settings.record_dir:
            path = Path(self.settings.record_dir) / f"step-{record['step']:05d}" / f"{record['uid']}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            save_json(path, record)

    def _agent_loop(self):
        """An agent loop built as verl's worker builds one (for AlphaSteerAgentLoop.teacher_turn)."""
        return AlphaSteerAgentLoop(trainer_config=DictConfigWrap(self.config), server_manager=self.llm_client,
                                   tokenizer=self.tokenizer, processor=self.processor, hf_model_type=self.hf_model_type,
                                   dataset_cls=self.dataset_cls, data_config=DictConfigWrap(self.config.data),
                                   tools=ToolListWrap(self.tools))

    async def _model_request(self, body, student=False):
        """POST to the Qwen3-32B server through verl's reward router, with the teacher's retries."""
        address = self.config.alphasteer.student_server if student else self.config.alphasteer.teacher_router
        model = self.config.actor_rollout_ref.model.path if student else self.config.reward.reward_model.model_path
        url = f"http://{address}/v1/completions"
        for attempt in range(self.teacher["retries"] + 1):
            try:
                async with httpx.AsyncClient(timeout=self.config.alphasteer.teacher_timeout_seconds) as client:
                    response = await client.post(url, json={"model": model, **body})
                    response.raise_for_status()
                return response.json()
            except httpx.HTTPError:
                if attempt == self.teacher["retries"]:
                    raise
                await asyncio.sleep(2 ** attempt)

    async def _select(self, source):
        """Rescore the synchronized rollout policy and teacher on identical token prefixes."""
        output, history = source["output"], source["history"]
        candidates = restart_points(output, history, self.inference["max_tool_calls"], self.inference["max_assistant_turns"])
        sequence = list(output.prompt_ids) + list(output.response_ids)
        prefix_length = len(output.prompt_ids)
        spans = [(prefix_length + turn["start"], min(len(sequence), prefix_length + turn["end"]))
                 for turn in history["turns"]]
        first, last = spans[candidates[0]][0], spans[candidates[-1]][1]
        # RL history is append-only, so one prefill per model covers all eligible turns.
        body = {"prompt": sequence[:last], "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": TOP_K}
        student = await self._model_request(body, student=True)
        own = logprob_tables(student["choices"][0]["prompt_logprobs"][first:])
        support = [student_support(row) for row in own]
        teacher = await self._model_request({**body, "vllm_xargs": support_args(support)})
        other = logprob_tables(teacher["choices"][0]["prompt_logprobs"][first:])
        if len(own) != last - first or len(other) != last - first:
            raise ValueError("Model score response is misaligned with the RL trajectory")
        turns = [None] * len(spans)
        for index in candidates:
            start, end = spans[index]
            segment = slice(start - first, end - first)
            turns[index], _, _ = scored_turn(sequence[start:end], own[segment], other[segment],
                                             support[segment], self.steering["action_weight"])
        result = select_turn([turn["d"] if turn else 0.0 for turn in turns], candidates)
        return {**result, "turns": turns, "estimator": "topk", "prefill_per_model": last}

    async def _teacher_sample(self, restart):
        """One teacher turn at the restart state: (generated token IDs, finish reason).

        The teacher sees exactly the student's tokens: its system prompt, history and generation
        prompt (as in collection). A turn may use the teacher's per-turn limit, but no more than
        the student's remaining token budget or verl's response cap.
        """
        room = min(self.teacher["max_tokens_per_turn"], self.generated_budget - restart["budget"]["generated_tokens"],
                   self.config.actor_rollout_ref.rollout.response_length - restart["response_length"] - 1)
        if room < 1:
            raise ValueError("No token budget is left for a teacher turn")
        teacher = self.teacher
        payload = await self._model_request({
            "prompt": restart["token_ids"], "n": 1, "max_tokens": room,
            "temperature": teacher["temperature"], "top_p": teacher["top_p"], "top_k": teacher["top_k"],
            "return_token_ids": True})
        choice = payload["choices"][0]
        return list(choice["token_ids"]), choice["finish_reason"]


class MixedRLOOAgentLoopManager(AgentLoopManagerTQ):
    """verl's TransferQueue agent-loop manager with MixedRLOOAgentLoopWorker as its workers."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = MixedRLOOAgentLoopWorker


# ---------------------------------------------------------------------------
# Credit and loss: mixed groups in verl's trainer and actor
# ---------------------------------------------------------------------------

def assign_credit(rows):
    """(advantage of the row's sampled tokens, imitation weight of its teacher turn) for every row.

    `rows` hold uid, role (on_policy, steered or padding), reward and valid (judged, no
    infrastructure failure). Leave-one-out over the whole group of a question, on-policy and
    steered rows alike: a valid row's advantage is its reward minus the mean reward of the group's
    other valid rows (0 if it has none). Invalid rows are no outcome: they are left out of every
    mean and train nothing. A steered group's teacher turn gets Q, the mean reward of its valid
    steered rows, once, on the first of them (the turn's tokens are the same in every one).
    """
    credit = [(0.0, 0.0)] * len(rows)
    groups = {}
    for index, row in enumerate(rows):
        if row["role"] != "padding":
            groups.setdefault(row["uid"], []).append(index)
    for indices in groups.values():
        valid = [index for index in indices if rows[index]["valid"]]
        total = sum(rows[index]["reward"] for index in valid)
        if len(valid) > 1:
            for index in valid:
                credit[index] = (rows[index]["reward"] - (total - rows[index]["reward"]) / (len(valid) - 1), 0.0)
        steered = [index for index in valid if rows[index]["role"] == "steered"]
        if steered:
            credit[steered[0]] = (credit[steered[0]][0], sum(rows[index]["reward"] for index in steered) / len(steered))
    return credit


def alphasteer_ppo_loss(config, model_output, data, dp_group=None):
    """verl's PPO loss on the student's tokens, plus the imitation term (module docstring).

    `imitation_weights` (written by AlphaSteerTrainer, zero outside teacher turns) holds
    β · Q / (|turn| · M) on the tokens of a steered group's teacher turn. Summed over a mini-batch's
    micro-batches, the term is β · (1/M) · Σ Q · mean NLL of the turn. Teacher tokens are not in
    the response mask, so verl's term and its token count never see them.
    """
    loss, metrics = ppo_loss(config, model_output, data, dp_group)
    log_prob = no_padding_2_padding(model_output["log_probs"], data)
    weights = data.select("imitation_weights").to_padded_tensor()["imitation_weights"]
    # FSDP averages gradients over data-parallel ranks; scale as verl's sft_loss does.
    imitation = -(log_prob * weights).sum() * data["dp_size"]
    metrics["actor/imitation_loss"] = Metric(value=imitation.detach(), aggregation=AggregationType.SUM)
    return loss + imitation, metrics


class AlphaSteerTrainer(PPOTrainerSync):
    """verl's synchronous trainer; mixed groups get the credit of the module docstring.

    verl computes everything up to the advantages as usual: rollout and actor log-probabilities,
    the rollout-correction weights (on the student's own sampled tokens), and RLOO by question.
    Then the advantages are replaced by `assign_credit` (identical to verl's RLOO for an ordinary
    group without failed rows), and the teacher turns get their imitation weights
    (`imitation_weights`, read by alphasteer_ppo_loss).
    """

    def _setup(self):
        self.settings = check_settings(self.config)
        parent = Path(self.config.actor_rollout_ref.model.path).resolve()
        directory = Path(self.config.trainer.default_local_dir)
        directory.mkdir(parents=True, exist_ok=True)
        # The initialization, recorded for evaluation reports (a record, never a gate: a resume from
        # a different parent simply records the new one).
        save_json(directory / "lineage.json", {"parent_checkpoint": os.path.relpath(parent, ROOT),
                                               "parent_sha256": weights_identity(parent)})
        super()._setup()
        # Steered groups send teacher requests to the judge's server through verl's reward router.
        # The workers are created after this, from this same config object.
        self.config.alphasteer.teacher_router = self.reward_loop_manager.reward_router_address
        self.config.alphasteer.student_server = self.llm_server_manager.server_addresses[0]

    def _compute_advantage(self, batch, metrics):
        batch = super()._compute_advantage(batch, metrics)
        # verl's old-log-prob pass stored the current policy's log-probability and entropy (T = the
        # rollout temperature) at every response position, teacher-turn tokens included.
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id,
                               select_fields=["uid", "rm_scores", "responses", "response_mask", "old_log_probs",
                                              "entropy", "extra_fields"])
        masks = data["response_mask"].unbind()
        responses, log_probs, entropies = (data[key].unbind() for key in ("responses", "old_log_probs", "entropy"))
        rows = []
        # Non-tensor fields come back as a list, a NonTensorStack or an array, depending on the
        # TransferQueue backend; list() reads all three (as verl's own reward step does).
        for index, (uid, extra, scores) in enumerate(zip(list(data["uid"]), list(data["extra_fields"]),
                                                         data["rm_scores"].unbind())):
            padding = batch.tags[index].get("is_padding", False)
            role = {"role": "padding"} if padding else (extra.get("mixed_rloo") or {"role": "on_policy"})
            judge_error = bool((extra.get("reward_extra_info") or {}).get("judge_error"))
            valid = not padding and extra.get("status") != "infrastructure_error" and not judge_error
            token_ids = responses[index].tolist()
            row = {"uid": uid, "reward": float(scores.sum()), "valid": valid, "status": extra.get("status"),
                   "judge_error": judge_error, **{key: extra.get(key) or 0 for key in COUNTERS},
                   "fresh_tokens": int(masks[index].sum()),
                   "entropy": role_sums(token_ids, entropies[index], own_turns(masks[index])), **role}
            if row["role"] == "steered" and row["status"] != "infrastructure_error":
                # A failed continuation is an empty trajectory: no teacher turn to score.
                row["teacher_nll"] = role_sums(token_ids, -log_probs[index], [row["teacher_span"]])
            rows.append(row)
        credit = assign_credit(rows)

        # β · Q / (|turn| · M) on the teacher turn's tokens, M the questions of one mini-batch.
        scale = self.settings.imitation_coef / self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        advantages, new_masks, imitation_weights, teacher_tokens = [], [], [], 0
        for index, (row, (advantage, weight)) in enumerate(zip(rows, credit)):
            mask = masks[index].clone() if row["valid"] else torch.zeros_like(masks[index])
            mask[:row.get("steered_from", 0)] = 0  # τ's turns before s*: the prefix its steered rollouts share
            advantages.append(advantage * mask.to(torch.float32))
            new_masks.append(mask)
            turn = torch.zeros(len(mask), dtype=torch.float32)
            if scale * weight > 0:
                start, end = row["teacher_span"][0], min(row["teacher_span"][1], len(mask))
                turn[start:end] = scale * weight / (end - start)
                teacher_tokens += end - start
            imitation_weights.append(turn)

        def nested(tensors):
            return torch.nested.as_nested_tensor(list(tensors), layout=torch.jagged)

        output = {"advantages": nested(advantages), "returns": nested(advantages), "response_mask": nested(new_masks),
                  "loss_mask": nested(new_masks), "imitation_weights": nested(imitation_weights)}
        # Return this write's metadata, as verl's own _compute_advantage does: the actor fetches only
        # the fields the metadata lists (verl's tqbridge), and `imitation_weights` is new here.
        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id,
                                fields=TensorDict(output, batch_size=len(batch.keys)))
        metrics.update(step_metrics(rows, credit, self.settings.imitation_coef, teacher_tokens))
        return batch


def own_turns(mask):
    """(start, end) of every run of mask-1 response positions: each is one of the student's own
    turns, whole (tool observations, restored prefixes and teacher turns are mask 0)."""
    edges = torch.nn.functional.pad(mask.long(), (1, 1)).diff()
    return list(zip((edges == 1).nonzero().flatten().tolist(), (edges == -1).nonzero().flatten().tolist()))


def role_sums(token_ids, values, spans):
    """{part: [sum, count]} of a per-position value over whole assistant turns ((start, end) spans).

    "all" is every position of the turns; "think" and "action" are those selection.token_roles
    scores as reasoning or as the tool call or answer after it (as steering's divergence does:
    control tokens and empty reasoning are neither).
    """
    values = values.tolist()
    sums = {part: [0.0, 0] for part in PARTS}
    for start, end in spans:
        for value, role in zip(values[start:end], token_roles(token_ids[start:end])):
            for part in ("all", role) if role else ("all",):
                sums[part][0] += value
                sums[part][1] += 1
    return sums


def step_metrics(rows, credit, coef, teacher_tokens):
    """Per-step metrics (details per steered group: record_dir).

    alphasteer/, over the on-policy rollouts (the policy's own, unassisted):
      root_accuracy, answered, response_cap (stopped by verl's response-length cap),
      infrastructure_errors, tool_calls, search_queries, browses, generated_tokens;
      early_answer (answered after at most two tool calls) and early_wrong (answered after at
      most two tool calls and judged wrong: evaluation's early-wrong rate);
      entropy: the policy's entropy before this step's update, a token mean over its own tokens
      (verl's actor/entropy also counts the steered rollouts); entropy_think and entropy_action
      over the tokens `role_sums` assigns to reasoning and to the action after it;
      and invalid_rows, over every row of the update: the share without a valid outcome (a
      tool-provider or judge failure).
    compute/: student trajectories, freshly generated student tokens (restored prefixes and teacher
      turns excluded), judge calls, and the teacher's scoring prefill and generated tokens.
    steered/:
      all_fail_questions, steered_questions, skipped_<reason>, teacher_dropped[_<reason>];
      q (mean reward of a group's steered rollouts), q_positive (share of steered groups with
      Q > 0), imitation_weight (the applied β·Q), teacher_tokens (trained), response_cap (of the
      steered rollouts);
      entropy[_think|_action]: as for alphasteer/, over the steered rollouts' own tokens (the
      continuation after the teacher turn);
      teacher_nll[_think|_action]: the student's mean NLL of a teacher turn's tokens before this
      step's update (over all of them, the quantity the imitation term trains), averaged over the
      step's teacher turns, Q = 0 included;
      signal_ordinary_questions and signal_steered_questions: the questions whose group trains
      something (a nonzero advantage, or an applied imitation weight), by kind of group;
      all_correct_questions: ordinary questions whose valid rollouts are all correct (no signal).
    A token-mean metric is left out of a step that has no such tokens.
    """
    def mean(values):
        values = list(values)
        return sum(values) / len(values) if values else 0.0

    def token_mean(sums, part):
        count = sum(entry[part][1] for entry in sums)
        return sum(entry[part][0] for entry in sums) / count if count else None

    groups = {}
    for row, (advantage, weight) in zip(rows, credit):
        if row["role"] != "padding":
            groups.setdefault(row["uid"], []).append((row, advantage, weight))
    stored = [row for members in groups.values() for row, _, _ in members]
    on_policy = [row for row in stored if row["role"] == "on_policy"]
    infos = [row["group"] for row in on_policy if "group" in row]
    kinds = {uid: any(row["role"] == "steered" for row, _, _ in members) for uid, members in groups.items()}
    steered = [members for uid, members in groups.items() if kinds[uid]]
    ordinary = [members for uid, members in groups.items() if not kinds[uid]]
    trains = lambda members: any(advantage != 0 or coef * weight > 0 for _, advantage, weight in members)
    all_correct = lambda members: min((row["reward"] for row, _, _ in members if row["valid"]), default=0) > 0
    early = lambda row: row["status"] == "answered" and row["tool_calls"] <= 2
    qs = [mean(row["reward"] for row, _, _ in members if row["role"] == "steered" and row["valid"]) for members in steered]
    skipped = Counter(info["skipped"] for info in infos if info.get("skipped"))
    drops = Counter(reason for info in infos for reason in info.get("teacher_drops", []))
    valid = [row for row in on_policy if row["valid"]]
    continuations = [row for members in steered for row, _, _ in members if row["role"] == "steered"]
    # Each teacher turn once: its tokens are the same in every steered rollout of the group.
    turns = [next((row["teacher_nll"] for row, _, _ in members if "teacher_nll" in row), None) for members in steered]
    token_metrics = {}
    for part in PARTS:
        suffix = "" if part == "all" else f"_{part}"
        nll = [turn[part][0] / turn[part][1] for turn in turns if turn and turn[part][1]]
        values = {f"alphasteer/entropy{suffix}": token_mean([row["entropy"] for row in on_policy], part),
                  f"steered/entropy{suffix}": token_mean([row["entropy"] for row in continuations], part),
                  f"steered/teacher_nll{suffix}": mean(nll) if nll else None}
        token_metrics.update({key: value for key, value in values.items() if value is not None})
    return {"alphasteer/root_accuracy": mean(row["reward"] for row in valid),
            "alphasteer/answered": mean(row["status"] == "answered" for row in on_policy),
            "alphasteer/response_cap": mean(row["status"] == "response_cap" for row in on_policy),
            "alphasteer/infrastructure_errors": mean(row["status"] == "infrastructure_error" for row in on_policy),
            **{f"alphasteer/{key}": mean(row[key] for row in on_policy) for key in COUNTERS},
            "alphasteer/early_answer": mean(early(row) for row in on_policy),
            "alphasteer/early_wrong": mean(early(row) and row["valid"] and row["reward"] == 0 for row in on_policy),
            "alphasteer/invalid_rows": mean(not row["valid"] for row in stored),
            **token_metrics,
            "compute/student_trajectories": len(stored),
            "compute/student_tokens": sum(row["fresh_tokens"] for row in stored),
            "compute/judge_calls": sum(row["status"] == "answered" for row in stored),
            "compute/student_scoring_tokens": sum(info.get("student_prefill", 0) for info in infos),
            "compute/teacher_prefill_tokens": sum(info.get("teacher_prefill", 0) for info in infos),
            "compute/teacher_generated_tokens": sum(info.get("teacher_generated", 0) for info in infos),
            "steered/all_fail_questions": sum(info.get("skipped") != "invalid_rollouts" for info in infos),
            "steered/steered_questions": len(steered),
            **{f"steered/skipped_{reason}": count for reason, count in skipped.items()},
            "steered/teacher_dropped": sum(drops.values()),
            **{f"steered/teacher_dropped_{reason}": count for reason, count in drops.items()},
            "steered/q": mean(qs), "steered/q_positive": mean(q > 0 for q in qs),
            "steered/imitation_weight": coef * mean(qs),
            "steered/teacher_tokens": teacher_tokens,
            "steered/response_cap": mean(row["status"] == "response_cap" for members in steered
                                         for row, _, _ in members if row["role"] == "steered"),
            "steered/signal_ordinary_questions": sum(trains(members) for members in ordinary),
            "steered/signal_steered_questions": sum(trains(members) for members in steered),
            "steered/all_correct_questions": sum(all_correct(members) for members in ordinary)}


def setup_worker():
    """Ray worker setup hook (`ray_kwargs.ray_init.runtime_env` in configs/rl_mixed_rloo.yaml).

    verl looks its trainer up by `trainer.v1.trainer_mode` and treats the name "sync" specially
    (its replay buffer, checkpoint and refill rules), so AlphaSteerTrainer, a PPOTrainerSync,
    takes over that registry entry instead of registering a new name. The actor worker binds its
    loss to `engine_workers.ppo_loss` when it builds its model, so pointing that name at
    alphasteer_ppo_loss adds the imitation term. Every verl process runs this at start-up; only the
    task runner builds the trainer, and only the actor builds the loss.
    """
    trainer_base.TRAINER_REGISTRY["sync"] = AlphaSteerTrainer
    engine_workers.ppo_loss = alphasteer_ppo_loss
