"""Mixed-policy RLOO on verl's synchronous trainer.

`rollout.n` on-policy roots share a question. When all validly fail, draw one eligible
source uniformly with the question-and-step seed: one failed root is steered, never all of
them. The live student and teacher score its turns on the student's top-20 support. Replace
the winning turn with one valid teacher tool turn, execute its tools once, and add
`continuations` student rollouts from that state.

Each valid row receives reward minus the mean of the other valid rewards. Train only
sampled student tokens and mask the selected source before the intervention. For each
teacher turn, add βQ/M times its mean token NLL once. Q is the valid continuations'
mean reward and M is the configured nominal question batch size. Teacher tokens stay
outside PPO clipping, importance weighting, and the student-token denominator.

The worker owns group formation and caps the trajectories in flight, so their prefixes stay in
vLLM's cache between turns. The trainer writes masks and credit through TransferQueue, and saves
the policy once, after the last step: the end of the pool, the time budget, or a STOP file.
The actor's loss hook adds the imitation term to verl's clipped policy loss."""

import asyncio
import logging
import math
import os
import random
import time
from collections import Counter
from pathlib import Path

import httpx
import ray
import torch
import transfer_queue as tq
import verl.trainer.ppo.v1.trainer_base as trainer_base
from tensordict import TensorDict

from data import save_json, save_provenance, weights_identity
from rl_agent import ROOT, AlphaSteerAgentLoop, collection_config, model_request, prefix_digest, restart_state, served_model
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
NOT_RESAMPLED = {"tools_failed", "response_budget", "generated_budget"}
# Per-trajectory counters of rl_agent.AlphaSteerAgentLoop that step_metrics averages.
COUNTERS = ("tool_calls", "search_queries", "browses", "generated_tokens")
PARTS = ("all", "think", "action")  # token sets of role_sums


def check_settings(config):
    """The method's settings (`alphasteer.mixed_rloo`), checked against the rest of the config."""
    settings = config.alphasteer.mixed_rloo
    # AlphaSteerTrainer replaces verl's advantages with leave-one-out credit over each group
    # (assign_credit), so verl's own pass must be the same estimator.
    if config.algorithm.adv_estimator != "rloo":
        raise ValueError("Mixed-policy RLOO's credit is leave-one-out: set algorithm.adv_estimator to rloo")
    if config.reward.reward_model.enable:
        raise ValueError("The judge and teacher are the collection config's Qwen3-32B server, which `main.py rl` starts "
                         "beside verl: set reward.reward_model.enable to false")
    rollout = config.actor_rollout_ref.rollout
    if rollout.n < 2:
        raise ValueError("RLOO needs at least two on-policy rollouts")
    if settings.enable_steering and rollout.max_model_len <= rollout.prompt_length + rollout.response_length:
        raise ValueError("Scoring needs a generation position beyond the maximum trajectory length")
    if (config.actor_rollout_ref.actor.use_dynamic_bsz and
            config.actor_rollout_ref.actor.ppo_max_token_len_per_gpu < rollout.prompt_length + rollout.response_length):
        raise ValueError("Actor token capacity must cover a complete trajectory")
    if settings.continuations < 1 or settings.imitation_coef < 0:
        raise ValueError("mixed_rloo needs at least one steered rollout and imitation_coef >= 0")
    if not config.actor_rollout_ref.rollout.calculate_log_probs:
        raise ValueError("Rollout correction needs the sampled student log-probabilities")
    hours, cap = config.alphasteer.max_hours, config.alphasteer.concurrent_trajectories
    if (hours is not None and hours <= 0) or cap < 1:
        raise ValueError("alphasteer.max_hours must be positive (or null) and concurrent_trajectories at least 1")
    return settings


def judge_usage(extra):
    return {key: value for key, value in (extra.get("reward_extra_info") or {}).items()
            if key.startswith("judge_") and key != "judge_error"}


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
    """Judge roots before storing them, steer eligible all-fail groups, and publish all
    members under one uid. Validation follows verl's standard path."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.settings = self.config.alphasteer.mixed_rloo
        # Trajectories in flight, this worker's share of `concurrent_trajectories`. verl would start
        # every rollout of the batch at once; far more than the KV cache holds would evict each
        # trajectory's prefix between its turns, so every turn would prefill its whole context again.
        workers = self.config.actor_rollout_ref.rollout.agent.num_workers
        self.slots = asyncio.Semaphore(math.ceil(self.config.alphasteer.concurrent_trajectories / workers))
        collection = collection_config(self.config.alphasteer.base_config)
        self.steering, self.teacher, self.inference = collection["steering"], collection["teacher"], collection["inference"]
        self.teacher_url = self.teacher["base_url"].rstrip("/") + "/completions"
        self.seed, self.generated_budget = collection["seed"], self.inference["max_generated_tokens"]
        self.eos_ids = {self.tokenizer.convert_tokens_to_ids(token) for token in ("<|im_end|>", "<|endoftext|>")}

    async def _agent_loop_postprocess(self, output, validate, **kwargs):
        """Judge a finished training trajectory and return it to `_run_prompt` instead of storing it."""
        history = output.extra_fields.pop("history", None)
        kwargs.pop("restart", None)
        if validate:
            return await super()._agent_loop_postprocess(output, validate, **kwargs)
        counts = kwargs.pop("dispatch_work")
        counts.update(output.extra_fields.get("work", {}))
        counts["student_trajectories"] += 1
        await self._compute_score([output], kwargs=kwargs)
        counts.update(judge_usage(output.extra_fields))
        return {"output": output, "kwargs": kwargs, "history": history}

    async def _run_prompt(self, prompt, sampling_params, trajectory, trace=False):
        """Publish the group after all its sessions settle, including a per-dispatch usage record."""
        if trajectory["validate"]:
            return await super()._run_prompt(prompt, sampling_params, trajectory, trace)
        uid = prompt["uid"]
        await tq.async_kv_put(key=uid, partition_id="train", tag={"status": "running"})
        work, steering_work = Counter(), Counter()
        prompt = {**prompt, "dispatch_work": work}
        try:
            n = prompt.pop("__rollout_n__", self.config.actor_rollout_ref.rollout.n)
            params = dict(sampling_params)
            if not prompt.pop("__do_sample__", True):
                apply_greedy_sampling_params(params)
            sessions = await self._run_rollouts(prompt, params, trajectory, trace, [None] * n)
            for session in sessions:
                session["output"].extra_fields["mixed_rloo"] = {"role": "on_policy"}
            if self.settings.enable_steering:
                sessions += await self._steer(prompt, sessions, params, trajectory, trace, steering_work)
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
        try:
            if self.settings.record_dir:
                path = Path(self.settings.record_dir).parent / "usage" / f"step-{int(trajectory['step']):05d}" / f"{uid}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                save_json(path, {"question_id": prompt["extra_info"]["question_id"], "status": status,
                                 "work": work + steering_work})
        finally:
            await tq.async_kv_put(key=uid, partition_id="train", tag={"status": status})

    async def _run_rollouts(self, prompt, params, trajectory, trace, restarts, first=0):
        """Run the sessions, at most `self.slots` of the worker's at a time, and settle siblings
        before publishing a group failure. Continuation session IDs follow the roots so
        TransferQueue keys stay unique."""
        async def session(index, restart):
            async with self.slots:
                return await self._run_agent_loop(params, trajectory=trajectory, trace=trace, session_id=first + index,
                                                  restart=restart, **prompt)

        tasks = [asyncio.create_task(session(index, restart)) for index, restart in enumerate(restarts)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, BaseException):
                raise result
        return results

    async def _steer(self, prompt, sessions, params, trajectory, trace, work):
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
        index = random.Random(f"{self.seed}:{question_id}:{step}").choice(sources)
        source = sessions[index]
        record.update(source=index, eligible_sources=sources)
        drops, attempts = [], []
        accounting = {"work": work, "teacher_drops": drops}
        try:
            selection = await self._select(source, work)
            turn = selection["selected_turn"]
            record["selection"] = selection
            restart = restart_state(source["output"], source["history"], turn)
            span = source["history"]["turns"][turn]
            if self.settings.verify_scoring and span["input_sha256"] != prefix_digest(restart["token_ids"]):
                raise ValueError("Reconstructed source prefix differs from the original student generation request")
            record["student_turn"] = self.tokenizer.decode(source["output"].response_ids[span["start"]:span["end"]],
                                                           skip_special_tokens=False)
            record["room_before_teacher"] = self._room(restart)
            after = None
            for _ in range(2):
                room = self._room(restart)
                if min(room.values()) <= 1:
                    drops.append("generated_budget" if room["generated"] <= 1 else "response_budget")
                    break
                token_ids, finish_reason = await self._teacher_sample(restart, work)
                entry, after = await self._teacher_turn(restart, token_ids, finish_reason, work)
                entry["room_after_teacher"] = {k: v - len(token_ids) for k, v in room.items()}
                attempts.append(entry)
                record["teacher"] = entry
                if after is not None:
                    record["room_after_observation"] = self._room(after)
                    break
                drops.append(entry["dropped"])
                if entry["dropped"] in NOT_RESAMPLED:
                    break
            record["earlier_teacher_attempts"] = attempts[:-1]
        except httpx.TransportError as error:
            return self._skip(sessions, {**record, "error": repr(error)}, "teacher_error", accounting)
        except (httpx.HTTPStatusError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as error:
            # Surface serving/patch contract errors on the trainer before the optimizer update.
            accounting["contract_error"] = repr(error)
            return self._skip(sessions, record, "model_contract", accounting)
        if after is None:
            return self._skip(sessions, record, "teacher_dropped", accounting)
        steered = await self._run_rollouts(prompt, params, trajectory, trace, [after] * self.settings.continuations,
                                          first=len(sessions))
        turn = selection["selected_turn"]
        # τ's turns before s*: the prefix its steered rollouts continued from (no credit, see 4.).
        source["output"].extra_fields["mixed_rloo"]["steered_from"] = source["history"]["turns"][turn]["start"]
        sessions[0]["output"].extra_fields["mixed_rloo"]["group"] = {"all_fail": True, **accounting}
        record.update(accounting)
        record["steered"] = []
        for draw, session in enumerate(steered):
            extra = session["output"].extra_fields
            extra["mixed_rloo"] = {"role": "steered", "draw": draw, "turn": turn, "teacher_span": after["teacher_span"]}
            record["steered"].append({"splice_check": extra.get("splice_check", {"reason": "no_student_turn"}),
                                      "status": extra["status"], "final_answer": extra["final_answer"],
                                      "reward": session["output"].reward_score,
                                      "judge_error": extra.get("reward_extra_info", {}).get("judge_error"),
                                      "tool_calls": extra["tool_calls"],
                                      "turns": turn_kinds(session["output"], session["history"], self.eos_ids)})
        self._save(record)
        return steered

    async def _teacher_turn(self, restart, token_ids, finish_reason, work):
        """(record entry, the state after the teacher's turn and its observations, or None if dropped)."""
        entry = {"text": self.tokenizer.decode(token_ids, skip_special_tokens=False), "tokens": len(token_ids)}
        loop = self._agent_loop()
        try:
            # Its own agent loop: teacher_turn keeps the trajectory's budgets on the loop object.
            after = await loop.teacher_turn(restart, token_ids, finish_reason)
        except InfrastructureError as error:
            return {**entry, "dropped": "tools_failed", "error": str(error)}, None
        finally:
            work.update(loop.work)
        if "dropped" in after:
            return {**entry, **after}, None
        return entry, after

    def _skip(self, sessions, record, reason, accounting=None):
        """Store an all-fail group as it is (it trains nothing), recording why it was not steered."""
        sessions[0]["output"].extra_fields["mixed_rloo"]["group"] = {"all_fail": True, "skipped": reason, **(accounting or {})}
        self._save({**record, **(accounting or {}), "skipped": reason})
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

    async def _model_request(self, body, work, stage, student=False):
        """A completion from the live rollout policy (`student`) or the teacher's server (the judge's)."""
        url = f"http://{self.config.alphasteer.student_server}/v1/completions" if student else self.teacher_url
        model = self.config.actor_rollout_ref.model.path if student else self.teacher["model"]
        return await model_request(url, {"model": model, **body}, self.config.alphasteer.teacher_timeout_seconds,
                                   self.teacher["retries"], work, stage)

    async def _select(self, source, work):
        """Prefill the exact emitted sequence. Only assistant spans contribute support and scores."""
        output, history = source["output"], source["history"]
        candidates = restart_points(output, history, self.inference["max_tool_calls"], self.inference["max_assistant_turns"])
        sequence = list(output.prompt_ids) + list(output.response_ids)
        prefix = len(output.prompt_ids)
        spans = [(prefix + turn["start"], prefix + turn["end"]) for turn in history["turns"]]
        first, last = spans[candidates[0]][0], spans[candidates[-1]][1]
        if first <= 0 or last > len(sequence):
            raise ValueError("Candidate span lies outside the emitted sequence")
        body = {"prompt": sequence[:last], "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": TOP_K}

        async def tables(request, student):
            stage = "student_scoring" if student else "teacher_scoring"
            result = await self._model_request(request, work, stage, student)
            entries = result["choices"][0]["prompt_logprobs"]
            if len(entries) != last:
                raise ValueError("Prompt scores differ in length from the emitted trajectory")
            return [logprob_tables(entries[start:end]) for start, end in (spans[i] for i in candidates)]

        student = await tables(body, True)
        # The patch expects a contiguous suffix. Gap rows use legal placeholder IDs;
        # their results are discarded. This saves host parsing, not transformer prefill.
        support = [range(TOP_K)] * (last - first)
        for i, rows in zip(candidates, student, strict=True):
            start, end = spans[i]
            support[start - first:end - first] = [student_support(row) for row in rows]
        teacher = await tables({**body, "vllm_xargs": support_args(support)}, False)
        turns = [None] * len(spans)
        for i, own, other in zip(candidates, student, teacher, strict=True):
            start, end = spans[i]
            ids = support[start - first:end - first]
            turns[i], _, _ = scored_turn(sequence[start:end], own, other, ids, self.steering["action_weight"])
            if self.settings.verify_scoring:
                # First and last predictions of each span bracket tool gaps and any prefill chunks.
                for pos in sorted({start, end - 1}):
                    j = pos - start
                    observed = sequence[pos]
                    gap = abs(own[j][observed] - output.response_logprobs[pos - prefix])
                    if not gap <= 0.05:
                        raise ValueError(f"Student rollout/rescore mismatch at {pos}: {gap}")
                    for token in {observed, ids[j][-1]}:
                        check = {**body, "prompt": sequence[:pos] + [token], "prompt_logprobs": 1}
                        raw = await self._model_request(check, work, "verification")
                        forced = logprob_tables(raw["choices"][0]["prompt_logprobs"][-1:])[0][token]
                        if not abs(forced - other[j][token]) <= 0.05:
                            raise ValueError(f"Independent teacher forcing differs at {pos}, token {token}")
        result = select_turn([turn["d"] if turn else 0.0 for turn in turns], candidates)
        return {**result, "turns": turns, "estimator": "topk", "prefill_per_model": last}

    def _room(self, restart):
        return {"response": self.config.actor_rollout_ref.rollout.response_length - restart["response_length"],
                "generated": self.generated_budget - restart["budget"]["generated_tokens"]}

    async def _teacher_sample(self, restart, work):
        """Generate on the exact restart tokens with room left for a continuation."""
        room = min(self.teacher["max_tokens_per_turn"], self.generated_budget - restart["budget"]["generated_tokens"] - 1,
                   self.config.actor_rollout_ref.rollout.response_length - restart["response_length"] - 1)
        if room < 1:
            raise ValueError("No token budget is left for a teacher turn")
        teacher = self.teacher
        payload = await self._model_request({
            "prompt": restart["token_ids"], "n": 1, "max_tokens": room,
            "temperature": teacher["temperature"], "top_p": teacher["top_p"], "top_k": teacher["top_k"],
            "return_token_ids": True}, work, "teacher_generation")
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


def training_fields(rows, masks, credit, coef, nominal_questions):
    """Actor tensors aligned to response positions. The imitation scale uses nominal questions per update."""
    # β · Q / (|turn| · M) on the teacher turn's tokens, M the configured nominal number of questions.
    scale = coef / nominal_questions
    advantages, new_masks, imitation_weights, teacher_tokens = [], [], [], 0
    for index, (row, (advantage, weight)) in enumerate(zip(rows, credit)):
        mask = masks[index].clone() if row["valid"] else torch.zeros_like(masks[index])
        mask[:row.get("steered_from", 0)] = 0  # τ's turns before s*: the prefix its steered rollouts share
        advantages.append(advantage * mask.to(torch.float32))
        new_masks.append(mask)
        turn = torch.zeros(len(mask), dtype=torch.float32)
        if scale * weight > 0:
            start, end = row["teacher_span"]
            if not 0 <= start < end <= len(mask) or mask[start:end].any():
                raise ValueError(f"Invalid teacher imitation span for {row['uid']}")
            turn[start:end] = scale * weight / (end - start)
            teacher_tokens += end - start
        imitation_weights.append(turn)

    def nested(tensors):
        return torch.nested.as_nested_tensor(list(tensors), layout=torch.jagged)

    output = {"advantages": nested(advantages), "returns": nested(advantages), "response_mask": nested(new_masks),
              "loss_mask": nested(new_masks), "imitation_weights": nested(imitation_weights)}
    return output, teacher_tokens


def alphasteer_ppo_loss(config, model_output, data, dp_group=None):
    """verl's PPO loss on the student's tokens, plus the imitation term (module docstring).

    `imitation_weights` (written by AlphaSteerTrainer, zero outside teacher turns) holds
    β · Q / (|turn| · M) on the tokens of a steered group's teacher turn. Summed over a mini-batch's
    micro-batches, the term is β · (1/M) · Σ Q · mean NLL of the turn. Teacher tokens are not in
    the response mask, so verl's term and its token count never see them.
    """
    # A mini-batch can be entirely invalid or padding. Its PG numerator is zero.
    if data["batch_num_tokens"] == 0:
        data = data.clone(recurse=False)
        data.set_non_tensor("batch_num_tokens", 1)
    loss, metrics = ppo_loss(config, model_output, data, dp_group)
    log_prob = no_padding_2_padding(model_output["log_probs"], data)
    weights = data.select("imitation_weights").to_padded_tensor()["imitation_weights"]
    # FSDP averages gradients over data-parallel ranks; scale as verl's sft_loss does.
    imitation = -(log_prob * weights).sum() * data["dp_size"]
    metrics["actor/imitation_loss"] = Metric(value=imitation.detach(), aggregation=AggregationType.SUM)
    return loss + imitation, metrics


class AlphaSteerTrainer(PPOTrainerSync):
    """Keep verl's rollout correction and replace its advantages with valid mixed-group credit."""

    def _setup(self):
        self.started = time.monotonic()  # the time budget counts start-up too
        self.settings = check_settings(self.config)
        parent = Path(self.config.actor_rollout_ref.model.path).resolve()
        directory = Path(self.config.trainer.default_local_dir)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "STOP").unlink(missing_ok=True)  # left by an earlier run
        initialization = {"parent_checkpoint": os.path.relpath(parent, ROOT), "parent_sha256": weights_identity(parent)}
        super()._setup()
        # The run saves only its final policy, so it always starts at step 0 from this parent; evaluation
        # finds this file above the exported model (agent.training_lineage).
        save_json(directory / "lineage.json", initialization)
        rollout = self.config.actor_rollout_ref.rollout
        save_provenance(directory, "rl", {"configured_parent": initialization,
                                          "flashinfer_sampler": os.getenv("VLLM_USE_FLASHINFER_SAMPLER"),
                                          "continuations": self.settings.continuations,
                                          "steering_enabled": self.settings.enable_steering,
                                          "max_hours": self.config.alphasteer.max_hours,
                                          "concurrent_trajectories": self.config.alphasteer.concurrent_trajectories,
                                          "rollout_engine": dict(rollout.engine_kwargs.vllm)})
        # Top-20 scoring asks the live rollout policy. The workers are created after this, from this
        # same config object.
        self.config.alphasteer.student_server = self.llm_server_manager.server_addresses[0]

    def _submit_batch_to_rollout(self, batch):
        count = super()._submit_batch_to_rollout(batch)
        self.questions_dispatched = getattr(self, "questions_dispatched", 0) + count
        return count

    def on_train_begin(self):
        super().on_train_begin()
        self.step_seconds, self.step_ended = [], time.monotonic()

    def on_step_end(self):
        """Save once, after the last step, and end the run there.

        The last step is the pool's last batch, the last one that fits in `alphasteer.max_hours`
        (the next would end past the budget at the mean step time so far), or the one during which
        a STOP file appeared in the checkpoint directory. Shortening the run this way sets verl's
        step count to the current step, so its loop ends after this step's logging.
        """
        super().on_step_end()  # wake the rollout engine with the updated weights
        now = time.monotonic()
        self.step_seconds.append(now - self.step_ended)
        self.step_ended = now
        directory = Path(self.config.trainer.default_local_dir)
        hours = self.config.alphasteer.max_hours
        reason = ("pool" if self.global_steps >= self.total_training_steps
                  else "stop_file" if (directory / "STOP").exists()
                  else "time_budget" if hours and now - self.started + sum(self.step_seconds) / len(self.step_seconds) > hours * 3600
                  else None)
        if reason is None:
            return
        save_freq = self.config.trainer.save_freq
        if not (save_freq > 0 and (reason == "pool" or self.global_steps % save_freq == 0)):  # else verl has just saved
            self._save_checkpoint()
        self.total_training_steps = self.global_steps
        (directory / "STOP").unlink(missing_ok=True)
        save_json(directory / "stopped.json", {"reason": reason, "step": self.global_steps,
                                               "questions": self.global_steps * self.config.data.train_batch_size,
                                               "hours": (time.monotonic() - self.started) / 3600,
                                               "step_hours": [seconds / 3600 for seconds in self.step_seconds]})
        print(f"RL ends after step {self.global_steps} ({reason}); policy saved", flush=True)

    def on_init_end(self):
        super().on_init_end()  # the synchronized rollout engine is awake
        # Exercise both routes before dispatching any live web-tool requests.
        collection = collection_config(self.config.alphasteer.base_config)
        student = "http://" + self.config.alphasteer.student_server
        teacher = collection["teacher"]["base_url"].rstrip("/").removesuffix("/v1")
        with httpx.Client(timeout=self.config.alphasteer.teacher_timeout_seconds, trust_env=False) as client:
            def model_id(address, expected):
                response = client.get(f"{address}/v1/models")
                response.raise_for_status()
                return served_model(response.json(), expected)

            def complete(address, name, body):
                response = client.post(f"{address}/v1/completions", json={"model": name, **body})
                response.raise_for_status()
                return response.json()["choices"][0]

            policy = model_id(student, self.config.actor_rollout_ref.model.path)
            judge = model_id(teacher, collection["teacher"]["model"])
            if self.settings.enable_steering:
                prompt = [151644, 8948, 198, 40, 30]
                body = {"prompt": prompt, "max_tokens": 1, "temperature": 0., "prompt_logprobs": TOP_K}
                own = logprob_tables(complete(student, policy, body)["prompt_logprobs"][-2:])
                ids = [student_support(row) for row in own]
                other = logprob_tables(complete(teacher, judge, {**body, "vllm_xargs": support_args(ids)})["prompt_logprobs"][-2:])
                scored_turn(prompt[-2:], own, other, ids, 0.5)
                chosen = ids[-1][-1]
                probe = {"prompt": [*prompt[:-1], chosen], "max_tokens": 1, "prompt_logprobs": 1, "return_token_ids": True}
                result = complete(teacher, judge, probe)
                forced = logprob_tables(result["prompt_logprobs"][-1:])[0][chosen]
                if not result["token_ids"] or not abs(forced - other[-1][chosen]) <= 0.05:
                    raise ValueError("Live teacher support differs from independent teacher forcing")
                if self.settings.verify_scoring:
                    # Exercise multiple prefill chunks at the configured trajectory cap before web work.
                    length = self.config.data.max_prompt_length + self.config.data.max_response_length
                    long_body = {**body, "prompt": random.Random(769).choices(range(256, 8192), k=length)}
                    entries = complete(student, policy, long_body)["prompt_logprobs"]
                    if len(entries) != length:
                        raise ValueError("Incomplete long student prefill")
                    support = [student_support(row) for row in logprob_tables(entries[1:])]
                    del entries
                    entries = complete(teacher, judge, {**long_body, "vllm_xargs": support_args(support)})["prompt_logprobs"]
                    if len(entries) != length or not set(support[-1]).issubset(logprob_tables(entries[-1:])[0]):
                        raise ValueError("Incomplete long teacher prefill")
                    del entries, support
                    print(f"Long Top-20 prefill passed on both servers ({length} prompt tokens)", flush=True)
            from grading import JUDGE_RESPONSE_FORMAT, judge_messages, parse_verdict
            response = client.post(f"{teacher}/v1/chat/completions", json={
                "model": judge, "messages": judge_messages("What is 1 + 1?", "2", "2"), "temperature": 0.,
                "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False},
                "response_format": JUDGE_RESPONSE_FORMAT})
            response.raise_for_status()
            if not parse_verdict(response.json()["choices"][0])["correct"]:
                raise ValueError("The live judge rejected its known-answer startup check")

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
            role = {"role": "padding"} if padding else extra["mixed_rloo"]
            judge_error = bool((extra.get("reward_extra_info") or {}).get("judge_error"))
            valid = not padding and extra.get("status") != "infrastructure_error" and not judge_error
            token_ids = responses[index].tolist()
            row = {"uid": uid, "reward": float(scores.sum()), "valid": valid, "status": extra.get("status"),
                   "judge_error": judge_error, **{key: extra.get(key) or 0 for key in COUNTERS},
                   "fresh_tokens": int(masks[index].sum()),
                   "entropy": role_sums(token_ids, entropies[index], student_turn_spans(masks[index])), **role}
            if row["role"] == "steered" and row["status"] != "infrastructure_error":
                # A failed continuation is an empty trajectory: no teacher turn to score.
                row["teacher_nll"] = role_sums(token_ids, -log_probs[index], [row["teacher_span"]])
            row["work"] = extra.get("work", {})
            row["judge_work"] = judge_usage(extra)
            if not padding and row.get("group", {}).get("contract_error"):
                # The group was stored unsteered and trains nothing; `steered/skipped_model_contract`
                # counts these per step (a run where it stays high is not steering).
                logger.warning("Steering contract failed for %s: %s", uid, row["group"]["contract_error"])
            rows.append(row)
        credit = assign_credit(rows)

        nominal_questions = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        output, teacher_tokens = training_fields(rows, masks, credit, self.settings.imitation_coef, nominal_questions)
        # For the configured single actor rank and sequential sampler these slices are
        # exactly the optimizer batches. Keep the fixed nominal imitation scale visible.
        actor = self.config.actor_rollout_ref.actor
        if self.config.trainer.n_gpus_per_node * self.config.trainer.nnodes == 1 and not actor.shuffle:
            width = nominal_questions * self.config.actor_rollout_ref.rollout.n
            for j, start in enumerate(range(0, len(rows), width), 1):
                stop = start + width
                real = [row for row in rows[start:stop] if row["role"] != "padding"]
                metrics.update({f"optimizer/{j}/real_rows": len(real),
                                f"optimizer/{j}/questions": len({r["uid"] for r in real}),
                                f"optimizer/{j}/student_tokens": sum(int(x.sum()) for x in output["response_mask"].unbind()[start:stop]),
                                f"optimizer/{j}/teacher_weight": sum(float(x.sum()) for x in output["imitation_weights"].unbind()[start:stop])})
        # Return this write's metadata, as verl's own _compute_advantage does: the actor fetches only
        # the fields the metadata lists (verl's tqbridge), and `imitation_weights` is new here.
        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id,
                                fields=TensorDict(output, batch_size=len(batch.keys)))
        metrics.update(step_metrics(rows, credit, self.settings.imitation_coef, teacher_tokens))
        metrics["compute/questions_dispatched"] = self.questions_dispatched
        self.questions_dispatched = 0
        return batch


def student_turn_spans(mask):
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
    """Aggregate real rows by uid. Entropy is token-weighted, teacher NLL and Q are group means.
    Invalid continuations supply neither a reward observation nor a teacher weight.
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
    observed = [[row["reward"] for row, _, _ in members if row["role"] == "steered" and row["valid"]] for members in steered]
    qs = [mean(rewards) for rewards in observed if rewards]
    paired_draws = []
    for members in steered:
        draws = {row.get("draw"): row["reward"] for row, _, _ in members if row["role"] == "steered" and row["valid"]}
        if 0 in draws and 1 in draws:
            paired_draws.append((draws[0], draws[1]))
    work = Counter()
    for row in stored:
        work.update(row["work"])
        work.update(row["judge_work"])
        work[f"{row['role']}_student_tokens"] += row["work"].get("student_tokens", 0)
    for info in infos:
        work.update(info.get("work", {}))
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
            **{f"compute/{key}": value for key, value in work.items()},
            "compute/judge_calls": work["judge_requests"],
            "compute/search_queries": work["search_queries"], "compute/browses": work["browses"],
            "compute/questions_stored": len(groups),
            "compute/padding_rows": len(rows) - len(stored),
            "compute/student_scoring_tokens": work["student_scoring_prompt_tokens"],
            "compute/teacher_prefill_tokens": work["teacher_scoring_prompt_tokens"] + work["teacher_generation_prompt_tokens"],
            "compute/teacher_generated_tokens": work["teacher_generation_completion_tokens"],
            "steered/valid_first_two": len(paired_draws),
            "steered/second_only_rescues": sum(first == 0 and second == 1 for first, second in paired_draws),
            "steered/eligible_questions": sum(info.get("skipped") not in ("invalid_rollouts", "no_candidate_turn") for info in infos),
            "steered/no_valid_continuation": len(steered) - len(qs),
            "steered/all_fail_questions": sum(info.get("skipped") != "invalid_rollouts" for info in infos),
            "steered/steered_questions": len(steered),
            **{f"steered/skipped_{reason}": count for reason, count in skipped.items()},
            "steered/teacher_dropped": sum(drops.values()),
            **{f"steered/teacher_dropped_{reason}": count for reason, count in drops.items()},
            **({"steered/q": mean(qs), "steered/q_positive": mean(q > 0 for q in qs),
                "steered/imitation_weight": coef * mean(qs)} if qs else {}),
            "steered/teacher_tokens": teacher_tokens,
            "steered/response_cap": mean(row["status"] == "response_cap" for members in steered
                                         for row, _, _ in members if row["role"] == "steered"),
            "steered/signal_ordinary_questions": sum(trains(members) for members in ordinary),
            "steered/signal_steered_questions": sum(trains(members) for members in steered),
            "steered/all_correct_questions": sum(all_correct(members) for members in ordinary)}


def setup_worker():
    """Install the custom sync trainer and actor loss in Ray workers before engine creation.
    Keeping the sync registry key preserves verl's checkpoint, replay and refill behavior."""
    logger.info("Ray worker sampler environment VLLM_USE_FLASHINFER_SAMPLER=%s", os.getenv("VLLM_USE_FLASHINFER_SAMPLER"))
    trainer_base.TRAINER_REGISTRY["sync"] = AlphaSteerTrainer
    engine_workers.ppo_loss = alphasteer_ppo_loss
