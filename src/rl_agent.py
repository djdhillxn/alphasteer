"""DeepForge RL data, token-level search episodes and binary judge reward for verl.
Group formation, credit and actor updates live in rl_trainer.py."""

import asyncio
import hashlib
import json
import logging
import time
from array import array
from collections import Counter
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx

from agent import FINAL_STEP, final_answer, same_model, new_episode, utc_now
from data import dataset_settings, load_dataset, load_json, save_json, save_provenance
from grading import JUDGE_RESPONSE_FORMAT, judge_messages, parse_verdict, reference_answer
from selection import teacher_problem
from tools import TOOL_SCHEMAS, InfrastructureError, WebTools, tool_usage
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState, ToolAgentLoop
from verl.tools.schemas import OpenAIFunctionToolSchema, ToolResponse


ROOT = Path(__file__).resolve().parents[1]
AGENT_NAME = "alphasteer"
# The budget and tool-use counters a restart state carries over (`AlphaSteerAgentLoop.state`).
BUDGET_KEYS = ("tool_calls", "search_queries", "browses", "generated_tokens", "final_step")


# ---------------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------------

def prefix_digest(token_ids):
    """Same-process identity of the token sequence submitted to a smoke generation."""
    return hashlib.sha256(array("I", token_ids)).hexdigest()


def rl_row(config, task, index):
    """One verl dataset row: the chat the agent starts from, the reference answer, and our IDs.

    The prompt is the exact starting state of a baseline episode (the system prompt, then the
    question). The reference goes to the reward function only; the agent never sees it.
    """
    return {"data_source": task["dataset"], "agent_name": AGENT_NAME,
            "prompt": new_episode(config, task, attempt=0)["messages"],
            "reward_model": {"style": "model", "ground_truth": reference_answer(task)},
            "extra_info": {"index": index, "question_id": task["id"], "depth": task.get("depth"),
                           "tier": task.get("tier"), "question": task["question"]}}


def prepare_rl_data(config, output=None):
    """Prepare the training slice for verl.

    The slice is one contiguous range of the prepared pool, an order that is already seeded and
    stratified, with deduplicated questions. verl reads it in file order, so a rerun trains on the
    same questions, and a range apart from SFT collection shares no question with it (DATASETS.md).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    base = load_json(ROOT / config["base_config"])
    data = base["data"]
    if not dataset_settings(data["name"]).get("official_training_split"):
        raise ValueError("RL requires an official training pool; evaluation benchmarks stay out of training")
    records, manifest = load_dataset(data, ROOT / data["directory"], data.get("split"))
    output = ROOT / Path(output or config["output"]).expanduser()
    start, count = config["train"]["offset"], config["train"]["limit"]
    if start < 0 or count < 1 or start + count > len(records):
        raise ValueError(f"Invalid {data['name']} training slice")
    tasks = records[start:start + count]
    rows = [rl_row(base, task, index) for index, task in enumerate(tasks)]
    output.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rows), output / "train.parquet")
    bucket_key = "tier" if tasks and "tier" in tasks[0] else "depth"
    summary = {"train": {"questions": len(tasks), f"{bucket_key}_counts": dict(Counter(str(t.get(bucket_key)) for t in tasks))}}
    save_json(output / "data_manifest.json", manifest)
    save_json(output / "manifest.json", {"stage": "rl_data", "created_at_utc": utc_now(), "config": config, **summary})
    save_provenance(output, "rl_data")
    return {"output": str(output), **summary}


# ---------------------------------------------------------------------------
# The search agent as a verl agent loop
# ---------------------------------------------------------------------------

# verl creates one agent-loop object per trajectory but reuses its worker process, so the
# collection config and the web tools (HTTP clients, on-disk cache) are loaded once per process.
@lru_cache(maxsize=None)
def collection_config(base_config):
    return load_json(ROOT / base_config)


@lru_cache(maxsize=None)
def worker_resources(base_config, tool_cache):
    """Share a configured web client between episodes on this worker."""
    config = collection_config(base_config)
    return config, WebTools(config["tools"], ROOT / tool_cache)


def answer_text(text):
    """The answer part of a generated turn: after the reasoning, without end-of-turn tokens."""
    if "<think>" in text and "</think>" not in text:
        return ""
    answer = text.split("</think>")[-1]
    for token in ("<|im_end|>", "<|endoftext|>"):
        answer = answer.replace(token, "")
    return answer.strip()


class AlphaSteerAgentLoop(ToolAgentLoop):
    """The search agent on verl's continuous-token state machine. Budgets, tools and grading
    match collection. A restart restores exact token IDs and budgets, masking the copied prefix.
    History records the response offsets used to reconstruct each possible steering point."""

    def __init__(self, *args, tools=None, **kwargs):
        # verl's tool registry is not used: the tools are ours (one schema source, tools.py).
        super().__init__(*args, tools=None, **kwargs)
        settings = self.config.alphasteer
        config, self.web = worker_resources(settings.base_config, settings.tool_cache)
        inference = config["inference"]
        self.max_tool_calls = inference["max_tool_calls"]
        self.max_turns = inference["max_assistant_turns"]
        self.turn_tokens = inference["max_tokens_per_turn"]
        self.generated_budget = inference["max_generated_tokens"]
        self.retries = settings.rollout_retries
        self.verify_scoring = settings.mixed_rloo.verify_scoring
        # Rendered exactly as in collection (verl's schema model would drop `items`/`additionalProperties`).
        self.tool_schemas = TOOL_SCHEMAS
        self.tools = {schema["function"]["name"]: SimpleNamespace(tool_schema=OpenAIFunctionToolSchema.model_validate(schema))
                      for schema in TOOL_SCHEMAS}
        # Our budgets replace verl's turn limits, and every tool call of a turn is executed.
        self.max_assistant_turns, self.max_user_turns, self.max_parallel_calls = None, None, 1024
        self.eos_ids = {self.tokenizer.convert_tokens_to_ids(token) for token in ("<|im_end|>", "<|endoftext|>")}

    def new_state(self, retry=0):
        """Outcome and budget counters of a fresh trajectory."""
        return {"status": None, "final_answer": None, "tool_calls": 0, "search_queries": 0, "browses": 0,
                "generated_tokens": 0, "final_step": False, "retries": retry, "error": None}

    async def run(self, sampling_params, restart=None, **kwargs):
        """Run one trajectory; restart it after a tool-provider failure, like collection's retries.

        `restart` (a restart state) starts the trajectory from that prefix instead of the
        question. A trajectory that still fails is kept with an empty training mask (no tokens
        trained) and status `infrastructure_error`; the reward function gives it 0 without
        calling the judge.
        """
        kwargs.pop("dispatch_work", None)  # belongs to the group worker
        self.work = Counter()
        self.restart = restart
        for retry in range(self.retries + 1):
            self.state, self.turns = self.new_state(retry), []
            self.work["trajectory_attempts"] += 1
            start_tokens = self.work["student_tokens"]
            try:
                output = await super().run(sampling_params, **kwargs)
            except InfrastructureError as error:
                self.work["failed_attempt_student_tokens"] += self.work["student_tokens"] - start_tokens
                self.state.update(status="infrastructure_error", error=json.dumps(error.details, default=str))
                continue
            if self.state["status"] is None:
                # verl stopped the loop on its response-length cap (rollout.response_length): a turn
                # that ended exactly there, or tool observations that did not fit.
                self.state["status"] = "response_cap"
            output.extra_fields.update(self.state, work=dict(self.work))
            # Restart points for steered groups. The mixed-policy worker removes them before the
            # trajectory is stored (the chat holds every tool observation).
            output.extra_fields["history"] = {"messages": self.agent_data.messages, "turns": self.turns}
            return output
        prompt_ids = await self.ct_build_initial_tokens(list(kwargs["raw_prompt"]), tools=self.tool_schemas)
        eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        return AgentLoopOutput(prompt_ids=prompt_ids, response_ids=[eos], response_mask=[0], response_logprobs=[0.0],
                               num_turns=1, metrics={}, extra_fields={**self.state, "work": dict(self.work)})

    def restore(self, agent_data, restart):
        """Load a restart state into `agent_data` and the budgets; its response tokens are context."""
        length = restart["response_length"]
        agent_data.prompt_ids = list(restart["token_ids"])
        agent_data.response_mask = [0] * length
        # verl aligns log-probabilities with the mask; context positions carry 0.0, as for tools.
        agent_data.response_logprobs = [0.0] * length if self.rollout_config.calculate_log_probs else []
        agent_data.messages = list(restart["messages"])
        agent_data.user_turns, agent_data.assistant_turns = restart["user_turns"], restart["assistant_turns"]
        self.state.update(restart["budget"])

    def snapshot(self, agent_data):
        """The restart state at the current point of the trajectory."""
        return {"token_ids": list(agent_data.prompt_ids), "response_length": len(agent_data.response_mask),
                "messages": list(agent_data.messages), "user_turns": agent_data.user_turns,
                "assistant_turns": agent_data.assistant_turns,
                "budget": {key: self.state[key] for key in BUDGET_KEYS}}

    async def _handle_pending_state(self, agent_data, sampling_params):
        self.agent_data = agent_data
        if self.restart is None:
            return await super()._handle_pending_state(agent_data, sampling_params)
        self.restore(agent_data, self.restart)
        return AgentState.GENERATING

    async def teacher_turn(self, restart, token_ids, finish_reason):
        """Validate the teacher's exact tokens against collection's rule, splice them as context,
        and execute the tools once. All continuations share the returned observations and teacher span."""
        self.state = self.new_state()
        self.work = Counter()
        content, calls = await self.tool_parser.extract_tool_calls(token_ids, [tool.tool_schema for tool in self.tools.values()])
        problem = teacher_problem(token_ids, finish_reason, [{"name": call.name, "arguments": call.arguments} for call in calls],
                                  restart["budget"]["tool_calls"], self.max_tool_calls)
        if problem:
            return {"dropped": problem}
        agent_data = AgentData(messages=[], image_data=None, video_data=None, audio_data=None,
                               mm_processor_kwargs=None, metrics={}, request_id=uuid4().hex, tools_kwargs={})
        self.restore(agent_data, restart)
        start = len(agent_data.response_mask)
        merged, mask, logprobs = await self.ct_merge_assistant_token(
            agent_data.prompt_ids, token_ids, agent_data.response_mask, agent_data.response_logprobs,
            assistant_logprobs=[0.0] * len(token_ids))
        agent_data.prompt_ids, agent_data.response_logprobs = merged.token_ids, logprobs
        agent_data.response_mask = mask[:start] + [0] * (len(mask) - start)
        agent_data.assistant_turns += 1
        self.state["generated_tokens"] += len(token_ids)
        if self.state["generated_tokens"] >= self.generated_budget:
            return {"dropped": "generated_budget"}
        span = [start, len(agent_data.response_mask)]
        agent_data.tool_calls = calls
        agent_data.messages.append(self._build_assistant_message(content, agent_data))
        if await self._handle_processing_tools_state(agent_data) == AgentState.TERMINATED:
            return {"dropped": "response_budget"}
        return {**self.snapshot(agent_data), "teacher_span": span}

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
        state = self.state
        remaining = self.generated_budget - state["generated_tokens"]
        if remaining < 1:
            state["status"] = "generated_token_budget_exhausted"
            return AgentState.TERMINATED
        if not state["final_step"] and (state["tool_calls"] >= self.max_tool_calls
                                        or agent_data.assistant_turns == self.max_turns - 1):
            # The same rule as agent.rollout: say that tools are gone and ask for the answer.
            # The message is context (mask 0), merged with verl's chat-template boundary handling.
            previous = agent_data.messages
            updated = [*previous, {"role": "user", "content": FINAL_STEP}]
            merged, mask, logprobs = await self.ct_merge_context_msg(
                previous, updated, agent_data.prompt_ids, agent_data.response_mask,
                agent_data.response_logprobs if self.rollout_config.calculate_log_probs else None, tools=self.tool_schemas)
            if len(mask) >= self.response_length:
                state["status"] = "response_cap"
                return AgentState.TERMINATED
            agent_data.messages = updated
            agent_data.prompt_ids, agent_data.response_mask = merged.token_ids, mask
            if self.rollout_config.calculate_log_probs:
                agent_data.response_logprobs = logprobs or []
            agent_data.user_turns += 1
            state["final_step"] = True
        # verl checks its response cap only after a turn, so a turn could otherwise run past it.
        room = self.response_length - len(agent_data.response_mask)
        if room < 1:
            state["status"] = "response_cap"
            return AgentState.TERMINATED
        if not self.turns and self.restart and "teacher_span" in self.restart:
            # Compare against the actual generation input after any forced-final message merge.
            expected = self.restart["token_ids"]
            base = len(expected) - self.restart["response_length"]
            start, end = (base + offset for offset in self.restart["teacher_span"])
            state["splice_check"] = {
                "teacher_tokens_retained": agent_data.prompt_ids[start:end] == expected[start:end],
                "observation_tokens_retained": agent_data.prompt_ids[end:len(expected)] == expected[end:],
                "forced_final": state["final_step"], "response_room": room, "generated_room": remaining}
            if not all(state["splice_check"][key] for key in ("teacher_tokens_retained", "observation_tokens_retained")):
                raise ValueError("Steered continuation input lost teacher or observation tokens")
        messages_before = len(agent_data.messages)
        # Where this turn starts: enough to rebuild the restart state before it (restart_state).
        turn = {"start": len(agent_data.response_mask), "messages": messages_before,
                "user_turns": agent_data.user_turns, "assistant_turns": agent_data.assistant_turns,
                "budget": {key: state[key] for key in BUDGET_KEYS}}
        if self.verify_scoring:
            turn["input_sha256"] = prefix_digest(agent_data.prompt_ids)
        self.turns.append(turn)
        params = {**sampling_params, "max_tokens": min(self.turn_tokens, remaining, room)}
        started = time.monotonic()
        # Our max_tokens already enforces the cap. Let verl parse an answer that ends exactly there.
        next_state = await super()._handle_generating_state(agent_data, params, ignore_termination=True)
        self.work["student_generation_seconds"] += time.monotonic() - started
        turn.update(end=len(agent_data.response_mask), tool_call=next_state == AgentState.PROCESSING_TOOLS)
        generated = agent_data.response_ids
        state["generated_tokens"] += len(generated)
        self.work["student_tokens"] += len(generated)
        if not generated or generated[-1] not in self.eos_ids:
            # The turn hit its token limit before the end-of-turn token: verl's response cap when that
            # was the tightest limit, else the per-turn or per-trajectory budget (as in collection).
            state["status"] = "response_cap" if room < min(self.turn_tokens, remaining) else "response_length_limit"
            return AgentState.TERMINATED
        if next_state == AgentState.PROCESSING_TOOLS:
            if state["final_step"]:
                state["status"] = "tool_call_after_budget"
                return AgentState.TERMINATED
            if len(agent_data.response_mask) >= self.response_length:
                state["status"] = "response_cap"
                return AgentState.TERMINATED
            return next_state
        text = self.tokenizer.decode(generated, skip_special_tokens=False)
        state["status"], state["final_answer"] = final_answer(answer_text(text))
        return AgentState.TERMINATED

    async def _handle_processing_tools_state(self, agent_data):
        # Let parallel siblings finish before retrying a failed trajectory with fresh state.
        self.tool_error = None
        state = await super()._handle_processing_tools_state(agent_data)
        if self.tool_error is not None:
            raise self.tool_error
        return state

    async def _call_tool(self, tool_call, tools_kwargs, agent_data):
        """Account for parallel tool calls in submission order before the first await.
        Provider failures restart the trajectory after the other calls in this turn settle."""
        state = self.state
        state["browses"] += tool_call.name == "browse"
        if state["tool_calls"] >= self.max_tool_calls:
            observation = {"error": "tool_budget_exhausted"}
        else:
            state["tool_calls"] += 1
            try:
                arguments = json.loads(tool_call.arguments)
            except (ValueError, TypeError):
                observation = {"error": "invalid_arguments", "message": "Arguments must be valid JSON"}
            else:
                counts = Counter()
                token = tool_usage.set(counts)
                try:
                    output = await asyncio.to_thread(self.web.execute, tool_call.name, arguments)
                except InfrastructureError as error:
                    self.tool_error = error
                    return ToolResponse(text=""), 0.0, {}
                finally:
                    tool_usage.reset(token)
                    self.work.update(counts)
                state["search_queries"] += output.get("search_queries", 0)
                self.work["search_queries"] += output.get("search_queries", 0)
                self.work["reader_chunks"] += output.get("reader_chunks", 0)
                observation = output["observation"]
        return ToolResponse(text=json.dumps(observation, ensure_ascii=False)), 0.0, {}


def restart_state(output, history, index):
    """The restart state just before assistant turn `index` of a finished trajectory.

    The context is append-only, so the state is a prefix of the trajectory: the tokens up to the
    turn's first generated token, the messages written before it, and the counters recorded when
    it started.
    """
    turn = history["turns"][index]
    return {"token_ids": list(output.prompt_ids) + list(output.response_ids[:turn["start"]]),
            "response_length": turn["start"], "messages": history["messages"][:turn["messages"]],
            "user_turns": turn["user_turns"], "assistant_turns": turn["assistant_turns"], "budget": dict(turn["budget"])}


# ---------------------------------------------------------------------------
# Reward: the judge's verdict on the final answer
# ---------------------------------------------------------------------------

_CLIENTS = {}
_SERVED_MODELS = {}


def served_model(models, expected):
    entries = models["data"]
    matches = [model["id"] for model in entries
               if expected == model["id"] or same_model(model.get("root"), expected)]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(f"Expected model {expected!r}, server advertised {[(m['id'], m.get('root')) for m in entries]}")


async def model_request(url, body, timeout, retries, work, stage, parse=None):
    """Reuse connections on the owning event loop and meter each HTTP attempt."""
    loop = asyncio.get_running_loop()
    if loop not in _CLIENTS:
        _CLIENTS[loop] = httpx.AsyncClient()
    for attempt in range(retries + 1):
        started = time.monotonic()
        try:
            base = url.split("/v1/")[0]
            key = (base, body.get("model"))
            if key[1] and key not in _SERVED_MODELS:
                info = await _CLIENTS[loop].get(f"{base}/v1/models", timeout=timeout)
                info.raise_for_status()
                _SERVED_MODELS[key] = served_model(info.json(), key[1])
            payload = {**body, "model": _SERVED_MODELS[key]} if key[1] else body
            work[f"{stage}_requests"] += 1
            if isinstance(body.get("prompt"), list):
                work[f"{stage}_requested_prompt_tokens"] += len(body["prompt"])
            response = await _CLIENTS[loop].post(url, json=payload, timeout=timeout)
            response.raise_for_status()
            result = response.json()
            for name in ("prompt_tokens", "completion_tokens"):
                work[f"{stage}_{name}"] += (result.get("usage") or {}).get(name) or 0
            return parse(result) if parse else result
        except (ValueError, KeyError, TypeError, IndexError):
            if parse is None or attempt == retries:
                raise
        except httpx.HTTPError as error:
            status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
            if attempt >= retries or (status and status < 500 and status not in (408, 429)):
                raise
        finally:
            work[f"{stage}_seconds"] += time.monotonic() - started
        await asyncio.sleep(2 ** attempt)


async def compute_score(data_source, solution_str, ground_truth, extra_info, reward_router_address=None,
                        reward_model_tokenizer=None, base_config="configs/openresearcher.json"):
    """Grade a completed answer through verl's reward router with the collection judge.
    Model failures score zero. A missing provider or judge outcome is excluded from group credit."""
    config = collection_config(base_config)
    status = extra_info.get("status")
    result = {"score": 0.0, "correct": False, "judged": False, "judge_error": False, "status": str(status),
              "extracted_answer": "", "tool_calls": int(extra_info.get("tool_calls") or 0),
              "question_id": extra_info["question_id"]}
    if status != "answered":
        return result
    judge = config["judge"]
    request = {"messages": judge_messages(extra_info["question"], ground_truth, extra_info["final_answer"]),
               "temperature": judge["temperature"], "top_p": judge["top_p"], "top_k": judge["top_k"],
               "max_tokens": judge["max_tokens"], "response_format": JUDGE_RESPONSE_FORMAT,
               "chat_template_kwargs": {"enable_thinking": False}}
    if reward_model_tokenizer is not None:
        # verl serves the reward model under its model path, which is also the tokenizer's path.
        request["model"] = reward_model_tokenizer.name_or_path
    work = Counter()
    try:
        verdict = await model_request(f"http://{reward_router_address}/v1/chat/completions", request,
                                      judge["timeout_seconds"], judge["retries"], work, "judge",
                                      parse=lambda result: parse_verdict(result["choices"][0]))
        result.update(score=float(verdict["correct"]), correct=verdict["correct"], judged=True,
                      extracted_answer=verdict["extracted_answer"] or "")
    except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError) as error:
        logging.getLogger(__name__).warning("Judge failed for %s: %r", result["question_id"], error)
        result["judge_error"] = True
    result.update(work)
    return result
