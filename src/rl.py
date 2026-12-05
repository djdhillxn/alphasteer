"""Group RL for the search agent on verl: training data, the agent loop, and the judge reward.

verl runs the RL itself: its V1 trainer (`python -m verl.trainer.main_ppo`), configured by
`configs/rl_mixed_rloo.yaml`. This module supplies the project-specific pieces verl loads;
`mixed_rloo.py` adds the method on top: steered groups, their credit and the imitation loss.

  prepare_rl_data       DeepForge questions -> a training parquet file in verl's dataset format.
  AlphaSteerAgentLoop   The search agent as a verl agent loop. It has the same system prompt,
                        tools, budgets and final-step rule as baseline collection
                        (`agent.rollout`), but it works on token IDs. The trained tokens are
                        exactly the sampled ones, and their vLLM log-probabilities come with them.
                        A trajectory can also start from a restart state (a prefix of another
                        trajectory, optionally followed by a teacher turn).
  compute_score         The reward. It is 1 if the Qwen3-32B judge marks the final answer
                        correct, else 0. verl serves the judge as a generative reward model on
                        its own GPU, and this function sends it the same request as `grading.py`.

Groups, advantages and the update are verl's (see the config): n rollouts per question, RLOO
advantages, token-mean PPO loss, and truncated importance weights against the rollout
log-probabilities. Prompt and tool-observation tokens have response_mask 0 and are never trained.
"""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from agent import FINAL_STEP, final_answer, new_episode, utc_now
from data import load_dataset, load_json, save_json, save_provenance
from grading import JUDGE_RESPONSE_FORMAT, judge_messages, parse_verdict, reference_answer
from selection import teacher_problem
from tools import TOOL_SCHEMAS, InfrastructureError, WebTools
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

def rl_row(config, task, index):
    """One verl dataset row: the chat the agent starts from, the reference answer, and our IDs.

    The prompt is the exact starting state of a baseline episode (the system prompt, then the
    question). The reference goes to the reward function only; the agent never sees it.
    """
    return {"data_source": "deepforge", "agent_name": AGENT_NAME,
            "prompt": new_episode(config, task, attempt=0)["messages"],
            "reward_model": {"style": "model", "ground_truth": reference_answer(task)},
            "extra_info": {"index": index, "question_id": task["id"], "depth": task.get("depth"),
                           "question": task["question"]}}


def prepare_rl_data(config, output=None):
    """Prepare the DeepForge training slice for verl.

    The slice is one contiguous range of the prepared pool, an order that is already seeded and
    depth-stratified, with one question per seed entity. verl reads it in file order, so a rerun
    trains on the same questions, and a range apart from the SFT collection's shares no question
    or seed entity with it (DATASETS.md).
    """
    from collections import Counter
    import pyarrow as pa
    import pyarrow.parquet as pq

    base = load_json(ROOT / config["base_config"])
    data = base["data"]
    if data["name"] != "deepforge":
        raise ValueError("RL trains on DeepForge; evaluation benchmarks stay out of training")
    records, manifest = load_dataset(data, ROOT / data["directory"], data.get("split"))
    output = ROOT / Path(output or config["output"]).expanduser()
    start, count = config["train"]["offset"], config["train"]["limit"]
    if start < 0 or count < 1 or start + count > len(records):
        raise ValueError("Invalid DeepForge training slice")
    tasks = records[start:start + count]
    rows = [rl_row(base, task, index) for index, task in enumerate(tasks)]
    output.mkdir(parents=True, exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rows), output / "train.parquet")
    summary = {"train": {"questions": len(tasks), "depth_counts": dict(Counter(str(t.get("depth")) for t in tasks))}}
    save_json(output / "data_manifest.json", manifest)
    save_json(output / "manifest.json", {"stage": "rl_data", "created_at_utc": utc_now(), "config": config, **summary})
    save_provenance(output, "rl_data")
    return {"output": str(output), **summary}


# ---------------------------------------------------------------------------
# The search agent as a verl agent loop
# ---------------------------------------------------------------------------

# verl creates one agent-loop object per trajectory but reuses its worker process, so the
# collection config and the web tools (HTTP clients, on-disk cache) are loaded once per process.
_RESOURCES = {}


def worker_resources(base_config, tool_cache):
    """(collection config, WebTools) for this process, built on first use."""
    if "config" not in _RESOURCES:
        _RESOURCES["config"] = load_json(ROOT / base_config)
        _RESOURCES["web"] = WebTools(_RESOURCES["config"]["tools"], ROOT / tool_cache)
    return _RESOURCES["config"], _RESOURCES["web"]


def answer_text(text):
    """The answer part of a generated turn: after the reasoning, without end-of-turn tokens."""
    if "<think>" in text and "</think>" not in text:
        return ""
    answer = text.split("</think>")[-1]
    for token in ("<|im_end|>", "<|endoftext|>"):
        answer = answer.replace(token, "")
    return answer.strip()


class AlphaSteerAgentLoop(ToolAgentLoop):
    """Our search agent, run token-in/token-out by verl (registered in configs/rl_agent_loops.yaml).

    It follows `agent.rollout`, the loop of baseline collection.
    - The tools are search and browse, with the same JSON observations.
    - At most `max_tool_calls` tool calls; extra calls get `tool_budget_exhausted`.
    - At most `max_tokens_per_turn` tokens per turn and `max_generated_tokens` per trajectory.
    - Once the tool budget is spent, or on the last allowed turn, the FINAL_STEP message asks for
      the answer, and a tool call after it ends the trajectory.

    The state machine and token bookkeeping are verl's ToolAgentLoop. This class only adds the
    budgets, the final-step rule, the outcome status and the final answer. Those go into
    `extra_fields`, where the reward function and verl's logs read them.

    Difference from collection: verl keeps the exact generated tokens in the context, while
    collection re-renders the chat each turn. The tokens trained on are therefore exactly the
    tokens the model saw.

    Restart states (for steered groups, `mixed_rloo.py`). A restart state is a trajectory
    prefix: its tokens (prompt plus response so far), its chat messages, its turn counters and
    the budgets it used. `run(restart=...)` continues from one instead of from the question; the
    restored response tokens are context (mask 0). Each trajectory reports where every assistant
    turn started (`extra_fields["history"]`), so `restart_state` can rebuild the state before any
    turn. `teacher_turn` appends a teacher's turn to a restart state.
    """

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
        self.restart = restart
        for retry in range(self.retries + 1):
            self.state, self.turns = self.new_state(retry), []
            try:
                output = await super().run(sampling_params, **kwargs)
            except InfrastructureError as error:
                self.state.update(status="infrastructure_error", error=json.dumps(error.details, default=str))
                continue
            if self.state["status"] is None:
                # verl stopped the loop on its response-length cap (rollout.response_length): a turn
                # that ended exactly there, or tool observations that did not fit.
                self.state["status"] = "response_cap"
            output.extra_fields.update(self.state)
            # Restart points for steered groups. The mixed-policy worker removes them before the
            # trajectory is stored (the chat holds every tool observation).
            output.extra_fields["history"] = {"messages": self.agent_data.messages, "turns": self.turns}
            return output
        prompt_ids = await self.ct_build_initial_tokens(list(kwargs["raw_prompt"]), tools=self.tool_schemas)
        eos = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        return AgentLoopOutput(prompt_ids=prompt_ids, response_ids=[eos], response_mask=[0], response_logprobs=[0.0],
                               num_turns=1, metrics={}, extra_fields=dict(self.state))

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
        """Append a teacher's turn (its exact tokens) to a restart state and run its tool calls.

        Restart points always have tools available (`selection.eligible_turns`). The turn must pass
        collection's acceptance rule (`selection.teacher_problem`: complete, well formed, and valid
        calls that fit the remaining budget); otherwise {"dropped": reason} comes back before any
        tool runs. The calls run here, once, and the returned state ends after their observations,
        so every student continuation of the teacher turn sees the same observations. The teacher's
        tokens are context (mask 0); `teacher_span` gives their response positions so the trainer
        can find them. A turn whose observations do not fit in the response budget returns
        {"dropped": "response_budget"}. Tool-provider failures raise InfrastructureError.
        """
        self.state = self.new_state()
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
            previous = list(agent_data.messages)
            agent_data.messages.append({"role": "user", "content": FINAL_STEP})
            merged, mask, logprobs = await self.ct_merge_context_msg(
                previous, agent_data.messages, agent_data.prompt_ids, agent_data.response_mask,
                agent_data.response_logprobs or None, tools=self.tool_schemas)
            agent_data.prompt_ids, agent_data.response_mask = merged.token_ids, mask
            if agent_data.response_logprobs:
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
                "forced_final": state["final_step"]}
        messages_before = len(agent_data.messages)
        # Where this turn starts: enough to rebuild the restart state before it (restart_state).
        turn = {"start": len(agent_data.response_mask), "messages": messages_before,
                "user_turns": agent_data.user_turns, "assistant_turns": agent_data.assistant_turns,
                "budget": {key: state[key] for key in BUDGET_KEYS}}
        self.turns.append(turn)
        params = {**sampling_params, "max_tokens": min(self.turn_tokens, remaining, room)}
        next_state = await super()._handle_generating_state(agent_data, params, ignore_termination)
        turn.update(end=len(agent_data.response_mask), tool_call=next_state == AgentState.PROCESSING_TOOLS)
        generated = agent_data.response_ids
        state["generated_tokens"] += len(generated)
        if not generated or generated[-1] not in self.eos_ids:
            # The turn hit its token limit before the end-of-turn token: verl's response cap when that
            # was the tightest limit, else the per-turn or per-trajectory budget (as in collection).
            state["status"] = "response_cap" if room < min(self.turn_tokens, remaining) else "response_length_limit"
            return AgentState.TERMINATED
        if len(agent_data.messages) == messages_before:
            # verl stopped before parsing the turn (its response-length cap); run() records it.
            return next_state
        if next_state == AgentState.PROCESSING_TOOLS:
            if state["final_step"]:
                state["status"] = "tool_call_after_budget"
                return AgentState.TERMINATED
            return next_state
        text = self.tokenizer.decode(generated, skip_special_tokens=False)
        state["status"], state["final_answer"] = final_answer(answer_text(text))
        return AgentState.TERMINATED

    async def _call_tool(self, tool_call, tools_kwargs, agent_data):
        """Execute one call with our web tools; returns (response, tool reward, metrics).

        Budget accounting happens before the first await, so parallel calls of one turn take
        budget in the order the model wrote them. Provider failures (InfrastructureError) are not
        turned into observations: they propagate and restart the trajectory. Every browse call
        the model writes counts, over budget or not, as evaluation counts them (agent.episode_row).
        """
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
                output = await asyncio.to_thread(self.web.execute, tool_call.name, arguments)
                state["search_queries"] += output.get("search_queries", 0)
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

_JUDGE_CONFIGS = {}


async def compute_score(data_source, solution_str, ground_truth, extra_info, reward_router_address=None,
                        reward_model_tokenizer=None, base_config="configs/deepforge.json"):
    """1.0 if the judge marks the agent's final answer correct, else 0.0.

    Trajectories without a completed answer get 0 without a judge call, as in collection grading.
    The judge request is the one `grading.Judge` sends: the BrowseComp grader template filled with
    the question, the agent's final answer and the reference, its structured verdict fields, and
    thinking off. verl's reward loop
    supplies the router of the Qwen3-32B judge servers. A judge that keeps failing gives 0 and sets
    `judge_error`, so such cases are visible in the logs. The result also carries `question_id`:
    verl's validation uids are random each time, so its dumps join per question on this field.
    """
    import httpx

    if base_config not in _JUDGE_CONFIGS:
        _JUDGE_CONFIGS[base_config] = load_json(ROOT / base_config)
    config = _JUDGE_CONFIGS[base_config]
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
    for attempt in range(judge["retries"] + 1):
        try:
            async with httpx.AsyncClient(timeout=judge["timeout_seconds"]) as client:
                response = await client.post(f"http://{reward_router_address}/v1/chat/completions", json=request)
                response.raise_for_status()
            verdict = parse_verdict(response.json()["choices"][0])
        except (httpx.HTTPError, ValueError, KeyError, TypeError, IndexError):
            if attempt < judge["retries"]:
                await asyncio.sleep(2 ** attempt)
            continue
        result.update(score=float(verdict["correct"]), correct=verdict["correct"], judged=True,
                      extracted_answer=verdict["extracted_answer"] or "")
        return result
    result["judge_error"] = True
    return result
