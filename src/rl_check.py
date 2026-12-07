"""Small deterministic CPU checks for the production RL loss and online selection path."""

import asyncio
import struct
from collections import Counter
from types import SimpleNamespace

import torch
from hydra import compose, initialize_config_dir
from tensordict import TensorDict
from verl.utils.config import omega_conf_to_dataclass

from rl_agent import ROOT, AlphaSteerAgentLoop
from sft import sft_loss
from verl.experimental.agent_loop.tool_agent_loop import AgentData, AgentState
from verl.workers.rollout.replica import TokenOutput
from rl_trainer import MixedRLOOAgentLoopWorker, alphasteer_ppo_loss, assign_credit, check_settings, training_fields
from selection import TOP_K, scored_turn, select_turn


def check_gradient(config):
    # Four failed roots, one rescued suffix and one invalid suffix. The selected root
    # shares its first token with the copied prefix. Two ordinary rows and one pad follow.
    rows = [{"uid": "rescue", "role": "on_policy", "reward": 0, "valid": True} for _ in range(4)]
    rows[0]["steered_from"] = 1
    rows += [{"uid": "rescue", "role": "steered", "reward": int(valid), "valid": valid, "teacher_span": [1, 3]}
             for valid in (True, False)]
    rows += [{"uid": "ordinary", "role": "on_policy", "reward": r, "valid": True} for r in (1, 0)]
    rows.append({"uid": "pad", "role": "padding", "reward": 0, "valid": False})
    masks = [[1, 1], [1], [1], [1], [0, 0, 0, 0, 1], [0], [1], [1], [0]]
    masks = [torch.tensor(mask) for mask in masks]
    credit = assign_credit(rows)
    expected = [(-.25, 0)] * 4 + [(1, 1), (0, 0), (1, 0), (-1, 0), (0, 0)]
    assert credit == expected
    actor = omega_conf_to_dataclass(config.actor_rollout_ref.actor)

    def run(parts, beta):
        # Two prompt tokens per row. Log-probs already predict the following token.
        values = [torch.linspace(-2, -1, 2 + len(mask)).requires_grad_() for mask in masks]
        reference = -sum(a * (values[i] - values[i].detach()).exp()[1:-1][mask.bool()].sum()
                         for i, (mask, a) in enumerate(zip(
                             [torch.tensor([0, 1]), *masks[1:]], [x[0] for x in expected], strict=True))) / 7
        weights = torch.zeros_like(values[4]).unsqueeze(0)
        weights[0, 3:5] = 0.5  # target positions in the full prompt + response sequence
        teacher = TensorDict({key: weights for key in ("token_weight", "think_weight", "action_weight")}, [1])
        teacher.set_non_tensor("global_batch_size", 2)
        sft, _ = sft_loss({"log_probs": values[4]}, teacher)
        torch.testing.assert_close(sft, -values[4][2:4].mean() / 2)
        reference = reference + beta * sft
        wanted = torch.autograd.grad(reference, values)
        total = 0
        for indices in parts:
            local = [rows[i] for i in indices]
            fields, _ = training_fields(local, [masks[i] for i in indices], [credit[i] for i in indices], beta, 2)

            def nested(items):
                return torch.nested.as_nested_tensor(items, layout=torch.jagged)

            data = TensorDict({**fields, "prompts": nested([torch.ones(2, dtype=torch.long) for i in indices]),
                               "responses": nested([torch.ones_like(masks[i]) for i in indices]),
                               "old_log_probs": nested([values[i].detach()[1:-1] for i in indices]),
                               "rollout_is_weights": nested([torch.ones_like(masks[i]).float() for i in indices])},
                              batch_size=[len(indices)])
            for key, value in {"batch_num_tokens": 7, "global_batch_size": len(rows), "dp_size": 1}.items():
                data.set_non_tensor(key, value)
            loss, _ = alphasteer_ppo_loss(actor, {"log_probs": torch.cat([values[i] for i in indices])}, data)
            if not data["response_mask"].values().any():
                data.set_non_tensor("batch_num_tokens", 0)
                empty, _ = alphasteer_ppo_loss(actor, {"log_probs": torch.cat([values[i] for i in indices])}, data)
                assert torch.isfinite(empty) and empty.item() == 0
            loss.backward()
            total += loss.detach()
        torch.testing.assert_close(total, reference.detach())
        for actual, target in zip(values, wanted, strict=True):
            torch.testing.assert_close(actual.grad, target)

    for beta in (0., 1.):
        run([list(range(len(rows)))], beta)
        run([[0, 4, 6], [1, 2, 3, 7], [5, 8]], beta)
        run([[i] for i in range(len(rows))], beta)  # the configured micro-batches: one row each
    for rewards in ([0], [0, 0], [1, 1]):
        assert all(a == 0 for a, _ in assign_credit([{**rows[0], "reward": r} for r in rewards]))


async def check_selector():
    # A sampled token outside top-20, an observation crossing a prefill boundary,
    # and two assistant turns. The transport emulates only the pinned wire format.
    prefix = [100] * 8190
    response = [55, 59, 60, 61, 55]
    spans = [(0, 1), (4, 5)]
    history = {"turns": [{"start": start, "end": end, "budget": {"tool_calls": i}}
                         for i, (start, end) in enumerate(spans)]}
    output = SimpleNamespace(prompt_ids=prefix, response_ids=response, response_logprobs=[-8.] * len(response))
    sequence = prefix + response
    worker = MixedRLOOAgentLoopWorker.__ray_actor_class__
    settings = SimpleNamespace(verify_scoring=True)
    stub = SimpleNamespace(inference={"max_tool_calls": 40, "max_assistant_turns": 64}, steering={"action_weight": .5},
                           settings=settings)
    def student_table(position, token):
        first = 0 if position < 8192 else TOP_K
        return {**{i: -4. for i in range(first, first + TOP_K)}, token: -8.}

    def teacher(position, token):
        return (-4.6 if position < 8192 else -5.) if token < 2 * TOP_K else -8.

    async def request(body, work, stage, student=False):
        tokens = body["prompt"]
        if stage == "verification":
            assert tokens[:-1] == sequence[:len(tokens)-1]
            return {"choices": [{"prompt_logprobs": [{tokens[-1]: teacher(len(tokens)-1, tokens[-1])}]}]}
        assert tokens == sequence
        entries = [None] * len(prefix)
        if student:
            entries.extend(student_table(len(prefix) + j, token) for j, token in enumerate(response))
        else:
            packed = bytes.fromhex(body["vllm_xargs"]["alphasteer_support"])
            groups = list(struct.iter_unpack("<20i", packed))
            assert len(groups) == len(response)
            entries.extend([{t: teacher(len(prefix)+j, t) for t in (*ids, response[j])} for j, ids in enumerate(groups)])
        return {"choices": [{"prompt_logprobs": entries}]}

    stub._model_request = request
    actual = await worker._select(stub, {"output": output, "history": history}, Counter())
    d = []
    for start, _ in spans:
        own = student_table(len(prefix) + start, 55)
        support = sorted(t for t in own if t != 55)
        other = {t: teacher(len(prefix) + start, t) for t in own}
        turn, _, _ = scored_turn([55], [own], [other], [support], .5)
        d.append(turn["d"])
    expected = select_turn(d, [0, 1])
    assert actual["d"] == expected["d"] and actual["ranked"] == expected["ranked"] == [1, 0]


async def check_response_boundary():
    """Run the real verl generation state against a token server with a known answer."""
    from verl.utils.tokenizer.continuous_token import ContinuousTokenBuilder

    agent = object.__new__(AlphaSteerAgentLoop)
    agent.verify_scoring = False
    agent.loop = asyncio.get_running_loop()
    agent.continuous_token_builder = object.__new__(ContinuousTokenBuilder)
    agent.max_assistant_turns = agent.max_user_turns = None
    agent.tools, agent.eos_ids = {}, {151645}
    agent.max_turns, agent.max_tool_calls, agent.turn_tokens, agent.generated_budget = 64, 40, 8192, 24576
    agent.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "2<|im_end|>")
    seen = []

    async def generate(**request):
        seen.append(list(request["prompt_ids"]))
        tokens = [17, 151645][:request["sampling_params"]["max_tokens"]]
        return TokenOutput(token_ids=tokens, log_probs=[-.1] * len(tokens))

    async def parse(tokens, schemas):
        return "2", []

    agent.server_manager = SimpleNamespace(generate=generate)
    agent.tool_parser = SimpleNamespace(stop_token_ids=[], extract_tool_calls=parse)
    for cap, expected in [(7, "answered"), (6, "answered"), (5, "response_cap")]:
        data = AgentData([], None, None, None, {}, {}, "cpu", {})
        prefix = [8, 9, 16, 21, 22, 23]
        agent.rollout_config = SimpleNamespace(calculate_log_probs=True)
        agent.restart = {"token_ids": prefix, "response_length": 4, "teacher_span": [1, 3], "messages": [],
                         "user_turns": 1, "assistant_turns": 1, "budget": {}}
        agent.state, agent.work, agent.turns = agent.new_state(), Counter(), []
        agent.restore(data, agent.restart)
        agent.response_length = cap
        assert await agent._handle_generating_state(data, {}) == AgentState.TERMINATED
        assert agent.state["status"] == expected and seen[-1] == prefix
        assert len(data.response_ids) + 4 == len(data.response_mask) == len(data.response_logprobs) <= cap
        assert data.response_mask[:4] == [0] * 4
    # A forced-final context message exactly filling the response leaves no room for an answer.
    previous = list(data.prompt_ids)
    agent.state["tool_calls"] = agent.max_tool_calls
    agent.tool_schemas = []
    async def merge(*args, **kwargs):
        return SimpleNamespace(token_ids=previous + [41]), data.response_mask + [0], data.response_logprobs + [0.]
    agent.ct_merge_context_msg = merge
    agent.response_length = len(data.response_mask) + 1
    messages = list(data.messages)
    assert await agent._handle_generating_state(data, {}) == AgentState.TERMINATED
    assert agent.state["status"] == "response_cap" and data.messages == messages and data.prompt_ids == previous


def check_rl():
    with initialize_config_dir(version_base=None, config_dir=str(ROOT / "configs")):
        config = compose(config_name="rl_mixed_rloo")
    check_settings(config)
    # The rollout engine shares the GPU with the teacher: its top-20 scoring prefill runs in small chunks.
    rollout = config.actor_rollout_ref.rollout
    assert rollout.enable_chunked_prefill and rollout.max_num_batched_tokens == 1024
    check_gradient(config)
    asyncio.run(check_selector())
    asyncio.run(check_response_boundary())
    return {"chunked_prefill_rollout": "passed", "actor_gradient_and_sft_parity": "passed", "online_selection_fixture": "passed", "response_boundaries": "passed"}
