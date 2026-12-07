"""Where should the teacher step in? Per-turn teacher–student divergence and drift-onset selection.

Notation follows the midterm slides. Student turn s is a generated sequence (reasoning inside
<think>…</think>, then a tool call or an answer). At each generated position the student π_θ
and the teacher π_T are compared on exactly the student's context; the prompt and the tool
observations are context only and are never scored.

Each position uses the exact reverse KL on the student's top-20 token IDs and a shared tail
bucket. The sampled token is also scored by both models for the contested-position mask.

Which tokens count (`token_roles`). Reasoning is the text inside the think block; the action is
everything after it (a tool call or an answer). Control tokens are never scored: <think> and
</think> (however many), </tool_call>, <|im_end|>, <|endoftext|>, and a <tool_call> opened inside
an unclosed think block. On most later turns the student skips reasoning while the teacher almost
never does; scoring those tokens would let that formatting habit dominate every turn score.

Contested positions. Most tool-call tokens are deterministic JSON (both models are sure what comes
next), so a plain mean dilutes a short tool call far more than prose. A position is contested when
either model gives the generated token less than 0.99. A segment's divergence is the mean over its
contested positions (0 if it has tokens but none are contested), which puts reasoning, tool calls
and answers on one scale without per-trajectory floors or hand-written masks.

Turn divergence (slide 8): d_s = (1 − η)·d_reasoning + η·d_action when both segments exist,
otherwise the segment that exists. Drift onset (slide 9) runs over the candidate turns C, with
floor b = min_{k ∈ C} d_k and d_{s−1} the previous candidate's d (b before the first):
  δ_s = max(0, d_s − d_{s−1}),  w_s = 1 / (1 + Σ_{k ∈ C, k<s} max(0, d_k − b)),  σ_s = w_s·δ_s,
  s* = argmax_{s ∈ C} σ_s   (argmax d_s if every σ_s is zero).
The other candidates, ranked after s*, are where steering falls back when the teacher's turn at s*
is rejected.
"""

import math

from tools import parse_call

THINK_START, THINK_END, TOOL_CALL, IM_END = 151667, 151668, 151657, 151645  # Qwen3 special tokens
CONTROL = {THINK_START, THINK_END, 151658, IM_END, 151643}   # also </tool_call>, <|endoftext|>
WHITESPACE = {198, 220, 271}                                  # "\n", " ", "\n\n"
CONTESTED = math.log(0.99)                                    # either model below 0.99 on the generated token
TOP_K = 20                                                    # vLLM's default limit on returned log-probabilities


def student_support(table):
    """The generated token can be an extra entry outside the student's top 20."""
    if len(table) < TOP_K:
        raise ValueError("Student returned fewer than 20 token probabilities")
    return sorted(table, key=lambda token: (-table[token], token))[:TOP_K]


def support_args(support):
    """vLLM extension payload: little-endian int32 token IDs, one row per response token."""
    import struct

    pack = struct.Struct("<" + "i" * TOP_K).pack
    return {"alphasteer_support": b"".join(pack(*row) for row in support).hex()}


def topk_score(student, teacher, support):
    """KL on the student's 20 tokens and the common complement, using actual teacher probabilities."""
    if any(token not in teacher for token in support):
        raise RuntimeError("Teacher omitted student support IDs. Check the pinned vLLM patch and run check-steering.")
    own = [math.exp(student[token]) for token in support]
    other = [math.exp(teacher[token]) for token in support]
    q_tail, p_tail = 1 - math.fsum(own), 1 - math.fsum(other)
    if min(q_tail, p_tail) < -1e-5 or not all(math.isfinite(x) for x in own + other):
        raise ValueError("Invalid normalized log probabilities")
    kl = math.fsum(q * (student[token] - teacher[token]) for token, q in zip(support, own))
    if q_tail > 0:
        # Full-vocabulary float32 log-softmax can round a near-unit listed mass to one.
        kl += q_tail * math.log(q_tail / max(1e-12, p_tail))
    return max(0.0, kl)


def scored_turn(token_ids, student, teacher, support, action_weight):
    """Same estimator, contested mask and turn aggregation for collection and the live RL policy."""
    scores = [topk_score(s, t, ids) for s, t, ids in zip(student, teacher, support, strict=True)]
    own = [row[token] for row, token in zip(student, token_ids, strict=True)]
    other = [row[token] for row, token in zip(teacher, token_ids, strict=True)]
    return turn_divergence(scores, token_ids, own, other, action_weight), scores, other


def token_roles(token_ids):
    """"think", "action" or None (not scored) for every generated token of one turn."""
    ids = list(token_ids)
    roles = [None] * len(ids)
    after = 0
    if THINK_START in ids:
        start = ids.index(THINK_START) + 1
        if THINK_END in ids[start:]:
            end = ids.index(THINK_END, start)
        elif TOOL_CALL in ids[start:]:
            end = ids.index(TOOL_CALL, start)  # a tool call opened inside an unclosed think block
        else:
            end = len(ids)                     # cut off (or ended) while reasoning
        think = [i for i in range(start, end) if ids[i] not in CONTROL]
        if any(ids[i] not in WHITESPACE for i in think):
            for i in think:
                roles[i] = "think"
        after = end + 1
    while after < len(ids) and ids[after] in WHITESPACE:  # the template's "\n\n" after </think>
        after += 1
    for i in range(after, len(ids)):
        if ids[i] not in CONTROL:
            roles[i] = "action"
    return roles


def well_formed(token_ids):
    """A whole Qwen3 turn: one think block opened and closed, an action after it, then the end of the turn.

    A teacher turn must be one to steer (steering.py), and a turn must be one to be trained on
    (sft.py). A turn that is not is left out rather than taught: a tool call opened inside the think
    block (the server would still run it), or nothing but whitespace after `</think>`.
    """
    ids = list(token_ids)
    if not ids or ids[0] != THINK_START or ids.count(THINK_START) != 1 or ids.count(THINK_END) != 1 or ids[-1] != IM_END:
        return False
    end = ids.index(THINK_END)
    return TOOL_CALL not in ids[:end] and any(i not in CONTROL and i not in WHITESPACE for i in ids[end + 1:])


def turn_divergence(scores, token_ids, student_logprobs, teacher_logprobs, action_weight):
    """d_s for one turn, with each segment's contested mean, plain mean and token counts."""
    roles = token_roles(token_ids)
    contested = [s < CONTESTED or t < CONTESTED for s, t in zip(student_logprobs, teacher_logprobs)]
    result = {}
    for role in ("think", "action"):
        positions = [i for i, r in enumerate(roles) if r == role]
        hot = [i for i in positions if contested[i]]
        result[f"d_{role}"] = (sum(scores[i] for i in hot) / len(hot) if hot else 0.0) if positions else None
        result[f"d_{role}_all"] = sum(scores[i] for i in positions) / len(positions) if positions else None
        result[f"{role}_tokens"], result[f"{role}_contested"] = len(positions), len(hot)
    think, action = result["d_think"], result["d_action"]
    d = action if think is None else think if action is None else (1 - action_weight) * think + action_weight * action
    return {"d": 0.0 if d is None else d, **result}


def eligible_turns(turns, max_tool_calls, max_assistant_turns):
    """Turns where the teacher can step in: some scored token, and tools still available.

    `turns` holds each assistant turn's generated token IDs and the tool calls made before it. A
    turn on the forced final step (tool budget spent, or the last allowed turn) is not eligible:
    the teacher's turn must call a tool. The final answer turn is eligible; there the teacher's
    tool call means "don't stop yet".
    """
    return [index for index, turn in enumerate(turns)
            if any(token_roles(turn["token_ids"])) and turn["tool_calls_before"] < max_tool_calls
            and index < max_assistant_turns - 1]


def drift_onset(d, candidates):
    """Turn drift δ, prefix trust w, and score σ for every turn (slide 9).

    Only candidate turns move the running previous d and the excess. A turn that is not a candidate
    has no divergence of its own (no scored token, or the forced final step): it gets δ = σ = 0.
    """
    d = [max(0.0, value) for value in d]
    eligible = set(candidates)
    floor = min(d[i] for i in candidates) if len(candidates) > 1 else 0.0
    delta, w, sigma = [], [], []
    previous, excess = floor, 0.0
    for index, value in enumerate(d):
        delta.append(max(0.0, value - previous) if index in eligible else 0.0)
        w.append(1.0 / (1.0 + excess))
        sigma.append(w[-1] * delta[-1])
        if index in eligible:
            excess += max(0.0, value - floor)
            previous = value
    return {"floor": floor, "delta": delta, "w": w, "sigma": sigma}


def select_turn(d, candidates):
    """Pick s*, the drift-onset turn (the most divergent turn if every σ is zero).

    `ranked` lists every candidate, s* first and then the others by σ, then d: the order in which
    steering falls back.
    """
    scores = drift_onset(d, candidates)
    sigma = scores["sigma"]
    if max(sigma[i] for i in candidates) > 0:
        selected = max(candidates, key=lambda i: sigma[i])
    else:
        selected = max(candidates, key=lambda i: d[i])
    ranked = [selected] + sorted((i for i in candidates if i != selected), key=lambda i: (sigma[i], d[i]), reverse=True)
    return {"method": "drift_onset", "candidates": candidates, "selected_turn": selected, "ranked": ranked, "d": list(d), **scores}


def teacher_problem(token_ids, finish_reason, calls, tool_calls_before, max_tool_calls):
    """Why a teacher turn cannot steer, or None. Collection and RL's steered groups share this rule.

    `calls` are the turn's parsed tool calls as {"name", "arguments"}. The turn must be complete and
    well formed, every <tool_call> in it must have parsed, and its calls must be valid and fit the
    student's remaining budget. An answer or a cut-off turn gives the student nothing to continue
    from (in the midterm runs, direct teacher answers were accepted 2 times out of 90). A malformed or
    over-budget call would run its continuations only to be left out of SFT (training.target_problem),
    or in RL earn imitation weight for a call the tools rejected.
    """
    if finish_reason == "length":
        return "cut_off"
    if not calls:
        return "no_tool_call"
    if not well_formed(token_ids) or list(token_ids).count(TOOL_CALL) != len(calls):
        return "malformed_turn"
    if tool_calls_before + len(calls) > max_tool_calls:
        return "tool_budget_exhausted"
    errors = [parse_call(call)[1] for call in calls]
    return next((error["error"] for error in errors if error), None)
