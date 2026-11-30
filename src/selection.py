"""Where should the teacher step in? Per-turn teacher–student divergence and drift-onset selection.

Notation follows the midterm slides. Student turn s is a generated sequence (reasoning inside
<think>…</think>, then a tool call or an answer). At each generated position the student π_θ
and the teacher π_T are compared on exactly the student's context; the prompt and the tool
observations are context only and are never scored.

Per-position divergence, an estimate of the reverse KL D_KL(π_θ(·|c) ‖ π_T(·|c)):
  * "k1": log π_θ(x|c) − log π_T(x|c) for the token x the student generated. Unbiased
    when x was drawn from π_θ itself (RL samples at temperature 1). Collection samples with Qwen's
    temperature 0.6 / top-p 0.95 / top-k 20, which favours likely tokens, so there it is biased.
  * "topk": Σ_v π_θ(v)[log π_θ(v) − log π_T(v)] over the student's top-k tokens plus one tail
    bucket, from both models' top-k log-probabilities at that position. It compares the two
    distributions directly, so it does not depend on which token happened to be sampled.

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

THINK_START, THINK_END, TOOL_CALL, IM_END = 151667, 151668, 151657, 151645  # Qwen3 special tokens
CONTROL = {THINK_START, THINK_END, 151658, IM_END, 151643}   # also </tool_call>, <|endoftext|>
WHITESPACE = {198, 220, 271}                                  # "\n", " ", "\n\n"
CONTESTED = math.log(0.99)                                    # either model below 0.99 on the generated token
TOP_K = 20                                                    # vLLM's default limit on returned log-probabilities


def k1_scores(student_logprobs, teacher_logprobs):
    """k1 per generated token: log π_θ(x) − log π_T(x) on the token the student generated."""
    if len(student_logprobs) != len(teacher_logprobs):
        raise ValueError("Student and teacher log-probabilities are not aligned")
    return [s - t for s, t in zip(student_logprobs, teacher_logprobs)]


def topk_score(student, teacher, k=TOP_K):
    """Reverse KL at one position from the two models' {token id: log-probability} tables.

    Each table holds that model's top-k tokens plus the generated token. A student token missing
    from the teacher's table gets the largest probability it could have there: the teacher's k-th
    listed probability, and never more than the teacher's unlisted mass. The student's probability
    outside its own table forms one tail bucket, scored against the teacher mass left over.
    Raising a missing token's probability lowers its term, but that mass leaves the teacher's tail
    bucket and raises the tail term. The estimate is exact when the student's table holds its whole
    mass and sits inside the teacher's. It stays below the true KL unless the imputed mass nearly
    exhausts the teacher's mass outside both tables, which takes a vocabulary barely larger than k:
    on synthetic LLM-like distributions over Qwen's 151,936 tokens, no position exceeded the exact
    KL beyond float32 rounding, while a 23-token vocabulary did.
    """
    listed = sum(math.exp(lp) for lp in teacher.values())
    cap = min(sorted(teacher.values(), reverse=True)[:k][-1], math.log(max(1e-12, 1.0 - listed)))
    kl = q_listed = p_listed = 0.0
    for token, q_log in student.items():
        p_log = teacher.get(token, cap)
        q = math.exp(q_log)
        kl += q * (q_log - p_log)
        q_listed += q
        p_listed += math.exp(p_log)
    q_tail = 1.0 - q_listed
    if q_tail > 1e-9:
        kl += q_tail * (math.log(q_tail) - math.log(max(1e-12, 1.0 - p_listed)))
    return max(0.0, kl)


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
    """A whole Qwen3 turn: one think block opened and closed, then the end of the turn.

    A teacher turn must be one to steer (steering.py), and a turn must be one to be trained on
    (training.py). A turn that is not, such as a tool call opened inside an unclosed think block, is
    left out rather than taught.
    """
    ids = list(token_ids)
    return bool(ids) and ids[0] == THINK_START and ids.count(THINK_START) == 1 and ids.count(THINK_END) == 1 and ids[-1] == IM_END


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


def select_turn(d, candidates, method):
    """Pick s*: the drift-onset turn, or the most divergent turn for method "max".

    `ranked` lists every candidate, s* first and then the others by the same rule (σ, then d, for
    drift onset; d for "max"): the order in which steering falls back.
    """
    scores = drift_onset(d, candidates)
    sigma = scores["sigma"]
    if method == "drift_onset" and max(sigma[i] for i in candidates) > 0:
        selected = max(candidates, key=lambda i: sigma[i])
    else:
        selected = max(candidates, key=lambda i: d[i])
    key = (lambda i: (sigma[i], d[i])) if method == "drift_onset" else (lambda i: d[i])
    ranked = [selected] + sorted((i for i in candidates if i != selected), key=key, reverse=True)
    return {"method": method, "candidates": candidates, "selected_turn": selected, "ranked": ranked, "d": list(d), **scores}
