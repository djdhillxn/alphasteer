"""Where should the teacher step in? Per-turn teacher–student divergence and drift-onset selection.

Notation follows the midterm slides. Student turn s is a generated sequence x_{s,1..N_s}
(reasoning, then a tool call or an answer). At each generated position the student π_θ and
the teacher π_T are compared on the same context c_{s,i} (the student's exact prompt plus the
tokens it already generated in that turn). Tool observations and the prompt are context only;
they are never scored.

Per-position divergence, an estimate of the reverse KL D_KL(π_θ(·|c) ‖ π_T(·|c)):
  * "sampled" (k1): log π_θ(x_{s,i}|c) − log π_T(x_{s,i}|c) for the one token the student sampled.
    Unbiased only if x_{s,i} is drawn from the distribution whose log-probabilities we use; ours
    are raw (temperature-1) log-probabilities while sampling used Qwen's T=0.6/top-p/top-k.
  * "topk": Σ_v π_θ(v)[log π_θ(v) − log π_T(v)] over the student's top-k tokens plus one tail
    bucket. It compares the two distributions directly, so it does not depend on which token was
    sampled. It needs the student's top-k log-probabilities saved at generation time.

Per-turn divergence (slide 8): d_s = (1 − η)·d_think + η·d_action, where d_think and d_action are
(trimmed) means over the turn's reasoning and action tokens. A turn without reasoning content is
scored by its action alone, and vice versa. The <think>/</think> tags are not scored: the student
skips reasoning on most later turns while the teacher almost never does, so that formatting gap
would otherwise dominate every turn score.

Drift onset (slide 9), with floor b = min over candidate turns of d_s and d_0 = b:
  δ_s = max(0, d_s − d_{s−1}),  w_s = 1 / (1 + Σ_{k<s} max(0, d_k − b)),  σ_s = w_s·δ_s,
  s* = argmax_{s ∈ T_cand} σ_s   (falls back to argmax d_s if every σ_s is zero).
"""

import math

THINK_START, THINK_END, TOOL_CALL = 151667, 151668, 151657  # Qwen3 special tokens
WHITESPACE = {198, 220, 271}  # "\n", " ", "\n\n": an empty <think> block holds only these


def sampled_scores(student_logprobs, teacher_logprobs):
    """k1 per generated token: log π_θ(x) − log π_T(x) on the token the student actually sampled."""
    if len(student_logprobs) != len(teacher_logprobs):
        raise ValueError("Student and teacher log-probabilities are not aligned")
    return [s - t for s, t in zip(student_logprobs, teacher_logprobs)]


def topk_score(student_ids, student_logprobs, teacher, k):
    """Reverse KL at one position over the student's top-k tokens, plus one tail bucket.

    `teacher` maps token id → teacher log-probability for the teacher's own top-k at this
    position (vLLM also includes the sampled token). A student candidate missing from that list
    has π_T(v) at most the teacher's k-th probability and at most its unlisted mass, so we use
    that bound. Probability the student puts outside its top-k forms one bucket against the
    teacher probability left over. Both approximations can only lower the estimate, and it is
    exact when the student's top-k covers its mass and sits inside the teacher's top-k.
    """
    top = sorted(teacher.values(), reverse=True)[:k]
    unlisted = max(1e-12, 1.0 - sum(math.exp(lp) for lp in top))
    cap = min(top[-1], math.log(unlisted))
    kl, q_listed, p_listed = 0.0, 0.0, 0.0
    for token, q_log in zip(student_ids, student_logprobs):
        p_log = teacher.get(token, cap)
        q = math.exp(q_log)
        kl += q * (q_log - p_log)
        q_listed += q
        p_listed += math.exp(p_log)
    q_tail = 1.0 - q_listed
    if q_tail > 1e-9:
        kl += q_tail * (math.log(q_tail) - math.log(max(1e-12, 1.0 - p_listed)))
    return max(0.0, kl)


def segments(token_ids):
    """Split one generated turn into reasoning and action token positions.

    Reasoning: tokens strictly inside <think>…</think>, empty when they are only whitespace.
    Action: every token after </think> (tool call or answer, through <|im_end|>).
    The token that ends reasoning is not scored: </think>, or a <tool_call> the student opened
    inside an unclosed think block (another way of skipping reasoning). A turn with neither was
    cut off mid-reasoning and has no action; a turn without <think> (thinking off) is all action.
    """
    ids = list(token_ids)
    if THINK_START not in ids:
        return [], list(range(len(ids)))
    start = ids.index(THINK_START) + 1
    if THINK_END in ids:
        end = ids.index(THINK_END)
        action = list(range(end + 1, len(ids)))
    elif TOOL_CALL in ids[start:]:
        end = ids.index(TOOL_CALL, start)
        action = list(range(end + 1, len(ids)))
    else:
        end, action = len(ids), []
    think = list(range(start, end))
    if all(ids[i] in WHITESPACE for i in think):
        think = []
    return think, action


def trimmed_mean(values, trim):
    """Mean after dropping ⌊trim·n⌋ of the smallest and of the largest values (None if empty)."""
    if not values:
        return None
    cut = int(trim * len(values))
    kept = sorted(values)[cut:len(values) - cut]
    return sum(kept) / len(kept)


def turn_divergence(scores, token_ids, action_weight, trim):
    """d_s for one turn from per-token scores, with its reasoning and action parts."""
    think, action = segments(token_ids)
    d_think = trimmed_mean([scores[i] for i in think], trim)
    d_action = trimmed_mean([scores[i] for i in action], trim)
    if d_think is None or d_action is None:
        d = d_action if d_think is None else d_think
    else:
        d = (1 - action_weight) * d_think + action_weight * d_action
    return {"d": 0.0 if d is None else d, "d_think": d_think, "d_action": d_action,
            "think_tokens": len(think), "action_tokens": len(action)}


def candidate_turns(turns, exclude_final_answer_turn):
    """Eligible steering turns T_cand: every turn, optionally minus a final answer turn."""
    last = turns[-1]["response"]["choices"][0]["message"]
    if exclude_final_answer_turn and len(turns) > 1 and not last.get("tool_calls"):
        return list(range(len(turns) - 1))
    return list(range(len(turns)))


def drift_onset(d, candidates):
    """Turn drift δ, prefix trust w, and score σ for every turn (slide 9)."""
    d = [max(0.0, value) for value in d]
    floor = min(d[i] for i in candidates) if len(candidates) > 1 else 0.0
    delta, w, sigma = [], [], []
    previous, excess = floor, 0.0
    for value in d:
        delta.append(max(0.0, value - previous))
        w.append(1.0 / (1.0 + excess))
        sigma.append(w[-1] * delta[-1])
        excess += max(0.0, value - floor)
        previous = value
    return {"floor": floor, "delta": delta, "w": w, "sigma": sigma}


def select_turn(d, candidates, method):
    """Pick s*: the drift-onset turn, or the most divergent turn for method "max"."""
    scores = drift_onset(d, candidates)
    sigma = scores["sigma"]
    if method == "drift_onset" and max(sigma[i] for i in candidates) > 0:
        selected = max(candidates, key=lambda i: sigma[i])
    else:
        selected = max(candidates, key=lambda i: d[i])
    return {"method": method, "candidates": candidates, "selected_turn": selected,
            "d": list(d), **scores}
