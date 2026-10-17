import torch
import torch.nn.functional as F

from src.data import load_json, read_jsonl


# ============================================================================
# 1. Token-Level Reverse KL Divergence Primitives (PyTorch)
# ============================================================================

def compute_token_reverse_kl_from_logits(student_logits, teacher_logits):
    """Compute exact token-level Reverse KL D_KL(pi_student || pi_teacher) from logits.

    Mathematical definition at token position t with conditioning prefix h_t = y_{<t}:
        D_KL(pi_theta(. | h_t) || pi_teacher(. | h_t))
        = sum_{v in V} pi_theta(v | h_t) * (log pi_theta(v | h_t) - log pi_teacher(v | h_t))

    We use PyTorch's gold-standard F.kl_div(..., log_target=True).
    Note on argument order in torch.nn.functional.kl_div(input, target, log_target=True):
        PyTorch defines kl_div(input, target, log_target=True) as:
            exp(target) * (target - input)
        Therefore, to obtain Reverse KL D_KL(pi_student || pi_teacher),
        `input` MUST be `teacher_log_probs` and `target` MUST be `student_log_probs`.
    """
    # Normalize raw vocabulary logits into log-probability distributions along the vocab axis.
    student_log_probs = F.log_softmax(student_logits.float(), dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits.float(), dim=-1)

    # Compute point-wise Reverse KL per vocabulary entry and sum over the vocabulary dimension.
    token_kl = F.kl_div(
        teacher_log_probs,
        student_log_probs,
        reduction="none",
        log_target=True,
    ).sum(dim=-1)

    # Clamp tiny negative floating-point rounding artifacts so D_KL >= 0 strictly holds.
    return torch.clamp_min(token_kl, 0.0)


def compute_token_reverse_kl_from_logprobs(
    student_token_logprobs,
    teacher_token_logprobs,
    estimator="k3",
):
    """Estimate non-negative token-level divergence from sampled-token log-probabilities.

    When episodes are generated via vLLM (as in src/agent.py) and scored via a teacher
    API or forward pass that returns the log-probability of the actually sampled student
    tokens y_{s,t} ~ pi_theta(. | h_{s,t}), the single-sample log-ratio
        log pi_theta(y_t | h_t) - log pi_teacher(y_t | h_t)
    has expectation equal to D_KL(pi_theta || pi_teacher), but can be negative at individual
    tokens. Because Drift-Onset Selection requires non-negative per-turn divergences (d_s >= 0)
    so that cumulative prefix divergence is monotonically non-decreasing, we use:

    - estimator == "k3" (default, Schulman k3 / Bregman divergence estimator):
          k3(r_t) = exp(r_t) - 1 - r_t,  where r_t = log pi_teacher(y_t | h_t) - log pi_theta(y_t | h_t)
      Properties:
          1) Strictly non-negative (k3(r_t) >= 0 for all r_t, with equality iff pi_theta == pi_teacher).
          2) Unbiased in expectation under y_t ~ pi_theta(. | h_t):
                 E_{y_t ~ pi_theta}[exp(r_t) - 1 - r_t]
                 = (sum_v pi_teacher(v)) - 1 + E_{y_t ~ pi_theta}[log pi_theta - log pi_teacher]
                 = 1 - 1 + D_KL(pi_theta || pi_teacher)
                 = D_KL(pi_theta || pi_teacher).
          3) Lowest variance among standard Monte Carlo KL estimators.

    - estimator == "abs":
          |log pi_theta(y_t | h_t) - log pi_teacher(y_t | h_t)| >= 0
      Symmetric L1 log-probability gap along the realized trajectory.
    """
    student_lp = torch.as_tensor(student_token_logprobs, dtype=torch.float32)
    teacher_lp = torch.as_tensor(teacher_token_logprobs, dtype=torch.float32)

    if student_lp.shape != teacher_lp.shape:
        raise ValueError(
            f"Shape mismatch between student_token_logprobs {tuple(student_lp.shape)} "
            f"and teacher_token_logprobs {tuple(teacher_lp.shape)}"
        )

    if estimator == "k3":
        # log_ratio r_t = log pi_teacher(y_t | h_t) - log pi_student(y_t | h_t).
        # Clamp r_t from above at 20.0 before exp() to prevent overflow on extreme outliers.
        log_ratio = teacher_lp - student_lp
        safe_log_ratio = torch.clamp(log_ratio, max=20.0)
        token_div = torch.exp(safe_log_ratio) - 1.0 - log_ratio
        return torch.clamp_min(token_div, 0.0)

    if estimator == "abs":
        return torch.abs(student_lp - teacher_lp)

    raise ValueError(f"Unsupported token divergence estimator: {estimator!r}. Expected 'k3' or 'abs'.")


# ============================================================================
# 2. Observation-Masked Turn Divergence Aggregation
# ============================================================================

def compute_turn_divergence(token_divergences, action_mask=None):
    """Aggregate token-level divergences over assistant-generated tokens I_s of a single turn s.

    Implements Equation (1) (Turn Divergence with Observation Exclusion):
        d_s = (1 / L_s) * sum_{t in I_s} D_KL(pi_theta(. | h_t) || pi_teacher(. | h_t))

    Crucially, environment observations o_k (search snippets and browsed page contents)
    and initial question tokens x are NEVER included in I_s. If a full sequence tensor is
    passed, `action_mask` must be 1 (or True) on assistant-generated tokens t in I_s and
    0 (or False) on prompt and tool-observation tokens.
    """
    div_tensor = torch.as_tensor(token_divergences, dtype=torch.float32)

    if action_mask is None:
        # When `token_divergences` already contains only the L_s assistant tokens I_s:
        if div_tensor.numel() == 0:
            return 0.0
        return float(div_tensor.mean().item())

    # Apply the binary assistant-token mask m_t = 1[t in I_s] to exclude observations/prompts.
    mask_tensor = torch.as_tensor(action_mask, dtype=torch.float32)
    if mask_tensor.shape != div_tensor.shape:
        raise ValueError(
            f"Shape mismatch between token_divergences {tuple(div_tensor.shape)} "
            f"and action_mask {tuple(mask_tensor.shape)}"
        )

    active_token_count = mask_tensor.sum()
    if active_token_count.item() <= 0:
        return 0.0

    masked_sum = (div_tensor * mask_tensor).sum()
    return float((masked_sum / active_token_count).item())


def compute_turn_divergences_from_spans(sequence_token_divergences, assistant_turn_spans):
    """Compute [d_1, ..., d_S] from a full trajectory token divergence tensor and turn spans.

    Parameters
    ----------
    sequence_token_divergences : 1D tensor or list of length T (full trajectory token length)
        Token-level Reverse KL values at every token position in the trajectory.
    assistant_turn_spans : list of (start_idx, end_idx) tuples
        Half-open token index intervals [start_idx, end_idx) corresponding to the
        assistant-generated token index sets I_1, I_2, ..., I_S. All token indices outside
        these spans (question prompt x and tool observations o_1, ..., o_S) are ignored.
    """
    seq_div = torch.as_tensor(sequence_token_divergences, dtype=torch.float32)
    turn_divergences = []

    for start_idx, end_idx in assistant_turn_spans:
        # Slice only the assistant-generated tokens I_s = [start_idx, end_idx).
        turn_slice = seq_div[start_idx:end_idx]
        turn_divergences.append(compute_turn_divergence(turn_slice))

    return turn_divergences


# ============================================================================
# 3. Core Drift-Onset Teacher Steering Selection (Hyperparameter-Free)
# ============================================================================

def compute_drift_onset_scores(turn_divergences):
    """Compute Turn Drift (delta_s), Prefix Trust (w_s), and Drift-Onset Score (sigma_s).

    Given non-negative per-turn divergences d = [d_1, d_2, ..., d_S] (with d_s >= 0):

    1. Turn Drift (Equation 2):
           delta_s = max(0, d_s - d_{s-1})   with boundary condition d_0 = 0.
       Captures the positive upward jump in student-teacher divergence at turn s
       (the onset of reasoning or query-formulation failure).

    2. Prefix Trust Weight (Equation 3):
           w_s = 1 / (1 + sum_{k=1}^{s-1} d_k)   with w_1 = 1.
       Monotonically attenuates turns whose conditioning history h_s already contains
       accumulated upstream student divergence, without requiring any hyperparameter.

    3. Drift-Onset Score (Equation 4):
           sigma_s = w_s * delta_s = max(0, d_s - d_{s-1}) / (1 + sum_{k=1}^{s-1} d_k).

    Returns a dictionary of 1D PyTorch tensors and Python lists for full inspectability.
    """
    d = torch.as_tensor(turn_divergences, dtype=torch.float32)
    if d.ndim != 1 or d.numel() == 0:
        raise ValueError("turn_divergences must be a non-empty 1D sequence of per-turn divergences.")

    # Enforce non-negativity d_s >= 0 so prefix trust w_s stays strictly inside (0, 1].
    d = torch.clamp_min(d, 0.0)

    # Prepend boundary condition d_0 = 0.0 to form [0, d_1, d_2, ..., d_{S-1}].
    zero_prefix = torch.zeros(1, dtype=torch.float32, device=d.device)
    d_prev = torch.cat([zero_prefix, d[:-1]], dim=0)

    # Equation (2): Turn Drift delta_s = max(0, d_s - d_{s-1}).
    delta = torch.clamp_min(d - d_prev, 0.0)

    # Equation (3): Cumulative prior divergence D_{<s} = sum_{k=1}^{s-1} d_k.
    # For s = 1 (index 0), D_{<1} = 0, so w_1 = 1 / (1 + 0) = 1.0.
    cumulative_prior_d = torch.cumsum(d_prev, dim=0)
    w = 1.0 / (1.0 + cumulative_prior_d)

    # Equation (4): Drift-Onset Score sigma_s = w_s * delta_s.
    sigma = w * delta

    return {
        "d_tensor": d,
        "delta_tensor": delta,
        "w_tensor": w,
        "sigma_tensor": sigma,
        "cumulative_prior_d_tensor": cumulative_prior_d,
        "d": [float(x) for x in d.tolist()],
        "delta": [float(x) for x in delta.tolist()],
        "w": [float(x) for x in w.tolist()],
        "sigma": [float(x) for x in sigma.tolist()],
        "cumulative_prior_d": [float(x) for x in cumulative_prior_d.tolist()],
    }


def resolve_candidate_turn_indices(num_turns, final_turn_has_tool_calls=False, candidate_indices=None):
    """Determine the candidate steering turn set T_cand (0-indexed).

    In our paper formulation, for a standard S-turn trajectory where turns 0 .. S-2
    issue search/browse tool calls and the final turn S-1 synthesizes the final answer,
    T_cand = {0, ..., S-2} (or {1, ..., S-1} in 1-based notation) so that at least one
    student continuation turn follows the teacher's single-turn intervention.

    Edge cases handled gracefully:
    - If `candidate_indices` is explicitly supplied, validate and use it directly.
    - If `num_turns == 1` or `final_turn_has_tool_calls` is True (e.g., an episode that
      exhausted its turn budget while still calling tools), all turns {0, ..., num_turns - 1}
      are eligible candidates.
    """
    if num_turns <= 0:
        raise ValueError("num_turns must be >= 1.")

    if candidate_indices is not None:
        valid = [int(i) for i in candidate_indices if 0 <= int(i) < num_turns]
        if not valid:
            raise ValueError(f"No valid candidate_indices in {candidate_indices} for num_turns={num_turns}.")
        return valid

    if num_turns == 1 or final_turn_has_tool_calls:
        return list(range(num_turns))

    # Standard multi-turn episode ending in a final answer turn: exclude the final answer turn.
    return list(range(num_turns - 1))


def select_steering_turn(
    turn_divergences,
    candidate_indices=None,
    final_turn_has_tool_calls=False,
):
    """Select the single steering turn s* via Drift-Onset Selection (Equation 5 & Algorithm 1).

    Computes:
        s* = argmax_{s in T_cand} sigma_s

    Also records the raw-max baseline used by FutureBridge-OPD:
        s*_futurebridge = argmax_{s in T_cand} d_s
    so downstream evaluation scripts can log when Drift-Onset Selection selects an earlier
    root-cause bifurcation turn than raw maximum divergence.
    """
    scores = compute_drift_onset_scores(turn_divergences)
    d_tensor = scores["d_tensor"]
    sigma_tensor = scores["sigma_tensor"]
    num_turns = int(d_tensor.numel())

    candidates = resolve_candidate_turn_indices(
        num_turns=num_turns,
        final_turn_has_tool_calls=final_turn_has_tool_calls,
        candidate_indices=candidate_indices,
    )
    cand_index_tensor = torch.tensor(candidates, dtype=torch.long, device=d_tensor.device)

    # Slice sigma_s and d_s onto the eligible candidate turn set T_cand.
    cand_sigma = sigma_tensor.index_select(0, cand_index_tensor)
    cand_d = d_tensor.index_select(0, cand_index_tensor)

    # Primary selection rule: s* = argmax_{s in T_cand} sigma_s.
    # If all candidate sigma_s are identically 0 (e.g., all d_s == 0), fall back to argmax d_s.
    if float(cand_sigma.max().item()) > 0.0:
        best_cand_pos = int(torch.argmax(cand_sigma).item())
        selection_mode = "drift_onset"
    else:
        best_cand_pos = int(torch.argmax(cand_d).item())
        selection_mode = "fallback_max_divergence"

    selected_turn = candidates[best_cand_pos]

    # Also compute the FutureBridge-OPD baseline (raw max d_s over T_cand) for diagnostics.
    fb_cand_pos = int(torch.argmax(cand_d).item())
    futurebridge_turn = candidates[fb_cand_pos]

    # Build a clean per-turn diagnostic table (both 0-based and 1-based turn numbering).
    per_turn_metrics = []
    for idx in range(num_turns):
        per_turn_metrics.append({
            "turn": idx,
            "turn_1based": idx + 1,
            "is_candidate": idx in candidates,
            "d_s": scores["d"][idx],
            "delta_s": scores["delta"][idx],
            "cumulative_prior_d": scores["cumulative_prior_d"][idx],
            "w_s": scores["w"][idx],
            "sigma_s": scores["sigma"][idx],
            "is_selected": idx == selected_turn,
            "is_futurebridge_selected": idx == futurebridge_turn,
        })

    return {
        "selected_turn": selected_turn,
        "selected_turn_1based": selected_turn + 1,
        "selected_sigma": scores["sigma"][selected_turn],
        "selected_d": scores["d"][selected_turn],
        "selected_delta": scores["delta"][selected_turn],
        "selected_w": scores["w"][selected_turn],
        "futurebridge_turn": futurebridge_turn,
        "futurebridge_turn_1based": futurebridge_turn + 1,
        "futurebridge_d": scores["d"][futurebridge_turn],
        "differs_from_futurebridge": selected_turn != futurebridge_turn,
        "selection_mode": selection_mode,
        "candidate_turns": candidates,
        "num_turns": num_turns,
        "d": scores["d"],
        "delta": scores["delta"],
        "w": scores["w"],
        "sigma": scores["sigma"],
        "per_turn_metrics": per_turn_metrics,
    }


# ============================================================================
# 4. Integration with waxOnWaxOff Episode Artifacts (src/agent.py & src/grading.py)
# ============================================================================

def extract_episode_turn_data(episode):
    """Extract per-turn token IDs, student logprobs, and prefix boundaries from an episode dict.

    In `src/agent.py`, each turn record inside `episode["turns"]` stores:
      - `step["turn"]`: 0-based turn index s.
      - `step["message_count_before"]`: index into `episode["messages"]` right before turn s.
        Crucially, `episode["messages"][:step["message_count_before"]]` is the exact
        clean message history h_s = (x, a_1, o_1, ..., a_{s-1}, o_{s-1}) before turn s!
      - `step["response"]["prompt_token_ids"]`: token IDs of the rendered prompt h_s
        (including system prompt, user question x, prior assistant turns, and prior tool
        observations o_1, ..., o_{s-1}).
      - `step["response"]["choices"][0]["token_ids"]`: token IDs of the assistant's generated
        response a_s for turn s (the index set I_s of length L_s).
      - `step["response"]["choices"][0]["logprobs"]["content"]`: per-token log-probabilities
        log pi_theta(y_{s,t} | h_{s,t}) for each token in I_s.
    """
    turns = episode.get("turns") or []
    extracted_turns = []

    for turn_idx, step in enumerate(turns):
        response = step.get("response") or {}
        choices = response.get("choices") or [{}]
        choice = choices[0] if choices else {}
        message = choice.get("message") or {}

        # Conditioning prefix token IDs h_s (prompt + all prior turns and tool observations).
        prompt_token_ids = list(response.get("prompt_token_ids") or [])

        # Assistant-generated token IDs I_s for turn s (reasoning + tool call / answer).
        assistant_token_ids = list(choice.get("token_ids") or [])

        # Extract student log-probabilities log pi_theta(y_{s,t} | h_{s,t}) for t in I_s.
        logprobs_obj = choice.get("logprobs") or {}
        content_logprobs = logprobs_obj.get("content") or []
        student_token_logprobs = [
            float(entry["logprob"])
            for entry in content_logprobs
            if isinstance(entry, dict) and "logprob" in entry
        ]

        tool_calls = message.get("tool_calls") or []
        tool_results = step.get("tool_results") or []

        extracted_turns.append({
            "turn": int(step.get("turn", turn_idx)),
            "message_count_before": int(step.get("message_count_before", 0)),
            "prompt_token_ids": prompt_token_ids,
            "prompt_text": response.get("prompt_text", ""),
            "assistant_token_ids": assistant_token_ids,
            "student_token_logprobs": student_token_logprobs,
            "num_assistant_tokens": len(assistant_token_ids),
            "has_tool_calls": bool(tool_calls or tool_results),
            "raw_assistant_text": step.get("raw_assistant_text", ""),
        })

    return extracted_turns


@torch.no_grad()
def score_episode_with_hf_teacher(
    episode,
    teacher_model,
    student_model=None,
    estimator="k3",
    device=None,
):
    """Score each assistant turn I_s of a saved episode using a HuggingFace CausalLM teacher.

    Supports two modes:
    1. If `student_model` is provided alongside `teacher_model`:
       Computes the exact full-vocabulary Reverse KL D_KL(pi_theta(. | h_t) || pi_teacher(. | h_t))
       over the vocabulary logits at every assistant token position t in I_s using
       `compute_token_reverse_kl_from_logits`.
    2. If only `teacher_model` is provided (default when student logprobs are already saved
       inside the vLLM episode artifact):
       Evaluates log pi_teacher(y_{s,t} | h_{s,t}) at the realized assistant tokens I_s and
       combines them with the saved student log-probabilities using
       `compute_token_reverse_kl_from_logprobs(..., estimator=estimator)`.

    Notice how observation exclusion is enforced structurally:
    For turn s, the input to the transformer is `prompt_token_ids + assistant_token_ids`,
    where `prompt_token_ids` (length P_s) contains the system prompt, question x, and all
    prior tool observations o_1, ..., o_{s-1}. We slice the output logits exclusively to
    positions [P_s - 1 : P_s + L_s - 1], which predict the L_s assistant tokens I_s.
    """
    turn_data = extract_episode_turn_data(episode)
    if not turn_data:
        raise ValueError("Episode contains no turns to score.")

    if device is None:
        device = next(teacher_model.parameters()).device

    turn_divergences = []
    turn_token_divergences = []

    for item in turn_data:
        prompt_ids = item["prompt_token_ids"]
        assistant_ids = item["assistant_token_ids"]
        prefix_len = len(prompt_ids)
        assistant_len = len(assistant_ids)

        if prefix_len == 0 or assistant_len == 0:
            turn_divergences.append(0.0)
            turn_token_divergences.append([])
            continue

        # Concatenate conditioning history h_s (prompt_ids) and assistant action a_s (assistant_ids).
        full_ids = torch.tensor(
            [prompt_ids + assistant_ids],
            dtype=torch.long,
            device=device,
        )

        # Forward pass through the teacher model; slice logits that predict assistant_ids.
        # In causal LMs, token at index (prefix_len + j) is predicted by logits at (prefix_len + j - 1).
        teacher_outputs = teacher_model(input_ids=full_ids)
        teacher_turn_logits = teacher_outputs.logits[0, prefix_len - 1 : prefix_len + assistant_len - 1, :]

        if student_model is not None:
            # Exact full-vocabulary Reverse KL using both student and teacher logit distributions.
            student_outputs = student_model(input_ids=full_ids.to(next(student_model.parameters()).device))
            student_turn_logits = student_outputs.logits[
                0, prefix_len - 1 : prefix_len + assistant_len - 1, :
            ].to(teacher_turn_logits.device)
            token_div = compute_token_reverse_kl_from_logits(student_turn_logits, teacher_turn_logits)
        else:
            # Gather log pi_teacher(y_{s,t} | h_{s,t}) at the realized student token IDs y_{s,t}.
            teacher_log_probs = F.log_softmax(teacher_turn_logits.float(), dim=-1)
            target_ids = torch.tensor(assistant_ids, dtype=torch.long, device=teacher_log_probs.device)
            teacher_selected_lp = teacher_log_probs.gather(
                dim=-1,
                index=target_ids.unsqueeze(-1),
            ).squeeze(-1)

            student_lp = item["student_token_logprobs"]
            if len(student_lp) != assistant_len:
                raise ValueError(
                    f"Turn {item['turn']} has {assistant_len} assistant token_ids "
                    f"but {len(student_lp)} saved student logprobs."
                )

            token_div = compute_token_reverse_kl_from_logprobs(
                student_token_logprobs=student_lp,
                teacher_token_logprobs=teacher_selected_lp.cpu(),
                estimator=estimator,
            )

        turn_divergences.append(compute_turn_divergence(token_div))
        turn_token_divergences.append([float(x) for x in token_div.cpu().tolist()])

    return {
        "turn_divergences": turn_divergences,
        "turn_token_divergences": turn_token_divergences,
    }


def score_episode_with_vllm_teacher(
    episode,
    http_client,
    base_url,
    teacher_model_name,
    estimator="k3",
    timeout_s=120,
):
    """Score each assistant turn I_s of a saved episode via a vLLM /v1/completions endpoint.

    When the teacher model is hosted on a vLLM server (matching the infrastructure in
    `src/agent.py` and `src/grading.py`), we can query the teacher's exact log-probabilities
    log pi_teacher(y_{s,t} | h_{s,t}) without generating new tokens by passing:
      - `prompt`: `prompt_token_ids + assistant_token_ids`
      - `max_tokens`: 1
      - `temperature`: 0.0
      - `prompt_logprobs`: 1
    vLLM returns the teacher's log-probability for every prompt token in a single prefill pass.
    We then slice the returned `prompt_logprobs` to the assistant span [P_s : P_s + L_s],
    thereby excluding all prompt and tool-observation tokens from the divergence average.
    """
    turn_data = extract_episode_turn_data(episode)
    if not turn_data:
        raise ValueError("Episode contains no turns to score.")

    endpoint = f"{base_url.rstrip('/')}/completions"
    turn_divergences = []
    turn_token_divergences = []

    for item in turn_data:
        prompt_ids = item["prompt_token_ids"]
        assistant_ids = item["assistant_token_ids"]
        student_lp = item["student_token_logprobs"]
        prefix_len = len(prompt_ids)
        assistant_len = len(assistant_ids)

        if prefix_len == 0 or assistant_len == 0:
            turn_divergences.append(0.0)
            turn_token_divergences.append([])
            continue

        if len(student_lp) != assistant_len:
            raise ValueError(
                f"Turn {item['turn']} has {assistant_len} assistant token_ids "
                f"but {len(student_lp)} saved student logprobs."
            )

        # Send the full prefix + assistant turn token IDs to vLLM for a single prefill pass.
        response = http_client.post(
            endpoint,
            json={
                "model": teacher_model_name,
                "prompt": prompt_ids + assistant_ids,
                "max_tokens": 1,
                "temperature": 0.0,
                "prompt_logprobs": 1,
            },
            timeout=timeout_s,
        )
        response.raise_for_status()
        payload = response.json()
        choice = (payload.get("choices") or [{}])[0]
        prompt_logprobs = choice.get("prompt_logprobs") or []

        # Extract log pi_teacher(y_{s,t} | h_{s,t}) at indices [prefix_len : prefix_len + assistant_len].
        teacher_lp = []
        for offset, token_id in enumerate(assistant_ids):
            pos = prefix_len + offset
            entry = prompt_logprobs[pos] if pos < len(prompt_logprobs) else None
            if not entry or not isinstance(entry, dict):
                raise ValueError(f"Missing prompt_logprobs at position {pos} in turn {item['turn']}.")
            # vLLM keys prompt_logprobs dicts by stringified token_id (or integer token_id).
            token_info = entry.get(str(token_id)) or entry.get(token_id) or next(iter(entry.values()))
            if isinstance(token_info, dict) and "logprob" in token_info:
                teacher_lp.append(float(token_info["logprob"]))
            else:
                teacher_lp.append(float(token_info))

        token_div = compute_token_reverse_kl_from_logprobs(
            student_token_logprobs=student_lp,
            teacher_token_logprobs=teacher_lp,
            estimator=estimator,
        )
        turn_divergences.append(compute_turn_divergence(token_div))
        turn_token_divergences.append([float(x) for x in token_div.tolist()])

    return {
        "turn_divergences": turn_divergences,
        "turn_token_divergences": turn_token_divergences,
    }


def extract_steering_context(episode, selected_turn):
    """Extract the clean conditioning history h_{s*} right before `selected_turn`.

    In `src/agent.py`, `episode["messages"]` stores the flat conversation message list
    (system message, user question x, and alternating assistant turns a_k and tool
    observations o_k). Each turn step records `message_count_before`, the exact length of
    `episode["messages"]` immediately prior to generating that assistant turn.

    Slicing `episode["messages"][:message_count_before]` therefore recovers the exact
    clean history:
        h_{s*} = (x, a_1, o_1, ..., a_{s*-1}, o_{s*-1})
    ready to be passed to the teacher model to sample a single corrective turn
        tilde{a}_{s*} ~ pi_teacher(. | h_{s*}).
    """
    turns = episode.get("turns") or []
    if not (0 <= selected_turn < len(turns)):
        raise ValueError(
            f"selected_turn={selected_turn} out of bounds for episode with {len(turns)} turns."
        )

    step = turns[selected_turn]
    message_count_before = int(step.get("message_count_before", 0))
    all_messages = episode.get("messages") or []

    # Copy the prefix message list so downstream mutation cannot alter the original episode.
    steering_messages = [dict(msg) for msg in all_messages[:message_count_before]]
    response = step.get("response") or {}

    return {
        "question_id": episode.get("question_id"),
        "attempt": episode.get("attempt"),
        "selected_turn": selected_turn,
        "selected_turn_1based": selected_turn + 1,
        "message_count_before": message_count_before,
        "steering_messages": steering_messages,
        "prompt_token_ids": list(response.get("prompt_token_ids") or []),
        "prompt_text": response.get("prompt_text", ""),
        "replaced_student_turn": step,
    }


def select_episode_steering_point(
    episode,
    turn_divergences=None,
    teacher_turn_logprobs=None,
    estimator="k3",
    candidate_indices=None,
):
    """Run Drift-Onset Selection on a failed student episode and return the steering package.

    Accepts either:
      1. `turn_divergences`: precomputed list of per-turn divergences [d_1, ..., d_S], OR
      2. `teacher_turn_logprobs`: list of per-turn lists of teacher log-probabilities
         log pi_teacher(y_{s,t} | h_{s,t}) for each assistant token t in I_s, which are
         combined with the student log-probabilities already stored in `episode["turns"]`.
    """
    turn_data = extract_episode_turn_data(episode)
    if not turn_data:
        raise ValueError("Cannot select a steering point on an episode with zero turns.")

    if turn_divergences is None:
        if teacher_turn_logprobs is None:
            raise ValueError(
                "Either `turn_divergences` or `teacher_turn_logprobs` must be provided."
            )
        if len(teacher_turn_logprobs) != len(turn_data):
            raise ValueError(
                f"Expected {len(turn_data)} turns in teacher_turn_logprobs, "
                f"got {len(teacher_turn_logprobs)}."
            )

        turn_divergences = []
        for item, teacher_lp in zip(turn_data, teacher_turn_logprobs):
            student_lp = item["student_token_logprobs"]
            if len(student_lp) == 0 or len(teacher_lp) == 0:
                turn_divergences.append(0.0)
                continue
            token_div = compute_token_reverse_kl_from_logprobs(
                student_token_logprobs=student_lp,
                teacher_token_logprobs=teacher_lp,
                estimator=estimator,
            )
            turn_divergences.append(compute_turn_divergence(token_div))

    # Check whether the final turn in the episode issued tool calls (e.g. turn budget exhausted)
    # or whether it was a terminal answer synthesis turn.
    final_turn_has_tool_calls = bool(turn_data[-1]["has_tool_calls"])

    selection = select_steering_turn(
        turn_divergences=turn_divergences,
        candidate_indices=candidate_indices,
        final_turn_has_tool_calls=final_turn_has_tool_calls,
    )

    context = extract_steering_context(episode, selection["selected_turn"])
    return {
        **selection,
        **context,
    }


def build_teacher_steered_messages(steering_context, teacher_assistant_message, teacher_tool_messages=None):
    """Construct the spliced trajectory prefix after the teacher's single-turn intervention.

    Given `steering_context` (which holds h_{s*} = (x, a_1, o_1, ..., a_{s*-1}, o_{s*-1})),
    appends the teacher's corrective turn tilde{a}_{s*} and the resulting environment tool
    observation messages tilde{o}_{s*}, yielding:
        (x, a_1, o_1, ..., a_{s*-1}, o_{s*-1}, tilde{a}_{s*}, tilde{o}_{s*})
    From this exact message state, the student policy pi_theta resumes generating the
    remaining turns s* + 1, ..., S' until termination.
    """
    messages = [dict(msg) for msg in steering_context["steering_messages"]]
    messages.append(dict(teacher_assistant_message))
    if teacher_tool_messages:
        for tool_msg in teacher_tool_messages:
            messages.append(dict(tool_msg))
    return messages


def load_failed_episodes(failed_index_path):
    """Load failed student episode records indexed by `failed_trajectories.jsonl` (`src/grading.py`)."""
    entries = read_jsonl(failed_index_path)
    loaded = []
    for entry in entries:
        episode_path = entry.get("episode_file")
        if episode_path:
            loaded.append({
                "index_entry": entry,
                "episode": load_json(episode_path),
            })
    return loaded
