"""Drift-onset steering point selection, teacher intervention, student continuation, and judge validation."""

import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

import torch
import torch.nn.functional as F

from agent import ROOT, VLLM_VERSION, Student, attempt_key, episode_seed, model_api_key, performance_server_options, server_environment, utc_now, validate_config, validate_cuda_devices
from data import file_sha256, json_sha256, load_json, read_jsonl, save_bytes, save_json, save_provenance, steering_methodology
from grading import (
    EXCLUDED_STATUSES,
    MODEL_FAILURES,
    Judge,
    format_assessment,
    judge_shares_teacher_server,
    validate_judge_config,
)
from tools import InfrastructureError, REQUIRED_ENV, TOOL_SCHEMAS, WebTools, public_url, request_with_retries, tool_environment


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


THINK_START_TOKEN_ID = 151667
THINK_END_TOKEN_ID = 151668
EMPTY_THINK_TAG_TOKENS = {THINK_START_TOKEN_ID, THINK_END_TOKEN_ID, 198, 271, 220}


def compute_segment_turn_divergence(
    token_divergences,
    assistant_token_ids=None,
    think_end_token_id=THINK_END_TOKEN_ID,
    think_weight=0.5,
    aggregation="segment_balanced",
):
    """Compute segment-demarcated turn divergences (d_think, d_action, d_all, and balanced d_s).

    In Qwen3 (`--reasoning-parser qwen3`), every completed assistant turn I_s is demarcated by
    the special closing tag `</think>` (token ID 151668) into two distinct semantic segments:
      1. Thinking segment I_{s,think} = token_ids[:think_end_pos]:
         The internal Chain-of-Thought scratchpad (`<think> ... </think>`), which typically
         spans 500 to 3,500 tokens.
      2. Action segment I_{s,action} = token_ids[think_end_pos:]:
         The externalized ReAct decision (`<tool_call>...</tool_call>` or final answer),
         which typically spans only 40 to 150 tokens.

    An unweighted average over all tokens in I_s (`d_all`) gives ~95% weight to `<think>`
    verbosity and only ~5% weight to the actual tool-call/action decision. By computing
    the mean Reverse-KL divergence separately on `I_{s,think}` (`d_think`) and `I_{s,action}`
    (`d_action`) and combining them with equal segment weight (`think_weight = 0.5`), both
    reasoning drift inside `<think>` and tool-call/premature-stopping drift in `<tool_call>`
    contribute equally to the turn divergence `d_s`.
    """
    if aggregation not in ("segment_balanced", "token_mean", "thinking_only", "action_only"):
        raise ValueError(f"Unknown turn aggregation: {aggregation}")
    if not math.isfinite(think_weight) or not 0 <= think_weight <= 1:
        raise ValueError("think_weight must be between 0 and 1")
    div_tensor = torch.as_tensor(token_divergences, dtype=torch.float32)
    total_tokens = int(div_tensor.numel())
    if total_tokens == 0:
        return {
            "d": 0.0,
            "d_all": 0.0,
            "d_think": 0.0,
            "d_action": 0.0,
            "think_tokens": 0,
            "action_tokens": 0,
        }

    d_all = compute_turn_divergence(div_tensor)
    ids = list(assistant_token_ids) if assistant_token_ids is not None else []
    if len(ids) == total_tokens and think_end_token_id in ids:
        think_end_pos = ids.index(think_end_token_id) + 1
        think_slice = div_tensor[:think_end_pos]
        action_slice = div_tensor[think_end_pos:]
        has_think_content = any(tok not in EMPTY_THINK_TAG_TOKENS for tok in ids[:think_end_pos])
        think_tokens = int(think_slice.numel()) if has_think_content else 0
        action_tokens = int(action_slice.numel())
        d_think = compute_turn_divergence(think_slice) if think_tokens > 0 else 0.0
        d_action = compute_turn_divergence(action_slice) if action_tokens > 0 else 0.0
        if think_tokens > 0 and action_tokens > 0:
            w_t = float(think_weight)
            d_balanced = w_t * d_think + (1.0 - w_t) * d_action
        elif action_tokens > 0:
            d_balanced = d_action
        else:
            d_balanced = d_all
    else:
        # Either thinking was disabled (no </think> token) or generation truncated inside <think>.
        think_tokens = total_tokens
        action_tokens = 0
        d_think = d_all
        d_action = d_all
        d_balanced = d_all

    # The diagnostic segment means remain available for every ablation. Only d,
    # the scalar passed to the selector, changes with the configured aggregation.
    selected_d = {"segment_balanced": d_balanced, "token_mean": d_all,
                  "thinking_only": d_think, "action_only": d_action}[aggregation]
    return {
        "d": float(selected_d),
        "d_all": float(d_all),
        "d_think": float(d_think),
        "d_action": float(d_action),
        "think_tokens": think_tokens,
        "action_tokens": action_tokens,
    }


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

def compute_drift_onset_scores(turn_divergences, baseline_floor=0.0, prefix_trust="excess"):
    """Compute Turn Drift (delta_s), Prefix Trust (w_s), and Drift-Onset Score (sigma_s).

    Given non-negative per-turn divergences d = [d_1, d_2, ..., d_S] (with d_s >= 0):

    1. Turn Drift (Equation 2):
           delta_s = max(0, d_s - d_{s-1})   with boundary condition d_0 = baseline_floor.
       Captures the positive upward jump in student-teacher divergence at turn s
       (the onset of reasoning or query-formulation failure). When `baseline_floor` is set to
       the trajectory's minimum candidate turn divergence d_min (for |T_cand| >= 2), d_0 = d_min
       removes the constant capacity-gap offset between student and teacher so Turn 0 is not
       trivially favored when the student's initial turn was at its normal baseline KL level.

    2. Prefix Trust Weight (Equation 3):
           w_s = 1 / (1 + sum_{k=1}^{s-1} max(0, d_k - baseline_floor))   with w_1 = 1.
       Monotonically attenuates turns whose conditioning history h_s already contains
       accumulated upstream student divergence, without requiring any hyperparameter.

    3. Drift-Onset Score (Equation 4):
           sigma_s = w_s * delta_s = max(0, d_s - d_{s-1}) / (1 + sum_{k=1}^{s-1} max(0, d_k - baseline_floor)).

    Returns a dictionary of 1D PyTorch tensors and Python lists for full inspectability.
    """
    d = torch.as_tensor(turn_divergences, dtype=torch.float32)
    if d.ndim != 1 or d.numel() == 0:
        raise ValueError("turn_divergences must be a non-empty 1D sequence of per-turn divergences.")

    # Enforce non-negativity d_s >= 0 so prefix trust w_s stays strictly inside (0, 1].
    d = torch.clamp_min(d, 0.0)
    floor_val = max(0.0, float(baseline_floor))

    # Prepend boundary condition d_0 = floor_val to form [d_0, d_1, d_2, ..., d_{S-1}].
    init_prefix = torch.full((1,), floor_val, dtype=torch.float32, device=d.device)
    d_prev = torch.cat([init_prefix, d[:-1]], dim=0)

    # Equation (2): Turn Drift delta_s = max(0, d_s - d_{s-1}).
    delta = torch.clamp_min(d - d_prev, 0.0)

    # Equation (3): Cumulative prior excess divergence D_{<s} = sum_{k=1}^{s-1} max(0, d_k - floor_val).
    # For s = 1 (index 0), D_{<1} = 0, so w_1 = 1 / (1 + 0) = 1.0.
    zero_prefix = torch.zeros(1, dtype=torch.float32, device=d.device)
    excess_prev = torch.cat([zero_prefix, torch.clamp_min(d[:-1] - floor_val, 0.0)], dim=0)
    cumulative_prior_d = torch.cumsum(excess_prev, dim=0)
    if prefix_trust == "raw":
        cumulative_prior_d = torch.cumsum(torch.cat([zero_prefix, d[:-1]]), dim=0)
    elif prefix_trust == "none":
        cumulative_prior_d = torch.zeros_like(d)
    elif prefix_trust != "excess":
        raise ValueError(f"Unknown prefix trust mode: {prefix_trust}")
    w = 1.0 / (1.0 + cumulative_prior_d)

    # Equation (4): Drift-Onset Score sigma_s = w_s * delta_s.
    sigma = w * delta

    return {
        "d_tensor": d,
        "delta_tensor": delta,
        "w_tensor": w,
        "sigma_tensor": sigma,
        "cumulative_prior_d_tensor": cumulative_prior_d,
        "baseline_floor": floor_val,
        "d": [float(x) for x in d.tolist()],
        "delta": [float(x) for x in delta.tolist()],
        "w": [float(x) for x in w.tolist()],
        "sigma": [float(x) for x in sigma.tolist()],
        "cumulative_prior_d": [float(x) for x in cumulative_prior_d.tolist()],
    }


def resolve_candidate_turn_indices(
    num_turns,
    final_turn_has_tool_calls=False,
    candidate_indices=None,
    exclude_final_answer_turn=False,
):
    """Determine the candidate steering turn set T_cand (0-indexed).

    In failed multi-turn ReAct episodes, two distinct failure topologies occur:
      1. Upstream query/reasoning failure at an early turn s < S-1.
      2. Premature termination at the final turn s = S-1, where the student made valid
         tool calls on turns 0 .. S-2 and then prematurely emitted a wrong final answer on
         turn S-1 instead of issuing the required next-hop search/browse tool call.
    Keeping all turns {0, ..., num_turns - 1} in T_cand by default (`exclude_final_answer_turn=False`)
    allows the teacher to intervene at turn S-1 with a corrective next-hop tool call while
    preserving the student's valid earlier turns 0 .. S-2, after which the student resumes at
    turn S to synthesize the verified final answer.

    Edge cases handled gracefully:
    - If `candidate_indices` is explicitly supplied, validate and use it directly.
    - If `exclude_final_answer_turn` is True and `num_turns > 1` and `not final_turn_has_tool_calls`,
      returns `list(range(num_turns - 1))`.
    """
    if num_turns <= 0:
        raise ValueError("num_turns must be >= 1.")

    if candidate_indices is not None:
        valid = [int(i) for i in candidate_indices if 0 <= int(i) < num_turns]
        if not valid:
            raise ValueError(f"No valid candidate_indices in {candidate_indices} for num_turns={num_turns}.")
        return valid

    if exclude_final_answer_turn and num_turns > 1 and not final_turn_has_tool_calls:
        return list(range(num_turns - 1))

    return list(range(num_turns))


def select_steering_turn(
    turn_divergences,
    candidate_indices=None,
    final_turn_has_tool_calls=False,
    selection_method="drift_onset",
    use_candidate_baseline_floor=True,
    prefix_trust="excess",
    exclude_final_answer_turn=False,
):
    """Select the single steering turn s* via Drift-Onset Selection (Equation 5 & Algorithm 1).

    Computes:
        s* = argmax_{s in T_cand} sigma_s

    When |T_cand| >= 2 and `use_candidate_baseline_floor` is True (default), sets the
    pre-trajectory reference d_0 = min_{k in T_cand} d_k so the constant capacity gap
    between the student and teacher models does not artificially inflate Turn 0's drift
    score over genuine mid-trajectory drift turns.

    Also records the raw-max baseline used by FutureBridge-OPD:
        s*_futurebridge = argmax_{s in T_cand} d_s
    so downstream evaluation scripts can log when Drift-Onset Selection selects an earlier
    root-cause bifurcation turn than raw maximum divergence.
    """
    if selection_method not in ("drift_onset", "futurebridge_max"):
        raise ValueError(f"Unsupported selection_method: {selection_method!r}")

    d_raw = torch.clamp_min(torch.as_tensor(turn_divergences, dtype=torch.float32), 0.0)
    if d_raw.ndim != 1 or d_raw.numel() == 0:
        raise ValueError("turn_divergences must be a non-empty 1D sequence of per-turn divergences.")
    num_turns = int(d_raw.numel())

    candidates = resolve_candidate_turn_indices(
        num_turns=num_turns,
        final_turn_has_tool_calls=final_turn_has_tool_calls,
        candidate_indices=candidate_indices,
        exclude_final_answer_turn=exclude_final_answer_turn,
    )
    cand_index_tensor = torch.tensor(candidates, dtype=torch.long, device=d_raw.device)
    cand_d_raw = d_raw.index_select(0, cand_index_tensor)

    # When there are multiple candidate turns (|T_cand| >= 2), calibrate d_0 to the minimum
    # divergence across T_cand (the student's empirical baseline KL floor on this episode).
    baseline_floor = (
        float(cand_d_raw.min().item())
        if (use_candidate_baseline_floor and len(candidates) >= 2)
        else 0.0
    )

    scores = compute_drift_onset_scores(turn_divergences, baseline_floor=baseline_floor, prefix_trust=prefix_trust)
    d_tensor = scores["d_tensor"]
    sigma_tensor = scores["sigma_tensor"]

    # Slice sigma_s and d_s onto the eligible candidate turn set T_cand.
    cand_sigma = sigma_tensor.index_select(0, cand_index_tensor)
    cand_d = d_tensor.index_select(0, cand_index_tensor)

    # Primary selection rule: s* = argmax_{s in T_cand} sigma_s.
    # If all candidate sigma_s are identically 0 (e.g., all d_s == baseline_floor), fall back to argmax d_s.
    if selection_method == "futurebridge_max":
        best_cand_pos = int(torch.argmax(cand_d).item())
        selection_mode = "futurebridge_max"
    elif float(cand_sigma.max().item()) > 0.0:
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
        "baseline_floor": scores["baseline_floor"],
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
    aggregation="segment_balanced",
    think_weight=0.5,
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
    turn_all_divergences = []
    turn_think_divergences = []
    turn_action_divergences = []
    turn_segment_stats = []
    turn_token_divergences = []
    teacher_turn_logprobs = []

    for item in turn_data:
        prompt_ids = item["prompt_token_ids"]
        assistant_ids = item["assistant_token_ids"]
        prefix_len = len(prompt_ids)
        assistant_len = len(assistant_ids)

        if prefix_len == 0 or assistant_len == 0:
            turn_divergences.append(0.0)
            turn_all_divergences.append(0.0)
            turn_think_divergences.append(0.0)
            turn_action_divergences.append(0.0)
            turn_segment_stats.append({
                "d": 0.0,
                "d_all": 0.0,
                "d_think": 0.0,
                "d_action": 0.0,
                "think_tokens": 0,
                "action_tokens": 0,
            })
            turn_token_divergences.append([])
            teacher_turn_logprobs.append([])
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

        # Gather log pi_teacher(y_{s,t} | h_{s,t}) at the realized student token IDs y_{s,t}.
        teacher_log_probs = F.log_softmax(teacher_turn_logits.float(), dim=-1)
        target_ids = torch.tensor(assistant_ids, dtype=torch.long, device=teacher_log_probs.device)
        teacher_selected_lp = teacher_log_probs.gather(
            dim=-1,
            index=target_ids.unsqueeze(-1),
        ).squeeze(-1)
        teacher_turn_logprobs.append([float(x) for x in teacher_selected_lp.cpu().tolist()])

        if student_model is not None:
            # Exact full-vocabulary Reverse KL using both student and teacher logit distributions.
            student_outputs = student_model(input_ids=full_ids.to(next(student_model.parameters()).device))
            student_turn_logits = student_outputs.logits[
                0, prefix_len - 1 : prefix_len + assistant_len - 1, :
            ].to(teacher_turn_logits.device)
            token_div = compute_token_reverse_kl_from_logits(student_turn_logits, teacher_turn_logits)
        else:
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

        seg = compute_segment_turn_divergence(token_div, assistant_ids, think_weight=think_weight, aggregation=aggregation)
        turn_divergences.append(seg["d"])
        turn_all_divergences.append(seg["d_all"])
        turn_think_divergences.append(seg["d_think"])
        turn_action_divergences.append(seg["d_action"])
        turn_segment_stats.append(seg)
        turn_token_divergences.append([float(x) for x in token_div.cpu().tolist()])

    return {
        "turn_divergences": turn_divergences,
        "turn_all_divergences": turn_all_divergences,
        "turn_think_divergences": turn_think_divergences,
        "turn_action_divergences": turn_action_divergences,
        "turn_segment_stats": turn_segment_stats,
        "turn_token_divergences": turn_token_divergences,
        "teacher_turn_logprobs": teacher_turn_logprobs,
    }


def score_episode_with_vllm_teacher(
    episode,
    http_client,
    base_url,
    teacher_model_name,
    estimator="k3",
    timeout_s=120,
    retries=2,
    aggregation="segment_balanced",
    think_weight=0.5,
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
    turn_all_divergences = []
    turn_think_divergences = []
    turn_action_divergences = []
    turn_segment_stats = []
    turn_token_divergences = []
    teacher_turn_logprobs = []
    scoring_requests = []

    for item in turn_data:
        prompt_ids = item["prompt_token_ids"]
        assistant_ids = item["assistant_token_ids"]
        student_lp = item["student_token_logprobs"]
        prefix_len = len(prompt_ids)
        assistant_len = len(assistant_ids)

        if prefix_len == 0 or assistant_len == 0:
            turn_divergences.append(0.0)
            turn_all_divergences.append(0.0)
            turn_think_divergences.append(0.0)
            turn_action_divergences.append(0.0)
            turn_segment_stats.append({
                "d": 0.0,
                "d_all": 0.0,
                "d_think": 0.0,
                "d_action": 0.0,
                "think_tokens": 0,
                "action_tokens": 0,
            })
            turn_token_divergences.append([])
            teacher_turn_logprobs.append([])
            continue

        if len(student_lp) != assistant_len:
            raise ValueError(
                f"Turn {item['turn']} has {assistant_len} assistant token_ids "
                f"but {len(student_lp)} saved student logprobs."
            )

        # Send the full prefix + assistant turn token IDs to vLLM for a single prefill pass.
        request_body = {
            "model": teacher_model_name,
            "prompt": prompt_ids + assistant_ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": 1,
        }
        response, attempts = request_with_retries(
            "teacher_score",
            lambda body=request_body: http_client.post(endpoint, json=body, timeout=timeout_s),
            retries,
        )
        payload = response.json()
        choice = (payload.get("choices") or [{}])[0]
        prompt_logprobs = choice.get("prompt_logprobs") or []

        # Extract log pi_teacher(y_{s,t} | h_{s,t}) at indices [prefix_len : prefix_len + assistant_len].
        teacher_lp = []
        for offset, token_id in enumerate(assistant_ids):
            pos = prefix_len + offset
            entry = prompt_logprobs[pos] if pos < len(prompt_logprobs) else None
            if not entry or not isinstance(entry, dict):
                raise InfrastructureError(
                    "teacher_score",
                    f"Missing prompt_logprobs at position {pos} in turn {item['turn']}.",
                    attempts,
                )
            # vLLM keys prompt_logprobs dicts by stringified token_id (or integer token_id).
            token_info = entry.get(str(token_id))
            if token_info is None:
                token_info = entry.get(token_id)
            if token_info is None:
                # A top-ranked alternative is not the sampled student's token. Substituting
                # it would silently corrupt the KL estimate and intervention selection.
                raise InfrastructureError(
                    "teacher_score", f"Missing sampled token {token_id} at position {pos}.", attempts,
                )
            if isinstance(token_info, dict) and "logprob" in token_info:
                val = float(token_info["logprob"])
            else:
                val = float(token_info)
            if not math.isfinite(val):
                raise InfrastructureError(
                    "teacher_score",
                    f"Non-finite teacher logprob at position {pos} in turn {item['turn']}.",
                    attempts,
                )
            teacher_lp.append(val)

        token_div = compute_token_reverse_kl_from_logprobs(
            student_token_logprobs=student_lp,
            teacher_token_logprobs=teacher_lp,
            estimator=estimator,
        )
        seg = compute_segment_turn_divergence(token_div, assistant_ids, think_weight=think_weight, aggregation=aggregation)
        turn_divergences.append(seg["d"])
        turn_all_divergences.append(seg["d_all"])
        turn_think_divergences.append(seg["d_think"])
        turn_action_divergences.append(seg["d_action"])
        turn_segment_stats.append(seg)
        turn_token_divergences.append([float(x) for x in token_div.tolist()])
        teacher_turn_logprobs.append(teacher_lp)
        scoring_requests.append({
            "turn": item["turn"],
            "prefix_tokens": prefix_len,
            "assistant_tokens": assistant_len,
            "think_tokens": seg["think_tokens"],
            "action_tokens": seg["action_tokens"],
            "attempts": attempts,
            "usage": payload.get("usage") or {},
        })

    return {
        "turn_divergences": turn_divergences,
        "turn_all_divergences": turn_all_divergences,
        "turn_think_divergences": turn_think_divergences,
        "turn_action_divergences": turn_action_divergences,
        "turn_segment_stats": turn_segment_stats,
        "turn_token_divergences": turn_token_divergences,
        "teacher_turn_logprobs": teacher_turn_logprobs,
        "scoring_requests": scoring_requests,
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
    # If the original turn s* was a forced final step where agent.py had appended
    # "Final step: no further tools are available. Give your final answer now.",
    # strip that synthetic budget message so the teacher can use tools freely at h_{s*}.
    steering_messages = [dict(msg) for msg in all_messages[:message_count_before]]
    if (
        len(steering_messages) > 2
        and steering_messages[-1].get("role") == "user"
        and "Final step: no further tools are available" in (steering_messages[-1].get("content") or "")
    ):
        steering_messages.pop()

    # Count how many tool calls, search queries, and generated tokens occurred in the
    # prefix turns 0 .. selected_turn - 1 so continuation budgets remain exact.
    prefix_tool_calls = 0
    prefix_search_queries = 0
    prefix_generated_tokens = 0
    for prior_step in turns[:selected_turn]:
        prior_results = prior_step.get("tool_results") or []
        prefix_tool_calls += len(prior_results)
        for res in prior_results:
            prefix_search_queries += int(res.get("search_queries", 0))
        prior_choice = ((prior_step.get("response") or {}).get("choices") or [{}])[0]
        prefix_generated_tokens += len(prior_choice.get("token_ids") or [])

    response = step.get("response") or {}

    return {
        "question_id": episode.get("question_id"),
        "attempt": episode.get("attempt"),
        "selected_turn": selected_turn,
        "selected_turn_1based": selected_turn + 1,
        "message_count_before": len(steering_messages),
        "steering_messages": steering_messages,
        "prefix_tool_calls": prefix_tool_calls,
        "prefix_search_queries": prefix_search_queries,
        "prefix_generated_tokens": prefix_generated_tokens,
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
    selection_method="drift_onset",
    turn_segment_stats=None,
    aggregation="segment_balanced",
    think_weight=0.5,
    use_candidate_baseline_floor=True,
    prefix_trust="excess",
    exclude_final_answer_turn=False,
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
        turn_segment_stats = []
        for item, teacher_lp in zip(turn_data, teacher_turn_logprobs):
            student_lp = item["student_token_logprobs"]
            assistant_ids = item["assistant_token_ids"]
            if len(student_lp) == 0 or len(teacher_lp) == 0:
                turn_divergences.append(0.0)
                turn_segment_stats.append({
                    "d": 0.0,
                    "d_all": 0.0,
                    "d_think": 0.0,
                    "d_action": 0.0,
                    "think_tokens": 0,
                    "action_tokens": 0,
                })
                continue
            token_div = compute_token_reverse_kl_from_logprobs(
                student_token_logprobs=student_lp,
                teacher_token_logprobs=teacher_lp,
                estimator=estimator,
            )
            seg = compute_segment_turn_divergence(token_div, assistant_ids, think_weight=think_weight, aggregation=aggregation)
            turn_divergences.append(seg["d"])
            turn_segment_stats.append(seg)

    # Check whether the final turn in the episode issued tool calls (e.g. turn budget exhausted)
    # or whether it was a terminal answer synthesis turn.
    final_turn_has_tool_calls = bool(turn_data[-1]["has_tool_calls"])

    selection = select_steering_turn(
        turn_divergences=turn_divergences,
        candidate_indices=candidate_indices,
        final_turn_has_tool_calls=final_turn_has_tool_calls,
        selection_method=selection_method,
        use_candidate_baseline_floor=use_candidate_baseline_floor,
        prefix_trust=prefix_trust,
        exclude_final_answer_turn=exclude_final_answer_turn,
    )

    if turn_segment_stats and len(turn_segment_stats) == len(selection["per_turn_metrics"]):
        selection["d_all"] = [float(s["d_all"]) for s in turn_segment_stats]
        selection["d_think"] = [float(s["d_think"]) for s in turn_segment_stats]
        selection["d_action"] = [float(s["d_action"]) for s in turn_segment_stats]
        for idx, seg in enumerate(turn_segment_stats):
            selection["per_turn_metrics"][idx].update({
                "d_all": float(seg["d_all"]),
                "d_think": float(seg["d_think"]),
                "d_action": float(seg["d_action"]),
                "think_tokens": int(seg["think_tokens"]),
                "action_tokens": int(seg["action_tokens"]),
                "has_tool_calls": bool(turn_data[idx]["has_tool_calls"]),
            })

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
    """Load failed student episode records indexed by `failed_trajectories.jsonl` (`src/grading.py`).

    Resolves each relative `episode_file` path against the grading directory containing
    `failed_trajectories.jsonl` and verifies its SHA-256 digest before loading.
    """
    failed_index_path = Path(failed_index_path).resolve()
    base_dir = failed_index_path.parent
    entries = read_jsonl(failed_index_path)
    loaded = []
    for entry in entries:
        episode_rel = entry.get("episode_file")
        if episode_rel:
            episode_path = (base_dir / episode_rel).resolve()
            if entry.get("episode_sha256") and file_sha256(episode_path) != entry["episode_sha256"]:
                raise ValueError(f"Checksum mismatch for failed episode {episode_path}")
            loaded.append({
                "index_entry": entry,
                "episode_path": episode_path,
                "episode": load_json(episode_path),
            })
    return loaded


# ============================================================================
# 5. End-to-End Steering Pipeline: Serve Teacher, Select, Intervene, Continue, Validate
# ============================================================================

def validate_steering_config(config):
    """Validate student, teacher, steering, tool, and semantic-judge settings before execution.

    Enforces:
      - Full 40-character SHA-1 commit hashes for student, teacher, and judge model revisions.
      - Well-formed HTTP(S) `/v1` OpenAI-compatible endpoints without query/fragment parameters.
      - Positive integer token/turn/sequence budgets and valid sampling ranges (`temperature >= 0`,
        `0 < top_p <= 1`, `0 < gpu_memory_utilization < 1`).
      - Valid Drift-Onset selection method (`drift_onset` or `futurebridge_max`), Reverse-KL
        estimator (`k3` or `abs`), continuation count `M >= 1`, and acceptance threshold in `(0, 1]`.
    """
    validate_config({
        **config,
        "baseline": config.get("baseline", {"offset": 0, "limit": 8, "attempts": 1, "workers": 1}),
    })
    validate_judge_config(config)
    teacher = config["teacher"]
    steering = config["steering"]
    if not re.fullmatch(r"[0-9a-f]{40}", teacher["revision"]):
        raise ValueError("teacher.revision must be a full model commit hash")
    endpoint = urlparse(teacher["base_url"])
    if (not public_url(teacher["base_url"]) or endpoint.path.rstrip("/") != "/v1"
            or endpoint.query or endpoint.fragment):
        raise ValueError("teacher.base_url must end in /v1 without a query or fragment")
    for key in ("max_model_len", "max_tokens_per_turn", "tensor_parallel_size", "max_num_seqs", "timeout_seconds"):
        if type(teacher[key]) is not int or teacher[key] < 1:
            raise ValueError(f"teacher.{key} must be a positive integer")
    if type(teacher["retries"]) is not int or teacher["retries"] < 0:
        raise ValueError("teacher.retries must be a nonnegative integer")
    if not 0 < teacher["max_tokens_per_turn"] < teacher["max_model_len"]:
        raise ValueError("teacher.max_tokens_per_turn must be smaller than teacher.max_model_len")
    if not (math.isfinite(teacher["temperature"]) and teacher["temperature"] >= 0
            and 0 < teacher["top_p"] <= 1 and 0 < teacher["gpu_memory_utilization"] < 1):
        raise ValueError("Invalid teacher sampling or GPU memory settings")
    if type(teacher["top_k"]) is not int or teacher["top_k"] < -1:
        raise ValueError("teacher.top_k must be -1, 0, or positive")
    if "system_prompt" in teacher and (not isinstance(teacher["system_prompt"], str) or not teacher["system_prompt"].strip()):
        raise ValueError("teacher.system_prompt must be a non-empty string when provided")
    if steering["selection_method"] not in ("drift_onset", "futurebridge_max"):
        raise ValueError("steering.selection_method must be 'drift_onset' or 'futurebridge_max'")
    if steering["estimator"] not in ("k3", "abs"):
        raise ValueError("steering.estimator must be 'k3' or 'abs'")
    choices = steering_methodology(config)
    if choices["turn_aggregation"] not in ("segment_balanced", "token_mean", "thinking_only", "action_only"):
        raise ValueError("Unknown steering.turn_aggregation")
    if not math.isfinite(choices["think_weight"]) or not 0 <= choices["think_weight"] <= 1:
        raise ValueError("steering.think_weight must be in [0, 1]")
    if choices["prefix_trust"] not in ("excess", "raw", "none"):
        raise ValueError("steering.prefix_trust must be excess, raw, or none")
    if type(choices["use_candidate_baseline_floor"]) is not bool:
        raise ValueError("steering.use_candidate_baseline_floor must be a boolean")
    if type(choices["exclude_final_answer_turn"]) is not bool:
        raise ValueError("steering.exclude_final_answer_turn must be a boolean")
    if choices["thinking_fallback"] not in ("disabled", "retry_without_thinking"):
        raise ValueError("teacher.thinking_fallback must be disabled or retry_without_thinking")
    if type(teacher["enable_thinking"]) is not bool:
        raise ValueError("teacher.enable_thinking must be a boolean")
    if type(steering["continuations"]) is not int or steering["continuations"] < 1:
        raise ValueError("steering.continuations must be a positive integer")
    if type(steering["workers"]) is not int or steering["workers"] < 1:
        raise ValueError("steering.workers must be a positive integer")
    if not (math.isfinite(steering["acceptance_threshold"]) and 0 < steering["acceptance_threshold"] <= 1):
        raise ValueError("steering.acceptance_threshold must be in (0, 1]")
    if ("strip_teacher_reasoning_for_student" in steering
            and type(steering["strip_teacher_reasoning_for_student"]) is not bool):
        raise ValueError("steering.strip_teacher_reasoning_for_student must be a boolean")
    validate_cuda_devices(teacher, "teacher")
    performance_server_options(teacher)
    # Raises if teacher and judge share an endpoint but disagree on the model they expect there.
    judge_shares_teacher_server(config)


def teacher_server_command(config):
    """Build the pinned vLLM command for serving the teacher model with tool and reasoning parsers.

    Unlike the answer-equivalence judge (which disables tool calls and uses JSON-schema output),
    the teacher server must both:
      1) Score existing student trajectories via `/v1/completions` with `prompt_logprobs=1` and
         `--logprobs-mode raw_logprobs`, AND
      2) Sample replacement ReAct turns `tilde{a}_{s*} ~ pi_teacher(. | h_{s*})` with native
         Qwen3 `<think>` reasoning (`--reasoning-parser qwen3`) and Hermes tool calls
         (`--enable-auto-tool-choice --tool-call-parser hermes`).
    """
    validate_steering_config(config)
    settings = config["teacher"]
    endpoint = urlparse(settings["base_url"])
    if endpoint.hostname not in ("127.0.0.1", "localhost") or endpoint.scheme != "http":
        raise ValueError("serve-teacher requires a localhost HTTP endpoint")
    return [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", settings["model"], "--revision", settings["revision"],
        "--tokenizer-revision", settings["revision"], "--served-model-name", settings["served_model"],
        "--host", endpoint.hostname, "--port", str(endpoint.port or 80), "--dtype", settings["dtype"],
        "--tensor-parallel-size", str(settings["tensor_parallel_size"]),
        "--max-model-len", str(settings["max_model_len"]),
        "--gpu-memory-utilization", str(settings["gpu_memory_utilization"]),
        "--max-num-seqs", str(settings["max_num_seqs"]),
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--reasoning-parser", "qwen3",
        "--generation-config", "vllm", "--logprobs-mode", "raw_logprobs",
        # Interventions, judge requests, and continuations reuse long shared prefixes. vLLM
        # recomputes (rather than reads from cache) any request that asks for prompt
        # log-probabilities, so drift scoring still receives every prompt position.
        "--enable-prefix-caching",
    ] + performance_server_options(settings)


def serve_teacher(config, dry_run=False):
    """Launch the teacher vLLM OpenAI-compatible server on Linux GPU machines."""
    command = teacher_server_command(config)
    key = model_api_key(config, "teacher")
    devices = config["teacher"].get("cuda_visible_devices")
    prefix = f"CUDA_VISIBLE_DEVICES={devices} " if devices is not None else ""
    if dry_run:
        print(prefix + "VLLM_USE_FLASHINFER_SAMPLER=0 " + shlex.join(command))
        return
    from importlib.metadata import version

    if sys.platform != "linux" or version("vllm").split("+", 1)[0] != VLLM_VERSION:
        raise ValueError("Use Linux and the pinned requirements-gpu.txt environment")
    subprocess.run(command, env=server_environment(config["teacher"], key), check=True)


class Teacher:
    """Client for the frozen teacher vLLM server supporting turn log-prob scoring and single-turn intervention."""

    def __init__(self, config, directory=None):
        import httpx
        from huggingface_hub import snapshot_download
        from openai import OpenAI
        from tokenizers import Tokenizer

        self.config = config
        self.settings = config["teacher"]
        base = self.settings["base_url"].rstrip("/")
        key = model_api_key(config, "teacher") or "EMPTY"
        self.http = httpx.Client(headers={"Authorization": "Bearer " + key}, timeout=self.settings["timeout_seconds"])
        self.client = OpenAI(base_url=base, api_key=key, timeout=self.settings["timeout_seconds"], max_retries=0)
        self.root_url = base[:-3]
        self.tokenizer = None
        try:
            # Verify server vLLM version, served model alias, root repo ID, and context length on connect.
            version, _ = request_with_retries("teacher", lambda: self.http.get(self.root_url + "/version"), self.settings["retries"])
            version = version.json()["version"]
            models, _ = request_with_retries("teacher", lambda: self.client.models.list(), self.settings["retries"])
            match = next((m.model_dump(mode="json") for m in models.data if m.id == self.settings["served_model"]), None)
            if (version.split("+", 1)[0] != VLLM_VERSION or not match
                    or match.get("root") != self.settings["model"]
                    or match.get("max_model_len") != self.settings["max_model_len"]):
                raise ValueError("Teacher server differs from configuration; launch it with serve-teacher")
            self.identity = {
                "version": version,
                "model": {k: match[k] for k in ("id", "root", "max_model_len")},
                "requested_model_revision": self.settings["revision"],
            }
            if directory is not None:
                tokenizer_dir = Path(directory) / "teacher_tokenizer"
                snapshot_download(
                    repo_id=self.settings["model"],
                    revision=self.settings["revision"],
                    allow_patterns=[
                        "tokenizer.json",
                        "tokenizer_config.json",
                        "chat_template.jinja",
                        "config.json",
                        "generation_config.json",
                        "special_tokens_map.json",
                    ],
                    local_dir=tokenizer_dir,
                )
                self.tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
        except BaseException:
            self.close()
            raise

    def close(self):
        self.client.close()
        self.http.close()

    def score_episode(self, episode, estimator="k3"):
        """Score every assistant turn I_s of a failed episode under the teacher using prompt_logprobs=1."""
        return score_episode_with_vllm_teacher(
            episode=episode,
            http_client=self.http,
            base_url=self.settings["base_url"],
            teacher_model_name=self.settings["served_model"],
            estimator=estimator,
            timeout_s=self.settings["timeout_seconds"],
            retries=self.settings["retries"],
            aggregation=self.config["steering"].get("turn_aggregation", "segment_balanced"),
            think_weight=self.config["steering"].get("think_weight", 0.5),
        )

    def generate_intervention(self, messages, seed, tokenizer=None):
        """Sample a single corrective replacement turn tilde{a}_{s*} ~ pi_teacher(. | h_{s*}).

        Given the clean prefix conversation history `messages = h_{s*}`, checks the prompt token
        budget via `/tokenize`, then requests one assistant completion with `return_token_ids=True`
        and `logprobs=True` so that both the teacher's parsed message (`reasoning` + `tool_calls`)
        and its exact token sequence `a* = (y*_1, ..., y*_L)` are preserved for downstream
        steering NLL (`ell_steer = -log pi_theta(a* | h_{s*})`).
        """
        template = {"enable_thinking": self.settings["enable_thinking"]}
        prompt_request = {
            "model": self.settings["served_model"],
            "messages": messages,
            "tools": TOOL_SCHEMAS,
            "chat_template_kwargs": template,
            "add_generation_prompt": True,
        }
        response, tokenization_attempts = request_with_retries(
            "teacher_tokenize",
            lambda: self.http.post(self.root_url + "/tokenize", json=prompt_request),
            self.settings["retries"],
        )
        prompt = response.json()
        if prompt["max_model_len"] != self.settings["max_model_len"]:
            raise InfrastructureError("teacher", "Teacher server context limit differs from configuration")
        context_left = self.settings["max_model_len"] - prompt["count"]
        if context_left < 1:
            return {
                "context_exhausted": True,
                "prompt_token_count": prompt["count"],
                "prompt_token_ids": prompt["tokens"],
                "tokenization_attempts": tokenization_attempts,
            }
        options = {
            "model": self.settings["served_model"],
            "tools": TOOL_SCHEMAS,
            "tool_choice": "auto",
            "temperature": self.settings["temperature"],
            "top_p": self.settings["top_p"],
            "max_tokens": min(context_left, self.settings["max_tokens_per_turn"]),
            "seed": seed,
            "logprobs": True,
            "top_logprobs": 0,
            "stream": False,
        }
        extras = {
            "top_k": self.settings["top_k"],
            "return_token_ids": True,
            "return_prompt_text": True,
            "chat_template_kwargs": template,
        }
        response, attempts = request_with_retries(
            "teacher",
            lambda: self.client.chat.completions.create(messages=messages, **options, extra_body=extras),
            self.settings["retries"],
        )
        raw = response.model_dump(mode="json")
        choice = raw["choices"][0]
        thinking_fallback_used = False
        fallback_reasoning = None

        # If the teacher exhausted max_tokens_per_turn inside <think> without emitting its tool call
        # (`finish_reason == "length"` while `enable_thinking` is True), automatically re-query at
        # the same prefix with `enable_thinking: False` so the teacher immediately emits its tool call,
        # while preserving the clean opening problem-decomposition paragraphs from the initial <think>.
        generation_history = []
        if (choice.get("finish_reason") == "length" and template.get("enable_thinking")
                and self.settings.get("thinking_fallback", "retry_without_thinking") == "retry_without_thinking"):
            # Retain the full unsuccessful response, not just the short pedagogical
            # excerpt used by the legacy fallback. This keeps every generated token.
            generation_history.append({"request_options": {**options, **extras}, "response": raw})
            initial_msg = choice.get("message") or {}
            initial_reasoning = (initial_msg.get("reasoning") or initial_msg.get("reasoning_content") or "").strip()
            if initial_reasoning:
                paragraphs = [p.strip() for p in initial_reasoning.split("\n\n") if p.strip()]
                fallback_reasoning = "\n\n".join(paragraphs[:2])[:1200].strip()
            fallback_template = {"enable_thinking": False}
            fb_prompt_req = {**prompt_request, "chat_template_kwargs": fallback_template}
            fb_tok_resp, fb_tok_attempts = request_with_retries(
                "teacher_tokenize",
                lambda: self.http.post(self.root_url + "/tokenize", json=fb_prompt_req),
                self.settings["retries"],
            )
            tokenization_attempts += fb_tok_attempts
            fb_prompt = fb_tok_resp.json()
            fb_context_left = self.settings["max_model_len"] - fb_prompt["count"]
            if fb_context_left >= 1:
                fb_options = {**options, "max_tokens": min(fb_context_left, self.settings["max_tokens_per_turn"])}
                fb_extras = {**extras, "chat_template_kwargs": fallback_template}
                fb_resp, fb_gen_attempts = request_with_retries(
                    "teacher",
                    lambda: self.client.chat.completions.create(messages=messages, **fb_options, extra_body=fb_extras),
                    self.settings["retries"],
                )
                attempts += fb_gen_attempts
                prompt = fb_prompt
                options = fb_options
                extras = fb_extras
                raw = fb_resp.model_dump(mode="json")
                choice = raw["choices"][0]
                thinking_fallback_used = True

        ids = choice.get("token_ids")
        probabilities = (choice.get("logprobs") or {}).get("content")
        if not ids or not probabilities or len(ids) != len(probabilities):
            raise InfrastructureError("teacher", "Teacher server did not return aligned generated token IDs and log-probabilities")
        if raw.get("prompt_token_ids") != prompt["tokens"]:
            raise InfrastructureError("teacher", "Teacher tokenize and generation endpoints used different prompt tokens")
        if any(not math.isfinite(item["logprob"]) for item in probabilities):
            raise InfrastructureError("teacher", "Teacher server returned invalid token log-probabilities")
        active_tokenizer = tokenizer if tokenizer is not None else self.tokenizer
        raw_text = active_tokenizer.decode(ids, skip_special_tokens=False) if active_tokenizer is not None else ""
        for previous in generation_history:
            previous_ids = previous["response"]["choices"][0].get("token_ids") or []
            previous["raw_assistant_text"] = active_tokenizer.decode(previous_ids, skip_special_tokens=False) if active_tokenizer else ""
        return {
            "request_options": {**options, **extras},
            "response": raw,
            "raw_assistant_text": raw_text,
            "tokenization_attempts": tokenization_attempts,
            "generation_attempts": attempts,
            "thinking_fallback_used": thinking_fallback_used,
            "fallback_reasoning": fallback_reasoning,
            "generation_history": generation_history,
        }


def graded_failed_snapshot(grades_dir):
    """Verify the grading directory and load its failed trajectory index (`failed_trajectories.jsonl`).

    Verifies SHA-256 digests of every referenced baseline episode and grade record, while
    allowing steering to proceed on all graded failed trajectories even when some baseline
    attempts were excluded or remain incomplete.
    """
    grades_dir = Path(grades_dir).resolve()
    run_path = grades_dir / "run.json"
    summary_path = grades_dir / "summary.json"
    failed_path = grades_dir / "failed_trajectories.jsonl"
    if not run_path.is_file() or not summary_path.is_file() or not failed_path.is_file():
        raise ValueError("Supply a grading directory containing run.json, summary.json, and failed_trajectories.jsonl")
    run = load_json(run_path)
    if run.get("stage") != "grading":
        raise ValueError("Supply a grading directory produced by `main.py grade`")
    source_baseline = (grades_dir / run["source_run"]).resolve()
    failed_rows = read_jsonl(failed_path)
    verified_rows = []
    for row in failed_rows:
        if row.get("correct") is not False or row.get("status") != "graded":
            raise ValueError("failed_trajectories.jsonl contains an entry that is not a graded failure")
        ep_rel = row.get("episode_file")
        gr_rel = row.get("grade_file")
        if not ep_rel or not gr_rel:
            raise ValueError("Failed trajectory row is missing episode_file or grade_file")
        ep_path = (grades_dir / ep_rel).resolve()
        gr_path = (grades_dir / gr_rel).resolve()
        if file_sha256(ep_path) != row["episode_sha256"]:
            raise ValueError(f"Source episode checksum mismatch for {row['question_id']}")
        if file_sha256(gr_path) != row["grade_sha256"]:
            raise ValueError(f"Grade record checksum mismatch for {row['question_id']}")
        verified_rows.append(row)
    return {
        "grades_run_sha256": file_sha256(run_path),
        "grades_summary_sha256": file_sha256(summary_path),
        "failed_index_sha256": file_sha256(failed_path),
        "source_baseline": str(source_baseline),
        "dataset": run["source"]["dataset"],
        "failed_episodes": verified_rows,
    }


def steering_plan(config, grades_dir):
    """Build a dry-run execution plan summarizing failed trajectories, endpoints, and steering parameters."""
    validate_steering_config(config)
    snapshot = graded_failed_snapshot(grades_dir)
    return {
        "grades_directory": str(Path(grades_dir).resolve()),
        "source_baseline": snapshot["source_baseline"],
        "dataset": snapshot["dataset"],
        "failed_trajectory_count": len(snapshot["failed_episodes"]),
        "failed_questions": [
            {"question_id": row["question_id"], "attempt": row["attempt"], "retry": row["retry"]}
            for row in snapshot["failed_episodes"]
        ],
        "selection_method": config["steering"]["selection_method"],
        "methodology": steering_methodology(config),
        "estimator": config["steering"]["estimator"],
        "continuations_per_candidate": config["steering"]["continuations"],
        "acceptance_threshold": config["steering"]["acceptance_threshold"],
        "student_endpoint": config["inference"]["base_url"],
        "teacher_endpoint": config["teacher"]["base_url"],
        "judge_endpoint": config["judge"]["base_url"],
        "teacher_model": config["teacher"]["model"],
        "judge_model": config["judge"]["model"],
        "shared_teacher_judge_endpoint": (
            config["teacher"]["base_url"].rstrip("/") == config["judge"]["base_url"].rstrip("/")
            and config["teacher"]["served_model"] == config["judge"]["served_model"]
        ),
        "required_environment": {name: bool(os.environ.get(name)) for name in REQUIRED_ENV},
    }


def latest_candidate_record(directory, question_id, attempt):
    """Return the path and loaded JSON of the latest `-sN` steering retry for (question_id, attempt)."""
    paths = list((Path(directory) / "candidates").glob(attempt_key(question_id, attempt) + "-s*.json.gz"))
    if not paths:
        return None, None
    path = max(paths, key=lambda p: int(p.name.rsplit("-s", 1)[1].split(".")[0]))
    return path, load_json(path)


def run_student_continuation(
    config,
    task,
    question_id,
    attempt,
    continuation_idx,
    initial_messages,
    initial_turns,
    initial_tool_calls,
    initial_generated_tokens,
    initial_search_queries,
    student,
    web,
    stop,
    seed_key=None,
):
    """Roll out the student policy pi_theta from the spliced state h^+ = (h_{s*}, a*, o*) to completion.

    Follows the exact multi-turn execution loop and token/tool budgets of `run_episode` in
    `src/agent.py`, starting from turn index `len(initial_turns)` with the prefix + teacher
    messages and tool counts already populated. Each continuation `continuation_idx` in
    `0 .. M-1` receives a distinct deterministic seed so Monte Carlo continuations explore
    independent student completions from `h^+`. `seed_key` lets other stages (RL rollouts
    from the pre-intervention prefix h_{s*}) use their own seed namespace.
    """
    settings = config["inference"]
    record = {
        "question_id": question_id,
        "attempt": attempt,
        "continuation": continuation_idx,
        "task": task,
        "status": "running",
        "created_at_utc": utc_now(),
        "final_answer": None,
        "messages": [dict(m) for m in initial_messages],
        "turns": [dict(t) for t in initial_turns],
        "tool_calls": int(initial_tool_calls),
        "generated_tokens": int(initial_generated_tokens),
        "search_queries": int(initial_search_queries),
        "student_continuation_turns": 0,
        "student_continuation_tokens": 0,
    }
    started = time.monotonic()
    start_turn_idx = len(record["turns"])
    # When retaining the intervention, require its nonempty reasoning in the
    # actual student prompt, not just the saved message dictionary. Empty teacher
    # traces remain empty; this verifies delivery without inventing reasoning.
    required_reasoning = None
    if initial_turns and not config["steering"].get("strip_teacher_reasoning_for_student", True):
        teacher_message = initial_turns[-1].get("assistant_message") or {}
        required_reasoning = teacher_message.get("reasoning") or teacher_message.get("reasoning_content")
    try:
        for turn in range(start_turn_idx, settings["max_assistant_turns"]):
            if stop.is_set():
                record["status"] = "interrupted"
                break
            remaining = settings["max_generated_tokens"] - record["generated_tokens"]
            if remaining < 1:
                record["status"] = "generated_token_budget_exhausted"
                break
            final_turn = record["tool_calls"] >= settings["max_tool_calls"] or turn == settings["max_assistant_turns"] - 1
            if final_turn:
                record["messages"].append({
                    "role": "user",
                    "content": "Final step: no further tools are available. Give your final answer now.",
                })
            before = len(record["messages"])
            call_started = time.monotonic()
            seed = episode_seed(config["seed"], seed_key or f"{question_id}:steer:c{continuation_idx}", attempt, turn)
            result = student.generate(record["messages"], seed, remaining, final_turn, required_reasoning=required_reasoning)
            if result.get("context_exhausted"):
                record["status"] = "context_budget_exhausted"
                record["next_prompt_token_count"] = result["prompt_token_count"]
                record["terminal_prompt"] = result
                break
            step = {
                "turn": turn,
                "actor": "student",
                "message_count_before": before,
                "seconds": time.monotonic() - call_started,
                "created_at_utc": utc_now(),
                **result,
                "tool_results": [],
            }
            record["turns"].append(step)
            record["student_continuation_turns"] += 1
            choice = result["response"]["choices"][0]
            message = choice["message"]
            assistant = {"role": "assistant", "content": message.get("content") or ""}
            reasoning = message.get("reasoning", message.get("reasoning_content"))
            if reasoning is not None:
                assistant["reasoning"] = reasoning
            calls = message.get("tool_calls") or []
            if calls:
                assistant["tool_calls"] = calls
            record["messages"].append(assistant)
            gen_len = len(choice["token_ids"])
            record["generated_tokens"] += gen_len
            record["student_continuation_tokens"] += gen_len
            if choice["finish_reason"] == "length":
                record["status"] = "response_length_limit"
                break
            if not calls:
                content = assistant["content"].strip()
                if any(tag in content for tag in ("<tool_call>", "</tool_call>", "<tool_response>")):
                    record["status"] = "unparsed_tool_call"
                elif content:
                    record["final_answer"], record["status"] = content, "answered"
                else:
                    record["status"] = "empty_final_answer"
                break
            if final_turn:
                record["status"] = "tool_call_after_budget"
                break
            for call in calls:
                if stop.is_set():
                    record["status"] = "interrupted"
                    break
                function = call["function"]
                tool_started = time.monotonic()
                if record["tool_calls"] >= settings["max_tool_calls"]:
                    output = {"observation": {"error": "tool_budget_exhausted"}, "cache": []}
                else:
                    record["tool_calls"] += 1
                    try:
                        arguments = (
                            json.loads(function["arguments"])
                            if isinstance(function["arguments"], str)
                            else function["arguments"]
                        )
                    except (ValueError, TypeError):
                        output = {
                            "observation": {"error": "invalid_arguments", "message": "Arguments must be valid JSON"},
                            "cache": [],
                        }
                    else:
                        output = web.execute(function["name"], arguments)
                record["search_queries"] += output.get("search_queries", 0)
                step["tool_results"].append({
                    "tool_call_id": call["id"],
                    "name": function["name"],
                    "seconds": time.monotonic() - tool_started,
                    **output,
                })
                record["messages"].append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(output["observation"], ensure_ascii=False),
                })
            if record["status"] == "interrupted":
                break
        else:
            record["status"] = "assistant_turn_budget_exhausted"
    except InfrastructureError as error:
        record["search_queries"] += error.details.get("search_queries_attempted", 0)
        record["status"], record["error"] = "infrastructure_error", error.details
    finally:
        record["finished_at_utc"] = utc_now()
        record["seconds"] = time.monotonic() - started
    return record


def steer_single_episode(
    config,
    grades_dir,
    failed_row,
    steer_retry,
    directory,
    student,
    teacher,
    judge,
    web,
    stop,
    existing_record=None,
):
    """Execute the 4-step Teacher Steering + LLM Judge Validation pipeline for one failed trajectory.

    Supports both single-pass execution (when Student, Teacher, and Judge servers are all online
    simultaneously) and phased execution on a single GPU (where `serve-teacher` and `serve` cannot
    occupy GPU memory at the same time):

    1. Score every assistant turn of the failed trajectory under the teacher model and select
       the optimal intervention turn s* using Drift-Onset Selection.
    2. Slice the clean prefix history h_{s*}, sample a single corrective turn tilde{a}_{s*}
       from the teacher, and execute its tool calls to obtain observation tilde{o}_{s*}.
       If the student server is currently offline, checkpoint `status = "awaiting_student"`.
    3. Form the spliced trajectory state h^+ = append(h_{s*}, tilde{a}_{s*}, tilde{o}_{s*})
       and sample M independent continuations from the student policy pi_theta.
       If the judge server is currently offline, checkpoint `status = "awaiting_judge"`.
    4. Validate each completed student continuation using the semantic LLM Judge (`Judge.evaluate`
       from `src/grading.py`) to compute the empirical rescue rate Q_rescue and determine
       whether the candidate intervention is accepted (`status = "completed"`).
    """
    question_id = failed_row["question_id"]
    attempt = failed_row["attempt"]
    episode_path = (Path(grades_dir) / failed_row["episode_file"]).resolve()
    episode = load_json(episode_path)
    task = episode["task"]
    settings = config["inference"]
    steering_cfg = config["steering"]

    record_path = Path(directory) / "candidates" / f"{attempt_key(question_id, attempt)}-s{steer_retry}.json.gz"
    if existing_record is not None:
        record = existing_record
    else:
        record = {
            "schema_version": 1,
            "question_id": question_id,
            "attempt": attempt,
            "steer_retry": steer_retry,
            "source_episode": failed_row,
            "task": task,
            "status": "running",
            "created_at_utc": utc_now(),
            "selection": None,
            "teacher_intervention": None,
            "spliced_state": None,
            "continuations": [],
            "validation": None,
            "seconds": 0.0,
        }
        save_json(record_path, record)

    started = time.monotonic()
    prev_seconds = float(record.get("seconds") or 0.0)

    try:
        # --------------------------------------------------------------------
        # Phase 1 (Steps 1 & 2): Teacher Drift-Onset Scoring & Intervention
        # --------------------------------------------------------------------
        if record.get("teacher_intervention") is None:
            if teacher is None:
                record["status"] = "pending"
                return record

            # Step 1: Score every assistant turn of the failed trajectory under the teacher and select s*.
            scoring = teacher.score_episode(episode, estimator=steering_cfg["estimator"])
            selection = select_episode_steering_point(
                episode=episode,
                turn_divergences=scoring["turn_divergences"],
                estimator=steering_cfg["estimator"],
                selection_method=steering_cfg["selection_method"],
                turn_segment_stats=scoring.get("turn_segment_stats"),
                aggregation=steering_cfg.get("turn_aggregation", "segment_balanced"),
                think_weight=steering_cfg.get("think_weight", 0.5),
                use_candidate_baseline_floor=steering_cfg.get("use_candidate_baseline_floor", True),
                prefix_trust=steering_cfg.get("prefix_trust", "excess"),
                exclude_final_answer_turn=steering_cfg.get("exclude_final_answer_turn", False),
            )
            selection["methodology"] = steering_methodology(config)
            selection["turn_token_divergences"] = scoring["turn_token_divergences"]
            selection["teacher_turn_logprobs"] = scoring["teacher_turn_logprobs"]
            selection["scoring_requests"] = scoring["scoring_requests"]
            record["selection"] = selection
            save_json(record_path, record)

            if stop.is_set():
                record["status"] = "interrupted"
                return record

            # Step 2: Query the teacher at the clean prefix h_{s*} to generate a single replacement turn tilde{a}_{s*}.
            selected_turn = selection["selected_turn"]
            prefix_messages = [dict(m) for m in selection["steering_messages"]]
            teacher_messages = [dict(m) for m in prefix_messages]
            teacher_sys_prompt = (config["teacher"].get("system_prompt") or "").strip()
            if teacher_sys_prompt and teacher_messages and teacher_messages[0].get("role") == "system":
                teacher_messages[0] = {"role": "system", "content": teacher_sys_prompt}
            teacher_seed = episode_seed(config["seed"], f"{question_id}:teacher_steer", attempt, selected_turn)
            teacher_call_started = time.monotonic()
            tok = student.tokenizer if student is not None else teacher.tokenizer
            teacher_gen = teacher.generate_intervention(teacher_messages, teacher_seed, tokenizer=tok)
            if teacher_gen.get("context_exhausted"):
                record["status"] = "teacher_context_exhausted"
                record["teacher_intervention"] = teacher_gen
                return record

            t_choice = teacher_gen["response"]["choices"][0]
            t_message = t_choice["message"]
            t_calls = t_message.get("tool_calls") or []

            teacher_assistant_msg = {"role": "assistant", "content": t_message.get("content") or ""}
            t_reasoning = t_message.get("reasoning", t_message.get("reasoning_content"))
            if not t_reasoning and teacher_gen.get("fallback_reasoning"):
                t_reasoning = teacher_gen["fallback_reasoning"]
            if t_reasoning is not None:
                teacher_assistant_msg["reasoning"] = t_reasoning
            if t_calls:
                teacher_assistant_msg["tool_calls"] = t_calls

            teacher_step = {
                "turn": selected_turn,
                "actor": "teacher",
                "message_count_before": len(prefix_messages),
                "seconds": time.monotonic() - teacher_call_started,
                "created_at_utc": utc_now(),
                **teacher_gen,
                "assistant_message": teacher_assistant_msg,
                "tool_results": [],
            }

            tool_calls_after_teacher = selection["prefix_tool_calls"]
            search_queries_after_teacher = selection["prefix_search_queries"]
            generated_tokens_after_teacher = selection["prefix_generated_tokens"] + len(t_choice["token_ids"])
            teacher_tool_messages = []

            if t_choice["finish_reason"] == "length":
                record["teacher_intervention"] = teacher_step
                record["status"] = "teacher_response_length_limit"
                record["validation"] = {
                    "accepted": False,
                    "rescue_rate": 0.0,
                    "successful_continuations": 0,
                    "total_continuations": 0,
                    "reason": "teacher_response_length_limit",
                }
                return record

            # Execute the tool calls requested by the teacher's replacement turn tilde{a}_{s*}.
            for call in t_calls:
                if stop.is_set():
                    record["status"] = "interrupted"
                    return record
                function = call["function"]
                tool_started = time.monotonic()
                if tool_calls_after_teacher >= settings["max_tool_calls"]:
                    output = {"observation": {"error": "tool_budget_exhausted"}, "cache": []}
                else:
                    tool_calls_after_teacher += 1
                    try:
                        arguments = (
                            json.loads(function["arguments"])
                            if isinstance(function["arguments"], str)
                            else function["arguments"]
                        )
                    except (ValueError, TypeError):
                        output = {
                            "observation": {"error": "invalid_arguments", "message": "Arguments must be valid JSON"},
                            "cache": [],
                        }
                    else:
                        output = web.execute(function["name"], arguments)
                search_queries_after_teacher += output.get("search_queries", 0)
                teacher_step["tool_results"].append({
                    "tool_call_id": call["id"],
                    "name": function["name"],
                    "seconds": time.monotonic() - tool_started,
                    **output,
                })
                teacher_tool_messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(output["observation"], ensure_ascii=False),
                })

            record["teacher_intervention"] = teacher_step

            # Build the spliced state h^+ = append(h_{s*}, tilde{a}_{s*}, tilde{o}_{s*}).
            # By default (`strip_teacher_reasoning_for_student == True`), strip the teacher's
            # internal <think> scratchpad from `spliced_messages` before passing to the student so
            # unverified intermediate guesses inside the teacher's <think> cannot anchor or mislead
            # the student's continuation turns, while still preserving the full teacher reasoning
            # and token IDs in `record["teacher_intervention"]` and `accepted_steering.jsonl`.
            spliced_teacher_msg = dict(teacher_assistant_msg)
            if steering_cfg.get("strip_teacher_reasoning_for_student", True):
                spliced_teacher_msg.pop("reasoning", None)
            spliced_messages = build_teacher_steered_messages(
                selection,
                spliced_teacher_msg,
                teacher_tool_messages,
            )
            prefix_turns = [dict(t) for t in (episode.get("turns") or [])[:selected_turn]]
            spliced_turns = prefix_turns + [teacher_step]
            record["spliced_state"] = {
                "spliced_messages": spliced_messages,
                "spliced_turns": spliced_turns,
                "tool_calls_after_teacher": tool_calls_after_teacher,
                "generated_tokens_after_teacher": generated_tokens_after_teacher,
                "search_queries_after_teacher": search_queries_after_teacher,
                "teacher_has_tool_calls": bool(t_calls),
            }

            if not t_calls:
                # If the teacher directly gave a final answer without calling tools (e.g. on a single-turn
                # episode), no student continuation rollout is required; transition directly to awaiting_judge.
                t_content = teacher_assistant_msg["content"].strip()
                if any(tag in t_content for tag in ("<tool_call>", "</tool_call>", "<tool_response>")):
                    cont_status = "unparsed_tool_call"
                    final_ans = None
                elif t_content:
                    cont_status = "answered"
                    final_ans = t_content
                else:
                    cont_status = "empty_final_answer"
                    final_ans = None
                record["continuations"] = [
                    {
                        "question_id": question_id,
                        "attempt": attempt,
                        "continuation": cont_idx,
                        "task": task,
                        "status": cont_status,
                        "created_at_utc": utc_now(),
                        "finished_at_utc": utc_now(),
                        "seconds": 0.0,
                        "final_answer": final_ans,
                        "messages": spliced_messages,
                        "turns": spliced_turns,
                        "tool_calls": tool_calls_after_teacher,
                        "generated_tokens": generated_tokens_after_teacher,
                        "search_queries": search_queries_after_teacher,
                        "student_continuation_turns": 0,
                        "student_continuation_tokens": 0,
                        "grade": None,
                    }
                    for cont_idx in range(steering_cfg["continuations"])
                ]
                record["status"] = "awaiting_judge"
            else:
                record["status"] = "awaiting_student"
            save_json(record_path, record)

        # --------------------------------------------------------------------
        # Phase 2 (Step 3): Student Continuation Rollouts from h^+
        # --------------------------------------------------------------------
        if record["status"] == "awaiting_student":
            if student is None:
                # Student server is not currently online (e.g. single-GPU teacher pass); keep checkpointed state.
                return record

            spliced = record["spliced_state"]
            num_continuations = steering_cfg["continuations"]
            if stop.is_set():
                record["status"] = "interrupted"
                return record

            # The M Monte Carlo continuations are independent given h^+: each has its own
            # deterministic seed (keyed by continuation index), its own message list, and
            # shares only the thread-safe student client and tool cache. Running them
            # concurrently lets vLLM batch their decoding instead of idling the GPU while
            # one rollout waits on a web tool. Results are stored by index, so ordering,
            # seeds, and the rescue-rate estimate are identical to sequential execution.
            # Seeds and the estimator definition are preserved; changed GPU batching and
            # live web timing can still change sampled outputs and the observed rescue rate.
            continuations = [None] * num_continuations
            pool = ThreadPoolExecutor(max_workers=num_continuations)
            try:
                futures = {
                    pool.submit(
                        run_student_continuation,
                        config=config,
                        task=task,
                        question_id=question_id,
                        attempt=attempt,
                        continuation_idx=cont_idx,
                        initial_messages=spliced["spliced_messages"],
                        initial_turns=spliced["spliced_turns"],
                        initial_tool_calls=spliced["tool_calls_after_teacher"],
                        initial_generated_tokens=spliced["generated_tokens_after_teacher"],
                        initial_search_queries=spliced["search_queries_after_teacher"],
                        student=student,
                        web=web,
                        stop=stop,
                    ): cont_idx
                    for cont_idx in range(num_continuations)
                }
                for future in as_completed(futures):
                    cont_record = future.result()
                    cont_record["grade"] = None
                    continuations[futures[future]] = cont_record
                    # Checkpoint finished rollouts as they arrive, in continuation order.
                    record["continuations"] = [c for c in continuations if c is not None]
                    save_json(record_path, record)
            finally:
                pool.shutdown(wait=True, cancel_futures=True)

            if stop.is_set():
                record["status"] = "interrupted"
                return record
            all_infra_error = bool(continuations) and all(c["status"] in EXCLUDED_STATUSES for c in continuations)

            if all_infra_error:
                record["status"] = "infrastructure_error"
                return record

            record["status"] = "awaiting_judge"
            save_json(record_path, record)

        # --------------------------------------------------------------------
        # Phase 3 (Step 4): LLM-as-a-Judge Validation of Continuations
        # --------------------------------------------------------------------
        if record["status"] == "awaiting_judge":
            if judge is None:
                # Judge server is not currently online (e.g. single-GPU student pass); keep checkpointed state.
                return record

            continuations = record["continuations"]
            judge_error_seen = False
            for cont_record in continuations:
                if stop.is_set():
                    record["status"] = "interrupted"
                    return record
                # Skip continuations that were already graded in an earlier attempt.
                if (cont_record.get("grade") or {}).get("status") == "graded":
                    continue
                if cont_record["status"] == "answered":
                    grade_result = judge.evaluate(cont_record)
                    grade_result["format"] = format_assessment(cont_record)
                    if grade_result["status"] == "graded":
                        grade_result["task_reward"] = (
                            int(grade_result["verdict"]["correct"])
                            + config["grading"]["format_reward_weight"] * int(grade_result["format"]["valid"])
                        )
                    else:
                        judge_error_seen = True
                    cont_record["grade"] = grade_result
                else:
                    fmt = format_assessment(cont_record)
                    cont_record["grade"] = {
                        "status": "graded",
                        "method": "no_final_answer",
                        "request": None,
                        "response": None,
                        "verdict": {
                            "correct": False,
                            "extracted_answer": None,
                            "reason": "No completed final answer: " + cont_record["status"],
                        },
                        "format": fmt,
                        "task_reward": config["grading"]["format_reward_weight"] * int(fmt["valid"]),
                    }
                save_json(record_path, record)

            if judge_error_seen:
                record["status"] = "judge_error"
                return record

            # Compute empirical rescue rate Q_rescue(h_{s*}, tilde{a}_{s*}) across the M continuations.
            selection = record["selection"]
            selected_turn = selection["selected_turn"]
            t_step = record["teacher_intervention"]
            t_choice = t_step["response"]["choices"][0]
            t_calls = t_step["assistant_message"].get("tool_calls") or []

            successes = sum(
                1 for c in continuations
                if (c.get("grade") or {}).get("status") == "graded"
                and c["grade"]["verdict"]["correct"]
            )
            rescue_rate = successes / len(continuations) if continuations else 0.0
            accepted = rescue_rate >= steering_cfg["acceptance_threshold"]

            record["validation"] = {
                "accepted": accepted,
                "rescue_rate": rescue_rate,
                "successful_continuations": successes,
                "total_continuations": len(continuations),
                "acceptance_threshold": steering_cfg["acceptance_threshold"],
                "selected_turn": selected_turn,
                "selected_turn_1based": selected_turn + 1,
                "selected_sigma": selection["selected_sigma"],
                "selected_d": selection["selected_d"],
                "selected_w": selection["selected_w"],
                "differs_from_futurebridge": selection["differs_from_futurebridge"],
                "teacher_generated_tokens": len(t_choice["token_ids"]),
                "teacher_tool_calls": len(t_calls),
            }
            record["status"] = "completed"
    except InfrastructureError as error:
        record["status"] = "infrastructure_error"
        record["error"] = error.details
    except Exception as error:
        record["status"] = "infrastructure_error"
        record["error"] = {
            "service": "steering_runner",
            "error_type": type(error).__name__,
            "message": str(error),
        }
        raise
    finally:
        record["finished_at_utc"] = utc_now()
        record["seconds"] = prev_seconds + (time.monotonic() - started)
        save_json(record_path, record)
    return record


def steering_summary(directory):
    """Acquire the steering directory lock and regenerate `candidates.jsonl`, `accepted_steering.jsonl`, and `summary.json`."""
    from filelock import FileLock

    directory = Path(directory).resolve()
    if not (directory / "run.json").is_file():
        raise ValueError("Supply an existing steering directory")
    with FileLock(str(directory / ".steering.lock"), timeout=0):
        return _steering_summary(directory)


def _steering_summary(directory):
    """Aggregate all candidate steering records, write JSONL manifests, and compute token/tool usage.

    Produces two distinct JSONL manifests alongside `summary.json`:
      - `candidates.jsonl`: One row per failed baseline trajectory, recording the selected
        intervention turn `s*`, Drift-Onset score `sigma_s*`, FutureBridge comparison,
        empirical rescue rate `Q_rescue`, and acceptance status.
      - `accepted_steering.jsonl`: Filtered subset of validated interventions (`accepted == True`),
        storing `prompt_token_ids` (the clean prefix `h_{s*}`), `teacher_token_ids` (the replacement
        turn `a* = (y*_1, ..., y*_L)`), and `teacher_token_logprobs`, ready for the steering NLL
        objective `ell_steer(h_{s*}, a*) = -log pi_theta(a* | h_{s*})`.
    """
    directory = Path(directory).resolve()
    run = load_json(directory / "run.json")
    if run.get("stage") != "steering":
        raise ValueError("Supply a steering run directory")
    grades_dir = (directory / run["grades_directory"]).resolve()
    current_grades = graded_failed_snapshot(grades_dir)
    if current_grades["failed_episodes"] != run["source_grades"]["failed_episodes"]:
        run["source_grades"] = current_grades
        save_json(directory / "run.json", run)
    if json_sha256(load_json(directory / "config.json")) != run["config_sha256"]:
        raise ValueError("Steering configuration checksum mismatch")
    for name, digest in run["source_sha256"].items():
        if Path(name).name != name or file_sha256(directory / "source" / name) != digest:
            raise ValueError("Steering source snapshot checksum mismatch")

    statuses = Counter()
    candidates_rows = []
    accepted_rows = []
    completed = 0
    accepted_count = 0
    differs_from_fb_count = 0
    usage = Counter()

    for failed_row in run["source_grades"]["failed_episodes"]:
        qid = failed_row["question_id"]
        attempt = failed_row["attempt"]
        path, record = latest_candidate_record(directory, qid, attempt)
        status = record["status"] if record else "pending"
        statuses[status] += 1

        row = {
            "question_id": qid,
            "attempt": attempt,
            "source_retry": failed_row["retry"],
            "steer_retry": record["steer_retry"] if record else None,
            "status": status,
            "candidate_file": path.relative_to(directory).as_posix() if path else None,
            "candidate_sha256": file_sha256(path) if path else None,
            "source_episode_file": failed_row["episode_file"],
            "source_episode_sha256": failed_row["episode_sha256"],
        }

        if record and record.get("selection"):
            sel = record["selection"]
            row.update({
                "selected_turn": sel["selected_turn"],
                "selected_turn_1based": sel["selected_turn_1based"],
                "num_turns": sel["num_turns"],
                "selected_sigma": sel["selected_sigma"],
                "selected_d": sel["selected_d"],
                "selected_delta": sel["selected_delta"],
                "selected_w": sel["selected_w"],
                "baseline_floor": sel.get("baseline_floor"),
                "futurebridge_turn": sel["futurebridge_turn"],
                "differs_from_futurebridge": sel["differs_from_futurebridge"],
                "selection_mode": sel["selection_mode"],
                "d": sel.get("d"),
                "d_all": sel.get("d_all"),
                "d_think": sel.get("d_think"),
                "d_action": sel.get("d_action"),
                "delta": sel.get("delta"),
                "w": sel.get("w"),
                "sigma": sel.get("sigma"),
            })

        if record and status == "completed" and record.get("validation"):
            completed += 1
            val = record["validation"]
            row.update({
                "accepted": val["accepted"],
                "rescue_rate": val["rescue_rate"],
                "successful_continuations": val["successful_continuations"],
                "total_continuations": val["total_continuations"],
            })
            if sel.get("differs_from_futurebridge"):
                differs_from_fb_count += 1
            if val["accepted"]:
                accepted_count += 1
                t_step = record["teacher_intervention"]
                t_choice = t_step["response"]["choices"][0]
                t_ids = list(t_choice["token_ids"])
                t_lps = [float(item["logprob"]) for item in t_choice["logprobs"]["content"]]
                # In Qwen3, token ID 151668 is `</think>`. Slice post-</think> tokens so downstream
                # steering NLL training (`ell_steer`) can supervise either the clean action/tool-call
                # tokens (`teacher_action_token_ids`) or the full turn (`teacher_token_ids`).
                action_start = t_ids.index(151668) + 1 if 151668 in t_ids else 0
                accepted_rows.append({
                    **row,
                    "prompt_token_ids": t_step["response"]["prompt_token_ids"],
                    "teacher_token_ids": t_ids,
                    "teacher_token_logprobs": t_lps,
                    "teacher_action_token_ids": t_ids[action_start:],
                    "teacher_action_token_logprobs": t_lps[action_start:],
                    "teacher_assistant_message": t_step["assistant_message"],
                })

        if record:
            if record.get("selection"):
                for req in record["selection"].get("scoring_requests") or []:
                    usage["teacher_scoring_prompt_tokens"] += (req.get("usage") or {}).get("prompt_tokens", 0)
            if record.get("teacher_intervention") and record["teacher_intervention"].get("response"):
                t_usage = record["teacher_intervention"]["response"].get("usage") or {}
                usage["teacher_intervention_prompt_tokens"] += t_usage.get("prompt_tokens", 0)
                usage["teacher_intervention_completion_tokens"] += t_usage.get("completion_tokens", 0)
                for previous in record["teacher_intervention"].get("generation_history", []):
                    previous_usage = previous.get("response", {}).get("usage") or {}
                    usage["teacher_intervention_prompt_tokens"] += previous_usage.get("prompt_tokens", 0)
                    usage["teacher_intervention_completion_tokens"] += previous_usage.get("completion_tokens", 0)
            for cont in record.get("continuations") or []:
                usage["student_continuation_tokens"] += cont.get("student_continuation_tokens", 0)
                usage["student_continuation_turns"] += cont.get("student_continuation_turns", 0)
                grade = cont.get("grade") or {}
                if grade.get("response"):
                    j_usage = grade["response"].get("usage") or {}
                    usage["judge_prompt_tokens"] += j_usage.get("prompt_tokens", 0)
                    usage["judge_completion_tokens"] += j_usage.get("completion_tokens", 0)

        candidates_rows.append(row)

    total_failed = len(run["source_grades"]["failed_episodes"])
    summary = {
        "failed_trajectories_total": total_failed,
        "completed_candidates": completed,
        "accepted_candidates": accepted_count,
        "rejected_candidates": completed - accepted_count,
        "acceptance_rate": accepted_count / completed if completed else None,
        "differs_from_futurebridge_count": differs_from_fb_count,
        "steering_complete": completed == total_failed,
        "statuses": dict(statuses),
        "usage_latest_attempts": dict(usage),
        "updated_at_utc": utc_now(),
    }

    for name, rows in (("candidates.jsonl", candidates_rows), ("accepted_steering.jsonl", accepted_rows)):
        save_bytes(directory / name, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
    save_json(directory / "summary.json", summary)
    return summary


def _try_connect_service(factory):
    """Attempt to connect a vLLM service client, returning `(client, None)` on success or `(None, error)` if offline."""
    try:
        return factory(), None
    except InfrastructureError as error:
        return None, error


def run_steering(config, grades_dir, directory, resume, environment):
    """Run or resume the teacher-steering and LLM-judge validation pipeline over `failed_trajectories.jsonl`.

    Supports both:
      - Concurrent execution when Student (`serve`) and Teacher/Judge (`serve-teacher`) servers are
        all online simultaneously (e.g., on an 80 GB GPU or multi-GPU setup), completing all 4 stages
        in a single command.
      - Phased single-GPU execution when only one model fits in VRAM at a time (e.g., on a single
        23 GiB L4 GPU):
          Pass 1 (`serve-teacher` online): runs Teacher Drift-Onset scoring + Teacher intervention
              + WebTools execution, saving candidates as `awaiting_student` (or `completed` if no
              tool calls were made).
          Pass 2 (`serve` student online, `--resume`): rolls out M student continuations from each
              `awaiting_student` checkpoint, saving them as `awaiting_judge`.
          Pass 3 (`serve-teacher` online, `--resume`): grades all `awaiting_judge` continuations
              with the LLM Judge, marking them `completed` and exporting `accepted_steering.jsonl`.
    """
    from filelock import FileLock

    validate_steering_config(config)
    identity = tool_environment()
    grades_dir = Path(grades_dir).resolve()
    directory = Path(directory).resolve()
    if directory == grades_dir or grades_dir in directory.parents:
        raise ValueError("Keep steering output outside the grading directory")

    snapshot = graded_failed_snapshot(grades_dir)
    hashes = {p.name: file_sha256(p) for p in sorted((ROOT / "src").glob("*.py"))}

    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
    elif not (directory / "run.json").is_file():
        raise ValueError("Resume requires an existing steering run")

    with FileLock(str(directory / ".steering.lock"), timeout=0):
        if resume:
            run = load_json(directory / "run.json")
            if (
                run.get("stage") != "steering"
                or run["config_sha256"] != json_sha256(config)
                or run["reader"] != identity
            ):
                raise ValueError("Steering configuration or reader changed; use a new steering directory")
            if (directory / run["grades_directory"]).resolve() != grades_dir:
                raise ValueError("Grades directory path changed; move folders together")
            if run["source_grades"] != snapshot or run["source_sha256"] != hashes:
                for name in hashes:
                    shutil.copyfile(ROOT / "src" / name, directory / "source" / name)
                run["source_grades"] = snapshot
                run["source_sha256"] = hashes
                save_json(directory / "run.json", run)
                save_provenance(directory, environment)
        else:
            (directory / "candidates").mkdir()
            (directory / "source").mkdir()
            for name in hashes:
                shutil.copyfile(ROOT / "src" / name, directory / "source" / name)
            save_json(directory / "config.json", config)
            save_json(directory / "environment.json", environment)
            save_provenance(directory, environment)
            save_json(directory / "tool_schemas.json", TOOL_SCHEMAS)
            run = {
                "schema_version": 1,
                "stage": "steering",
                "created_at_utc": utc_now(),
                "grades_directory": os.path.relpath(grades_dir, directory),
                "source_grades": snapshot,
                "methodology": steering_methodology(config),
                "git": environment.get("git"),
                "config_sha256": json_sha256(config),
                "source_sha256": hashes,
                "reader": identity,
                "student_server": None,
                "teacher_server": None,
                "judge_server": None,
                "status": "initializing",
            }
            save_json(directory / "run.json", run)

        student, teacher, judge, web = None, None, None, None
        stop = threading.Event()
        try:
            # Classify each failed trajectory by what phase it currently needs.
            all_pending = []
            for failed_row in snapshot["failed_episodes"]:
                _, previous = latest_candidate_record(directory, failed_row["question_id"], failed_row["attempt"])
                if previous is None:
                    all_pending.append((failed_row, 0, None, "teacher"))
                elif previous["status"] == "completed":
                    continue
                elif previous["status"] == "awaiting_student":
                    all_pending.append((failed_row, previous["steer_retry"], previous, "student"))
                elif previous["status"] in ("awaiting_judge", "judge_error"):
                    # Reuse completed student continuations if only the judge phase remains or failed.
                    previous["status"] = "awaiting_judge"
                    all_pending.append((failed_row, previous["steer_retry"], previous, "judge"))
                elif previous.get("spliced_state") and previous["status"] in ("infrastructure_error", "interrupted"):
                    # If Phase 1 (teacher intervention) already succeeded before an interruption in student rollout,
                    # resume from awaiting_student in a new retry record carrying the saved teacher intervention.
                    resumed_rec = dict(previous)
                    resumed_rec["steer_retry"] = previous["steer_retry"] + 1
                    resumed_rec["status"] = "awaiting_student"
                    resumed_rec["continuations"] = []
                    resumed_rec.pop("error", None)
                    all_pending.append((failed_row, resumed_rec["steer_retry"], resumed_rec, "student"))
                else:
                    all_pending.append((failed_row, previous["steer_retry"] + 1, None, "teacher"))

            if all_pending:
                needs_teacher = any(phase == "teacher" for _, _, _, phase in all_pending)
                needs_student = any(phase in ("teacher", "student") for _, _, _, phase in all_pending)
                needs_judge = True

                # Probe whichever servers are online so single-GPU phased execution works automatically.
                if needs_teacher:
                    teacher, t_err = _try_connect_service(lambda: Teacher(config, directory))
                if needs_student:
                    student, s_err = _try_connect_service(lambda: Student(config, directory))
                if needs_judge:
                    judge, j_err = _try_connect_service(lambda: Judge(config))

                if teacher is not None:
                    if run["teacher_server"] is not None and run["teacher_server"] != teacher.identity:
                        raise ValueError("Teacher server identity changed")
                    run["teacher_server"] = teacher.identity
                if student is not None:
                    if run["student_server"] is not None and run["student_server"] != student.server:
                        raise ValueError("Student server identity changed")
                    run["student_server"] = student.server
                if judge is not None:
                    if run["judge_server"] is not None and run["judge_server"] != judge.identity:
                        raise ValueError("Judge server identity changed")
                    run["judge_server"] = judge.identity

                # Filter jobs that can make progress with the currently online server(s).
                Runnable = []
                for failed_row, steer_retry, existing_rec, phase in all_pending:
                    if phase == "teacher" and teacher is not None:
                        Runnable.append((failed_row, steer_retry, existing_rec))
                    elif phase == "student" and student is not None:
                        Runnable.append((failed_row, steer_retry, existing_rec))
                    elif phase == "judge" and judge is not None:
                        Runnable.append((failed_row, steer_retry, existing_rec))

                if not Runnable:
                    needed_phases = sorted({phase for _, _, _, phase in all_pending})
                    raise ValueError(
                        f"Required vLLM server(s) for pending phase(s) {needed_phases} are not reachable. "
                        f"Start `serve-teacher` (for teacher/judge phases) or `serve` (for student continuation phase)."
                    )

                run["status"] = "running"
                save_json(directory / "run.json", run)

                web = WebTools(config["tools"], directory / "tool_cache")
                pool = ThreadPoolExecutor(max_workers=config["steering"]["workers"])
                futures = []
                try:
                    futures = [
                        pool.submit(
                            steer_single_episode,
                            config,
                            grades_dir,
                            failed_row,
                            steer_retry,
                            directory,
                            student,
                            teacher,
                            judge,
                            web,
                            stop,
                            existing_rec,
                        )
                        for failed_row, steer_retry, existing_rec in Runnable
                    ]
                    for future in as_completed(futures):
                        rec = future.result()
                        sel = rec.get("selection") or {}
                        val = rec.get("validation") or {}
                        print(
                            f"{rec['question_id']} attempt {rec['attempt']}: {rec['status']} "
                            f"(turn={sel.get('selected_turn_1based')}, rescue_rate={val.get('rescue_rate')}, "
                            f"accepted={val.get('accepted')})",
                            flush=True,
                        )
                finally:
                    stop.set()
                    pool.shutdown(wait=True, cancel_futures=True)
            run["status"] = "finished"
        except BaseException:
            run["status"] = "interrupted_or_error"
            raise
        finally:
            if web is not None:
                web.close()
            if judge is not None:
                judge.close()
            if teacher is not None:
                teacher.close()
            if student is not None:
                student.close()
            summary = _steering_summary(directory)
            if run["status"] == "finished" and not summary["steering_complete"]:
                run["status"] = "needs_resume"
            run["updated_at_utc"] = utc_now()
            save_json(directory / "run.json", run)
        return summary
