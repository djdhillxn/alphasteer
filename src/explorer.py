"""Read-only local explorer for baseline, grading, and teacher-steering artifacts.

This module deliberately imports no model or API clients. The browser sees saved
measurements, never a fresh rollout or a recomputed steering decision. Run links
come from run.json, so several steering experiments can share the same baseline.

The optional browser calculator labels hypothetical decisions separately from
recorded artifacts and never assigns them unobserved continuation outcomes.
"""

import argparse
import ast
import hashlib
import io
import json
import math
import re
import zipfile
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from data import file_sha256, json_sha256, load_json, read_jsonl, reasoning_info


ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent


def selection_projection(selection):
    """Send scalar turn measurements without copying large causal contexts.

    The browser's what-if calculator consumes this projection. Recorded selection
    and validation stay authoritative; hypothetical choices never acquire the
    rescue outcome observed at a different intervention boundary.
    """
    return {key: value for key, value in selection.items() if key not in {
        "turn_token_divergences", "teacher_turn_logprobs", "scoring_requests",
        "replaced_student_turn", "prompt_token_ids", "steering_messages", "prompt_text",
    }}


def contained(root, path):
    """Confine both artifact references and symlinks to the chosen runs folder."""
    root = Path(root).resolve()
    path = Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Artifact reference leaves the runs directory")
    return path


def task_category_info(task):
    """Extract a dataset-agnostic category label (hop depth, GAIA level, or reasoning type)."""
    task = task or {}
    if task.get("depth") is not None:
        depth = int(task["depth"])
        return {
            "depth": depth,
            "level": task.get("level"),
            "reasoning_types": task.get("reasoning_types"),
            "category": f"{depth}-hop",
            "category_order": depth,
            "category_dimension": "Hop depth",
        }
    if task.get("level") is not None:
        level = str(task["level"])
        order = int(level) if level.isdigit() else level
        return {
            "depth": None,
            "level": level,
            "reasoning_types": task.get("reasoning_types"),
            "category": f"Level {level}",
            "category_order": order,
            "category_dimension": "Difficulty level",
        }
    if task.get("reasoning_types"):
        rtype = str(task["reasoning_types"])
        return {
            "depth": None,
            "level": None,
            "reasoning_types": rtype,
            "category": rtype,
            "category_order": rtype,
            "category_dimension": "Reasoning type",
        }
    return {
        "depth": None,
        "level": None,
        "reasoning_types": None,
        "category": "All questions",
        "category_order": 0,
        "category_dimension": "Overall",
    }


def trusted_kl_summary(selection):
    """Summarize trajectory-wide Prefix-Trusted Reverse-KL from saved turn token divergences."""
    scores = (selection or {}).get("turn_token_divergences") or []
    weights = (selection or {}).get("w") or []
    selected_turn = (selection or {}).get("selected_turn")
    if not scores or not weights or len(scores) != len(weights):
        return None
    total_tokens = 0
    effective_tokens = 0.0
    unweighted_sum = 0.0
    trusted_sum = 0.0
    pre_unweighted_sum = 0.0
    post_unweighted_sum = 0.0
    post_trusted_sum = 0.0
    for idx, (div, w_s) in enumerate(zip(scores, weights)):
        if not div or not isinstance(w_s, (int, float)) or not math.isfinite(w_s):
            return None
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in div):
            return None
        count = len(div)
        mass = sum(div)
        total_tokens += count
        effective_tokens += w_s * count
        unweighted_sum += mass
        trusted_sum += w_s * mass
        if selected_turn is not None and idx < selected_turn:
            pre_unweighted_sum += mass
        elif selected_turn is not None:
            post_unweighted_sum += mass
            post_trusted_sum += w_s * mass
    if total_tokens == 0:
        return None
    return {
        "total_tokens": total_tokens,
        "effective_trusted_tokens": effective_tokens,
        "effective_trust_ratio": effective_tokens / total_tokens,
        "unweighted_kl_sum": unweighted_sum,
        "trusted_kl_sum": trusted_sum,
        "unweighted_kl_mean": unweighted_sum / total_tokens,
        "trusted_kl_mean": trusted_sum / total_tokens,
        "self_normalized_trusted_kl_mean": trusted_sum / effective_tokens if effective_tokens > 0 else 0.0,
        "pre_selected_kl_sum": pre_unweighted_sum,
        "post_selected_kl_sum": post_unweighted_sum,
        "post_selected_trusted_kl_sum": post_trusted_sum,
        "post_selected_attenuation": (1.0 - post_trusted_sum / post_unweighted_sum) if post_unweighted_sum > 0 else 0.0,
    }


def optional_json(path):
    return load_json(path) if path.is_file() else {}


def rows(path):
    return read_jsonl(path) if path.is_file() else []


def attempt_key(question_id, attempt):
    # Match the collector's filename contract without importing its API clients.
    readable = re.sub(r"[^A-Za-z0-9_-]", "_", question_id)
    return f"{readable}-{hashlib.sha256(question_id.encode()).hexdigest()[:8]}-a{attempt}"


def record_paths(root, directory, folder, key, marker):
    paths = [contained(root, p) for p in (directory / folder).glob(f"{key}-{marker}*.json.gz")]
    return sorted(paths, key=lambda p: int(p.name.rsplit(f"-{marker}", 1)[1].split(".")[0]))


def run_chain(root, name):
    """Follow explicit relative provenance, preserving distinct steering variants."""
    root = Path(root).resolve()
    directory = contained(root, root / name)
    run = load_json(directory / "run.json")
    chain = {"baseline": None, "grading": None, "steering": None}
    stage = run.get("stage")
    if stage == "steering":
        chain[stage] = directory
        directory = contained(root, directory / run["grades_directory"])
        run = load_json(directory / "run.json")
        stage = run.get("stage")
    if stage == "grading":
        chain[stage] = directory
        directory = contained(root, directory / run["source_run"])
        run = load_json(directory / "run.json")
        stage = run.get("stage")
    if stage != "baseline":
        raise ValueError("Expected a baseline, grading, or steering run.json")
    chain[stage] = directory
    return chain


def catalog(root):
    """List terminal experiment stages; parent runs appear through their child."""
    root = Path(root).resolve()
    experiments, warnings, parents = [], [], set()
    for path in sorted(root.glob("*/run.json")):
        try:
            if load_json(path).get("stage") not in ("baseline", "grading", "steering"):
                continue
            chain = run_chain(root, path.parent.name)
            config = optional_json(chain["baseline"] / "config.json")
            run = load_json(path)
            experiments.append({
                "id": path.parent.name,
                "stage": run["stage"],
                "dataset": config.get("data", {}).get("name", "unknown"),
                "student": config.get("models", {}).get("student", "unknown"),
                "created_at": run.get("created_at_utc", ""),
            })
            parents.update(p.name for p in chain.values() if p and p != path.parent)
        except (OSError, ValueError, KeyError, TypeError) as error:
            warnings.append(f"{path.parent.name}: {error}")
    experiments = [e for e in experiments if e["id"] not in parents]
    experiments.sort(key=lambda e: (e["created_at"], e["id"]), reverse=True)
    return {"runs": experiments, "warnings": warnings}


def experiment_metadata(root, chain):
    """Describe saved collection behavior, including legacy unknowns and code state.

    Missing ablation choices in old configs are inferred only from their archived
    implementation/measurements, never from the currently edited source tree.
    Actual nonempty reasoning is audited separately from enable_thinking.
    """
    stages = {}
    for stage, directory in chain.items():
        if not directory:
            continue
        run, config = load_json(directory / "run.json"), optional_json(directory / "config.json")
        environment = optional_json(directory / "environment.json")
        stages[stage] = {"experiment": config.get("experiment"), "git": environment.get("git") or run.get("git"),
                         "source_sha256": run.get("source_sha256", {}), "code_hash": json_sha256(run.get("source_sha256", {})),
                         "has_full_code_archive": (directory / "provenance.json").is_file()}
    directory = chain["steering"]
    if directory is None:
        return {"stages": stages, "methodology": None, "teacher_audit": [], "teacher_counts": {}}
    run, config = load_json(directory / "run.json"), load_json(directory / "config.json")
    settings = config.get("steering", {})
    method = run.get("methodology") or {k: settings.get(k) for k in
        ("selection_method", "estimator", "turn_aggregation", "think_weight", "use_candidate_baseline_floor", "prefix_trust")}
    inferred = []
    source = directory / "source/steering.py"
    defaults = {}
    if source.is_file():
        tree = ast.parse(source.read_text())
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                for argument, default in zip(node.args.args[-len(node.args.defaults):], node.args.defaults):
                    try:
                        defaults[(node.name, argument.arg)] = ast.literal_eval(default)
                    except ValueError:
                        pass
    audit, selection_records = [], []
    baseline_tasks = {row["id"]: row for row in rows(chain["baseline"] / "inputs.jsonl")} if chain.get("baseline") else {}
    candidate_rows = rows(directory / "candidates.jsonl")
    for row in candidate_rows:
        if not row.get("candidate_file"):
            continue
        record = load_json(contained(root, directory / row["candidate_file"]))
        if record.get("selection"):
            continuations = record.get("continuations") or []
            task_info = task_category_info(record.get("task") or baseline_tasks.get(record["question_id"]))
            selection_records.append({
                "question_id": record["question_id"], "attempt": record["attempt"],
                "status": record.get("status"), "validation": record.get("validation"),
                "selection": selection_projection(record["selection"]),
                "trusted_kl": trusted_kl_summary(record["selection"]),
                "student_resumed": any(c.get("student_continuation_turns", 0) > 0 for c in continuations),
                "has_continuations": bool(continuations),
                **task_info,
            })
        teacher = record.get("teacher_intervention")
        if not teacher or not teacher.get("response"):
            continue
        messages = (record.get("spliced_state") or {}).get("spliced_messages") or []
        index = (record.get("selection") or {}).get("message_count_before", len(messages))
        passed = messages[index] if index < len(messages) else None
        audit.append({"question_id": record["question_id"], "attempt": record["attempt"], **reasoning_info(teacher, passed)})
    legacy = {
        "turn_aggregation": "segment_balanced" if any(r.get("d_think") for r in candidate_rows) else "token_mean",
        "think_weight": defaults.get(("compute_segment_turn_divergence", "think_weight")),
        "use_candidate_baseline_floor": defaults.get(("select_steering_turn", "use_candidate_baseline_floor"), False) if source.is_file() else None,
        "prefix_trust": "excess" if ("compute_drift_onset_scores", "baseline_floor") in defaults else "raw" if source.is_file() else None,
    }
    for key, value in legacy.items():
        if method.get(key) is None:
            method[key] = value
            inferred.append(key)
    method.update({"teacher_thinking_enabled": config.get("teacher", {}).get("enable_thinking"),
                   "strip_teacher_reasoning_for_student": settings.get("strip_teacher_reasoning_for_student"),
                   "thinking_fallback": config.get("teacher", {}).get("thinking_fallback", "legacy; inspect saved source"),
                   "continuations": settings.get("continuations"), "acceptance_threshold": settings.get("acceptance_threshold"),
                   "inferred_legacy_fields": inferred})
    counts = {"interventions": len(audit), "nonempty_reasoning": sum(r["has_reasoning"] for r in audit),
              "empty_reasoning": sum(not r["has_reasoning"] for r in audit),
              "reasoning_passed_to_student": sum(r["passed_to_student"] for r in audit),
              "fallbacks": sum(r["fallback_used"] for r in audit),
              "correct_continuations": sum(r.get("successful_continuations", 0) for r in candidate_rows),
              "total_continuations": sum(r.get("total_continuations", 0) for r in candidate_rows)}
    return {"stages": stages, "methodology": method, "teacher_audit": audit, "teacher_counts": counts,
            "selection_records": selection_records}


def compare_runs(root, left, right):
    """Pair exact question/attempt snapshots, not merely equal question counts."""
    experiments = [experiment(root, name) for name in (left, right)]
    cohorts, episodes = [], []
    for name in (left, right):
        chain = run_chain(root, name)
        cohorts.append({t["id"]: json_sha256(t) for t in rows(chain["baseline"] / "inputs.jsonl")})
        source = optional_json(chain["grading"] / "run.json").get("source", {}) if chain["grading"] else {}
        episodes.append({(r["question_id"], r["attempt"]): r.get("sha256") for r in source.get("episodes", [])})
    questions = [{(q["id"], q["attempt"]): q for q in e["questions"]} for e in experiments]
    common = sorted(set(questions[0]) & set(questions[1]), key=lambda key: list(questions[0]).index(key))
    paired = [{"question_id": key[0], "attempt": key[1], "left": questions[0][key], "right": questions[1][key],
               "same_task": cohorts[0].get(key[0]) == cohorts[1].get(key[0]),
               "same_baseline_episode": bool(episodes[0].get(key)) and episodes[0].get(key) == episodes[1].get(key)} for key in common]
    same_cohort = cohorts[0] == cohorts[1] and set(questions[0]) == set(questions[1])
    same_baseline = same_cohort and all(p["same_baseline_episode"] for p in paired) and bool(paired)
    warnings = []
    for item in experiments:
        if item["summaries"].get("steering") and not item["summaries"]["steering"].get("steering_complete"):
            warnings.append(f"{item['id']}: steering is incomplete; its outcome counts are partial.")
    if not same_cohort:
        warnings.append("Question cohorts differ. Aggregate rates have different denominators; only shared matching tasks can be paired.")
    if not same_baseline:
        warnings.append("The saved original trajectory snapshots differ or cannot be verified. This is not a controlled steering-only comparison.")
    if experiments[0]["configs"].get("grading") != experiments[1]["configs"].get("grading"):
        warnings.append("Baseline grading configurations differ; check the judge settings before interpreting outcome changes.")
    for key in ("grading", "judge"):
        if (experiments[0]["configs"].get("steering") or {}).get(key) != (experiments[1]["configs"].get("steering") or {}).get(key):
            warnings.append("Steering judge/rubric settings differ. Rescue outcomes use different evaluation configurations.")
            break
    def flatten(value, prefix=""):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                result.update(flatten(item, f"{prefix}.{key}" if prefix else key))
            return result
        return {prefix: value}
    configurations = [flatten(e["configs"].get("steering") or e["configs"]["baseline"]) for e in experiments]
    differences = [{"setting": key, "left": configurations[0].get(key), "right": configurations[1].get(key)}
                   for key in sorted(set(configurations[0]) | set(configurations[1])) if configurations[0].get(key) != configurations[1].get(key)]
    return {"left": experiments[0], "right": experiments[1], "same_cohort": same_cohort,
            "same_baseline": same_baseline, "paired": paired, "warnings": warnings, "differences": differences}


def code_archive(root, name, stage):
    """Download the archived implementation with its config and code identity."""
    directory = run_chain(root, name).get(stage)
    if directory is None:
        raise ValueError("That experiment stage is not available")
    provenance = optional_json(directory / "provenance.json")
    run = load_json(directory / "run.json")
    sources = provenance.get("files") or {"source/" + k: v for k, v in run.get("source_sha256", {}).items()}
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, expected in sources.items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise ValueError("Unsafe path in saved source manifest")
            path = contained(root, directory / ("code" if provenance else "") / name)
            if file_sha256(path) != expected:
                raise ValueError(f"Source checksum mismatch: {name}")
            archive.writestr(name, path.read_bytes())
        for name in ("config.json", "environment.json", "run.json", "provenance.json"):
            if (directory / name).is_file():
                archive.writestr(name, (directory / name).read_bytes())
    return payload.getvalue()


def experiment(root, name):
    root = Path(root).resolve()
    chain = run_chain(root, name)
    baseline = chain["baseline"]
    run = load_json(baseline / "run.json")
    tasks = {row["id"]: row for row in rows(baseline / "inputs.jsonl")}
    grades = {(r["question_id"], r["attempt"]): r for r in rows(chain["grading"] / "index.jsonl")} if chain["grading"] else {}
    candidates = {(r["question_id"], r["attempt"]): r for r in rows(chain["steering"] / "candidates.jsonl")} if chain["steering"] else {}
    questions = []
    for question_id in run.get("question_ids", tasks):
        for attempt in range(run.get("attempts", 1)):
            key = (question_id, attempt)
            grade, candidate = grades.get(key, {}), candidates.get(key, {})
            correct, accepted = grade.get("correct"), candidate.get("accepted")
            if correct is True:
                outcome = "baseline_pass"
            elif accepted is True:
                outcome = "accepted"
            elif candidate.get("status") == "completed" and accepted is False:
                outcome = "rejected"
            elif candidate:
                outcome = "pending"
            elif correct is False:
                outcome = "baseline_fail"
            else:
                outcome = "ungraded"
            task_row = tasks.get(question_id, {})
            cat_info = task_category_info(task_row)
            questions.append({
                "id": question_id, "attempt": attempt,
                "question": task_row.get("question", question_id),
                "outcome": outcome, "correct": correct,
                "selected_turn": candidate.get("selected_turn_1based"),
                "futurebridge_turn": candidate.get("futurebridge_turn_1based"),
                "selected_d": candidate.get("selected_d"),
                "selected_delta": candidate.get("selected_delta"),
                "selected_w": candidate.get("selected_w"),
                "selected_sigma": candidate.get("selected_sigma"),
                "rescue_rate": candidate.get("rescue_rate"),
                "successful_continuations": candidate.get("successful_continuations"),
                "total_continuations": candidate.get("total_continuations"),
                "differs_from_futurebridge": candidate.get("differs_from_futurebridge", False),
                "status": candidate.get("status", grade.get("status", "ungraded")),
                **cat_info,
            })
    return {
        "id": name, "questions": questions,
        "counts": dict(Counter(q["outcome"] for q in questions)),
        "paths": {stage: p.relative_to(root).as_posix() if p else None for stage, p in chain.items()},
        "summaries": {stage: optional_json(p / "summary.json") for stage, p in chain.items() if p},
        "configs": {stage: optional_json(p / "config.json") for stage, p in chain.items() if p},
        "metadata": experiment_metadata(root, chain),
    }


def artifacts(root, name, question_id, attempt, retry=None):
    """Load the exact baseline referenced by a candidate or grading snapshot.

    A newer baseline retry must not silently replace the trajectory that was
    actually scored. Candidate retries remain selectable rather than overwritten.
    """
    root = Path(root).resolve()
    chain = run_chain(root, name)
    baseline, grading, steering = (chain[k] for k in ("baseline", "grading", "steering"))
    run = load_json(baseline / "run.json")
    if question_id not in run.get("question_ids", []) or attempt not in range(run.get("attempts", 1)):
        raise ValueError("Question or attempt is not part of this experiment")
    key = attempt_key(question_id, attempt)
    candidate_paths = record_paths(root, steering, "candidates", key, "s") if steering else []
    candidate_path = None
    if candidate_paths:
        candidate_path = candidate_paths[-1]
        if retry is not None:
            candidate_path = next((p for p in candidate_paths if p.name.endswith(f"-s{retry}.json.gz")), None)
            if candidate_path is None:
                raise ValueError("Steering retry does not exist")
    candidate = load_json(candidate_path) if candidate_path else None
    grade_row = next((r for r in rows(grading / "index.jsonl") if r["question_id"] == question_id and r["attempt"] == attempt), {}) if grading else {}
    source = (candidate or {}).get("source_episode") or grade_row
    episode_path, grade_path = None, None
    if grading and source.get("episode_file"):
        episode_path = contained(root, grading / source["episode_file"])
    else:
        paths = record_paths(root, baseline, "episodes", key, "r")
        if paths:
            episode_path = paths[-1]
    if grading and source.get("grade_file"):
        grade_path = contained(root, grading / source["grade_file"])
    episode = load_json(episode_path) if episode_path else None
    grade = load_json(grade_path) if grade_path else None
    warnings = []
    for path, expected in [(episode_path, source.get("episode_sha256")), (grade_path, source.get("grade_sha256"))]:
        if path and expected and hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            warnings.append(f"Checksum mismatch: {path.relative_to(root)}")
    if candidate_path and steering:
        row = next((r for r in rows(steering / "candidates.jsonl") if r.get("candidate_file") == candidate_path.relative_to(steering).as_posix()), {})
        if row.get("candidate_sha256") and file_sha256(candidate_path) != row["candidate_sha256"]:
            warnings.append(f"Checksum mismatch: {candidate_path.relative_to(root)}")
    return {
        "chain": chain, "episode": episode, "grade": grade, "candidate": candidate,
        "files": {"baseline": episode_path, "grade": grade_path, "candidate": candidate_path},
        "retries": [int(p.name.rsplit("-s", 1)[1].split(".")[0]) for p in candidate_paths],
        "warnings": warnings,
    }


def choice(turn):
    return ((turn.get("response") or {}).get("choices") or [{}])[0]


def display_turn(turn):
    """Keep readable text and observations; large token arrays load on demand."""
    selected = choice(turn)
    message = turn.get("assistant_message") or selected.get("message") or {}
    prompt = (turn.get("response") or {}).get("prompt_text") or ""
    header = "<|im_start|>assistant\n"
    header_index = prompt.rfind(header)
    return {
        "turn": turn.get("turn", 0), "actor": turn.get("actor", "student"),
        "content": message.get("content") or "",
        "reasoning": message.get("reasoning") or message.get("reasoning_content") or turn.get("fallback_reasoning") or "",
        "tool_calls": message.get("tool_calls") or [], "tool_results": turn.get("tool_results") or [],
        "raw_text": turn.get("raw_assistant_text") or "",
        "generation_prefix": prompt[header_index:] if header_index >= 0 else "",
        "finish_reason": selected.get("finish_reason"), "seconds": turn.get("seconds"),
        "model": (turn.get("response") or {}).get("model"),
        "tokens": len(selected.get("token_ids") or []),
        "thinking_fallback_used": turn.get("thinking_fallback_used", False),
    }


def transcript_turns(turns, messages):
    """Interleave exact assistant generations with the observations they received.

    A raw assistant generation ends at its message boundary, before any tool
    executes. Tool replies live in messages, and their actual ChatML serialization
    is saved in the following request's prompt_text. Use that exact substring
    when it exists, rather than pretending tool output was model-generated.
    If a run stopped before the next request, retain the saved message content
    and explicitly label that it has no recorded ChatML wrapper.
    """
    displayed = []
    for index, turn in enumerate(turns):
        item = display_turn(turn)
        following = []
        next_turn = turns[index + 1] if index + 1 < len(turns) else None
        next_prompt = ((next_turn or {}).get("response") or {}).get("prompt_text") or ""
        start = turn.get("message_count_before", len(messages)) + 1
        end = next_turn.get("message_count_before", len(messages)) if next_turn else len(messages)
        pending = messages[start:end]
        tool_names = {call.get("id"): call.get("function", {}).get("name", "tool") for call in item["tool_calls"]}
        while pending:
            first, *rest = pending
            group = [first]
            role = first.get("role", "unknown")
            if role == "tool":
                while rest and rest[0].get("role") == "tool":
                    group.append(rest.pop(0))
                expected = "<|im_start|>user" + "".join(
                    "\n<tool_response>\n" + m.get("content", "") + "\n</tool_response>" for m in group
                ) + "<|im_end|>\n"
            else:
                expected = "<|im_start|>" + role + "\n" + first.get("content", "") + "<|im_end|>\n"
            offset = next_prompt.find(expected)
            if offset >= 0:
                following.append({
                    "role": role, "raw_text": next_prompt[offset:offset + len(expected)],
                    "source": "saved_prompt", "message_count": len(group),
                    "names": [tool_names.get(m.get("tool_call_id"), "tool") for m in group] if role == "tool" else [],
                })
            else:
                for message in group:
                    following.append({
                        "role": role, "raw_text": message.get("content", ""),
                        "source": "saved_message", "message_count": 1,
                        "names": [tool_names.get(message.get("tool_call_id"), "tool")] if role == "tool" else [],
                    })
            pending = rest
        item["following_messages"] = following
        displayed.append(item)
    return displayed


def trajectory(root, name, question_id, attempt, retry=None):
    root = Path(root).resolve()
    loaded = artifacts(root, name, question_id, attempt, retry)
    episode, candidate = loaded["episode"], loaded["candidate"]
    candidate = candidate or {}
    selection = candidate.get("selection") or {}
    # Never send scoring requests, repeated prefixes, or token arrays with every
    # page load. Downloads retain the complete original JSON without projection.
    selection = selection_projection(selection)
    spliced = candidate.get("spliced_state") or {}
    message_index = selection.get("message_count_before", 0)
    spliced_messages = spliced.get("spliced_messages") or []
    passed_teacher = spliced_messages[message_index] if message_index < len(spliced_messages) else None
    # The teacher's tool observations are serialized in each continuation's
    # first student request. Attach them to the replacement, not the original
    # student action that was discarded at the intervention boundary.
    teacher_display = None
    if candidate.get("teacher_intervention"):
        teacher_display = transcript_turns([candidate["teacher_intervention"]], spliced_messages)[0]
    continuations = []
    for c in candidate.get("continuations") or []:
        # Saved continuations include the entire shared prefix and teacher turn.
        # Display only newly generated student turns after that exact boundary.
        boundary = len(spliced.get("spliced_turns") or [])
        if not boundary and selection:
            boundary = selection["selected_turn"] + 1
        displayed = transcript_turns(c.get("turns") or [], c.get("messages") or [])
        if teacher_display and boundary and len(displayed) >= boundary:
            teacher_display = displayed[boundary - 1]
        continuations.append({
            "index": c.get("continuation", len(continuations)), "status": c.get("status"),
            "final_answer": c.get("final_answer"), "grade": c.get("grade"),
            "student_turns": c.get("student_continuation_turns"),
            "student_tokens": c.get("student_continuation_tokens"),
            "turns": displayed[boundary:],
        })
    if teacher_display:
        teacher_display["reasoning_info"] = reasoning_info(candidate["teacher_intervention"], passed_teacher)
        teacher_display["generation_history"] = [display_turn(step) for step in candidate["teacher_intervention"].get("generation_history", [])]
    return {
        "question_id": question_id, "attempt": attempt,
        "task": (episode or {}).get("task") or candidate.get("task"),
        "baseline": {k: episode.get(k) for k in ["status", "retry", "final_answer", "generated_tokens", "tool_calls", "seconds"]} if episode else None,
        "original_turns": transcript_turns((episode or {}).get("turns", []), (episode or {}).get("messages", [])),
        "initial_messages": [m for m in (episode or {}).get("messages", []) if m.get("role") in ("system", "user")],
        "initial_prompt": ((episode or {}).get("turns") or [{}])[0].get("response", {}).get("prompt_text"),
        "grade": loaded["grade"], "selection": selection or None,
        "divergence_diagnostics": divergence_diagnostics(loaded),
        "teacher": teacher_display,
        "passed_teacher_message": passed_teacher,
        "teacher_prompt": (candidate.get("teacher_intervention") or {}).get("response", {}).get("prompt_text"),
        "continuations": continuations, "validation": candidate.get("validation"),
        "candidate_status": candidate.get("status"), "steer_retry": candidate.get("steer_retry"),
        "infrastructure_errors": [
            {"continuation": c.get("continuation"), "service": c["error"].get("service"),
             "message": c["error"].get("message")}
            for c in candidate.get("continuations") or []
            if isinstance(c.get("error"), dict)
        ],
        "retries": loaded["retries"], "warnings": loaded["warnings"],
        "files": {kind: p.relative_to(root).as_posix() if p else None for kind, p in loaded["files"].items()},
    }


def divergence_diagnostics(loaded):
    """Summarize only aligned saved tokens; never infer full-vocabulary KL.

    A sum of turn means measures a different quantity from a sum over generated
    tokens. Return both, with strict-before and through-current prefixes, so the
    explorer can demonstrate the distinction without treating tool observations
    as generated tokens. The signed log-ratio is k1; saved nonnegative scores may
    be k3 or absolute gaps depending on the original collection configuration.
    """
    selection = (loaded["candidate"] or {}).get("selection") or {}
    scores = selection.get("turn_token_divergences") or []
    teacher = selection.get("teacher_turn_logprobs") or []
    weights = selection.get("w") or []
    turns = (loaded["episode"] or {}).get("turns") or []
    result, cumulative_score, cumulative_gap, cumulative_tokens, cumulative_turn_d = [], 0.0, 0.0, 0, 0.0
    cumulative_trusted_score, cumulative_trusted_pg_sum, cumulative_effective_tokens = 0.0, 0.0, 0.0
    for index, turn in enumerate(turns):
        student = [p.get("logprob") for p in (choice(turn).get("logprobs") or {}).get("content") or []]
        div = scores[index] if index < len(scores) else []
        teacher_lp = teacher[index] if index < len(teacher) else []
        w_s = float(weights[index]) if index < len(weights) and isinstance(weights[index], (int, float)) else 1.0
        if not div or len(div) != len(student) or len(div) != len(teacher_lp):
            result.append({"turn": index, "available": False})
            # Once a turn is unmeasured, no later prefix may silently omit it.
            cumulative_score = cumulative_gap = cumulative_tokens = cumulative_turn_d = None
            cumulative_trusted_score = cumulative_trusted_pg_sum = cumulative_effective_tokens = None
            continue
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in div + student + teacher_lp):
            result.append({"turn": index, "available": False})
            cumulative_score = cumulative_gap = cumulative_tokens = cumulative_turn_d = None
            cumulative_trusted_score = cumulative_trusted_pg_sum = cumulative_effective_tokens = None
            continue
        gaps = [s - t for s, t in zip(student, teacher_lp)]
        mass, gap, count = sum(div), sum(gaps), len(div)
        token_score_mean = mass / count
        trusted_score_sum = w_s * mass
        trusted_score_mean = w_s * token_score_mean
        pg_advantage_sum = -gap
        pg_advantage_mean = -gap / count
        trusted_pg_advantage_sum = w_s * pg_advantage_sum
        trusted_pg_advantage_mean = w_s * pg_advantage_mean
        item = {
            "turn": index, "available": True, "tokens": count, "w_s": w_s,
            "token_score_sum": mass, "token_score_mean": token_score_mean,
            "trusted_token_score_sum": trusted_score_sum, "trusted_token_score_mean": trusted_score_mean,
            "signed_gap_sum": gap, "signed_gap_mean": gap / count,
            "pg_advantage_sum": pg_advantage_sum, "pg_advantage_mean": pg_advantage_mean,
            "trusted_pg_advantage_sum": trusted_pg_advantage_sum, "trusted_pg_advantage_mean": trusted_pg_advantage_mean,
            "max_token_score": max(div), "top_token_share": max(div) / mass if mass else 0.0,
            "exp_cap_tokens": sum(t - s > 20 for s, t in zip(student, teacher_lp)),
            "prior_token_score_sum": cumulative_score, "prior_signed_gap_sum": cumulative_gap,
            "prior_tokens": cumulative_tokens, "prior_turn_d_sum": cumulative_turn_d,
            "prior_trusted_token_score_sum": cumulative_trusted_score,
            "prior_effective_tokens": cumulative_effective_tokens,
        }
        if cumulative_tokens is not None:
            cumulative_score += mass
            cumulative_gap += gap
            cumulative_tokens += count
            cumulative_trusted_score += trusted_score_sum
            cumulative_trusted_pg_sum += trusted_pg_advantage_sum
            cumulative_effective_tokens += w_s * count
            saved_d = selection.get("d") or []
            cumulative_turn_d = (cumulative_turn_d + saved_d[index]
                                 if cumulative_turn_d is not None and index < len(saved_d) else None)
        item.update({"through_token_score_sum": cumulative_score, "through_signed_gap_sum": cumulative_gap,
                     "through_tokens": cumulative_tokens, "through_turn_d_sum": cumulative_turn_d,
                     "through_token_score_mean": cumulative_score / cumulative_tokens if cumulative_tokens else None,
                     "through_signed_gap_mean": cumulative_gap / cumulative_tokens if cumulative_tokens else None,
                     "through_trusted_token_score_sum": cumulative_trusted_score,
                     "through_trusted_token_score_mean": cumulative_trusted_score / cumulative_tokens if cumulative_tokens else None,
                     "through_self_norm_trusted_token_score_mean": cumulative_trusted_score / cumulative_effective_tokens if cumulative_effective_tokens else None,
                     "through_trusted_pg_advantage_mean": cumulative_trusted_pg_sum / cumulative_tokens if cumulative_tokens else None,
                     "through_effective_tokens": cumulative_effective_tokens,
                     "through_effective_trust_ratio": cumulative_effective_tokens / cumulative_tokens if cumulative_tokens else None})
        result.append(item)
    return result


def token_data(loaded, turn_index):
    episode, candidate = loaded["episode"] or {}, loaded["candidate"] or {}
    turns = episode.get("turns") or []
    if turn_index not in range(len(turns)):
        raise ValueError("Turn does not exist")
    selected = choice(turns[turn_index])
    logprobs = (selected.get("logprobs") or {}).get("content") or []
    selection = candidate.get("selection") or {}
    divergences = selection.get("turn_token_divergences") or []
    teacher = selection.get("teacher_turn_logprobs") or []
    weights = selection.get("w") or []
    w_s = float(weights[turn_index]) if turn_index < len(weights) and isinstance(weights[turn_index], (int, float)) else 1.0
    div = divergences[turn_index] if turn_index < len(divergences) else []
    teacher_lp = teacher[turn_index] if turn_index < len(teacher) else []
    ids = selected.get("token_ids") or []
    if div and len(logprobs) != len(div):
        raise ValueError("Saved token text and divergence arrays are not aligned")
    return {"turn": turn_index, "w_s": w_s, "tokens": [
        {"text": p.get("token", ""), "student_logprob": p.get("logprob"),
         "teacher_logprob": teacher_lp[i] if i < len(teacher_lp) else None,
         "divergence": div[i] if i < len(div) else None,
         "id": ids[i] if i < len(ids) else None}
        for i, p in enumerate(logprobs)
    ]}


def serve_explorer(runs_directory=None, port=8765):
    root = Path(runs_directory or ROOT / "runs").expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Runs directory does not exist: {root}")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, payload, content_type="application/json; charset=utf-8", status=200, filename=None):
            if not isinstance(payload, bytes):
                payload = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            # Only these two static assets and explicit JSON projections are
            # served. This is not a directory server for the research checkout.
            try:
                url = urlsplit(self.path)
                if url.path in ("/", "/explorer.js"):
                    filename = "explorer.html" if url.path == "/" else "explorer.js"
                    mime = "text/html" if filename.endswith("html") else "text/javascript"
                    self.reply((ASSETS / filename).read_bytes(), mime + "; charset=utf-8")
                    return
                if url.path == "/api/runs":
                    self.reply(catalog(root))
                    return
                if url.path not in ("/api/experiment", "/api/trajectory", "/api/tokens", "/api/artifact", "/api/compare", "/api/code"):
                    self.reply({"error": "Not found"}, status=404)
                    return
                params = {k: v[0] for k, v in parse_qs(url.query).items()}
                if url.path == "/api/compare":
                    self.reply(compare_runs(root, params["left"], params["right"]))
                    return
                name = params["run"]
                if url.path == "/api/code":
                    stage = params["stage"]
                    if stage not in ("baseline", "grading", "steering"):
                        raise ValueError("Unknown experiment stage")
                    self.reply(code_archive(root, name, stage), "application/zip", filename=f"{stage}-code.zip")
                    return
                if url.path == "/api/experiment":
                    self.reply(experiment(root, name))
                    return
                qid, attempt = params["question"], int(params.get("attempt", 0))
                retry = int(params["retry"]) if "retry" in params else None
                if url.path == "/api/trajectory":
                    self.reply(trajectory(root, name, qid, attempt, retry))
                    return
                loaded = artifacts(root, name, qid, attempt, retry)
                if url.path == "/api/tokens":
                    self.reply(token_data(loaded, int(params["turn"])))
                else:
                    kind = params["kind"]
                    if kind not in ("baseline", "grade", "candidate") or loaded[kind if kind != "baseline" else "episode"] is None:
                        raise ValueError("Artifact is not available")
                    record = loaded["episode" if kind == "baseline" else kind]
                    self.reply(record, filename=f"{attempt_key(qid, attempt)}-{kind}.json")
            except (BrokenPipeError, ConnectionResetError):
                pass
            except FileNotFoundError as error:
                self.reply({"error": f"Missing artifact: {error.filename}. Copy the linked baseline, grading, and steering folders together."}, status=404)
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.reply({"error": str(error)}, status=400)

        def log_message(self, format, *args):
            # The explorer can make many requests while switching trajectories.
            # Keep ordinary use quiet; errors remain visible in the browser.
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Trajectory explorer: http://127.0.0.1:{server.server_port}", flush=True)
    print(f"Reading {root}\nPress Ctrl+C to stop. No model servers or API keys needed.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    serve_explorer(args.runs_dir, args.port)
