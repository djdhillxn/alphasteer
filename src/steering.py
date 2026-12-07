"""Teacher steering: pick a turn of a failed trajectory, let the teacher write it, let the student finish.

Every failed baseline trajectory becomes one candidate file that moves through four phases:
  score    the teacher scores every eligible turn on the student's top-20 support, which the
           baseline saved with each token; the selection rule ranks the turns, s* first
  teacher  the teacher writes s* (a turn that calls the tools validly; resampled once, and tried at
           the next-ranked turn if s* is still rejected), and its tools run
  student  the student continues from the spliced state h⁺ = (h_{s*}, ã, õ): `continuations`
           rollouts
  judge    grade the continuations; the teacher turn is accepted when one of them rescues the
           candidate: correct, from a prompt that kept the teacher's calls and observations
A `steer` command advances every candidate through the phases whose servers are online and stops
each at the first phase whose server is not. On one GPU the student and the teacher take turns
(`collect` in pipeline.py): score, teacher and judge run while the teacher is up, student while
the student is up.

Steering takes the failed trajectories its grading run has graded so far (rerunning `steer` picks up
any graded later), and uses their baseline's tokenizer and tool cache: a query the original
trajectory issued gets the same results again, so the continuation sees the same snapshot of the web.
"""

import copy
import json
import os
import re
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import (UNFINISHED, Student, assistant_message, attempt_key, connect, episode_seed, load_tokenizer, rollout,
                   run_tools, utc_now, validate_config)
from data import load_json, read_jsonl, write_jsonl, save_json, save_provenance, json_sha256
from grading import Judge, grade
from selection import TOP_K, eligible_turns, scored_turn, select_turn, student_support, support_args, teacher_problem
from agent import Teacher
from tools import InfrastructureError, WebTools


TEACHER_ATTEMPTS = 2  # samples of the teacher's turn at one state before it is rejected there
TEACHER_TURNS = 2     # states tried: s*, then the next-ranked eligible turn (STEERING_PLAN F1)


def failed_trajectories(grades_dir):
    return read_jsonl(Path(grades_dir) / "failed_trajectories.jsonl")


def baseline_directory(grades_dir):
    return (Path(grades_dir) / load_json(Path(grades_dir) / "run.json")["source_run"]).resolve()


def candidate_path(directory, row):
    return Path(directory) / "candidates" / f"{attempt_key(row['question_id'], row['attempt'])}.json.gz"


def prefix_state(episode, turn):
    """The clean history h_{s*} before `turn`: messages, the student's exact prompt, and budgets used."""
    step, earlier = episode["turns"][turn], episode["turns"][:turn]
    return {"messages": copy.deepcopy(episode["messages"][:step["message_count_before"]]),
            "prompt_token_ids": step["response"]["prompt_token_ids"],
            "tool_calls": sum(len(t["tool_results"]) for t in earlier),
            "search_queries": sum(r.get("search_queries", 0) for t in earlier for r in t["tool_results"]),
            "generated_tokens": sum(len(t["response"]["choices"][0]["token_ids"]) for t in earlier)}


def rejected(reason):
    return {"accepted": False, "rescue_rate": 0.0, "rescues": 0, "correct": 0, "total": 0, "reason": reason}


def rescues(candidate):
    """The continuations that rescue a candidate: judged correct, and continued from an intact h⁺.

    A continuation whose first prompt lost the teacher's tool calls or their observations
    (`splice_check`) did not continue from the teacher's turn, so its answer says nothing about
    that turn: it is counted in `correct`, never credited.
    """
    return [c for c in candidate["continuations"] if c["grade"]["verdict"]["correct"]
            and c["splice_check"].get("action_retained", False) and c["splice_check"].get("observations_retained", False)]


def score_and_select(config, episode, teacher):
    """Score and rank eligible turns on the student's exact context.

    Returns the scoring cost (teacher prefill tokens) and the selection, None when no turn is
    eligible. The student's side is the top-20 support (and log-probabilities) the baseline saved
    with every generated token; the teacher scores the same support.
    """
    steering, settings, turns = config["steering"], config["inference"], episode["turns"]
    choices = [turn["response"]["choices"][0] for turn in turns]
    before = [sum(len(earlier["tool_results"]) for earlier in turns[:index]) for index in range(len(turns))]
    candidates = eligible_turns([{"token_ids": choice["token_ids"], "tool_calls_before": count} for choice, count in zip(choices, before)],
                                settings["max_tool_calls"], settings["max_assistant_turns"])
    if not candidates:
        return {"teacher": 0}, None
    stats, scores, teacher_lps, tables = [], [], [], []
    cost = {"teacher": 0}
    for index, (turn, choice) in enumerate(zip(turns, choices)):
        if index not in candidates:
            stats.append({"scored": False, "d": 0.0, "think_tokens": 0, "think_contested": 0,
                          "action_tokens": 0, "action_contested": 0})
            scores.append([])
            teacher_lps.append([])
            tables.append(None)
            continue
        prompt, ids = turn["response"]["prompt_token_ids"], choice["token_ids"]
        own = [{**dict(entry["student_top20"]), token: entry["logprob"]}
               for entry, token in zip(choice["logprobs"]["content"], ids, strict=True)]
        support = [student_support(row) for row in own]
        other = teacher.prompt_logprobs(prompt, ids, TOP_K, support_args(support))
        features, values, lps = scored_turn(ids, own, other, support, steering["action_weight"])
        stats.append({"scored": True, **features})
        scores.append(values)
        teacher_lps.append(lps)
        tables.append({"ids": support, "student": [[row[t] for t in keys] for row, keys in zip(own, support)],
                       "teacher": [[row[t] for t in keys] for row, keys in zip(other, support)]})
        cost["teacher"] += len(prompt) + len(ids)
    selection = select_turn([turn["d"] for turn in stats], candidates)
    selection.update(
        estimator="topk", action_weight=steering["action_weight"], turns={"topk": stats}, tool_calls_before=before,
        # What the student did at each turn, to compare which kinds of turns get steered and rescued.
        kinds=["cut_off" if choice["finish_reason"] == "length" else "answer" if not choice["message"].get("tool_calls")
               else "tool_after_reasoning" if turn["think_tokens"] else "tool_without_reasoning"
               for choice, turn in zip(choices, stats)],
        token_scores={"topk": scores}, teacher_logprobs=teacher_lps, support=tables)
    return cost, selection


def teacher_attempt(config, teacher, prefix, turn, seed):
    """One sample of the teacher's turn at h_s: (its step, None), or (None, why it was rejected).

    The teacher continues the student's own conversation (same system prompt, history and budgets)
    with the room the student had at that state: the per-turn cap, the generated tokens left and the
    context left. Its rendered prompt must be the student's saved prompt at s, the context SFT trains
    the turn in. The 8B and 32B share Qwen3's chat template, so a difference means a collection bug;
    the candidate pauses so the mismatch can be repaired before resuming.
    """
    settings, started = config["inference"], time.monotonic()
    room = min(config["teacher"]["max_tokens_per_turn"], settings["max_tokens_per_turn"],
               settings["max_generated_tokens"] - prefix["generated_tokens"],
               settings.get("context_budget", settings["max_model_len"]) - len(prefix["prompt_token_ids"]))
    result = teacher.chat(prefix["messages"], seed, room) if room >= 1 else {"context_exhausted": True}
    if result.get("context_exhausted"):
        return None, {"turn": turn, "reason": "context_exhausted"}
    if result["response"]["prompt_token_ids"] != prefix["prompt_token_ids"]:
        raise InfrastructureError("teacher_prompt", "Rendered teacher prompt differs from the saved student prompt")
    choice = result["response"]["choices"][0]
    calls = [call["function"] for call in choice["message"].get("tool_calls") or []]
    problem = teacher_problem(choice["token_ids"], choice["finish_reason"], calls, prefix["tool_calls"], settings["max_tool_calls"])
    if problem:
        return None, {"turn": turn, "reason": problem, "finish_reason": choice["finish_reason"],
                      "raw_assistant_text": result["raw_assistant_text"], "usage": result["response"].get("usage")}
    return {"turn": turn, "actor": "teacher", "message_count_before": len(prefix["messages"]),
            "seconds": time.monotonic() - started, "created_at_utc": utc_now(), **result, "tool_results": []}, None


def teacher_tools(step, prefix, web, max_tool_calls, stop):
    """Run the teacher turn's tool calls and return h⁺, or None if stopped.

    h⁺ is the student's history, the teacher's turn (reasoning kept) and its tool observations. A
    resumed run starts the calls over; finished ones come back from the tool cache.
    """
    choice = step["response"]["choices"][0]
    message = assistant_message(choice["message"])
    step["tool_results"] = []
    spliced = {"messages": prefix["messages"] + [message], "tool_calls": prefix["tool_calls"],
               "search_queries": prefix["search_queries"], "generated_tokens": prefix["generated_tokens"] + len(choice["token_ids"])}
    return spliced if run_tools(spliced, step, message["tool_calls"], web, max_tool_calls, stop) else None


def branch(config, owner, state, student, web, stop, seed_key, first_turn, **ids):
    """One student rollout from the spliced state h⁺ after the teacher's turn."""
    record = {**ids, "question_id": owner["question_id"], "attempt": owner["attempt"], "task": owner["task"],
              "final_answer": None, "turns": [],
              **{key: copy.deepcopy(state[key]) for key in ("messages", "tool_calls", "search_queries", "generated_tokens")}}
    return rollout(config, record, student, web, stop, seed_key, first_turn)


def score_phase(config, candidate, row, episode, teacher):
    started = time.monotonic()
    cost, selection = score_and_select(config, episode, teacher)
    cost["seconds"] = time.monotonic() - started
    candidate.update(task=episode["task"], baseline_status=episode["status"], binding_limits=episode.get("binding_limits", []),
                     source=row, created_at_utc=utc_now(), scoring_tokens=cost,
                     continuations=[], teacher_rejected=[])
    if selection is None:
        candidate.update(phase="done", status="no_eligible_turn", validation=rejected("no_eligible_turn"))
    else:
        candidate.update(selection=selection, phase="teacher", status="awaiting_teacher")


def steer_turn(config, candidate, episode, teacher, save):
    """The first accepted teacher turn, as (prefix, step): at s*, else at the next-ranked turn (F1)."""
    rejections = candidate["teacher_rejected"]
    for turn in candidate["selection"]["ranked"][:TEACHER_TURNS]:
        prefix = prefix_state(episode, turn)
        for attempt in range(sum(r["turn"] == turn for r in rejections), TEACHER_ATTEMPTS):
            seed = episode_seed(config["seed"], f"{candidate['question_id']}:teacher{attempt}", candidate["attempt"], turn)
            step, rejection = teacher_attempt(config, teacher, prefix, turn, seed)
            if step is not None:
                return prefix, step
            rejections.append(rejection)
            save(candidate)
    return None, None


def teacher_phase(config, candidate, episode, teacher, web, stop, save):
    """The teacher writes the steered turn, then its tools run.

    Every rejected sample is kept with its reason and token usage. The accepted turn is saved before
    its tools run, so a resume after a tool failure reruns the tools only.
    """
    if "teacher_intervention" not in candidate:
        prefix, step = steer_turn(config, candidate, episode, teacher, save)
        if step is None:
            candidate.update(phase="done", status="teacher_rejected", validation=rejected("teacher_rejected"))
            return
        candidate.update(prefix=prefix, teacher_intervention=step)
        save(candidate)
    spliced = teacher_tools(candidate["teacher_intervention"], candidate["prefix"], web, config["inference"]["max_tool_calls"], stop)
    if spliced is None:
        candidate["status"] = "interrupted"
        return
    candidate.update(spliced=spliced, phase="student", status="awaiting_student")


def splice_check(record, intervention, tokenizer):
    """Inspect the teacher turn and tool observations in the first actual continuation prompt."""
    if not record["turns"]:
        return {"reasoning": "no_student_turn", "status": record["status"]}
    first = record["turns"][0]
    prompt = tokenizer.decode(first["response"]["prompt_token_ids"], skip_special_tokens=False)
    # The last assistant header is the student's generation prompt, the previous one the teacher.
    parts = prompt.rsplit("<|im_start|>assistant", 2)
    suffix = parts[1] if len(parts) == 3 else ""
    action, _, observations = suffix.partition("<|im_end|>")
    message = assistant_message(intervention["response"]["choices"][0]["message"])
    reasoning = (message.get("reasoning") or "").strip()
    calls = message["tool_calls"]
    expected = []
    for call in calls:
        fn = call["function"]
        args = fn["arguments"]
        expected.append({"name": fn["name"], "arguments": json.loads(args) if isinstance(args, str) else args})
    try:
        rendered = [json.loads(block) for block in re.findall(r"<tool_call>(.*?)</tool_call>", action, re.S)]
    except ValueError:
        rendered = []
    results = [json.dumps(r["observation"], ensure_ascii=False) for r in intervention["tool_results"]]
    seen = [block.strip() for block in re.findall(r"<tool_response>(.*?)</tool_response>", observations, re.S)]
    return {"reasoning": ("empty" if not reasoning else "retained" if reasoning in action else "omitted"),
            "forced_final": first["request_options"]["tool_choice"] == "none",
            "action_retained": rendered == expected, "observations_retained": seen == results}


def student_phase(config, candidate, student, web, stop):
    """Run the missing continuations from h⁺ concurrently; unfinished ones are retried next time."""
    intervention, total = candidate["teacher_intervention"], config["steering"]["continuations"]
    finished = {c["continuation"]: c for c in candidate["continuations"] if c["status"] not in UNFINISHED}

    def continue_from_teacher(index):
        record = branch(config, candidate, candidate["spliced"], student, web, stop, f"{candidate['question_id']}:steer:c{index}",
                      intervention["turn"] + 1, continuation=index)
        record["splice_check"] = splice_check(record, intervention, student.tokenizer)
        return record

    missing = [index for index in range(total) if index not in finished]
    if missing:
        with ThreadPoolExecutor(max_workers=len(missing)) as pool:
            for record in pool.map(continue_from_teacher, missing):
                finished[record["continuation"]] = record
    candidate["continuations"] = [finished[index] for index in sorted(finished)]
    unfinished = [c["status"] for c in candidate["continuations"] if c["status"] in UNFINISHED]
    candidate.update(phase="student" if unfinished else "judge", status=unfinished[0] if unfinished else "awaiting_judge")


def grade_all(judge, rollouts):
    """Grade the ungraded rollouts; True when every one has a verdict."""
    for record in rollouts:
        if (record.get("grade") or {}).get("status") != "graded":
            record["grade"] = grade(judge, record)
    return all(record["grade"]["status"] == "graded" for record in rollouts)


def judge_phase(candidate, judge):
    """Grade ungraded continuations; the teacher turn is accepted when one of them rescues the candidate."""
    if not grade_all(judge, candidate["continuations"]):
        candidate["status"] = "judge_error"
        return
    correct = sum(c["grade"]["verdict"]["correct"] for c in candidate["continuations"])
    total, rescued = len(candidate["continuations"]), len(rescues(candidate))
    candidate["validation"] = {"accepted": rescued > 0, "rescue_rate": rescued / total, "rescues": rescued,
                               "correct": correct, "total": total}
    candidate.update(phase="done", status="completed")


# The server each phase runs on (the teacher's server is also the judge).
PHASE_SERVER = {"score": "teacher", "teacher": "teacher", "student": "student", "judge": "judge"}


def ready(servers, phase):
    return servers.get(PHASE_SERVER[phase]) is not None


def advance(config, row, directory, grades_dir, servers, web, stop):
    """Move one candidate through every phase whose servers are online.

    A tool or server failure leaves the candidate at its phase as `infrastructure_error`; any other
    exception as `error`, with its traceback. Either is retried by the next run.
    """
    path = candidate_path(directory, row)
    save = lambda value: save_json(path, value)
    candidate = {"question_id": row["question_id"], "attempt": row["attempt"], "phase": "score"}
    episode = None
    try:
        if path.is_file():
            candidate = load_json(path)
        while candidate["phase"] != "done" and ready(servers, candidate["phase"]) and not stop.is_set():
            phase = candidate["phase"]
            if phase in ("score", "teacher") and episode is None:
                episode = load_json(Path(grades_dir) / row["episode_file"])
            if phase == "score":
                score_phase(config, candidate, row, episode, servers["teacher"])
            elif phase == "teacher":
                teacher_phase(config, candidate, episode, servers["teacher"], web, stop, save)
            elif phase == "student":
                student_phase(config, candidate, servers["student"], web, stop)
            else:
                judge_phase(candidate, servers["judge"])
            candidate.pop("error", None)
            save(candidate)
            if candidate["phase"] == phase:
                break
    except InfrastructureError as error:
        candidate.update(status="infrastructure_error", error=error.details)
        save(candidate)
    except Exception as error:
        candidate.update(status="error", error={"type": type(error).__name__, "message": str(error),
                                                "traceback": traceback.format_exc()})
        save(candidate)
    return candidate


def count_usage(usage, teacher_usages, rollouts):
    """Add the teacher's generation (every sample, rejected ones included), rollout tokens and judge tokens."""
    for item in teacher_usages:
        usage["teacher_prompt_tokens"] += (item or {}).get("prompt_tokens", 0)
        usage["teacher_completion_tokens"] += (item or {}).get("completion_tokens", 0)
    for record in rollouts:
        for turn in record["turns"]:
            for result in turn["tool_results"]:
                usage["rollout_search_queries"] += result.get("search_queries", 0)
                usage["rollout_browses"] += result["name"] == "browse"
        usage["student_rollout_tokens"] += sum(len(t["response"]["choices"][0]["token_ids"]) for t in record["turns"])
        usage["judge_tokens"] += (((record.get("grade") or {}).get("response") or {}).get("usage") or {}).get("total_tokens", 0)


def count_scoring(usage, owner):
    scoring = owner.get("scoring_tokens") or {}
    usage["teacher_scoring_tokens"] += scoring.get("teacher", 0)
    usage["candidate_scoring_seconds"] += scoring.get("seconds", 0)


def steering_summary(directory):
    """Write candidates.jsonl (one row per failed trajectory) and summary.json."""
    directory = Path(directory)
    run = load_json(directory / "run.json")
    rows, statuses, usage, reasons, completed, accepted = [], Counter(), Counter(), Counter(), 0, 0
    grades_dir = (directory / run["grades_directory"]).resolve()
    upstream = load_json(grades_dir / "summary.json")
    baseline = baseline_directory(grades_dir)
    baseline_plan = load_json(baseline / "run.json")
    baseline_usage = load_json(baseline / "summary.json") if (baseline / "summary.json").is_file() else {}
    for key in ("generated_tokens", "search_queries", "browses", "excerpt_cache_misses", "search_cache_misses"):
        if key in baseline_usage:
            usage["baseline_" + key] = baseline_usage[key]
    usage["baseline_judge_tokens"] = upstream.get("judge_tokens", 0)
    phases, prompt_checks, ranks, tiers = Counter(), Counter(), Counter(), Counter()
    failures, binding_limits, completed_tiers = Counter(), Counter(), Counter()
    # Outcomes of the judged candidates: rescuing continuations per candidate (of K), candidates
    # accepted on their first k continuations alone (draws are exchangeable, so this is acceptance
    # at K = k), and correct answers from a prompt that lost the teacher's turn.
    correct_of_k, within_k, judged, rescued, unspliced = Counter(), Counter(), 0, 0, 0
    failed = failed_trajectories(grades_dir)
    upstream_current = json_sha256(failed) == upstream["failed_index_sha256"]
    for row in failed:
        path = candidate_path(directory, row)
        candidate = load_json(path) if path.is_file() else {}
        status = candidate.get("status", "pending")
        statuses[status] += 1
        phases[candidate.get("phase", "score")] += 1
        entry = {"question_id": row["question_id"], "attempt": row["attempt"], "status": status,
                 "candidate_file": path.relative_to(directory).as_posix() if candidate else None}
        if "task" in candidate:
            entry["tier"] = candidate["task"]["tier"]
        if candidate.get("selection"):
            selection = candidate["selection"]
            entry.update(selected_turn=selection["selected_turn"], turns=len(selection["d"]), d=selection["d"],
                         sigma=selection["sigma"])
        intervention = candidate.get("teacher_intervention")
        if intervention:
            entry["steered_turn"] = intervention["turn"]  # s*, or the next-ranked turn when s* was rejected
        rejections = candidate.get("teacher_rejected", [])
        usage["teacher_rejected_turns"] += len(rejections)
        reasons.update(r["reason"] for r in rejections)
        count_scoring(usage, candidate)
        count_usage(usage, [r.get("usage") for r in rejections] + ([intervention["response"].get("usage")] if intervention else []),
                    candidate.get("continuations", []))
        for record in candidate.get("continuations", []):
            prompt_checks.update([record.get("splice_check", {}).get("reasoning", "no_student_turn")])
            check = record.get("splice_check", {})
            for name in ("action_retained", "observations_retained", "forced_final"):
                if name in check:
                    prompt_checks[f"{name}={check[name]}"] += 1
        if intervention:
            for result in intervention["tool_results"]:
                usage["teacher_search_queries"] += result.get("search_queries", 0)
                usage["teacher_browses"] += result["name"] == "browse"
        if candidate.get("phase") == "done":
            completed += 1
            accepted += candidate["validation"]["accepted"]
            entry.update(candidate["validation"])
            failures[candidate.get("baseline_status", "unknown")] += 1
            binding_limits.update(candidate.get("binding_limits", []))
            completed_tiers[str(candidate["task"]["tier"])] += 1
            if candidate["status"] == "completed":
                indices = sorted(c["continuation"] for c in rescues(candidate))
                correct_of_k[str(len(indices))] += 1
                for k in range(1, len(candidate["continuations"]) + 1):
                    within_k[str(k)] += bool(indices) and indices[0] < k
                judged += len(candidate["continuations"])
                rescued += len(indices)
                unspliced += candidate["validation"]["correct"] - len(indices)
            if entry["accepted"]:
                ranks[str(selection["ranked"].index(intervention["turn"]) + 1)] += 1
                tiers[str(candidate["task"]["tier"])] += 1
        rows.append(entry)
    unique = len({r["question_id"] for r in rows if r.get("accepted")})
    planned = len(baseline_plan["question_ids"])
    summary = {"planned_questions": planned, "planned_attempts": upstream["planned_attempts"],
               "terminal_baselines": upstream["eligible_attempts"], "graded_attempts": upstream["graded_attempts"],
               "accepted_questions": unique, "accepted_per_planned_question": unique / planned if planned else None,
               "prompt_reasoning": dict(prompt_checks),
               "accepted_by_rank": dict(ranks), "accepted_by_tier": dict(tiers), "completed_by_tier": dict(completed_tiers),
               "correct_of_k": dict(correct_of_k), "accepted_within_k": dict(within_k),
               "continuation_success_rate": rescued / judged if judged else None, "unspliced_correct": unspliced,
               "baseline_failure_status": dict(failures),
               "baseline_binding_limits": dict(binding_limits),
               "caught_up": completed == len(rows), "failed_trajectories": len(rows), "completed": completed, "accepted": accepted,
               "acceptance_rate": accepted / completed if completed else None,
               "steering_complete": upstream_current and upstream["grading_complete"] and completed == len(rows),
               "statuses": dict(statuses), "phases": dict(phases),
               "teacher_rejections": dict(reasons), "continuations_without_teacher_reasoning": prompt_checks["omitted"],
               "usage": dict(usage), "updated_at_utc": utc_now()}
    summary["candidate_index_sha256"] = json_sha256(rows)
    write_jsonl(directory / "candidates.jsonl", rows)
    save_json(directory / "summary.json", summary)
    return summary


def steering_plan(config, grades_dir):
    validate_config(config)
    grading = load_json(Path(grades_dir) / "summary.json")
    return {"grades": str(Path(grades_dir).resolve()), "failed_trajectories": len(failed_trajectories(grades_dir)),
            "grading_complete": grading["grading_complete"], "grading_statuses": grading["statuses"],
            "steering": config["steering"], "teacher_endpoint": config["teacher"]["base_url"],
            "student_endpoint": config["inference"]["base_url"], "judge_endpoint": config["judge"]["base_url"]}


def open_run(config, grades_dir, directory):
    """The resolved (grades, run) directories of a new steering run, or of the one that exists there."""
    validate_config(config)
    grades_dir, directory = Path(grades_dir).resolve(), Path(directory).resolve()
    if not (directory / "run.json").is_file():
        (directory / "candidates").mkdir(parents=True, exist_ok=True)
        save_json(directory / "config.json", config)
        save_json(directory / "run.json", {"stage": "steering", "created_at_utc": utc_now(),
                                           "grades_directory": os.path.relpath(grades_dir, directory)})
    saved = (directory / load_json(directory / "run.json")["grades_directory"]).resolve()
    if saved != grades_dir:
        raise ValueError(f"Steering run {directory} belongs to {saved}, got {grades_dir}")
    return grades_dir, directory


def close(web, servers):
    if web is not None:
        web.close()
    for client in servers.values():
        if client is not None:
            client.close()


def run_steering(config, grades_dir, directory):
    """Create or continue a steering run and advance every candidate the online servers allow."""
    from filelock import FileLock

    grades_dir, directory = open_run(config, grades_dir, directory)
    with FileLock(str(directory / ".steering.lock"), timeout=0):
        rows = failed_trajectories(grades_dir)
        phases = {}
        for row in rows:
            path = candidate_path(directory, row)
            phase = load_json(path)["phase"] if path.is_file() else "score"
            if phase != "done":
                phases[(row["question_id"], row["attempt"])] = phase
        baseline = baseline_directory(grades_dir)
        tokenizer = load_tokenizer(baseline)
        servers, web, stop = {}, None, threading.Event()
        try:
            # Every online server, so a candidate resumed at any phase goes on through the later ones;
            # an offline server is None and its phases wait for the next run.
            if phases:
                servers = {"teacher": connect(lambda: Teacher(config, tokenizer)), "judge": connect(lambda: Judge(config)),
                           "student": connect(lambda: Student(config, directory, tokenizer))}
            runnable = [row for row in rows if (row["question_id"], row["attempt"]) in phases
                        and ready(servers, phases[(row["question_id"], row["attempt"])])]
            if servers.get("teacher") or servers.get("student"):
                web = WebTools(config["tools"], baseline / "tool_cache")
            save_provenance(directory, "steering", {
                "servers": {name: client.identity for name, client in servers.items() if client},
                "tools": web.identity if web else None, "tool_cache": str(baseline / "tool_cache")})
            with ThreadPoolExecutor(max_workers=config["steering"]["workers"]) as pool:
                try:
                    futures = [pool.submit(advance, config, row, directory, grades_dir, servers, web, stop) for row in runnable]
                    for future in as_completed(futures):
                        candidate = future.result()
                        selection = candidate.get("selection") or {}
                        steered = (candidate.get("teacher_intervention") or {}).get("turn")
                        print(f"{candidate.get('question_id')} attempt {candidate.get('attempt')}: {candidate.get('status')} "
                              f"(turn {steered if steered is not None else selection.get('selected_turn')}, "
                              f"{candidate.get('validation') or ''})", flush=True)
                finally:
                    stop.set()
        finally:
            close(web, servers)
        return steering_summary(directory)

