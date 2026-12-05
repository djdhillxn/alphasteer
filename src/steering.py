"""Teacher steering: pick a turn of a failed trajectory, let the teacher write it, let the student finish.

Every failed baseline trajectory becomes one candidate file that moves through four phases:
  score    both servers score every turn; the selection rule ranks the eligible turns, s* first
  teacher  the teacher writes s* (a turn that calls the tools validly; resampled once, and tried at
           the next-ranked turn if s* is still rejected), and its tools run
  student  the student continues from the spliced state h⁺ = (h_{s*}, ã, õ): `continuations`
           rollouts, one in the configs
  judge    grade the continuations; the teacher turn is accepted when one of them is correct
With the student on GPU 0 and the teacher/judge on GPU 1, one `steer` command runs every phase. If
a server is down, each candidate stops at the phase it needs and `steer --resume` continues it.

Steering takes the failed trajectories its grading run has graded so far (`steer --resume` picks up
any graded later), and uses their baseline's tokenizer and tool cache: a query the original
trajectory issued gets the same results again, so the continuation sees the same snapshot of the web.
"""

import copy
import json
import os
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import (UNFINISHED, Student, assistant_message, attempt_key, connect, episode_seed, load_tokenizer, rollout,
                   run_tools, utc_now, validate_config)
from data import load_json, read_jsonl, save_bytes, save_json, save_provenance, json_sha256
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
    return {"accepted": False, "rescue_rate": 0.0, "correct": 0, "total": 0, "reason": reason}


def score_and_select(config, episode, teacher, student):
    """Score and rank eligible turns on the student's exact context.

    Returns the scoring cost (prefill tokens per server) and the selection, None when no turn is
    eligible. The teacher scores the same top-20 support as the student.
    """
    steering, settings, turns = config["steering"], config["inference"], episode["turns"]
    choices = [turn["response"]["choices"][0] for turn in turns]
    before = [sum(len(earlier["tool_results"]) for earlier in turns[:index]) for index in range(len(turns))]
    candidates = eligible_turns([{"token_ids": choice["token_ids"], "tool_calls_before": count} for choice, count in zip(choices, before)],
                                settings["max_tool_calls"], settings["max_assistant_turns"])
    if not candidates:
        return {"student": 0, "teacher": 0}, None
    stats, scores, teacher_lps, tables = [], [], [], []
    cost = {"student": 0, "teacher": 0}
    for index, (turn, choice) in enumerate(zip(turns, choices)):
        if index not in candidates:
            stats.append({"scored": False, "d": 0.0, "think_tokens": 0, "think_contested": 0,
                          "action_tokens": 0, "action_contested": 0})
            scores.append([])
            teacher_lps.append([])
            tables.append(None)
            continue
        prompt, ids = turn["response"]["prompt_token_ids"], choice["token_ids"]
        content = choice["logprobs"]["content"]
        if all("student_top20" in entry for entry in content):
            own = [{**dict(entry["student_top20"]), token: entry["logprob"]}
                   for entry, token in zip(content, ids, strict=True)]
        else:
            own = student.prompt_logprobs(prompt, ids, TOP_K)
            cost["student"] += len(prompt) + len(ids)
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


def score_phase(config, candidate, row, episode, teacher, student):
    started = time.monotonic()
    cost, selection = score_and_select(config, episode, teacher, student)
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
    if candidate["paired"] and (candidate.get("control") or {}).get("status", "pending") in UNFINISHED:
        # The control starts before the replacement, with the same prefix counters and cache.
        candidate["control"] = branch(config, candidate, candidate["prefix"], student, web, stop,
                                      f"{candidate['question_id']}:control", intervention["turn"])
    if candidate.get("control") and candidate["control"]["status"] in UNFINISHED:
        unfinished.append(candidate["control"]["status"])
    candidate.update(phase="student" if unfinished else "judge", status=unfinished[0] if unfinished else "awaiting_judge")


def grade_all(config, judge, rollouts):
    """Grade the ungraded rollouts; True when every one has a verdict."""
    for record in rollouts:
        if (record.get("grade") or {}).get("status") != "graded":
            record["grade"] = grade(config, judge, record)
    return all(record["grade"]["status"] == "graded" for record in rollouts)


def judge_phase(config, candidate, judge):
    """Grade ungraded continuations; the teacher turn is accepted when one of them is correct."""
    if not grade_all(config, judge, candidate["continuations"] + ([candidate["control"]] if candidate.get("control") else [])):
        candidate["status"] = "judge_error"
        return
    correct = sum(c["grade"]["verdict"]["correct"] for c in candidate["continuations"])
    total = len(candidate["continuations"])
    candidate["validation"] = {"accepted": correct > 0, "rescue_rate": correct / total, "correct": correct, "total": total}
    candidate.update(phase="done", status="completed")


def ready(servers, phase):
    """Is every server this phase needs online? Scoring needs both: top-k re-scores on each."""
    if phase == "score":
        return servers.get("teacher") is not None and servers.get("student") is not None
    return servers.get(phase) is not None


def advance(config, row, directory, grades_dir, servers, web, stop, paired=False):
    """Move one candidate through every phase whose servers are online."""
    path = candidate_path(directory, row)
    candidate = load_json(path) if path.is_file() else {"question_id": row["question_id"], "attempt": row["attempt"], "phase": "score"}
    save = lambda value: save_json(path, value)
    candidate["paired"] = paired
    episode = None
    try:
        while candidate["phase"] != "done" and ready(servers, candidate["phase"]) and not stop.is_set():
            phase = candidate["phase"]
            if phase in ("score", "teacher") and episode is None:
                episode = load_json(Path(grades_dir) / row["episode_file"])
            if phase == "score":
                score_phase(config, candidate, row, episode, servers["teacher"], servers.get("student"))
            elif phase == "teacher":
                teacher_phase(config, candidate, episode, servers["teacher"], web, stop, save)
            elif phase == "student":
                student_phase(config, candidate, servers["student"], web, stop)
            else:
                judge_phase(config, candidate, servers["judge"])
            candidate.pop("error", None)
            save(candidate)
            if candidate["phase"] == phase:
                break
    except InfrastructureError as error:
        candidate.update(status="infrastructure_error", error=error.details)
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
                usage["rollout_reader_chunks"] += result.get("reader_chunks", 0)
        usage["student_rollout_tokens"] += sum(len(t["response"]["choices"][0]["token_ids"]) for t in record["turns"])
        usage["judge_tokens"] += (((record.get("grade") or {}).get("response") or {}).get("usage") or {}).get("total_tokens", 0)


def count_scoring(usage, owner):
    scoring = owner.get("scoring_tokens") or {}
    usage["teacher_scoring_tokens"] += scoring.get("teacher", 0)
    usage["student_scoring_tokens"] += scoring.get("student", 0)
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
    for key in ("generated_tokens", "search_queries", "reader_chunks", "reader_cache_misses", "search_cache_misses"):
        if key in baseline_usage:
            usage["baseline_" + key] = baseline_usage[key]
    usage["baseline_judge_tokens"] = upstream.get("judge_tokens", 0)
    control_usage = Counter()
    paired_outcomes, prompt_checks, ranks, depths = Counter(), Counter(), Counter(), Counter()
    failures, binding_limits = Counter(), Counter()
    failed = failed_trajectories(grades_dir)
    upstream_current = json_sha256(failed) == upstream["failed_index_sha256"]
    for row in failed:
        path = candidate_path(directory, row)
        candidate = load_json(path) if path.is_file() else {}
        status = candidate.get("status", "pending")
        statuses[status] += 1
        entry = {"question_id": row["question_id"], "attempt": row["attempt"], "status": status,
                 "candidate_file": path.relative_to(directory).as_posix() if candidate else None}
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
                usage["teacher_reader_chunks"] += result.get("reader_chunks", 0)
        if candidate.get("control"):
            count_usage(control_usage, [], [candidate["control"]])
        if candidate.get("phase") == "done":
            completed += 1
            accepted += candidate["validation"]["accepted"]
            entry.update(candidate["validation"])
            failures[candidate.get("baseline_status", "unknown")] += 1
            binding_limits.update(candidate.get("binding_limits", []))
            if entry["accepted"]:
                ranks[str(selection["ranked"].index(intervention["turn"]) + 1)] += 1
                depths[str(candidate["task"]["depth"])] += 1
            if candidate.get("control"):
                success = candidate["continuations"][0]["grade"]["verdict"]["correct"]
                control = candidate["control"]["grade"]["verdict"]["correct"]
                paired_outcomes[{(True, True): "both", (True, False): "teacher_only",
                                 (False, True): "student_only", (False, False): "neither"}[success, control]] += 1
        rows.append(entry)
    unique = len({r["question_id"] for r in rows if r.get("accepted")})
    planned = len(baseline_plan["question_ids"])
    usage.update({"control_" + key: value for key, value in control_usage.items()})
    summary = {"planned_questions": planned, "planned_attempts": upstream["planned_attempts"],
               "terminal_baselines": upstream["eligible_attempts"], "graded_attempts": upstream["graded_attempts"],
               "accepted_questions": unique, "accepted_per_planned_question": unique / planned if planned else None,
               "paired_first_draw": dict(paired_outcomes), "prompt_reasoning": dict(prompt_checks),
               "accepted_by_rank": dict(ranks), "accepted_by_depth": dict(depths), "baseline_failure_status": dict(failures),
               "baseline_binding_limits": dict(binding_limits),
               "caught_up": completed == len(rows), "failed_trajectories": len(rows), "completed": completed, "accepted": accepted,
               "acceptance_rate": accepted / completed if completed else None,
               "steering_complete": upstream_current and upstream["grading_complete"] and completed == len(rows), "statuses": dict(statuses),
               "teacher_rejections": dict(reasons), "continuations_without_teacher_reasoning": prompt_checks["omitted"],
               "usage": dict(usage), "updated_at_utc": utc_now()}
    summary["candidate_index_sha256"] = json_sha256(rows)
    save_bytes(directory / "candidates.jsonl", "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in rows).encode())
    save_json(directory / "summary.json", summary)
    return summary


def steering_plan(config, grades_dir):
    validate_config(config)
    grading = load_json(Path(grades_dir) / "summary.json")
    return {"grades": str(Path(grades_dir).resolve()), "failed_trajectories": len(failed_trajectories(grades_dir)),
            "grading_complete": grading["grading_complete"], "grading_statuses": grading["statuses"],
            "steering": config["steering"], "teacher_endpoint": config["teacher"]["base_url"],
            "student_endpoint": config["inference"]["base_url"], "judge_endpoint": config["judge"]["base_url"]}


def open_run(config, grades_dir, directory, resume):
    """The resolved (grades, run) directories of a new or resumed steering run."""
    validate_config(config)
    grades_dir, directory = Path(grades_dir).resolve(), Path(directory).resolve()
    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "candidates").mkdir()
        save_json(directory / "config.json", config)
        save_json(directory / "run.json", {"stage": "steering", "created_at_utc": utc_now(),
                                           "grades_directory": os.path.relpath(grades_dir, directory)})
    elif not (directory / "run.json").is_file():
        raise ValueError("Resume requires an existing steering run")
    return grades_dir, directory


def close(web, servers):
    if web is not None:
        web.close()
    for client in servers.values():
        if client is not None:
            client.close()


def run_steering(config, grades_dir, directory, resume):
    """Create or resume a steering run and advance every candidate the online servers allow."""
    from filelock import FileLock

    grades_dir, directory = open_run(config, grades_dir, directory, resume)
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
            # an offline server is None and its phases wait for the next --resume.
            if phases:
                servers = {"teacher": connect(lambda: Teacher(config, tokenizer)), "judge": connect(lambda: Judge(config)),
                           "student": connect(lambda: Student(config, directory, tokenizer))}
            runnable = [row for row in rows if (row["question_id"], row["attempt"]) in phases
                        and ready(servers, phases[(row["question_id"], row["attempt"])])]
            if phases and not runnable:
                raise ValueError("The servers for the pending phases are not online: start `serve` (student, GPU 0) and "
                                 "`serve-teacher` (teacher and judge, GPU 1), then rerun with --resume")
            if servers.get("teacher") or servers.get("student"):
                web = WebTools(config["tools"], baseline / "tool_cache")
            save_provenance(directory, "steering", {
                "servers": {name: client.identity for name, client in servers.items() if client},
                "reader": web.identity if web else None, "tool_cache": str(baseline / "tool_cache")})
            question_ids = load_json(baseline / "run.json")["question_ids"]
            paired_ids = set(question_ids[:config["steering"].get("paired_control_questions", 0)])
            with ThreadPoolExecutor(max_workers=config["steering"]["workers"]) as pool:
                try:
                    futures = [pool.submit(advance, config, row, directory, grades_dir, servers, web, stop,
                                           row["question_id"] in paired_ids) for row in runnable]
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

