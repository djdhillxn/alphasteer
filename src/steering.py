"""Teacher steering: pick a turn of a failed trajectory, let the teacher write it, let the student finish.

Every failed baseline trajectory becomes one candidate file that moves through three phases:
  teacher  score the turns (both servers), select s* among eligible turns, sample the teacher's
           turn s* (it must call a tool) and run its tools
  student  M student continuations from the spliced state h⁺ = (h_{s*}, ã, õ)
  judge    grade every continuation; accept the teacher turn if the rescue rate (correct
           continuations / M) reaches the acceptance threshold
With the student on GPU 0 and the teacher/judge on GPU 1, one `steer` command runs every phase. If
a server is down, each candidate stops at the phase it needs and `steer --resume` continues it.
"""

import copy
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import (UNFINISHED, Student, assistant_message, attempt_key, connect, episode_seed, final_answer,
                   load_tokenizer, rollout, run_tools, utc_now, validate_config)
from data import load_json, read_jsonl, save_bytes, save_json, save_provenance
from grading import Judge, grade
from selection import eligible_turns, select_turn, turn_divergence
from teacher import Teacher, score_turns
from tools import InfrastructureError, WebTools


def failed_trajectories(grades_dir):
    return read_jsonl(Path(grades_dir) / "failed_trajectories.jsonl")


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


TEACHER_ATTEMPTS = 2  # a teacher turn without a tool call (or cut off) is resampled once, then rejected


def rejected(reason):
    return {"accepted": False, "rescue_rate": 0.0, "correct": 0, "total": 0, "reason": reason}


def teacher_phase(config, row, grades_dir, teacher, student, web, stop):
    """Score the failed trajectory, select s*, and let the teacher write turn s* with a tool call."""
    steering, settings = config["steering"], config["inference"]
    episode = load_json(Path(grades_dir) / row["episode_file"])
    turns = episode["turns"]
    key = steering["estimator"]
    scored = score_turns(episode, teacher, student, key)
    estimators = [name for name in ("k1", "topk") if name in scored[0]]
    # Per-turn features under every computed estimator (k1 always, top-k when selected); the
    # selection uses `key`, and the others are kept to compare estimators offline.
    stats = {name: [turn_divergence(score[name], turn["response"]["choices"][0]["token_ids"],
                                    [entry["logprob"] for entry in turn["response"]["choices"][0]["logprobs"]["content"]],
                                    score["teacher_logprobs"], steering["action_weight"]) for score, turn in zip(scored, turns)]
             for name in estimators}
    candidates = eligible_turns([{"token_ids": turn["response"]["choices"][0]["token_ids"],
                                  "tool_calls_before": sum(len(earlier["tool_results"]) for earlier in turns[:index])}
                                 for index, turn in enumerate(turns)], settings["max_tool_calls"], settings["max_assistant_turns"])
    candidate = {"question_id": row["question_id"], "attempt": row["attempt"], "task": episode["task"], "source": row,
                 "created_at_utc": utc_now(), "continuations": []}
    if not candidates:
        return {**candidate, "phase": "done", "status": "no_eligible_turn", "validation": rejected("no_eligible_turn")}
    selection = select_turn([turn["d"] for turn in stats[key]], candidates, steering["selection_method"])
    selection.update(estimator=key, action_weight=steering["action_weight"], turns=stats,
                     token_scores={name: [score[name] for score in scored] for name in estimators},
                     teacher_logprobs=[score["teacher_logprobs"] for score in scored],
                     scoring_prefill_tokens=sum(score["prefill_tokens"] for score in scored) * (2 if key == "topk" else 1),
                     rescore_gap=max(score.get("rescore_gap", 0.0) for score in scored))
    turn = selection["selected_turn"]
    prefix = prefix_state(episode, turn)
    candidate.update(selection=selection, prefix=prefix, teacher_rejected=[])

    # The teacher continues the student's own conversation: same system prompt, history and budgets.
    # Its turn must call a tool: an answer or a cut-off turn gives the student nothing to continue
    # from (in the midterm runs, direct teacher answers were accepted 2 times out of 90).
    for attempt in range(TEACHER_ATTEMPTS):
        started = time.monotonic()
        result = teacher.chat(prefix["messages"], episode_seed(config["seed"], f"{row['question_id']}:teacher{attempt}",
                                                               row["attempt"], turn), config["teacher"]["max_tokens_per_turn"])
        if result.get("context_exhausted"):
            return {**candidate, "phase": "done", "status": "teacher_context_exhausted",
                    "validation": rejected("teacher_context_exhausted")}
        choice = result["response"]["choices"][0]
        message = assistant_message(choice["message"])
        if choice["finish_reason"] != "length" and message.get("tool_calls"):
            break
        candidate["teacher_rejected"].append({"raw_assistant_text": result["raw_assistant_text"],
                                              "finish_reason": choice["finish_reason"]})
    else:
        return {**candidate, "phase": "done", "status": "teacher_no_tool_call", "validation": rejected("teacher_no_tool_call")}
    step = {"turn": turn, "actor": "teacher", "message_count_before": len(prefix["messages"]),
            "seconds": time.monotonic() - started, "created_at_utc": utc_now(), **result, "tool_results": []}
    candidate["teacher_intervention"] = step

    # h⁺: the student's history plus the teacher's turn (reasoning kept) and its tool observations.
    spliced = {"messages": prefix["messages"] + [message], "tool_calls": prefix["tool_calls"],
               "search_queries": prefix["search_queries"], "generated_tokens": prefix["generated_tokens"] + len(choice["token_ids"])}
    if not run_tools(spliced, step, message["tool_calls"], web, settings["max_tool_calls"], stop):
        return {**candidate, "phase": "teacher", "status": "interrupted"}
    return {**candidate, "spliced": spliced, "phase": "student", "status": "awaiting_student"}


def student_phase(config, candidate, student, web, stop):
    """Run the missing continuations from h⁺ concurrently; unfinished ones are retried next time."""
    spliced, total = candidate["spliced"], config["steering"]["continuations"]
    reasoning = candidate["teacher_intervention"]["response"]["choices"][0]["message"].get("reasoning")
    first_turn = candidate["selection"]["selected_turn"] + 1
    finished = {c["continuation"]: c for c in candidate["continuations"] if c["status"] not in UNFINISHED}

    def continue_from_teacher(index):
        record = {"continuation": index, "question_id": candidate["question_id"], "attempt": candidate["attempt"],
                  "task": candidate["task"], "final_answer": None, "turns": [], **copy.deepcopy(spliced)}
        return rollout(config, record, student, web, stop, f"{candidate['question_id']}:steer:c{index}", first_turn,
                       required_reasoning=reasoning)

    missing = [index for index in range(total) if index not in finished]
    if missing:
        with ThreadPoolExecutor(max_workers=len(missing)) as pool:
            for record in pool.map(continue_from_teacher, missing):
                finished[record["continuation"]] = record
    candidate["continuations"] = [finished[index] for index in sorted(finished)]
    unfinished = [c["status"] for c in candidate["continuations"] if c["status"] in UNFINISHED]
    candidate.update(phase="student" if unfinished else "judge", status=unfinished[0] if unfinished else "awaiting_judge")


def judge_phase(config, candidate, judge):
    """Grade ungraded continuations and decide acceptance."""
    for continuation in candidate["continuations"]:
        if (continuation.get("grade") or {}).get("status") != "graded":
            continuation["grade"] = grade(config, judge, continuation)
    if any(c["grade"]["status"] != "graded" for c in candidate["continuations"]):
        candidate["status"] = "judge_error"
        return
    correct = sum(c["grade"]["verdict"]["correct"] for c in candidate["continuations"])
    total = len(candidate["continuations"])
    candidate["validation"] = {"accepted": correct / total >= config["steering"]["acceptance_threshold"],
                               "rescue_rate": correct / total, "correct": correct, "total": total}
    candidate.update(phase="done", status="completed")


def ready(config, servers, phase):
    """Is every server this phase needs online? Top-k scoring needs the student's server too."""
    if phase == "teacher" and config["steering"]["estimator"] == "topk" and servers.get("student") is None:
        return False
    return servers.get(phase) is not None


def advance(config, row, directory, grades_dir, servers, web, stop):
    """Move one candidate through every phase whose servers are online."""
    path = candidate_path(directory, row)
    candidate = load_json(path) if path.is_file() else {"question_id": row["question_id"], "attempt": row["attempt"], "phase": "teacher"}
    try:
        while candidate["phase"] != "done" and ready(config, servers, candidate["phase"]) and not stop.is_set():
            phase = candidate["phase"]
            if phase == "teacher":
                candidate = teacher_phase(config, row, grades_dir, servers["teacher"], servers.get("student"), web, stop)
            elif phase == "student":
                student_phase(config, candidate, servers["student"], web, stop)
            else:
                judge_phase(config, candidate, servers["judge"])
            save_json(path, candidate)
            if candidate["phase"] == phase:
                break
    except InfrastructureError as error:
        candidate.update(status="infrastructure_error", error=error.details)
        save_json(path, candidate)
    return candidate


def steering_summary(directory):
    """Write candidates.jsonl (one row per failed trajectory) and summary.json."""
    directory = Path(directory)
    run = load_json(directory / "run.json")
    rows, statuses, usage, completed, accepted = [], Counter(), Counter(), 0, 0
    for row in failed_trajectories((directory / run["grades_directory"]).resolve()):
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
            usage["scoring_prefill_tokens"] += selection["scoring_prefill_tokens"]
        usage["teacher_rejected_turns"] += len(candidate.get("teacher_rejected", []))
        if candidate.get("teacher_intervention"):
            teacher_usage = candidate["teacher_intervention"]["response"].get("usage") or {}
            usage["teacher_prompt_tokens"] += teacher_usage.get("prompt_tokens", 0)
            usage["teacher_completion_tokens"] += teacher_usage.get("completion_tokens", 0)
        for continuation in candidate.get("continuations", []):
            usage["student_continuation_tokens"] += sum(len(t["response"]["choices"][0]["token_ids"]) for t in continuation["turns"])
            judge_usage = ((continuation.get("grade") or {}).get("response") or {}).get("usage") or {}
            usage["judge_tokens"] += judge_usage.get("total_tokens", 0)
        if candidate.get("phase") == "done":
            completed += 1
            accepted += candidate["validation"]["accepted"]
            entry.update(candidate["validation"])
        rows.append(entry)
    summary = {"failed_trajectories": len(rows), "completed": completed, "accepted": accepted,
               "acceptance_rate": accepted / completed if completed else None,
               "steering_complete": completed == len(rows), "statuses": dict(statuses), "usage": dict(usage),
               "updated_at_utc": utc_now()}
    save_bytes(directory / "candidates.jsonl", "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in rows).encode())
    save_json(directory / "summary.json", summary)
    return summary


def steering_plan(config, grades_dir):
    validate_config(config)
    rows = failed_trajectories(grades_dir)
    return {"grades": str(Path(grades_dir).resolve()), "failed_trajectories": len(rows),
            "steering": config["steering"], "teacher_endpoint": config["teacher"]["base_url"],
            "student_endpoint": config["inference"]["base_url"], "judge_endpoint": config["judge"]["base_url"]}


def run_steering(config, grades_dir, directory, resume):
    """Create or resume a steering run and advance every candidate the online servers allow."""
    from filelock import FileLock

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
    with FileLock(str(directory / ".steering.lock"), timeout=0):
        rows = failed_trajectories(grades_dir)
        phases = {}
        for row in rows:
            path = candidate_path(directory, row)
            phase = load_json(path)["phase"] if path.is_file() else "teacher"
            if phase != "done":
                phases[(row["question_id"], row["attempt"])] = phase
        tokenizer = load_tokenizer((grades_dir / load_json(grades_dir / "run.json")["source_run"]).resolve())
        servers, web, stop = {}, None, threading.Event()
        try:
            if {"teacher", "judge"} & set(phases.values()):
                servers["teacher"] = connect(lambda: Teacher(config, tokenizer))
                servers["judge"] = connect(lambda: Judge(config))
            if {"teacher", "student"} & set(phases.values()):
                servers["student"] = connect(lambda: Student(config, directory))
            runnable = [row for row in rows if (row["question_id"], row["attempt"]) in phases
                        and ready(config, servers, phases[(row["question_id"], row["attempt"])])]
            if phases and not runnable:
                raise ValueError("The servers for the pending phases are not online: start `serve` (student, GPU 0) and "
                                 "`serve-teacher` (teacher and judge, GPU 1), then rerun with --resume")
            if servers.get("teacher") or servers.get("student"):
                web = WebTools(config["tools"], directory / "tool_cache")
            save_provenance(directory, "steering", {
                "servers": {name: client.identity for name, client in servers.items() if client},
                "reader": web.identity if web else None})
            with ThreadPoolExecutor(max_workers=config["steering"]["workers"]) as pool:
                try:
                    futures = [pool.submit(advance, config, row, directory, grades_dir, servers, web, stop) for row in runnable]
                    for future in as_completed(futures):
                        candidate = future.result()
                        selection = candidate.get("selection") or {}
                        print(f"{candidate.get('question_id')} attempt {candidate.get('attempt')}: {candidate.get('status')} "
                              f"(turn {selection.get('selected_turn')}, {candidate.get('validation') or ''})", flush=True)
                finally:
                    stop.set()
        finally:
            if web is not None:
                web.close()
            for client in servers.values():
                if client is not None:
                    client.close()
        return steering_summary(directory)
