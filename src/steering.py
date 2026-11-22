"""Teacher steering: pick a turn of a failed trajectory, let the teacher write it, let the student finish.

Every failed baseline trajectory becomes one candidate file that moves through three phases, so a
single GPU can serve one model at a time:
  teacher (serve-teacher)  score the turns, select s*, sample the teacher's turn and run its tools
  student (serve)          M student continuations from the spliced state h⁺ = (h_{s*}, ã, õ)
  judge   (serve-teacher)  grade every continuation; accept the teacher turn if the rescue rate
                           (correct continuations / M) reaches the acceptance threshold
`steer` moves each candidate as far as the online servers allow; after switching servers, run the
same command with --resume. A teacher turn that answers directly is graded once, with no
student continuation.
"""

import copy
import json
import os
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import (UNFINISHED, Student, assistant_message, attempt_key, episode_seed, final_answer, load_tokenizer,
                   rollout, run_tools, utc_now, validate_config)
from data import load_json, read_jsonl, save_bytes, save_json, save_provenance
from grading import Judge, grade
from selection import candidate_turns, select_turn, turn_divergence
from teacher import Teacher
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


def rejected(reason):
    return {"accepted": False, "rescue_rate": 0.0, "correct": 0, "total": 0, "reason": reason}


def teacher_phase(config, row, grades_dir, teacher, web, stop):
    """Score the failed trajectory, select s*, and let the teacher write turn s* (and run its tools)."""
    steering, settings = config["steering"], config["inference"]
    episode = load_json(Path(grades_dir) / row["episode_file"])
    scored = teacher.score(episode, steering["estimator"])
    turns = [turn_divergence(scores, turn["response"]["choices"][0]["token_ids"], steering["action_weight"], steering["trim"])
             for scores, turn in zip(scored["token_scores"], episode["turns"])]
    selection = select_turn([t["d"] for t in turns], candidate_turns(episode["turns"], steering["exclude_final_answer_turn"]),
                            steering["selection_method"])
    selection.update(estimator=steering["estimator"], action_weight=steering["action_weight"], trim=steering["trim"],
                     turns=turns, token_scores=scored["token_scores"], teacher_logprobs=scored["teacher_logprobs"],
                     scoring_prompt_tokens=scored["prompt_tokens"])
    turn = selection["selected_turn"]
    prefix = prefix_state(episode, turn)
    candidate = {"question_id": row["question_id"], "attempt": row["attempt"], "task": episode["task"], "source": row,
                 "created_at_utc": utc_now(), "selection": selection, "prefix": prefix, "continuations": []}

    # The teacher sees the same history under its own system prompt and the same budgets.
    messages = [{"role": "system", "content": config["teacher"]["system_prompt"]}] + prefix["messages"][1:]
    final_turn = prefix["tool_calls"] >= settings["max_tool_calls"] or turn == settings["max_assistant_turns"] - 1
    started = time.monotonic()
    result = teacher.chat(messages, episode_seed(config["seed"], f"{row['question_id']}:teacher", row["attempt"], turn),
                          config["teacher"]["max_tokens_per_turn"], final_turn)
    if result.get("context_exhausted"):
        return {**candidate, "phase": "done", "status": "teacher_context_exhausted", "validation": rejected("teacher_context_exhausted")}
    choice = result["response"]["choices"][0]
    message = assistant_message(choice["message"])
    step = {"turn": turn, "actor": "teacher", "message_count_before": len(prefix["messages"]),
            "seconds": time.monotonic() - started, "created_at_utc": utc_now(), **result, "tool_results": []}
    candidate["teacher_intervention"] = step
    if choice["finish_reason"] == "length":
        return {**candidate, "phase": "done", "status": "teacher_response_length_limit",
                "validation": rejected("teacher_response_length_limit")}

    # h⁺: the student's history plus the teacher's turn (reasoning kept) and its tool observations.
    spliced = {"messages": prefix["messages"] + [message], "tool_calls": prefix["tool_calls"],
               "search_queries": prefix["search_queries"], "generated_tokens": prefix["generated_tokens"] + len(choice["token_ids"])}
    if not message.get("tool_calls"):
        status, answer = final_answer(message["content"])
        teacher_answer = {"continuation": 0, "question_id": row["question_id"], "attempt": row["attempt"], "task": episode["task"],
                          "status": status, "final_answer": answer, "turns": [], **spliced}
        return {**candidate, "spliced": spliced, "continuations": [teacher_answer], "phase": "judge", "status": "awaiting_judge"}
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
    message = candidate["teacher_intervention"]["response"]["choices"][0]["message"]
    candidate["validation"] = {"accepted": correct / total >= config["steering"]["acceptance_threshold"],
                               "rescue_rate": correct / total, "correct": correct, "total": total,
                               "teacher_answered": not message.get("tool_calls")}
    candidate.update(phase="done", status="completed")


def advance(config, row, directory, grades_dir, servers, web, stop):
    """Move one candidate through every phase whose server is online."""
    path = candidate_path(directory, row)
    candidate = load_json(path) if path.is_file() else {"question_id": row["question_id"], "attempt": row["attempt"], "phase": "teacher"}
    try:
        while candidate["phase"] != "done" and servers.get(candidate["phase"]) and not stop.is_set():
            phase = candidate["phase"]
            if phase == "teacher":
                candidate = teacher_phase(config, row, grades_dir, servers["teacher"], web, stop)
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
            usage["teacher_scoring_prompt_tokens"] += selection["scoring_prompt_tokens"]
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


def connect(factory):
    """A client for an online server, or None when nothing is listening there."""
    try:
        return factory()
    except InfrastructureError:
        return None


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
            runnable = [row for row in rows if servers.get(phases.get((row["question_id"], row["attempt"])))]
            if phases and not runnable:
                raise ValueError("No server for the pending phases is online: start `serve-teacher` for the teacher and "
                                 "judge phases or `serve` for student continuations, then rerun with --resume")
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
