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
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import (UNFINISHED, Student, assistant_message, attempt_key, connect, episode_seed, load_tokenizer, rollout,
                   run_tools, utc_now, validate_config)
from data import load_json, read_jsonl, save_bytes, save_json, save_provenance
from grading import Judge, grade
from selection import TOOL_CALL, eligible_turns, select_turn, turn_divergence, well_formed
from teacher import Teacher, score_turns
from tools import InfrastructureError, WebTools, parse_call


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
    """Score every turn on exactly the student's context, then rank the eligible turns.

    Returns the scoring cost (prefill tokens per server) and the selection, None when no turn is
    eligible. Per-turn features are kept under every computed estimator (k1 always, top-k when
    selected), so estimators can be compared offline.
    """
    steering, settings = config["steering"], config["inference"]
    turns, key = episode["turns"], steering["estimator"]
    scored = score_turns(episode, teacher, student, key)
    prefill = sum(score["prefill_tokens"] for score in scored)
    cost = {"teacher": prefill, "student": prefill if key == "topk" else 0}
    choices = [turn["response"]["choices"][0] for turn in turns]
    estimators = [name for name in ("k1", "topk") if name in scored[0]]
    stats = {name: [turn_divergence(score[name], choice["token_ids"], [entry["logprob"] for entry in choice["logprobs"]["content"]],
                                    score["teacher_logprobs"], steering["action_weight"]) for score, choice in zip(scored, choices)]
             for name in estimators}
    before = [sum(len(earlier["tool_results"]) for earlier in turns[:index]) for index in range(len(turns))]
    candidates = eligible_turns([{"token_ids": choice["token_ids"], "tool_calls_before": count} for choice, count in zip(choices, before)],
                                settings["max_tool_calls"], settings["max_assistant_turns"])
    if not candidates:
        return cost, None
    selection = select_turn([turn["d"] for turn in stats[key]], candidates, steering["selection_method"])
    selection.update(
        estimator=key, action_weight=steering["action_weight"], turns=stats, tool_calls_before=before,
        # What the student did at each turn, to compare which kinds of turns get steered and rescued.
        kinds=["cut_off" if choice["finish_reason"] == "length" else "answer" if not choice["message"].get("tool_calls")
               else "tool_after_reasoning" if turn["think_tokens"] else "tool_without_reasoning"
               for choice, turn in zip(choices, stats[key])],
        token_scores={name: [score[name] for score in scored] for name in estimators},
        teacher_logprobs=[score["teacher_logprobs"] for score in scored],
        rescore_gap=max(score.get("rescore_gap", 0.0) for score in scored))
    return cost, selection


def teacher_problem(token_ids, finish_reason, calls, tool_calls_before, max_tool_calls):
    """Why a teacher turn cannot steer, or None. Collection and guided RL groups share this rule.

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


def teacher_attempt(config, teacher, prefix, turn, seed):
    """One sample of the teacher's turn at h_s: (its step, None), or (None, why it was rejected).

    The teacher continues the student's own conversation (same system prompt, history and budgets)
    with the room the student had at that state: the per-turn cap, the generated tokens left and the
    context left. Its rendered prompt must be the student's saved prompt at s, the context SFT trains
    the turn in. The 8B and 32B share Qwen3's chat template, so a difference means a collection bug;
    the sample is rejected (`prompt_mismatch`, counted in the summary), not the run.
    """
    settings, started = config["inference"], time.monotonic()
    room = min(config["teacher"]["max_tokens_per_turn"], settings["max_tokens_per_turn"],
               settings["max_generated_tokens"] - prefix["generated_tokens"],
               settings.get("context_budget", settings["max_model_len"]) - len(prefix["prompt_token_ids"]))
    result = teacher.chat(prefix["messages"], seed, room) if room >= 1 else {"context_exhausted": True}
    if result.get("context_exhausted"):
        return None, {"turn": turn, "reason": "context_exhausted"}
    if result["response"]["prompt_token_ids"] != prefix["prompt_token_ids"]:
        return None, {"turn": turn, "reason": "prompt_mismatch", "usage": result["response"].get("usage")}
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


def branch(config, owner, state, student, web, stop, seed_key, first_turn, teacher_reasoning, **ids):
    """One student rollout from the spliced state h⁺ after the teacher's turn."""
    record = {**ids, "question_id": owner["question_id"], "attempt": owner["attempt"], "task": owner["task"],
              "final_answer": None, "turns": [],
              **{key: copy.deepcopy(state[key]) for key in ("messages", "tool_calls", "search_queries", "generated_tokens")}}
    return rollout(config, record, student, web, stop, seed_key, first_turn, teacher_reasoning=teacher_reasoning)


def teacher_reasoning(step):
    return step["response"]["choices"][0]["message"].get("reasoning")


def score_phase(config, candidate, row, episode, teacher, student):
    cost, selection = score_and_select(config, episode, teacher, student)
    candidate.update(task=episode["task"], source=row, created_at_utc=utc_now(), scoring_tokens=cost,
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


def student_phase(config, candidate, student, web, stop):
    """Run the missing continuations from h⁺ concurrently; unfinished ones are retried next time."""
    intervention, total = candidate["teacher_intervention"], config["steering"]["continuations"]
    finished = {c["continuation"]: c for c in candidate["continuations"] if c["status"] not in UNFINISHED}

    def continue_from_teacher(index):
        return branch(config, candidate, candidate["spliced"], student, web, stop, f"{candidate['question_id']}:steer:c{index}",
                      intervention["turn"] + 1, teacher_reasoning(intervention), continuation=index)

    missing = [index for index in range(total) if index not in finished]
    if missing:
        with ThreadPoolExecutor(max_workers=len(missing)) as pool:
            for record in pool.map(continue_from_teacher, missing):
                finished[record["continuation"]] = record
    candidate["continuations"] = [finished[index] for index in sorted(finished)]
    unfinished = [c["status"] for c in candidate["continuations"] if c["status"] in UNFINISHED]
    candidate.update(phase="student" if unfinished else "judge", status=unfinished[0] if unfinished else "awaiting_judge")


def grade_all(config, judge, rollouts):
    """Grade the ungraded rollouts; True when every one has a verdict."""
    for record in rollouts:
        if (record.get("grade") or {}).get("status") != "graded":
            record["grade"] = grade(config, judge, record)
    return all(record["grade"]["status"] == "graded" for record in rollouts)


def judge_phase(config, candidate, judge):
    """Grade ungraded continuations; the teacher turn is accepted when one of them is correct."""
    if not grade_all(config, judge, candidate["continuations"]):
        candidate["status"] = "judge_error"
        return
    correct = sum(c["grade"]["verdict"]["correct"] for c in candidate["continuations"])
    total = len(candidate["continuations"])
    candidate["validation"] = {"accepted": correct > 0, "rescue_rate": correct / total, "correct": correct, "total": total}
    candidate.update(phase="done", status="completed")


def ready(config, servers, phase):
    """Is every server this phase needs online? Top-k scoring needs the student's server too."""
    if phase == "score":
        return servers.get("teacher") is not None and (config["steering"]["estimator"] != "topk" or servers.get("student") is not None)
    return servers.get(phase) is not None


def advance(config, row, directory, grades_dir, servers, web, stop):
    """Move one candidate through every phase whose servers are online."""
    path = candidate_path(directory, row)
    candidate = load_json(path) if path.is_file() else {"question_id": row["question_id"], "attempt": row["attempt"], "phase": "score"}
    save = lambda value: save_json(path, value)
    episode = None
    try:
        while candidate["phase"] != "done" and ready(config, servers, candidate["phase"]) and not stop.is_set():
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
        usage["student_rollout_tokens"] += sum(len(t["response"]["choices"][0]["token_ids"]) for t in record["turns"])
        usage["judge_tokens"] += (((record.get("grade") or {}).get("response") or {}).get("usage") or {}).get("total_tokens", 0)


def count_scoring(usage, owner):
    scoring = owner.get("scoring_tokens") or {}
    usage["teacher_scoring_tokens"] += scoring.get("teacher", 0)
    usage["student_scoring_tokens"] += scoring.get("student", 0)


def steering_summary(directory):
    """Write candidates.jsonl (one row per failed trajectory) and summary.json."""
    directory = Path(directory)
    run = load_json(directory / "run.json")
    rows, statuses, usage, reasons, completed, accepted, unreasoned = [], Counter(), Counter(), Counter(), 0, 0, 0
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
        intervention = candidate.get("teacher_intervention")
        if intervention:
            entry["steered_turn"] = intervention["turn"]  # s*, or the next-ranked turn when s* was rejected
        rejections = candidate.get("teacher_rejected", [])
        usage["teacher_rejected_turns"] += len(rejections)
        reasons.update(r["reason"] for r in rejections)
        # Continuations whose first prompt lost the teacher's reasoning to the chat template.
        unreasoned += sum(bool(c["turns"]) and c["turns"][0].get("teacher_reasoning_retained") is False
                          for c in candidate.get("continuations", []))
        count_scoring(usage, candidate)
        count_usage(usage, [r.get("usage") for r in rejections] + ([intervention["response"].get("usage")] if intervention else []),
                    candidate.get("continuations", []))
        if candidate.get("phase") == "done":
            completed += 1
            accepted += candidate["validation"]["accepted"]
            entry.update(candidate["validation"])
        rows.append(entry)
    summary = {"failed_trajectories": len(rows), "completed": completed, "accepted": accepted,
               "acceptance_rate": accepted / completed if completed else None,
               "steering_complete": completed == len(rows), "statuses": dict(statuses),
               "teacher_rejections": dict(reasons), "continuations_without_teacher_reasoning": unreasoned,
               "usage": dict(usage), "updated_at_utc": utc_now()}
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
                        and ready(config, servers, phases[(row["question_id"], row["attempt"])])]
            if phases and not runnable:
                raise ValueError("The servers for the pending phases are not online: start `serve` (student, GPU 0) and "
                                 "`serve-teacher` (teacher and judge, GPU 1), then rerun with --resume")
            if servers.get("teacher") or servers.get("student"):
                web = WebTools(config["tools"], baseline / "tool_cache")
            save_provenance(directory, "steering", {
                "servers": {name: client.identity for name, client in servers.items() if client},
                "reader": web.identity if web else None, "tool_cache": str(baseline / "tool_cache")})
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

