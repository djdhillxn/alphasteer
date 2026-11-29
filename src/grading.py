"""Answer grading: an LLM judge for semantic equivalence plus a separate native-format check."""

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import UNFINISHED, Endpoint, attempt_key, episode_seed, latest_episode, retry_files, model_api_key, utc_now, validate_config
from data import json_sha256, load_json, save_bytes, save_json, save_provenance
from tools import InfrastructureError, request_with_retries


MODEL_FAILURES = {
    "response_length_limit", "unparsed_tool_call", "empty_final_answer", "tool_call_after_budget",
    "generated_token_budget_exhausted", "context_budget_exhausted", "assistant_turn_budget_exhausted",
}
# `reason` precedes `correct`, so the judge (thinking disabled) writes its comparison against the
# references before it commits to the boolean verdict.
JUDGE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"extracted_answer": {"type": ["string", "null"]},
                   "reason": {"type": "string"}, "correct": {"type": "boolean"}},
    "required": ["extracted_answer", "reason", "correct"],
}
JUDGE_RESPONSE_FORMAT = {"type": "json_schema", "json_schema": {"name": "answer_grade", "strict": True, "schema": JUDGE_SCHEMA}}


def scorer_identity(config):
    return json_sha256([config["grading"]["policy"], config["grading"]["system_prompt"], JUDGE_SCHEMA,
                        "final-content-v1", sorted(MODEL_FAILURES)])


def reference_answers(task):
    answers = task["answer"] if isinstance(task["answer"], list) else [task["answer"]]
    if not answers or any(not isinstance(answer, str) or not answer.strip() for answer in answers):
        raise ValueError(f"Missing usable reference answer for {task['id']}")
    return answers


def judge_messages(config, question, answers, candidate):
    """The judge's chat: the grading prompt, then the question, references and candidate as JSON data.

    Collection grading and the RL reward both build the judge request here, so a reward during RL
    means exactly what `correct` means in a grading run.
    """
    payload = {"question": question, "reference_answers": answers, "candidate_answer": candidate}
    return [{"role": "system", "content": config["grading"]["system_prompt"]},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]


def parse_verdict(choice):
    """The verdict in one chat-completion choice (a dict); ValueError if it is unusable."""
    message = choice["message"]
    if choice["finish_reason"] != "stop" or message.get("refusal") or message.get("tool_calls"):
        raise ValueError("Judge refused or did not finish")
    verdict = json.loads(message.get("content") or "")
    if (not isinstance(verdict, dict) or set(verdict) != set(JUDGE_SCHEMA["required"])
            or type(verdict["correct"]) is not bool or not str(verdict["reason"]).strip()
            or (verdict["correct"] and not (verdict["extracted_answer"] or "").strip())):
        raise ValueError("Judge output does not match the grading schema")
    return verdict


def format_assessment(episode):
    """Check the native chat/tool contract separately from factual correctness."""
    errors = []
    answer = episode.get("final_answer") or ""
    if episode["status"] != "answered" or not answer.strip():
        errors.append("no_completed_final_answer")
    if any(tag in answer for tag in ("<tool_call>", "</tool_call>", "<tool_response>", "<think>", "</think>", "<|im_start|>", "<|im_end|>")):
        errors.append("unparsed_control_tags_in_final_answer")
    messages = episode.get("messages", [])
    if (not messages or messages[-1].get("role") != "assistant" or messages[-1].get("tool_calls")
            or (messages[-1].get("content") or "").strip() != answer.strip()):
        errors.append("invalid_final_message")
    pending, seen = set(), set()
    for message in messages:
        if message.get("role") == "assistant":
            if pending:
                errors.append("missing_tool_response")
            for call in message.get("tool_calls") or []:
                if not call.get("id") or call["id"] in seen:
                    errors.append("invalid_tool_call_id")
                seen.add(call.get("id"))
                pending.add(call.get("id"))
                try:
                    arguments = call["function"]["arguments"]
                    if not isinstance(json.loads(arguments) if isinstance(arguments, str) else arguments, dict):
                        errors.append("invalid_tool_arguments")
                except (KeyError, ValueError, TypeError):
                    errors.append("invalid_tool_arguments")
        elif message.get("role") == "tool":
            if message.get("tool_call_id") not in pending:
                errors.append("unmatched_tool_response")
            pending.discard(message.get("tool_call_id"))
    if pending:
        errors.append("missing_tool_response")
    for turn in episode.get("turns", []):
        for result in turn.get("tool_results", []):
            error = (result.get("observation") or {}).get("error") if isinstance(result.get("observation"), dict) else None
            if error in {"invalid_arguments", "unknown_tool", "tool_budget_exhausted"}:
                errors.append(error)
    return {"valid": not errors, "errors": sorted(set(errors))}


class Judge(Endpoint):
    def __init__(self, config):
        self.config = config
        super().__init__(config["judge"], config["judge"]["model"], model_api_key(config, "judge"))

    def evaluate(self, episode):
        """Compare only the final answer with the references; reasoning and evidence are not the rubric."""
        settings = self.settings
        messages = judge_messages(self.config, episode["task"]["question"], reference_answers(episode["task"]),
                                  episode["final_answer"])
        thinking = {"enable_thinking": False}
        options = {"model": settings["served_model"], "messages": messages, "temperature": settings["temperature"],
                   "top_p": settings["top_p"], "max_tokens": settings["max_tokens"],
                   "seed": episode_seed(self.config["seed"], episode["question_id"], episode["attempt"], 0),
                   "response_format": JUDGE_RESPONSE_FORMAT,
                   "extra_body": {"top_k": settings["top_k"], "chat_template_kwargs": thinking}}
        result = {"status": "judge_error", "method": "semantic_judge", "request": options, "response": None}
        try:
            tokenized = request_with_retries("judge_tokenize", lambda: self.http.post(self.root_url + "/tokenize", json={
                "model": settings["served_model"], "messages": messages, "chat_template_kwargs": thinking,
                "add_generation_prompt": True}), self.retries)[0].json()
            if tokenized["count"] + settings["max_tokens"] > settings["max_model_len"]:
                result["error"] = {"service": "judge", "message": "Judge context limit exceeded; input was not truncated"}
                return result
            raw = request_with_retries("judge", lambda: self.client.chat.completions.create(**options), self.retries)[0].model_dump(mode="json")
            result["response"] = raw
            result.update(status="graded", verdict=parse_verdict(raw["choices"][0]))
        except InfrastructureError as error:
            result["error"] = error.details
        except (ValueError, KeyError, TypeError, IndexError) as error:
            # A malformed judge reply is never counted as an incorrect answer; it is retried.
            result["error"] = {"service": "judge", "message": "Invalid judge response", "error_type": type(error).__name__}
        return result


def grade(config, judge, episode):
    """Judge an answered episode; an episode without a final answer is incorrect without a judge call."""
    if episode["status"] == "answered":
        result = judge.evaluate(episode)
    else:
        result = {"status": "graded", "method": "no_final_answer", "request": None, "response": None,
                  "verdict": {"correct": False, "extracted_answer": None, "reason": "No completed final answer: " + episode["status"]}}
    result["format"] = format_assessment(episode)
    if result["status"] == "graded":
        result["task_reward"] = int(result["verdict"]["correct"]) + config["grading"]["format_reward_weight"] * int(result["format"]["valid"])
    return result


def baseline_entries(baseline):
    """The latest retry of every planned attempt in a baseline run."""
    baseline = Path(baseline)
    run = load_json(baseline / "run.json")
    files = retry_files(baseline / "episodes", "-r")
    entries = []
    for question_id in run["question_ids"]:
        for attempt in range(run["attempts"]):
            path, episode = latest_episode(baseline, question_id, attempt, files)
            entries.append({"question_id": question_id, "attempt": attempt,
                            "retry": episode["retry"] if episode else None,
                            "status": episode["status"] if episode else "pending",
                            "file": path.relative_to(baseline).as_posix() if path else None})
    return entries


def latest_grade(directory, entry, files=None):
    """The newest grade of this exact baseline retry (a re-run attempt needs a new grade)."""
    files = retry_files(Path(directory) / "records", "-g") if files is None else files
    path = files.get(attempt_key(entry["question_id"], entry["attempt"]))
    if path is None:
        return None, None
    record = load_json(path)
    return (path, record) if record["episode"] == entry else (None, None)


def grading_summary(directory):
    """Write index.jsonl, failed_trajectories.jsonl (input to steering), and summary.json."""
    directory = Path(directory)
    run = load_json(directory / "run.json")
    source = (directory / run["source_run"]).resolve()
    statuses, rows, failed = Counter(), [], []
    correct = eligible = graded = format_valid = 0
    files = retry_files(directory / "records", "-g")
    for entry in baseline_entries(source):
        row = {"question_id": entry["question_id"], "attempt": entry["attempt"], "retry": entry["retry"],
               "episode_file": (Path(run["source_run"]) / entry["file"]).as_posix() if entry["file"] else None}
        if entry["status"] in UNFINISHED:
            row.update(status="excluded", reason=entry["status"], correct=None)
        else:
            eligible += 1
            path, record = latest_grade(directory, entry, files)
            row.update(status=record["status"] if record else "pending", correct=None)
            if record and record["status"] == "graded":
                graded += 1
                correct += record["verdict"]["correct"]
                format_valid += record["format"]["valid"]
                row.update(correct=record["verdict"]["correct"], grade_file=path.relative_to(directory).as_posix(),
                           task_reward=record["task_reward"])
                if not row["correct"]:
                    failed.append(row)
        statuses[row["status"]] += 1
        rows.append(row)
    summary = {"planned_attempts": len(rows), "eligible_attempts": eligible, "graded_attempts": graded,
               "statuses": dict(statuses), "correct": correct, "incorrect": graded - correct, "format_valid": format_valid,
               "accuracy": correct / eligible if eligible and graded == eligible else None,
               "grading_complete": graded == eligible, "failed_trajectory_count": len(failed), "updated_at_utc": utc_now()}
    for name, records in (("index.jsonl", rows), ("failed_trajectories.jsonl", failed)):
        save_bytes(directory / name, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode())
    save_json(directory / "summary.json", summary)
    return summary


def grading_plan(config, baseline):
    validate_config(config)
    statuses = Counter(entry["status"] for entry in baseline_entries(baseline))
    return {"source_run": str(baseline), "statuses": dict(statuses), "judge_requests": statuses["answered"],
            "judge": config["judge"]["base_url"], "workers": config["grading"]["workers"]}


def grade_run(config, source, directory, resume):
    """Grade (or resume grading) the latest retry of every finished baseline attempt."""
    from filelock import FileLock

    validate_config(config)
    source, directory = Path(source).resolve(), Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=resume)
    with FileLock(str(directory / ".grading.lock"), timeout=0):
        if not (directory / "run.json").is_file():
            (directory / "records").mkdir(exist_ok=True)
            save_json(directory / "config.json", config)
            save_json(directory / "run.json", {"stage": "grading", "created_at_utc": utc_now(),
                                               "source_run": os.path.relpath(source, directory)})
        files = retry_files(directory / "records", "-g")
        jobs = [entry for entry in baseline_entries(source)
                if entry["status"] not in UNFINISHED and (latest_grade(directory, entry, files)[1] or {}).get("status") != "graded"]
        judge = Judge(config) if any(entry["status"] == "answered" for entry in jobs) else None
        save_provenance(directory, "grading", {"judge_server": judge.identity if judge else None,
                                               "scorer_sha256": scorer_identity(config)})

        def grade_entry(entry):
            result = grade(config, judge, load_json(source / entry["file"]))
            previous = files.get(attempt_key(entry["question_id"], entry["attempt"]))
            number = 1 + int(previous.name[:-8].rsplit("-g", 1)[1]) if previous else 0
            result.update(episode=entry, created_at_utc=utc_now())
            save_json(directory / "records" / f"{attempt_key(entry['question_id'], entry['attempt'])}-g{number}.json.gz", result)
            return entry, result["status"]

        try:
            with ThreadPoolExecutor(max_workers=config["grading"]["workers"]) as pool:
                for future in as_completed([pool.submit(grade_entry, entry) for entry in jobs]):
                    entry, status = future.result()
                    print(f"{entry['question_id']} attempt {entry['attempt']}: {status}", flush=True)
        finally:
            if judge is not None:
                judge.close()
        return grading_summary(directory)
