"""Answer grading: the official BrowseComp grader (an LLM judge) plus a separate native-format check."""

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import UNFINISHED, Endpoint, attempt_key, episode_seed, frozen_episode, indexed_attempts, retry_files, model_api_key, utc_now, validate_config
from data import json_sha256, load_json, write_jsonl, save_json, save_provenance
from tools import InfrastructureError, request_with_retries


MODEL_FAILURES = {
    "response_length_limit", "unparsed_tool_call", "empty_final_answer", "tool_call_after_budget",
    "generated_token_budget_exhausted", "context_budget_exhausted", "assistant_turn_budget_exhausted",
}
# Tool observations that reject the call itself rather than report on the web: a format error by
# the model. They fail the format check here and keep a turn out of the SFT buffer (sft.py).
TOOL_FORMAT_ERRORS = {"invalid_arguments", "unknown_tool", "tool_budget_exhausted"}
# The official BrowseComp grader, verbatim: GRADER_TEMPLATE of browsecomp_eval.py in openai/simple-evals
# (MIT License, Copyright (c) 2024 OpenAI), which is also the judge prompt of Humanity's Last Exam.
# Every judge call uses it: collection grading, steering acceptance, the RL reward and evaluation.
# The raw string keeps the two "\%" exactly as upstream sends them.
GRADER_TEMPLATE = r"""Judge whether the following [response] to [question] is correct or not based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

Your judgement must be in the format and criteria specified below:

extracted_final_answer: The final exact answer extracted from the [response]. Put the extracted answer as 'None' if there is no exact, final answer to extract from the response.

[correct_answer]: {correct_answer}

reasoning: Explain why the extracted_final_answer is correct or incorrect based on [correct_answer], focusing only on if there are meaningful differences between [correct_answer] and the extracted_final_answer. Do not comment on any background to the problem, do not attempt to solve the problem, do not argue for any answer different than [correct_answer], focus only on whether the answers match.

correct: Answer 'yes' if extracted_final_answer matches the [correct_answer] given above, or is within a small margin of error for numerical problems. Answer 'no' otherwise, i.e. if there if there is any inconsistency, ambiguity, non-equivalency, or if the extracted answer is incorrect.


confidence: The extracted confidence score between 0|\%| and 100|\%| from [response]. Put 100 if there is no confidence score available."""
# The template's fields as structured output, as HLE's judge reads them (run_judge_results.py,
# ExtractedAnswer). The schema keeps the template's order, so the reasoning precedes the verdict.
JUDGE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"extracted_final_answer": {"type": "string"}, "reasoning": {"type": "string"},
                   "correct": {"type": "string", "enum": ["yes", "no"]}, "confidence": {"type": "integer"}},
    "required": ["extracted_final_answer", "reasoning", "correct", "confidence"],
}
JUDGE_RESPONSE_FORMAT = {"type": "json_schema", "json_schema": {"name": "grader_verdict", "strict": True, "schema": JUDGE_SCHEMA}}
# The scoring rule, recorded by grading runs and compared by evaluation reports.
SCORER = json_sha256([GRADER_TEMPLATE, JUDGE_SCHEMA, "final-content-parser-v2", sorted(MODEL_FAILURES)])


def reference_answer(task):
    answer = task["answer"]
    if not isinstance(answer, str) or not answer.strip():
        raise ValueError(f"Missing usable reference answer for {task['id']}")
    return answer


def judge_messages(question, correct_answer, response, template=GRADER_TEMPLATE):
    """The judge's chat: the filled grader template as one user message, with no system prompt
    (as simple-evals and HLE send it). `response` is the agent's final answer.

    Collection grading and the RL reward both build the judge request here, so a reward during RL
    means exactly what `correct` means in a grading run.
    """
    return [{"role": "user", "content": template.format(question=question, response=response, correct_answer=correct_answer)}]


def parse_verdict(choice):
    """The verdict in one chat-completion choice (a dict); ValueError if it is unusable.

    Only "yes" is correct. The template's 'None' (no final answer to extract) is recorded as None.
    """
    message = choice["message"]
    if choice["finish_reason"] != "stop" or message.get("refusal") or message.get("tool_calls"):
        raise ValueError("Judge refused or did not finish")
    fields = json.loads(message.get("content") or "")
    if (not isinstance(fields, dict) or set(fields) != set(JUDGE_SCHEMA["required"])
            or fields["correct"] not in ("yes", "no") or not isinstance(fields["extracted_final_answer"], str)
            or not isinstance(fields["reasoning"], str) or not fields["reasoning"].strip()
            or type(fields["confidence"]) is not int or not 0 <= fields["confidence"] <= 100):
        raise ValueError("Judge output does not have the grader's fields")
    answer = fields["extracted_final_answer"].strip()
    if answer in ("", "None") and fields["correct"] == "yes":
        raise ValueError("Positive verdict without an extracted final answer")
    return {"extracted_answer": None if answer in ("", "None") else answer, "reason": fields["reasoning"],
            "correct": fields["correct"] == "yes"}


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
            if error in TOOL_FORMAT_ERRORS:
                errors.append(error)
    return {"valid": not errors, "errors": sorted(set(errors))}


class Judge(Endpoint):
    def __init__(self, config):
        self.config = config
        super().__init__(config["judge"], config["judge"]["model"], model_api_key(config, "judge"))

    def evaluate(self, episode, template=GRADER_TEMPLATE):
        """Grade only the final answer against the reference; reasoning and evidence are not judged.

        `template` is the BrowseComp grader everywhere except the evaluation audit (`audit.py`).
        """
        settings = self.settings
        messages = judge_messages(episode["task"]["question"], reference_answer(episode["task"]), episode["final_answer"], template)
        thinking = {"enable_thinking": False}
        options = {"model": settings["served_model"], "messages": messages, "temperature": settings["temperature"],
                   "top_p": settings["top_p"], "max_tokens": settings["max_tokens"],
                   "seed": episode_seed(self.config["seed"], episode["question_id"], episode["attempt"], 0),
                   "response_format": JUDGE_RESPONSE_FORMAT,
                   "extra_body": {"top_k": settings["top_k"], "chat_template_kwargs": thinking}}
        result = {"status": "judge_error", "method": "judge", "request": options, "response": None}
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
    entries = []
    for row in indexed_attempts(baseline):
        entry = {k: row[k] for k in ("question_id", "attempt", "retry", "status")}
        key = attempt_key(entry["question_id"], entry["attempt"])
        entry["file"] = f"episodes/{key}-r{entry['retry']}.json.gz" if entry["retry"] is not None else None
        entry["episode_sha256"] = row.get("episode_sha256")
        entries.append(entry)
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
    correct = eligible = graded = format_valid = judge_tokens = 0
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
                judge_tokens += ((record.get("response") or {}).get("usage") or {}).get("total_tokens", 0)
                correct += record["verdict"]["correct"]
                format_valid += record["format"]["valid"]
                row.update(correct=record["verdict"]["correct"], grade_file=path.relative_to(directory).as_posix(),
                           task_reward=record["task_reward"], scorer_sha256=record.get("scorer_sha256"),
                           episode_sha256=entry["episode_sha256"])
                if not row["correct"]:
                    failed.append(row)
        statuses[row["status"]] += 1
        rows.append(row)
    summary = {"failed_index_sha256": json_sha256(failed), "judge_tokens": judge_tokens, "planned_attempts": len(rows), "eligible_attempts": eligible, "graded_attempts": graded,
               "statuses": dict(statuses), "correct": correct, "incorrect": graded - correct, "format_valid": format_valid,
               "accuracy": correct / eligible if eligible and graded == eligible else None,
               "caught_up": graded == eligible, "grading_complete": graded == len(rows), "failed_trajectory_count": len(failed), "updated_at_utc": utc_now()}
    for name, records in (("index.jsonl", rows), ("failed_trajectories.jsonl", failed)):
        write_jsonl(directory / name, records)
    save_json(directory / "summary.json", summary)
    return summary


def grading_plan(config, baseline):
    validate_config(config)
    statuses = Counter(entry["status"] for entry in baseline_entries(baseline))
    return {"source_run": str(baseline), "statuses": dict(statuses), "judge_requests": statuses["answered"],
            "judge": config["judge"]["base_url"], "workers": config["grading"]["workers"]}


def grade_run(config, source, directory):
    """Grade the latest retry of every finished baseline attempt not graded yet (a new run, or the one at `directory`)."""
    from filelock import FileLock

    validate_config(config)
    source, directory = Path(source).resolve(), Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".grading.lock"), timeout=0):
        if not (directory / "run.json").is_file():
            (directory / "records").mkdir(exist_ok=True)
            save_json(directory / "config.json", config)
            save_json(directory / "run.json", {"stage": "grading", "created_at_utc": utc_now(),
                                               "source_run": os.path.relpath(source, directory)})
        saved_source = (directory / load_json(directory / "run.json")["source_run"]).resolve()
        if source != saved_source:
            raise ValueError(f"Grades belong to {saved_source}, got {source}")
        files = retry_files(directory / "records", "-g")
        jobs = [entry for entry in baseline_entries(source)
                if entry["status"] not in UNFINISHED and (latest_grade(directory, entry, files)[1] or {}).get("status") != "graded"]
        judge = Judge(config) if any(entry["status"] == "answered" for entry in jobs) else None
        save_provenance(directory, "grading", {"judge_server": judge.identity if judge else None,
                                               "scorer_sha256": SCORER})

        def grade_entry(entry):
            episode, digest = frozen_episode(source / entry["file"], entry)
            if digest != entry["episode_sha256"]:
                raise ValueError(f"Episode changed while grading {entry['file']}")
            result = grade(config, judge, episode)
            previous = files.get(attempt_key(entry["question_id"], entry["attempt"]))
            number = 1 + int(previous.name[:-8].rsplit("-g", 1)[1]) if previous else 0
            result.update(episode=entry, scorer_sha256=SCORER, created_at_utc=utc_now())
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
