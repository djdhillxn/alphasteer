"""Reference-based grading with immutable trajectories and resumable judge records."""

import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlparse

from agent import ROOT, VLLM_VERSION, attempt_key, episode_seed, latest_episode, model_api_key, performance_server_options, server_environment, utc_now, validate_cuda_devices
from data import file_sha256, json_sha256, load_json, save_bytes, save_json, save_provenance
from tools import InfrastructureError, public_url, request_with_retries


MODEL_FAILURES = {
    "response_length_limit", "unparsed_tool_call", "empty_final_answer", "tool_call_after_budget",
    "generated_token_budget_exhausted", "context_budget_exhausted", "assistant_turn_budget_exhausted",
}
EXCLUDED_STATUSES = {"pending", "running", "interrupted", "infrastructure_error"}
# Order `reason` before `correct` in the JSON schema so that under `enable_thinking: False`
# the autoregressive judge generates its explicit comparison against `reference_answers`
# before sampling the boolean `correct` verdict token.
JUDGE_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {"extracted_answer": {"type": ["string", "null"]},
                   "reason": {"type": "string"}, "correct": {"type": "boolean"}},
    "required": ["extracted_answer", "reason", "correct"],
}


def validate_judge_config(config):
    settings, grading = config["judge"], config["grading"]
    if not re.fullmatch(r"[0-9a-f]{40}", settings["revision"]):
        raise ValueError("judge.revision must be a full model commit hash")
    endpoint = urlparse(settings["base_url"])
    if (not public_url(settings["base_url"]) or endpoint.path.rstrip("/") != "/v1"
            or endpoint.query or endpoint.fragment):
        raise ValueError("judge.base_url must end in /v1 without a query or fragment")
    for key in ("max_model_len", "max_tokens", "tensor_parallel_size", "max_num_seqs", "timeout_seconds"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"judge.{key} must be a positive integer")
    if type(settings["retries"]) is not int or settings["retries"] < 0:
        raise ValueError("judge.retries must be a nonnegative integer")
    if not 0 < settings["max_tokens"] < settings["max_model_len"]:
        raise ValueError("Reserve room for both the judge prompt and its output")
    if not (math.isfinite(settings["temperature"]) and settings["temperature"] >= 0
            and 0 < settings["top_p"] <= 1 and 0 < settings["gpu_memory_utilization"] < 1):
        raise ValueError("Invalid judge sampling or memory settings")
    if type(settings["top_k"]) is not int or settings["top_k"] < -1:
        raise ValueError("judge.top_k must be -1, 0, or positive")
    if grading["policy"] != "semantic_reference_v1" or grading["format_policy"] != "native_chat_v1":
        raise ValueError("Unsupported grading policy")
    if not grading["system_prompt"].strip() or not 0 <= grading["format_reward_weight"] <= 1:
        raise ValueError("Invalid grading prompt or format reward weight")
    # Older saved grading configurations have no worker count; they graded one answer at a time.
    if type(grading.get("workers", 1)) is not int or grading.get("workers", 1) < 1:
        raise ValueError("grading.workers must be a positive integer")
    validate_cuda_devices(settings, "judge")
    performance_server_options(settings)
    judge_shares_teacher_server(config)
    model_api_key(config, "judge")


def judge_shares_teacher_server(config):
    """Return True when the judge uses the teacher's vLLM server.

    One Qwen3-32B process then serves both roles: teacher scoring/intervention and answer
    grading. The teacher launcher is a superset of the judge launcher (it adds tool parsing
    and raw log-probabilities, which judge requests do not use), so `serve-judge` starts that
    same command. Sharing an endpoint with a different model or revision is a configuration
    error, not something to resolve silently.
    """
    teacher, judge = config.get("teacher"), config["judge"]
    if teacher is None or teacher["base_url"].rstrip("/") != judge["base_url"].rstrip("/"):
        return False
    for key in ("model", "revision", "served_model", "max_model_len", "dtype",
                "tensor_parallel_size", "gpu_memory_utilization", "max_num_seqs", "cuda_visible_devices"):
        if teacher.get(key) != judge.get(key):
            raise ValueError(f"teacher and judge share {judge['base_url']} but differ in {key}")
    if performance_server_options(teacher) != performance_server_options(judge):
        raise ValueError("A shared teacher/judge server requires matching max_num_batched_tokens")
    return True


def judge_server_command(config):
    validate_judge_config(config)
    settings = config["judge"]
    endpoint = urlparse(settings["base_url"])
    if endpoint.hostname not in ("127.0.0.1", "localhost") or endpoint.scheme != "http":
        raise ValueError("serve-judge requires a localhost HTTP endpoint")
    return [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", settings["model"], "--revision", settings["revision"],
        "--tokenizer-revision", settings["revision"], "--served-model-name", settings["served_model"],
        "--host", endpoint.hostname, "--port", str(endpoint.port or 80), "--dtype", settings["dtype"],
        "--tensor-parallel-size", str(settings["tensor_parallel_size"]),
        "--max-model-len", str(settings["max_model_len"]),
        "--gpu-memory-utilization", str(settings["gpu_memory_utilization"]),
        "--max-num-seqs", str(settings["max_num_seqs"]),
        "--reasoning-parser", "qwen3", "--generation-config", "vllm",
        # Judge prompts share the long grading system prompt; reuse its cached KV blocks.
        "--enable-prefix-caching",
    ] + performance_server_options(settings)


def serve_judge(config, dry_run=False):
    if judge_shares_teacher_server(config):
        # Function-local import avoids the grading/steering module dependency cycle.
        from steering import serve_teacher

        return serve_teacher(config, dry_run)
    command = judge_server_command(config)
    key = model_api_key(config, "judge")
    devices = config["judge"].get("cuda_visible_devices")
    prefix = f"CUDA_VISIBLE_DEVICES={devices} " if devices is not None else ""
    if dry_run:
        print(prefix + "VLLM_USE_FLASHINFER_SAMPLER=0 " + shlex.join(command))
        return
    from importlib.metadata import version

    if sys.platform != "linux" or version("vllm").split("+", 1)[0] != VLLM_VERSION:
        raise ValueError("Use Linux and the pinned requirements-gpu.txt environment")
    subprocess.run(command, env=server_environment(config["judge"], key), check=True)


def reference_answers(task):
    answers = task["answer"] if isinstance(task["answer"], list) else [task["answer"]]
    if not answers or any(not isinstance(answer, str) or not answer.strip() for answer in answers):
        raise ValueError(f"Missing usable reference answer for {task['id']}")
    return answers


def source_snapshot(directory):
    """Select the latest retry of every planned attempt without copying trajectories."""
    directory = Path(directory)
    run = load_json(directory / "run.json")
    config = load_json(directory / "config.json")
    if run.get("stage") != "baseline":
        raise ValueError("Grade a baseline run containing saved inputs and episodes")
    if file_sha256(directory / "inputs.jsonl") != run["inputs_sha256"]:
        raise ValueError("Baseline inputs checksum mismatch")
    if json_sha256(config) != run["config_sha256"]:
        raise ValueError("Baseline configuration checksum mismatch")
    for name, digest in run["source_sha256"].items():
        if Path(name).name != name or file_sha256(directory / "source" / name) != digest:
            raise ValueError("Baseline source snapshot checksum mismatch")
    tasks = [json.loads(line) for line in (directory / "inputs.jsonl").read_text().splitlines()]
    if ([task["id"] for task in tasks] != run["question_ids"]
            or len({task["id"] for task in tasks}) != len(tasks)):
        raise ValueError("Baseline question selection differs from saved inputs")
    if type(run["attempts"]) is not int or run["attempts"] < 1:
        raise ValueError("Baseline attempts must be a positive integer")
    entries = []
    for task in tasks:
        if not isinstance(task["question"], str) or not task["question"].strip():
            raise ValueError("Missing question text")
        reference_answers(task)
        for attempt in range(run["attempts"]):
            path, episode = latest_episode(directory, task["id"], attempt)
            status = episode["status"] if episode else "pending"
            if status not in MODEL_FAILURES | EXCLUDED_STATUSES | {"answered"}:
                raise ValueError(f"Unknown episode status: {status}")
            if episode and (episode["task"] != task or episode["question_id"] != task["id"]
                            or episode["attempt"] != attempt):
                raise ValueError("Episode task or attempt differs from saved inputs")
            if episode and status == "answered" and not (episode.get("final_answer") or "").strip():
                raise ValueError("Answered episode has no final answer")
            entries.append({"question_id": task["id"], "attempt": attempt,
                            "retry": episode["retry"] if episode else None, "status": status,
                            "file": path.relative_to(directory).as_posix() if path else None,
                            "sha256": file_sha256(path) if path else None,
                            "task_sha256": json_sha256(task)})
    return {"run_sha256": file_sha256(directory / "run.json"),
            "inputs_sha256": run["inputs_sha256"], "config_sha256": run["config_sha256"],
            "dataset": config["data"], "episodes": entries}


def grading_plan(config, directory):
    validate_judge_config(config)
    snapshot = source_snapshot(directory)
    statuses = Counter(entry["status"] for entry in snapshot["episodes"])
    return {"source_run": str(directory), "dataset": snapshot["dataset"],
            "workers": config["grading"].get("workers", 1),
            "question_ids": list(dict.fromkeys(e["question_id"] for e in snapshot["episodes"])),
            "statuses": dict(statuses), "judge_requests": statuses["answered"],
            "deterministic_no_answer_failures": sum(statuses[s] for s in MODEL_FAILURES),
            "excluded_attempts": sum(statuses[s] for s in EXCLUDED_STATUSES),
            "judge": config["judge"], "policy": config["grading"]["policy"]}


def format_assessment(episode):
    """Score the native chat/tool contract separately from factual correctness."""
    errors = []
    answer = episode.get("final_answer") or ""
    if episode["status"] != "answered" or not answer.strip():
        errors.append("no_completed_final_answer")
    if any(tag in answer for tag in ("<tool_call>", "</tool_call>", "<tool_response>", "<think>", "</think>", "<|im_start|>", "<|im_end|>")):
        errors.append("unparsed_control_tags_in_final_answer")
    messages = episode.get("messages", [])
    if (not messages or messages[-1].get("role") != "assistant"
            or (messages[-1].get("content") or "").strip() != answer.strip()
            or messages[-1].get("tool_calls")):
        errors.append("invalid_final_message")
    pending, seen = set(), set()
    for message in messages:
        if message.get("role") == "assistant":
            if pending:
                errors.append("missing_tool_response")
            for call in message.get("tool_calls") or []:
                call_id = call.get("id")
                if not call_id or call_id in seen:
                    errors.append("invalid_tool_call_id")
                seen.add(call_id)
                pending.add(call_id)
                try:
                    arguments = call["function"]["arguments"]
                    arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
                    if not isinstance(arguments, dict):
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
            observation = result.get("observation")
            if isinstance(observation, dict) and observation.get("error") in {
                "invalid_arguments", "unknown_tool", "tool_budget_exhausted"
            }:
                errors.append(observation["error"])
    return {"valid": not errors, "errors": sorted(set(errors)), "policy": "native_chat_v1"}


class Judge:
    def __init__(self, config):
        import httpx
        from openai import OpenAI

        self.config = config
        self.settings = config["judge"]
        base = self.settings["base_url"].rstrip("/")
        key = model_api_key(config, "judge") or "EMPTY"
        self.http = httpx.Client(headers={"Authorization": "Bearer " + key}, timeout=self.settings["timeout_seconds"])
        self.client = OpenAI(base_url=base, api_key=key, timeout=self.settings["timeout_seconds"], max_retries=0)
        self.root_url = base[:-3]
        try:
            version, _ = request_with_retries("judge", lambda: self.http.get(self.root_url + "/version"), self.settings["retries"])
            version = version.json()["version"]
            models, _ = request_with_retries("judge", lambda: self.client.models.list(), self.settings["retries"])
            match = next((m.model_dump(mode="json") for m in models.data if m.id == self.settings["served_model"]), None)
            if (version.split("+", 1)[0] != VLLM_VERSION or not match
                    or match.get("root") != self.settings["model"]
                    or match.get("max_model_len") != self.settings["max_model_len"]):
                raise ValueError("Judge server differs from configuration; launch it with serve-judge")
            # /models identifies the repository, not its weights' revision. The pinned launcher supplies that revision.
            self.identity = {"version": version, "model": {k: match[k] for k in ("id", "root", "max_model_len")},
                             "requested_model_revision": self.settings["revision"]}
        except BaseException:
            self.close()
            raise

    def close(self):
        self.client.close()
        self.http.close()

    def evaluate(self, episode):
        settings = self.settings
        # Only the final answer goes to the judge. Hidden reasoning and retrieved answer leaks do not become its rubric.
        payload = {"question": episode["task"]["question"], "reference_answers": reference_answers(episode["task"]),
                   "candidate_answer": episode["final_answer"]}
        messages = [{"role": "system", "content": self.config["grading"]["system_prompt"]},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        options = {"model": settings["served_model"], "messages": messages,
                   "temperature": settings["temperature"], "top_p": settings["top_p"],
                   "max_tokens": settings["max_tokens"],
                   "seed": episode_seed(self.config["seed"], episode["question_id"], episode["attempt"], 0),
                   "response_format": {"type": "json_schema", "json_schema": {
                       "name": "answer_grade", "strict": True, "schema": JUDGE_SCHEMA}},
                   "extra_body": {"top_k": settings["top_k"], "chat_template_kwargs": {"enable_thinking": False}}}
        result = {"status": "judge_error", "method": "semantic_judge", "request": options, "response": None}
        try:
            tokenized, attempts = request_with_retries("judge_tokenize", lambda: self.http.post(
                self.root_url + "/tokenize", json={"model": settings["served_model"], "messages": messages,
                    "chat_template_kwargs": {"enable_thinking": False}, "add_generation_prompt": True},
            ), settings["retries"])
            result["tokenization_attempts"] = attempts
            count = tokenized.json()["count"]
            if type(count) is not int or count < 1:
                raise ValueError("Invalid judge prompt token count")
            result["prompt_tokens"] = count
            if count + settings["max_tokens"] > settings["max_model_len"]:
                result["error"] = {"service": "judge", "message": "Judge context limit exceeded; input was not truncated"}
                return result
            response, attempts = request_with_retries("judge", lambda: self.client.chat.completions.create(**options), settings["retries"])
            raw = response.model_dump(mode="json")
            result.update(response=raw, generation_attempts=attempts)
            choice = raw["choices"][0]
            if (choice["finish_reason"] != "stop" or choice["message"].get("refusal")
                    or choice["message"].get("tool_calls")):
                raise ValueError("Judge refused or did not finish normally")
            verdict = json.loads(choice["message"].get("content") or "")
            if (not isinstance(verdict, dict) or set(verdict) != set(JUDGE_SCHEMA["required"])
                    or type(verdict["correct"]) is not bool or not isinstance(verdict["reason"], str)
                    or not verdict["reason"].strip()
                    or (verdict["extracted_answer"] is not None and not isinstance(verdict["extracted_answer"], str))
                    or (verdict["correct"] and not (verdict["extracted_answer"] or "").strip())):
                raise ValueError("Judge output does not match the grading schema")
            result.update(status="graded", verdict=verdict)
        except InfrastructureError as error:
            result["error"] = error.details
        except (ValueError, KeyError, TypeError, IndexError) as error:
            # Preserve the raw completion for diagnosis. A parsing failure is never an incorrect student label.
            result["error"] = {"service": "judge", "message": "Invalid judge response", "error_type": type(error).__name__}
        return result


def latest_grade(directory, entry):
    paths = list((Path(directory) / "records").glob(attempt_key(entry["question_id"], entry["attempt"]) + "-g*.json.gz"))
    if not paths:
        return None, None
    path = max(paths, key=lambda p: int(p.name.rsplit("-g", 1)[1].split(".")[0]))
    record = load_json(path)
    if record["episode"] != entry:
        raise ValueError("Grade refers to a different trajectory snapshot")
    return path, record


def grading_summary(directory):
    from filelock import FileLock

    directory = Path(directory)
    if not (directory / "run.json").is_file():
        raise ValueError("Supply an existing grading directory")
    with FileLock(str(directory / ".grading.lock"), timeout=0):
        return _grading_summary(directory)


def _grading_summary(directory):
    """Publish references only while their source snapshot still matches the graded data."""
    directory = Path(directory)
    run = load_json(directory / "run.json")
    if run.get("stage") != "grading":
        raise ValueError("Supply a grading run, not a baseline run")
    source = (directory / run["source_run"]).resolve()
    current_source = source_snapshot(source)
    if current_source != run["source"]:
        run["source"] = current_source
        save_json(directory / "run.json", run)
    if json_sha256(load_json(directory / "config.json")) != run["config_sha256"]:
        raise ValueError("Grading configuration checksum mismatch")
    for name, digest in run["source_sha256"].items():
        if Path(name).name != name or file_sha256(directory / "source" / name) != digest:
            raise ValueError("Grading source snapshot checksum mismatch")
    statuses, rows, failed = Counter(), [], []
    student_usage, judge_usage = Counter(), Counter()
    correct, eligible, completed, format_valid = 0, 0, 0, 0
    for entry in run["source"]["episodes"]:
        if entry["file"]:
            episode = load_json(source / entry["file"])
            for key in ("generated_tokens", "tool_calls", "search_queries"):
                student_usage[key] += episode[key]
            for turn in episode["turns"]:
                student_usage["prompt_tokens"] += (turn.get("response", {}).get("usage") or {}).get("prompt_tokens", 0)
        row = {"question_id": entry["question_id"], "attempt": entry["attempt"], "retry": entry["retry"],
               "episode_file": (Path(run["source_run"]) / entry["file"]).as_posix() if entry["file"] else None,
               "episode_sha256": entry["sha256"]}
        if entry["status"] in EXCLUDED_STATUSES:
            row.update(status="excluded", reason=entry["status"], correct=None)
        else:
            eligible += 1
            path, record = latest_grade(directory, entry)
            row.update(status=record["status"] if record else "pending", correct=None)
            if record:
                row.update(grade_file=path.relative_to(directory).as_posix(), grade_sha256=file_sha256(path),
                           format_valid=record["format"]["valid"], task_reward=record.get("task_reward"))
            if record and record["status"] == "graded":
                completed += 1
                correct += int(record["verdict"]["correct"])
                format_valid += int(record["format"]["valid"])
                row["correct"] = record["verdict"]["correct"]
                if not row["correct"]:
                    failed.append(row)
        statuses[row["status"]] += 1
        rows.append(row)
    # Count old judge retries too: failed or malformed responses can still consume tokens.
    for path in (directory / "records").glob("*.json.gz"):
        record = load_json(path)
        judge_usage["records"] += 1
        response = record.get("response")
        if response:
            usage = response.get("usage") or {}
            judge_usage["responses"] += 1
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                judge_usage[key] += usage.get(key) or 0
            judge_usage["responses_without_usage"] += int(not usage)
    summary = {"planned_attempts": len(rows), "eligible_attempts": eligible, "graded_attempts": completed,
               "statuses": dict(statuses), "correct": correct, "incorrect": completed - correct,
               "format_valid": format_valid, "accuracy_graded": correct / completed if completed else None,
               "accuracy": correct / eligible if eligible and completed == eligible else None,
               "grading_complete": completed == eligible, "collection_complete": not statuses["excluded"],
               "failed_trajectory_count": len(failed), "student_usage_latest_attempts": dict(student_usage),
               "judge_usage_all_retries": dict(judge_usage), "updated_at_utc": utc_now()}
    for name, records in (("index.jsonl", rows), ("failed_trajectories.jsonl", failed)):
        save_bytes(directory / name, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode())
    save_json(directory / "summary.json", summary)
    return summary


def grade_run(config, source, directory, resume, environment):
    from filelock import FileLock

    validate_judge_config(config)
    source, directory = Path(source).resolve(), Path(directory).resolve()
    if directory == source or source in directory.parents:
        raise ValueError("Keep grading output outside the original baseline directory")
    snapshot = source_snapshot(source)
    hashes = {p.name: file_sha256(p) for p in sorted((ROOT / "src").glob("*.py"))}
    if not resume:
        directory.mkdir(parents=True, exist_ok=False)
    elif not (directory / "run.json").is_file():
        raise ValueError("Resume requires an existing grading run")
    with FileLock(str(directory / ".grading.lock"), timeout=0):
        if resume:
            run = load_json(directory / "run.json")
            if run.get("stage") != "grading" or run["config_sha256"] != json_sha256(config):
                raise ValueError("Grading configuration changed; use a new grading directory")
            if (directory / run["source_run"]).resolve() != source:
                raise ValueError("Source run path changed; move baseline and grading folders together")
            if run["source"] != snapshot or run["source_sha256"] != hashes:
                for name in hashes:
                    shutil.copyfile(ROOT / "src" / name, directory / "source" / name)
                run["source"] = snapshot
                run["source_sha256"] = hashes
                save_json(directory / "run.json", run)
                save_provenance(directory, environment)
        else:
            (directory / "records").mkdir()
            (directory / "source").mkdir()
            for name in hashes:
                shutil.copyfile(ROOT / "src" / name, directory / "source" / name)
            save_json(directory / "config.json", config)
            save_json(directory / "environment.json", environment)
            save_provenance(directory, environment)
            run = {"schema_version": 1, "stage": "grading", "created_at_utc": utc_now(),
                   "source_run": os.path.relpath(source, directory), "source": snapshot,
                   "config_sha256": json_sha256(config), "source_sha256": hashes, "judge_server": None}
            save_json(directory / "run.json", run)
        judge = None
        try:
            jobs = []
            for entry in snapshot["episodes"]:
                if entry["status"] in EXCLUDED_STATUSES:
                    continue
                _, previous = latest_grade(directory, entry)
                if previous and previous["status"] == "graded":
                    continue
                jobs.append((entry, previous))
            # Connect once, before any worker starts, and only if some answer needs the judge.
            if any(entry["status"] == "answered" for entry, _ in jobs):
                judge = Judge(config)
                if run["judge_server"] is not None and run["judge_server"] != judge.identity:
                    raise ValueError("Judge server identity changed")
                run["judge_server"] = judge.identity
                save_json(directory / "run.json", run)

            def grade_entry(entry, previous):
                """Grade one attempt and write its own record file.

                Each attempt has an independent request, seed, and output path, so attempts can
                be graded concurrently. vLLM batches the concurrent requests on the GPU; the
                temperature-0 rubric, prompt, and schema are the same as sequential grading.
                """
                path = source / entry["file"]
                if file_sha256(path) != entry["sha256"]:
                    raise ValueError("Trajectory changed while grading")
                episode = load_json(path)
                if entry["status"] == "answered":
                    result = judge.evaluate(episode)
                else:
                    # Completed model failures have no submitted answer. Never grade an unfinished thought as an answer.
                    result = {"status": "graded", "method": "no_final_answer", "request": None, "response": None,
                              "verdict": {"correct": False, "extracted_answer": None,
                                          "reason": "No completed final answer: " + entry["status"]}}
                result.update(episode=entry, format=format_assessment(episode),
                              grade_retry=previous["grade_retry"] + 1 if previous else 0, created_at_utc=utc_now())
                if result["status"] == "graded":
                    result["task_reward"] = int(result["verdict"]["correct"]) + config["grading"]["format_reward_weight"] * int(result["format"]["valid"])
                output = directory / "records" / f"{attempt_key(entry['question_id'], entry['attempt'])}-g{result['grade_retry']}.json.gz"
                save_json(output, result)
                return entry, result

            pool = ThreadPoolExecutor(max_workers=config["grading"].get("workers", 1))
            try:
                futures = [pool.submit(grade_entry, entry, previous) for entry, previous in jobs]
                for future in as_completed(futures):
                    entry, result = future.result()
                    print(f"{entry['question_id']} attempt {entry['attempt']}: {result['status']}", flush=True)
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
        finally:
            if judge is not None:
                judge.close()
            summary = _grading_summary(directory)
        return summary
