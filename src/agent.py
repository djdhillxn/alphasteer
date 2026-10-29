"""Resumable Qwen search episodes through vLLM's native chat/tool interface."""

import hashlib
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
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from data import file_sha256, json_sha256, load_dataset, load_frames, load_json, save_bytes, save_json, save_provenance
from tools import InfrastructureError, REQUIRED_ENV, TOOL_SCHEMAS, WebTools, public_url, request_with_retries, tool_environment


ROOT = Path(__file__).resolve().parents[1]
VLLM_VERSION = "0.24.0"
RETRY_STATUSES = {"running", "interrupted", "infrastructure_error"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def validate_config(config):
    settings, baseline, tools = config["inference"], config["baseline"], config["tools"]
    if not re.fullmatch(r"[0-9a-f]{40}", config["models"]["student_revision"]):
        raise ValueError("models.student_revision must be a full commit hash")
    if not public_url(settings["base_url"]) or not settings["base_url"].rstrip("/").endswith("/v1"):
        raise ValueError("inference.base_url must be an HTTP(S) URL ending in /v1")
    if urlparse(settings["base_url"]).query:
        raise ValueError("inference.base_url must not contain query parameters")
    for section, keys in (
        (settings, ("max_model_len", "max_tokens_per_turn", "max_generated_tokens", "max_tool_calls",
                    "max_assistant_turns", "tensor_parallel_size", "max_num_seqs", "timeout_seconds")),
        (baseline, ("limit", "attempts", "workers")),
        (tools, ("search_results", "max_queries", "reader_max_tokens", "reader_chunk_tokens",
                 "search_timeout_seconds", "browse_timeout_seconds")),
    ):
        if any(type(section[key]) is not int or section[key] < 1 for key in keys):
            raise ValueError("Counts, limits, and timeouts must be positive integers")
    if type(baseline["offset"]) is not int or baseline["offset"] < 0:
        raise ValueError("baseline.offset must be a nonnegative integer")
    if type(tools["retries"]) is not int or tools["retries"] < 0:
        raise ValueError("tools.retries must be a nonnegative integer")
    if not 0 <= tools["reader_overlap_tokens"] < tools["reader_chunk_tokens"]:
        raise ValueError("Reader overlap must be smaller than its chunk size")
    if not (0 < settings["top_p"] <= 1 and settings["temperature"] >= 0
            and 0 < settings["gpu_memory_utilization"] < 1):
        raise ValueError("Invalid sampling or GPU memory settings")
    if type(settings["top_k"]) is not int or settings["top_k"] < -1:
        raise ValueError("inference.top_k must be -1, 0, or a positive integer")
    if not all(public_url(tools[key]) for key in ("search_url", "jina_url")):
        raise ValueError("Search and Jina endpoints must be HTTP(S) URLs")
    validate_cuda_devices(settings, "inference")
    performance_server_options(settings)


def validate_cuda_devices(settings, section):
    """Check the optional GPU pinning of one vLLM server.

    `cuda_visible_devices` is a comma-separated list of physical GPU indices such as "0" or
    "0,1", or null to inherit the shell's CUDA_VISIBLE_DEVICES. Pinning lets the 32B
    teacher/judge and the 4B student occupy separate GPUs of one VM, so every steering phase
    runs in a single command instead of stopping one server to start the other. Tensor
    parallelism needs at least as many visible GPUs as shards.
    """
    devices = settings.get("cuda_visible_devices")
    if devices is None:
        return
    if not isinstance(devices, str) or not re.fullmatch(r"\d+(,\d+)*", devices):
        raise ValueError(f"{section}.cuda_visible_devices must be null or a list such as \"0\" or \"0,1\"")
    if len(devices.split(",")) < settings["tensor_parallel_size"]:
        raise ValueError(f"{section}.cuda_visible_devices exposes fewer GPUs than tensor_parallel_size")
    if len(set(devices.split(","))) != len(devices.split(",")):
        raise ValueError(f"{section}.cuda_visible_devices must contain distinct GPU indices")


def performance_server_options(settings):
    """Keep the throughput controls consistent across the three serving entry points.

    Chunking schedules a long prefill across iterations without shortening its prompt.
    BF16 weights and the automatic (model dtype) KV cache retain the existing precision.
    The token budget controls work per scheduler iteration, not the context/output budget.
    Missing settings preserve compatibility with saved configurations from earlier runs.
    """
    budget = settings.get("max_num_batched_tokens", 8192)
    if type(budget) is not int or budget < settings["max_num_seqs"]:
        raise ValueError("max_num_batched_tokens must be an integer at least max_num_seqs")
    return ["--enable-chunked-prefill", "--max-num-batched-tokens", str(budget),
            "--kv-cache-dtype", "auto"]


def model_api_key(config, role):
    """Resolve authentication consistently when teacher and judge share one server.

    A single server has one credential. Either role's environment variable can supply it;
    conflicting values are rejected before requests or server startup. Secrets remain in
    memory and the process environment, outside saved configurations and dry-run output.
    """
    key = os.environ.get(role.upper() + "_API_KEY")
    teacher, judge = config.get("teacher"), config.get("judge")
    if (role in ("teacher", "judge") and teacher and judge
            and teacher["base_url"].rstrip("/") == judge["base_url"].rstrip("/")):
        other = os.environ.get("JUDGE_API_KEY" if role == "teacher" else "TEACHER_API_KEY")
        if key and other and key != other:
            raise ValueError("A shared teacher/judge server requires matching TEACHER_API_KEY and JUDGE_API_KEY, or only one set")
        key = key or other
    return key


def server_environment(settings, api_key):
    """Build the environment for a local vLLM server process.

    The configured GPU list overrides an inherited CUDA_VISIBLE_DEVICES so that the saved
    configuration, not shell state, records where each model ran. FlashInfer's optional
    top-k/top-p sampler stays disabled by default because its warmup needs nvcc (see GCP.md);
    vLLM then uses its other GPU sampler with the same sampling parameters.
    """
    environment = os.environ.copy()
    environment.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    if settings.get("cuda_visible_devices") is not None:
        environment["CUDA_VISIBLE_DEVICES"] = settings["cuda_visible_devices"]
    if api_key:
        environment["VLLM_API_KEY"] = api_key
    else:
        environment.pop("VLLM_API_KEY", None)
    return environment


def server_command(config):
    validate_config(config)
    settings = config["inference"]
    endpoint = urlparse(settings["base_url"])
    if endpoint.hostname not in ("127.0.0.1", "localhost") or endpoint.scheme != "http":
        raise ValueError("The local serve command expects an http://127.0.0.1:PORT/v1 base URL")
    return [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", config["models"]["student"], "--revision", config["models"]["student_revision"],
        "--tokenizer-revision", config["models"]["student_revision"],
        "--served-model-name", settings["served_model"], "--host", endpoint.hostname,
        "--port", str(endpoint.port or 80), "--dtype", settings["dtype"],
        "--tensor-parallel-size", str(settings["tensor_parallel_size"]),
        "--max-model-len", str(settings["max_model_len"]),
        "--gpu-memory-utilization", str(settings["gpu_memory_utilization"]),
        "--max-num-seqs", str(settings["max_num_seqs"]),
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--reasoning-parser", "qwen3",
        "--generation-config", "vllm", "--logprobs-mode", "raw_logprobs",
        # Every agent turn resends the whole conversation. Prefix caching reuses the KV blocks
        # of the unchanged history, so only the newest assistant/tool tokens are prefilled.
        # It is vLLM V1's default; stating it keeps the saved command explicit. Cached blocks
        # hold the same keys/values, so prompts, sampling, and budgets are unchanged.
        "--enable-prefix-caching",
    ] + performance_server_options(settings)


def serve(config, dry_run=False):
    command = server_command(config)
    key = model_api_key(config, "student")
    devices = config["inference"].get("cuda_visible_devices")
    prefix = f"CUDA_VISIBLE_DEVICES={devices} " if devices is not None else ""
    if dry_run:
        print(prefix + "VLLM_USE_FLASHINFER_SAMPLER=0 " + shlex.join(command))
        return
    from importlib.metadata import version

    # CUDA wheel metadata can append a local build suffix such as +cu129.
    if sys.platform != "linux" or version("vllm").split("+", 1)[0] != VLLM_VERSION:
        raise ValueError("Use Linux and the pinned requirements-gpu.txt environment")
    subprocess.run(command, env=server_environment(config["inference"], key), check=True)


def selected_records(config):
    name = config["data"]["name"]
    if name not in ("frames", "deepforge"):
        raise ValueError("Collection supports FRAMES and DeepForge; BrowseComp/GAIA currently support download and inspection")
    if name == "deepforge" and config["data"].get("split", "train") != "train":
        raise ValueError("DeepForge collection requires the strict-English SSPO-stratified train split")
    records, manifest = load_dataset(config["data"], ROOT / config["data"]["directory"], config["data"].get("split"))
    start, count = config["baseline"]["offset"], config["baseline"]["limit"]
    if start >= len(records) or start + count > len(records):
        raise ValueError(f"Requested subset exceeds the {len(records)} downloaded questions")
    return records[start:start + count], manifest


def plan(config):
    validate_config(config)
    records, _ = selected_records(config)
    result = {
        "student": config["models"]["student"], "revision": config["models"]["student_revision"],
        "dataset": config["data"]["name"], "split": config["data"].get("split"),
        "question_ids": [record["id"] for record in records],
        "attempts_per_question": config["baseline"]["attempts"], "workers": config["baseline"]["workers"],
        "endpoint": config["inference"]["base_url"],
        "required_environment": {name: bool(os.environ.get(name)) for name in REQUIRED_ENV},
        "tools": [tool["function"]["name"] for tool in TOOL_SCHEMAS],
    }
    if records and "depth" in records[0]:
        depths = Counter(record["depth"] for record in records)
        result["depth_counts"] = {str(depth): depths[depth] for depth in sorted(depths)}
    return result


class Student:
    def __init__(self, config, directory):
        import httpx
        from huggingface_hub import snapshot_download
        from openai import OpenAI
        from tokenizers import Tokenizer

        self.config = config
        self.settings = config["inference"]
        self.retries = config["tools"]["retries"]
        base = self.settings["base_url"].rstrip("/")
        key = model_api_key(config, "student") or "EMPTY"
        self.http = httpx.Client(headers={"Authorization": "Bearer " + key}, timeout=self.settings["timeout_seconds"])
        self.root_url = base[:-3]
        self.client = OpenAI(base_url=base, api_key=key, timeout=self.settings["timeout_seconds"], max_retries=0)
        response, _ = request_with_retries("student", lambda: self.http.get(self.root_url + "/version"), self.retries)
        self.server = {"version": response.json()["version"]}
        if self.server["version"].split("+", 1)[0] != VLLM_VERSION:
            raise ValueError(f"Expected vLLM {VLLM_VERSION}; start the server using our serve command")
        models, _ = request_with_retries("student", lambda: self.client.models.list(), self.retries)
        matches = [model.model_dump(mode="json") for model in models.data if model.id == self.settings["served_model"]]
        # RL serves a fine-tuned local export of the same architecture/tokenizer;
        # its server root is that directory rather than the Hub repository.
        expected_root = config["models"].get("student_served_root") or config["models"]["student"]
        if not matches or matches[0].get("root") != expected_root:
            raise ValueError("The running server does not expose the configured student model")
        # Server restart timestamps and permission IDs are not model identity.
        self.server["model"] = {key: matches[0].get(key) for key in ("id", "root", "max_model_len")}

        # Save only tokenizer/configuration files; model weights stay in the cluster's HF cache.
        tokenizer_dir = Path(directory) / "tokenizer"
        snapshot_download(
            repo_id=config["models"]["student"], revision=config["models"]["student_revision"],
            allow_patterns=["tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                            "config.json", "generation_config.json", "special_tokens_map.json"],
            local_dir=tokenizer_dir,
        )
        self.tokenizer = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
        self.server["tokenizer_files"] = {
            path.name: file_sha256(path) for path in tokenizer_dir.iterdir() if path.is_file()
        }
        self.server["requested_model_revision"] = config["models"]["student_revision"]

    def close(self):
        self.client.close()
        self.http.close()

    def generate(self, messages, seed, remaining_tokens, final_turn, required_reasoning=None):
        template = {"enable_thinking": self.settings["enable_thinking"]}
        prompt_request = {"model": self.settings["served_model"], "messages": messages,
                          "tools": TOOL_SCHEMAS, "chat_template_kwargs": template, "add_generation_prompt": True}
        response, tokenization_attempts = request_with_retries("student_tokenize", lambda: self.http.post(
            self.root_url + "/tokenize", json=prompt_request,
        ), self.retries)
        prompt = response.json()
        if prompt["max_model_len"] != self.settings["max_model_len"]:
            raise InfrastructureError("student", "Server context limit differs from configuration")
        # A retained reasoning field is insufficient if a server's chat template
        # drops it. Check the exact tokenized input before spending a generation
        # call; the response below also verifies these are the generation tokens.
        if required_reasoning and required_reasoning.strip() not in self.tokenizer.decode(prompt["tokens"], skip_special_tokens=False):
            raise InfrastructureError("student_tokenize", "Retained teacher reasoning is missing from the rendered student prompt")
        context_left = self.settings["max_model_len"] - prompt["count"]
        if context_left < 1:
            return {"context_exhausted": True, "prompt_token_count": prompt["count"],
                    "prompt_token_ids": prompt["tokens"], "tokenization_attempts": tokenization_attempts}
        options = {
            "model": self.settings["served_model"], "tools": TOOL_SCHEMAS,
            "tool_choice": "none" if final_turn else "auto",
            "temperature": self.settings["temperature"], "top_p": self.settings["top_p"],
            "max_tokens": min(context_left, remaining_tokens, self.settings["max_tokens_per_turn"]),
            "seed": seed, "logprobs": True, "top_logprobs": 0, "stream": False,
        }
        extras = {"top_k": self.settings["top_k"], "return_token_ids": True,
                  "return_prompt_text": True, "chat_template_kwargs": template}
        response, attempts = request_with_retries("student", lambda: self.client.chat.completions.create(
            messages=messages, **options, extra_body=extras,
        ), self.retries)
        raw = response.model_dump(mode="json")
        choice = raw["choices"][0]
        ids = choice.get("token_ids")
        probabilities = (choice.get("logprobs") or {}).get("content")
        if not ids or not probabilities or len(ids) != len(probabilities):
            raise InfrastructureError("student", "Server did not return aligned generated token IDs and log-probabilities")
        if raw.get("prompt_token_ids") != prompt["tokens"]:
            raise InfrastructureError("student", "Tokenize and generation endpoints used different prompt tokens")
        if any(not math.isfinite(item["logprob"]) for item in probabilities):
            raise InfrastructureError("student", "Server returned invalid token log-probabilities")
        if not isinstance(raw.get("prompt_text"), str):
            raise InfrastructureError("student", "Server did not return its rendered ChatML prompt")
        if self.tokenizer.encode(raw["prompt_text"], add_special_tokens=False).ids != raw["prompt_token_ids"]:
            raise InfrastructureError("student", "Saved tokenizer does not match the server's prompt tokenization")
        return {"request_options": {**options, **extras}, "response": raw,
                "raw_assistant_text": self.tokenizer.decode(ids, skip_special_tokens=False),
                "tokenization_attempts": tokenization_attempts, "generation_attempts": attempts}


def attempt_key(question_id, attempt):
    readable = re.sub(r"[^A-Za-z0-9_-]", "_", question_id)
    return f"{readable}-{hashlib.sha256(question_id.encode()).hexdigest()[:8]}-a{attempt}"


def latest_episode(directory, question_id, attempt):
    paths = list((Path(directory) / "episodes").glob(attempt_key(question_id, attempt) + "-r*.json.gz"))
    if not paths:
        return None, None
    path = max(paths, key=lambda item: int(item.name.split("-r")[-1].split(".")[0]))
    return path, load_json(path)


def episode_seed(seed, question_id, attempt, turn):
    value = json_sha256([seed, question_id, attempt, turn])
    return int(value[:8], 16) % (2 ** 31)


def run_episode(config, task, attempt, retry, directory, student, web, stop):
    settings = config["inference"]
    path = Path(directory) / "episodes" / f"{attempt_key(task['id'], attempt)}-r{retry}.json.gz"
    system = (settings["system_prompt"] + f"\nYou have at most {settings['max_tool_calls']} tool calls. "
              f"A search call may contain up to {config['tools']['max_queries']} queries. "
              "When tools are exhausted, answer using the information already available.")
    # Reference answers and URLs stay in the artifact. Only the question enters the actor's prompt.
    record = {"schema_version": 1, "question_id": task["id"], "attempt": attempt, "retry": retry,
              "seed": episode_seed(config["seed"], task["id"], attempt, -1), "task": task,
              "status": "running", "created_at_utc": utc_now(), "final_answer": None,
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": task["question"]}],
              "turns": [], "tool_calls": 0, "generated_tokens": 0, "search_queries": 0}
    save_json(path, record)
    started = time.monotonic()
    try:
        for turn in range(settings["max_assistant_turns"]):
            if stop.is_set():
                record["status"] = "interrupted"
                break
            remaining = settings["max_generated_tokens"] - record["generated_tokens"]
            if remaining < 1:
                record["status"] = "generated_token_budget_exhausted"
                break
            final_turn = record["tool_calls"] >= settings["max_tool_calls"] or turn == settings["max_assistant_turns"] - 1
            if final_turn:
                record["messages"].append({"role": "user", "content": "Final step: no further tools are available. Give your final answer now."})
            before = len(record["messages"])
            call_started = time.monotonic()
            result = student.generate(record["messages"], episode_seed(config["seed"], task["id"], attempt, turn), remaining, final_turn)
            if result.get("context_exhausted"):
                record["status"] = "context_budget_exhausted"
                record["next_prompt_token_count"] = result["prompt_token_count"]
                record["terminal_prompt"] = result
                break
            step = {"turn": turn, "message_count_before": before, "seconds": time.monotonic() - call_started,
                    "created_at_utc": utc_now(), **result, "tool_results": []}
            record["turns"].append(step)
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
            record["generated_tokens"] += len(choice["token_ids"])
            save_json(path, record)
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
                        arguments = json.loads(function["arguments"]) if isinstance(function["arguments"], str) else function["arguments"]
                    except (ValueError, TypeError):
                        output = {"observation": {"error": "invalid_arguments", "message": "Arguments must be valid JSON"}, "cache": []}
                    else:
                        output = web.execute(function["name"], arguments)
                record["search_queries"] += output.get("search_queries", 0)
                step["tool_results"].append({"tool_call_id": call["id"], "name": function["name"],
                                             "seconds": time.monotonic() - tool_started, **output})
                record["messages"].append({"role": "tool", "tool_call_id": call["id"],
                                           "content": json.dumps(output["observation"], ensure_ascii=False)})
                save_json(path, record)
            if record["status"] == "interrupted":
                break
        else:
            record["status"] = "assistant_turn_budget_exhausted"
    except InfrastructureError as error:
        record["search_queries"] += error.details.get("search_queries_attempted", 0)
        record["status"], record["error"] = "infrastructure_error", error.details
    except Exception as error:
        # Keep a recoverable checkpoint on unexpected failures without logging provider credentials.
        record["status"] = "infrastructure_error"
        record["error"] = {"service": "runner", "error_type": type(error).__name__,
                           "message": "Unexpected runner error; inspect the last saved turn and cluster logs"}
        raise
    finally:
        record["finished_at_utc"] = utc_now()
        record["seconds"] = time.monotonic() - started
        save_json(path, record)
    return record


def summarize(directory):
    directory = Path(directory)
    run = load_json(directory / "run.json")
    statuses, latest = Counter(), []
    for task in run["question_ids"]:
        for attempt in range(run["attempts"]):
            _, record = latest_episode(directory, task, attempt)
            statuses[record["status"] if record else "pending"] += 1
            if record:
                latest.append(record)
    summary = {
        "planned_attempts": len(run["question_ids"]) * run["attempts"], "statuses": dict(statuses),
        "answered": statuses["answered"], "graded": False,
        "generated_tokens_latest_attempts": sum(item["generated_tokens"] for item in latest),
        "tool_calls_latest_attempts": sum(item["tool_calls"] for item in latest),
        "search_queries_latest_attempts": sum(item["search_queries"] for item in latest),
        "episode_files_including_retries": len(list((directory / "episodes").glob("*.json.gz"))),
        "updated_at_utc": utc_now(),
    }
    save_json(directory / "summary.json", summary)
    return summary


def run_baseline(config, directory, resume, environment):
    from filelock import FileLock

    validate_config(config)
    identity = tool_environment()
    directory = Path(directory)
    if resume:
        if not (directory / "run.json").is_file():
            raise ValueError("Resume requires an existing baseline run")
    else:
        tasks, manifest = selected_records(config)
        directory.mkdir(parents=True, exist_ok=False)
    source_hashes = {path.name: file_sha256(path) for path in sorted((ROOT / "src").glob("*.py"))}
    with FileLock(str(directory / ".run.lock"), timeout=0):
        if resume:
            run = load_json(directory / "run.json")
            if run["config_sha256"] != json_sha256(config) or run["reader"] != identity:
                raise ValueError("Configuration or reader changed; start a new run")
            if run["source_sha256"] != source_hashes:
                for name in source_hashes:
                    shutil.copyfile(ROOT / "src" / name, directory / "source" / name)
                run["source_sha256"] = source_hashes
                save_json(directory / "run.json", run)
                save_provenance(directory, environment)
            inputs = directory / "inputs.jsonl"
            if file_sha256(inputs) != run["inputs_sha256"]:
                raise ValueError("Saved baseline input records changed")
            tasks = [json.loads(line) for line in inputs.read_text(encoding="utf-8").splitlines()]
        else:
            (directory / "episodes").mkdir()
            (directory / "source").mkdir()
            for name in source_hashes:
                shutil.copyfile(ROOT / "src" / name, directory / "source" / name)
            save_json(directory / "config.json", config)
            save_json(directory / "environment.json", environment)
            save_provenance(directory, environment)
            save_json(directory / "data_manifest.json", manifest)
            save_json(directory / "tool_schemas.json", TOOL_SCHEMAS)
            save_bytes(directory / "inputs.jsonl", "".join(json.dumps(task, ensure_ascii=False) + "\n" for task in tasks).encode("utf-8"))
            run = {"schema_version": 1, "stage": "baseline", "created_at_utc": utc_now(),
                   "question_ids": [task["id"] for task in tasks], "attempts": config["baseline"]["attempts"],
                   "config_sha256": json_sha256(config), "source_sha256": source_hashes,
                   "inputs_sha256": file_sha256(directory / "inputs.jsonl"), "reader": identity,
                   "server": None, "status": "initializing"}
            save_json(directory / "run.json", run)
        student, web = None, None
        stop = threading.Event()
        try:
            student = Student(config, directory)
            if run["server"] is not None and run["server"] != student.server:
                raise ValueError("Student server identity or tokenizer changed; start a new run")
            run["server"], run["status"] = student.server, "running"
            save_json(directory / "run.json", run)
            web = WebTools(config["tools"], directory / "tool_cache")
            jobs = []
            for task in tasks:
                for attempt in range(run["attempts"]):
                    _, previous = latest_episode(directory, task["id"], attempt)
                    if previous is None or previous["status"] in RETRY_STATUSES:
                        jobs.append((task, attempt, 0 if previous is None else previous["retry"] + 1))
            pool = ThreadPoolExecutor(max_workers=config["baseline"]["workers"])
            futures = []
            try:
                futures = [pool.submit(run_episode, config, task, attempt, retry, directory, student, web, stop)
                           for task, attempt, retry in jobs]
                for future in as_completed(futures):
                    record = future.result()
                    print(f"{record['question_id']} attempt {record['attempt']}: {record['status']}", flush=True)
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
            if student is not None:
                student.close()
            # Exact prompts make episodes large; read them once at shutdown, not after every question.
            summary = summarize(directory)
            if run["status"] == "finished" and any(summary["statuses"].get(status, 0) for status in RETRY_STATUSES | {"pending"}):
                run["status"] = "needs_resume"
            run["updated_at_utc"] = utc_now()
            save_json(directory / "run.json", run)
        return summary


def show_trajectory(directory, question_id, attempt=0, chatml=False, turn=-1):
    _, record = latest_episode(directory, question_id, attempt)
    if record is None:
        raise ValueError("No saved trajectory for that question and attempt")
    if chatml:
        if not record["turns"] or not -len(record["turns"]) <= turn < len(record["turns"]):
            raise ValueError("No such saved assistant turn")
        step = record["turns"][turn]
        print(step["response"]["prompt_text"] + step["raw_assistant_text"], end="")
    else:
        print(json.dumps({key: value for key, value in record.items() if key != "turns"}, indent=2, ensure_ascii=False))
