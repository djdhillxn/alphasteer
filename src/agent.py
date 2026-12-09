"""The search agent: vLLM endpoints, the tool-calling rollout loop, and baseline collection.

One rollout loop serves every actor. A baseline episode starts from the question; a steering
continuation starts from the spliced state after the teacher's turn. Both record each turn's
exact prompt token IDs, generated token IDs and raw log-probabilities, which is what the
teacher scores and what SFT later trains on.
"""

import gzip
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from corpus import retriever_settings
from data import json_sha256, weights_identity, load_dataset, load_json, read_jsonl, write_jsonl, save_json, save_provenance
from selection import TOP_K, student_support, support_args
from tools import EXCERPT_METHOD, InfrastructureError, TOOL_SCHEMAS, WebTools, local_corpus_url, parse_call, request_with_retries


ROOT = Path(__file__).resolve().parents[1]
# Attempts a rerun retries. `error` is an unexpected exception in our own code, kept with its traceback.
UNFINISHED = {"pending", "running", "interrupted", "infrastructure_error", "error"}
FINAL_STEP = "Final step: no further tools are available. Give your final answer now."
TOKENIZER_FILES = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json",
                   "generation_config.json", "special_tokens_map.json"]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def attempt_key(question_id, attempt):
    readable = re.sub(r"[^A-Za-z0-9_-]", "_", question_id)
    return f"{readable}-{hashlib.sha256(question_id.encode()).hexdigest()[:8]}-a{attempt}"


def episode_seed(seed, key, attempt, turn):
    value = hashlib.sha256(json.dumps([seed, key, attempt, turn]).encode()).hexdigest()
    return int(value[:8], 16) % (2 ** 31)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def validate_config(config):
    """Fail fast on settings that would waste a GPU session. Sections are checked when present."""
    def require(condition, message):
        if not condition:
            raise ValueError(message)

    def counts(section, name, keys):
        for key in keys:
            require(type(section[key]) is int and section[key] >= 1, f"{name}.{key} must be a positive integer")

    def server(section, name, revision):
        require(re.fullmatch(r"[0-9a-f]{40}", revision or ""), f"{name}: pin the model to a full commit hash")
        require(urlparse(section["base_url"]).path.rstrip("/") == "/v1", f"{name}.base_url must end in /v1")
        counts(section, name, ("max_model_len", "max_num_seqs", "timeout_seconds", "tensor_parallel_size"))
        require(0 < section["gpu_memory_utilization"] < 1, f"{name}.gpu_memory_utilization must be in (0, 1)")
        require(section["kv_cache_dtype"] in ("auto", "fp8"), f"{name}.kv_cache_dtype must be auto or fp8")
        require(section["temperature"] >= 0 and 0 < section["top_p"] <= 1, f"{name}: invalid sampling settings")

    inference, tools = config["inference"], config["tools"]
    server(inference, "inference", config["models"]["student_revision"])
    counts(inference, "inference", ("max_tokens_per_turn", "max_generated_tokens", "max_tool_calls", "max_assistant_turns"))
    require(0 < inference.get("context_budget", inference["max_model_len"]) <= inference["max_model_len"],
            "inference.context_budget must be in (0, max_model_len]")
    retriever = retriever_settings(tools["corpus"])
    if "embedder" in config:
        embedder = config["embedder"]
        require(urlparse(embedder["base_url"]).path.rstrip("/") == "/v1", "embedder.base_url must end in /v1")
        counts(embedder, "embedder", ("max_num_seqs", "max_num_batched_tokens", "timeout_seconds"))
        require(0 < embedder["gpu_memory_utilization"] < 1, "embedder.gpu_memory_utilization must be in (0, 1)")
        # The corpus server checks the live embedder on one page embedded at the index's full length.
        require(embedder["max_num_batched_tokens"] >= retriever["max_document_tokens"],
                "embedder.max_num_batched_tokens must hold one page at the retriever's max_document_tokens")
    require(local_corpus_url(tools["corpus_url"]), "tools.corpus_url must be a local http://127.0.0.1:PORT URL")
    counts(tools, "tools", ("search_results", "browse_excerpts", "browse_window_words", "browse_max_page_words",
                            "search_timeout_seconds", "browse_timeout_seconds"))
    require(0 <= tools["browse_overlap_words"] < tools["browse_window_words"], "browse_overlap_words must be smaller than browse_window_words")
    if "baseline" in config:
        counts(config["baseline"], "baseline", ("limit", "attempts", "workers"))
        require(type(config["baseline"]["offset"]) is int and config["baseline"]["offset"] >= 0, "baseline.offset must be ≥ 0")
    if "teacher" in config:
        teacher = config["teacher"]
        server(teacher, "teacher", teacher["revision"])
        counts(teacher, "teacher", ("max_tokens_per_turn",))
    if "judge" in config:
        judge, teacher = config["judge"], config.get("teacher", {})
        server(judge, "judge", judge["revision"])
        require(0 < judge["max_tokens"] < judge["max_model_len"], "judge.max_tokens must leave room for the prompt")
        if teacher.get("base_url", "").rstrip("/") == judge["base_url"].rstrip("/"):
            for key in ("model", "revision", "served_model", "max_model_len", "kv_cache_dtype", "attention_backend"):
                require(teacher[key] == judge[key], f"teacher and judge share one server but differ in {key}")
    if "steering" in config:
        steering = config["steering"]
        require(0 <= steering["action_weight"] <= 1, "steering.action_weight must be in [0, 1]")
        counts(steering, "steering", ("continuations", "workers"))
        # Top-k re-scores each turn's whole sequence on the student server, and vLLM rejects a prompt
        # that fills its context (it needs room for one output token). A turn cut off at the agent's
        # budget therefore needs a server limit above that budget.
        require(inference.get("context_budget", inference["max_model_len"]) < min(inference["max_model_len"], config["teacher"]["max_model_len"]),
                "steering re-scores full-context turns: inference.context_budget must be below max_model_len")


# ---------------------------------------------------------------------------
# Local vLLM servers
# ---------------------------------------------------------------------------

def model_api_key(config, role):
    """API key for a role's server. A teacher/judge pair sharing one server shares one key."""
    if (role == "student" and config.get("teacher")
            and config["inference"]["base_url"] == config["teacher"]["base_url"]
            and config["models"]["student"] == config["teacher"]["model"]):
        role = "teacher"
    key = os.environ.get(role.upper() + "_API_KEY")
    if role in ("teacher", "judge") and "teacher" in config and "judge" in config:
        other = os.environ.get("JUDGE_API_KEY" if role == "teacher" else "TEACHER_API_KEY")
        if key and other and key != other:
            raise ValueError("A shared teacher/judge server needs matching TEACHER_API_KEY and JUDGE_API_KEY")
        key = key or other
    return key


def server_environment(settings, api_key):
    """FlashInfer's sampler needs nvcc to warm up, so vLLM uses its other GPU sampler (see GCP.md)."""
    environment = os.environ.copy()
    environment.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    environment["VLLM_USE_V2_MODEL_RUNNER"] = "0"
    if settings.get("cuda_visible_devices") is not None:
        environment["CUDA_VISIBLE_DEVICES"] = settings["cuda_visible_devices"]
    environment.pop("VLLM_API_KEY", None)
    if api_key:
        environment["VLLM_API_KEY"] = api_key
    return environment


def vllm_command(model, revision, settings, weights=None):
    """Serve one model with Qwen3's reasoning and tool-call parsers and raw log-probabilities.

    `weights` is a fine-tuned checkpoint directory (an SFT `final` or RL `global_step_N/hf`
    export). The tokenizer and chat template always come from the pinned base model, so every
    evaluated checkpoint renders its prompts exactly as the base model does.

    Prefix caching reuses the unchanged conversation history of every agent turn. Requests that
    ask for prompt log-probabilities (teacher scoring) are recomputed by vLLM, so scoring still
    sees every position.

    `kv_cache_dtype` fp8 stores the attention keys and values in 8 bits (twice the cached tokens);
    weights and activations keep `dtype`. On the A100 (sm_80) only vLLM's FlashInfer backend has an
    FP8 KV cache (Triton's needs sm_89, FlashAttention's Hopper), so the configs name it.
    """
    endpoint = urlparse(settings["base_url"])
    if endpoint.hostname not in ("127.0.0.1", "localhost") or endpoint.scheme != "http":
        raise ValueError("Local serving expects an http://127.0.0.1:PORT/v1 base URL")
    return [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", weights or model, *([] if weights else ["--revision", revision]),
        "--tokenizer", model, "--tokenizer-revision", revision,
        "--served-model-name", settings["served_model"], "--host", endpoint.hostname,
        "--port", str(endpoint.port or 80), "--dtype", settings["dtype"],
        "--kv-cache-dtype", settings["kv_cache_dtype"], "--attention-backend", settings["attention_backend"],
        "--tensor-parallel-size", str(settings["tensor_parallel_size"]),
        "--max-model-len", str(settings["max_model_len"]),
        "--gpu-memory-utilization", str(settings["gpu_memory_utilization"]),
        "--max-num-seqs", str(settings["max_num_seqs"]), "--max-logprobs", str(TOP_K + 1),
        "--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--reasoning-parser", "qwen3",
        "--generation-config", "vllm", "--logprobs-mode", "raw_logprobs", "--enable-prefix-caching",
        "--enable-chunked-prefill", "--max-num-batched-tokens", str(settings.get("max_num_batched_tokens", 8192)),
    ]


def checkpoint_path(models):
    """The fine-tuned student's weights directory, or None for the pinned base model.

    A verl run directory (it records `latest_checkpointed_iteration.txt`) stands for the Hugging
    Face export of its newest saved step, so the RL row follows however many steps the run took.
    """
    if not models.get("checkpoint"):
        return None
    path = ROOT / models["checkpoint"]
    if (path / "latest_checkpointed_iteration.txt").is_file():
        step = int((path / "latest_checkpointed_iteration.txt").read_text().strip())
        path = path / f"global_step_{step}" / "actor" / "huggingface"
    return str(path)


def server_command(config):
    validate_config(config)
    models = config["models"]
    return vllm_command(models["student"], models["student_revision"], config["inference"], checkpoint_path(models))


def launch(command, settings, api_key, dry_run=False):
    """Run a vLLM server in the foreground (or print the command for a dry run)."""
    devices = settings.get("cuda_visible_devices")
    if dry_run:
        print((f"CUDA_VISIBLE_DEVICES={devices} " if devices is not None else "") + shlex.join(command))
        return
    subprocess.run(command, env=server_environment(settings, api_key), check=True)


def serve(config, dry_run=False):
    launch(server_command(config), config["inference"], model_api_key(config, "student"), dry_run)


def embedder_command(config):
    """Serve the corpus's retriever (Qwen3-Embedding, `retriever` in configs/datasets.json).

    vLLM's pooling runner reads the model's sentence-transformers modules: last-token pooling,
    then L2 normalization. The corpus server sends token IDs, so it alone decides truncation; the
    server's context holds the longest page the index embeds (`max_document_tokens`).
    """
    settings = config["embedder"]
    retriever = retriever_settings(config["tools"]["corpus"])
    endpoint = urlparse(settings["base_url"])
    if endpoint.hostname not in ("127.0.0.1", "localhost") or endpoint.scheme != "http":
        raise ValueError("Local serving expects an http://127.0.0.1:PORT/v1 base URL")
    return [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", retriever["model"], "--revision", retriever["revision"], "--runner", "pooling", "--convert", "embed",
        "--served-model-name", settings["served_model"], "--host", endpoint.hostname, "--port", str(endpoint.port or 80),
        "--dtype", "bfloat16", "--max-model-len", str(retriever["max_document_tokens"] + 1),
        "--no-enable-chunked-prefill",
        "--gpu-memory-utilization", str(settings["gpu_memory_utilization"]),
        "--max-num-seqs", str(settings["max_num_seqs"]), "--max-num-batched-tokens", str(settings["max_num_batched_tokens"]),
    ]


def serve_embedder(config, dry_run=False):
    validate_config(config)
    launch(embedder_command(config), config["embedder"], None, dry_run)


def load_tokenizer(directory):
    """The Qwen3 tokenizer saved beside a baseline run (shared by the 8B student and 32B teacher)."""
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(Path(directory) / "tokenizer" / "tokenizer.json"))


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

def logprob_tables(entries):
    """vLLM `prompt_logprobs` entries -> one {token id: log-probability} table per position."""
    return [{int(token): value["logprob"] if isinstance(value, dict) else value for token, value in (entry or {}).items()}
            for entry in entries]


def connect(factory):
    """A client for an online server, or None when nothing is listening there."""
    try:
        return factory()
    except InfrastructureError:
        return None


def same_model(advertised, expected):
    if not advertised or not expected:
        return False
    if advertised == expected:
        return True
    left, right = (Path(value).expanduser() for value in (advertised, expected))
    return left.is_dir() and right.is_dir() and left.resolve() == right.resolve()


class Endpoint:
    """An OpenAI-compatible vLLM server for one role; it refuses to talk to the wrong model.

    The server's vLLM version is recorded in `identity` (requirements-gpu.txt pins it), not checked.
    """

    def __init__(self, settings, model, api_key, tokenizer=None):
        import httpx
        from openai import OpenAI

        self.settings, self.tokenizer = settings, tokenizer
        self.retries = settings.get("retries", 2)
        base = settings["base_url"].rstrip("/")
        self.root_url = base[:-3]
        self.http = httpx.Client(headers={"Authorization": "Bearer " + (api_key or "EMPTY")},
                                 timeout=settings["timeout_seconds"])
        self.client = OpenAI(base_url=base, api_key=api_key or "EMPTY", timeout=settings["timeout_seconds"], max_retries=0)
        try:
            version = request_with_retries("server", lambda: self.http.get(self.root_url + "/version"), self.retries)[0]
            models = request_with_retries("server", lambda: self.client.models.list(), self.retries)[0]
            match = next((m.model_dump(mode="json") for m in models.data if m.id == settings["served_model"]), {})
            version = version.json()["version"]
            if not same_model(match.get("root"), model) or match.get("max_model_len") != settings["max_model_len"]:
                raise ValueError(f"{base} is not serving {model} with the configured context; check which server is running")
        except BaseException:
            self.close()
            raise
        self.identity = {"version": version, "model": model, "max_model_len": settings["max_model_len"]}

    def close(self):
        self.client.close()
        self.http.close()

    def prompt_logprobs(self, prompt_ids, generated_ids, k, extra=None):
        """Top-k log-probabilities (plus the actual token's) at every generated position.

        One prefill request on exactly this token sequence: the turn's saved prompt followed by
        the tokens generated in it. vLLM returns log-probabilities for every prompt position; the
        prompt part is dropped, so only generated tokens are scored.
        """
        body = {"model": self.settings["served_model"], "prompt": list(prompt_ids) + list(generated_ids),
                "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": k}
        if extra:
            body["vllm_xargs"] = extra
        response = request_with_retries("prompt_logprobs", lambda: self.http.post(
            self.root_url + "/v1/completions", json=body), self.retries)[0]
        tables = logprob_tables(response.json()["choices"][0]["prompt_logprobs"][len(prompt_ids):])
        if len(tables) != len(generated_ids) or any(token not in table for token, table in zip(generated_ids, tables)):
            raise InfrastructureError("prompt_logprobs", "Log-probabilities are missing for generated tokens")
        return tables

    def chat(self, messages, seed, max_tokens, final_turn=False):
        """Generate one assistant turn within the same budget in both trace modes.

        Collection keeps exact token IDs and log probabilities for steering. Compact evaluation
        uses the server's prompt and completion counts.
        """
        settings = self.settings
        template = {"enable_thinking": settings["enable_thinking"]}
        request = {"model": settings["served_model"], "messages": messages, "tools": TOOL_SCHEMAS,
                   "chat_template_kwargs": template, "add_generation_prompt": True}
        response, tokenization_attempts = request_with_retries(
            "tokenize", lambda: self.http.post(self.root_url + "/tokenize", json=request), self.retries)
        prompt = response.json()
        # `context_budget` (32,768) caps the conversation below the server's 36,864-token limit, so
        # steering can re-score a turn generated at the full budget (validate_config).
        room = settings.get("context_budget", settings["max_model_len"]) - prompt["count"]
        if room < 1:
            return {"context_exhausted": True, "prompt_token_count": prompt["count"],
                    "tokenization_attempts": tokenization_attempts}
        options = {"model": settings["served_model"], "tools": TOOL_SCHEMAS, "tool_choice": "none" if final_turn else "auto",
                   "temperature": settings["temperature"], "top_p": settings["top_p"], "max_tokens": min(room, max_tokens),
                   "seed": seed, "logprobs": True, "stream": False}
        extras = {"top_k": settings["top_k"], "return_token_ids": True, "return_prompt_text": True,
                  "chat_template_kwargs": template}
        if getattr(self, "capture_support", False):
            # The chat serializer lists the sampled token first, even outside the true top K.
            options["top_logprobs"] = TOP_K + 1
            extras["return_tokens_as_token_ids"] = True
        compact = settings.get("compact_trace", False)
        if compact:
            options["logprobs"] = False
            extras = {"top_k": settings["top_k"], "chat_template_kwargs": template}
        response, attempts = request_with_retries("generate", lambda: self.client.chat.completions.create(
            messages=messages, **options, extra_body=extras), self.retries)
        raw = response.model_dump(mode="json")
        choice = raw["choices"][0]
        if compact:
            usage = raw.get("usage") or {}
            if usage.get("prompt_tokens") != prompt["count"] or type(usage.get("completion_tokens")) is not int:
                raise InfrastructureError("generate", "Missing or inconsistent token usage")
            return {"response": {"choices": [{"message": choice["message"], "finish_reason": choice["finish_reason"]}],
                                 "model": raw["model"], "usage": usage}}
        ids, content = choice.get("token_ids"), (choice.get("logprobs") or {}).get("content")
        if not ids or not content or len(ids) != len(content) or raw.get("prompt_token_ids") != prompt["tokens"]:
            raise InfrastructureError("generate", "Server did not return aligned prompt/generated token IDs and log-probabilities")
        if getattr(self, "capture_support", False):
            for entry in content:
                table = {int(item["token"].removeprefix("token_id:")): item["logprob"]
                         for item in entry.pop("top_logprobs")}
                entry["student_top20"] = [[token, table[token]] for token in student_support(table)]
        return {"request_options": {**options, **extras}, "response": raw,
                "raw_assistant_text": self.tokenizer.decode(ids, skip_special_tokens=False),
                "tokenization_attempts": tokenization_attempts, "generation_attempts": attempts}


def teacher_command(config):
    validate_config(config)
    teacher = config["teacher"]
    return vllm_command(teacher["model"], teacher["revision"], teacher)


def serve_teacher(config, dry_run=False):
    """One Qwen3-32B server handles both teacher and judge requests."""
    launch(teacher_command(config), config["teacher"], model_api_key(config, "teacher"), dry_run)


class Teacher(Endpoint):
    def __init__(self, config, tokenizer):
        teacher = config["teacher"]
        super().__init__(teacher, teacher["model"], model_api_key(config, "teacher"), tokenizer)


def check_steering(config):
    """Compare selected-ID teacher scores with ordinary teacher forcing on short fixed prefixes.

    Collection scores the student's saved top 20 (never a live student), so only the teacher server
    is needed. Each requested row is half the teacher's own top tokens and half tokens outside them:
    the prompt-support patch must return every requested ID, at the teacher-forcing value.
    """
    from contextlib import closing

    validate_config(config)
    prompt, response = [151644, 8948, 198], [40, 30]
    with closing(Teacher(config, None)) as teacher:
        native = teacher.prompt_logprobs(prompt, response, TOP_K)
        support = []
        for natural in native:
            own = sorted(natural, key=lambda token: (-natural[token], token))[:TOP_K // 2]
            outside = [token for token in range(4 * TOP_K) if token not in natural][:TOP_K - len(own)]
            support.append(own + outside)
        scored = teacher.prompt_logprobs(prompt, response, TOP_K, support_args(support))
        errors = []
        for i, row in enumerate(support):
            if not set(row).issubset(scored[i]):
                raise ValueError("Teacher omitted requested IDs. Apply the pinned vLLM patch and restart the server.")
            for token in row:
                ordinary = teacher.prompt_logprobs(prompt + response[:i], [token], 1)
                errors.append(abs(ordinary[0][token] - scored[i][token]))
        return {"positions": len(response), "comparisons": len(errors), "max_abs_logprob_gap": max(errors),
                "passed": max(errors) <= 0.05}


class Student(Endpoint):
    def __init__(self, config, directory, tokenizer=None):
        """`tokenizer` is the one a baseline already saved (steering); otherwise it is saved beside the run."""
        from huggingface_hub import snapshot_download

        self.capture_support = tokenizer is None and not config["inference"].get("compact_trace")
        models = config["models"]
        # vLLM reports what it loaded as the model's root: the checkpoint directory or the base model.
        super().__init__(config["inference"], checkpoint_path(models) or models["student"], model_api_key(config, "student"),
                         tokenizer)
        if config["inference"].get("compact_trace") or tokenizer is not None:
            return
        try:
            snapshot_download(repo_id=models["student"], revision=models["student_revision"],
                              allow_patterns=TOKENIZER_FILES, local_dir=Path(directory) / "tokenizer")
            self.tokenizer = load_tokenizer(directory)
        except BaseException:
            self.close()
            raise


# ---------------------------------------------------------------------------
# Rollout
# ---------------------------------------------------------------------------

def assistant_message(message):
    """The assistant message fed back into the chat template, with its reasoning and tool calls."""
    reply = {"role": "assistant", "content": message.get("content") or ""}
    reasoning = message.get("reasoning") or message.get("reasoning_content")
    if reasoning is not None:
        reply["reasoning"] = reasoning
    if message.get("tool_calls"):
        reply["tool_calls"] = message["tool_calls"]
    return reply


def final_answer(content):
    """(status, answer) for an assistant message without tool calls."""
    content = (content or "").strip()
    if any(tag in content for tag in ("<tool_call>", "</tool_call>", "<tool_response>")):
        return "unparsed_tool_call", None
    return ("answered", content) if content else ("empty_final_answer", None)


def run_tools(record, step, calls, web, max_tool_calls, stop):
    """Execute a turn's tool calls; each observation becomes a tool message in `record`."""
    for call in calls:
        if stop.is_set():
            return False
        function, started = call["function"], time.monotonic()
        if record["tool_calls"] >= max_tool_calls:
            output = {"observation": {"error": "tool_budget_exhausted"}, "cache": [], "blocked": 0}
        else:
            record["tool_calls"] += 1
            arguments, error = parse_call(function)
            output = web.execute(function["name"], arguments) if error is None else {"observation": error, "cache": [], "blocked": 0}
        record["search_queries"] += output.get("search_queries", 0)
        step["tool_results"].append({"tool_call_id": call["id"], "name": function["name"],
                                     "seconds": time.monotonic() - started, **output})
        record["messages"].append({"role": "tool", "tool_call_id": call["id"],
                                   "content": json.dumps(output["observation"], ensure_ascii=False)})
    return True


def rollout(config, record, model, web, stop, seed_key, first_turn=0, save=None):
    """Continue `record` (messages and budget counters) until the model answers or a budget ends.

    `first_turn` numbers the first new turn: 0 for a fresh episode, s*+1 after a teacher turn.
    Budgets (generated tokens, tool calls, turns) count the whole trajectory, prefix included.
    """
    settings, started = config["inference"], time.monotonic()
    record["status"] = "running"
    try:
        for turn in range(first_turn, settings["max_assistant_turns"]):
            if stop.is_set():
                record["status"] = "interrupted"
                break
            remaining = settings["max_generated_tokens"] - record["generated_tokens"]
            if remaining < 1:
                record["status"] = "generated_token_budget_exhausted"
                break
            final_turn = record["tool_calls"] >= settings["max_tool_calls"] or turn == settings["max_assistant_turns"] - 1
            if final_turn:
                record["messages"].append({"role": "user", "content": FINAL_STEP})
            before, call_started = len(record["messages"]), time.monotonic()
            result = model.chat(record["messages"], episode_seed(config["seed"], seed_key, record["attempt"], turn),
                                min(remaining, settings["max_tokens_per_turn"]), final_turn)
            if result.get("context_exhausted"):
                record.update(status="context_budget_exhausted", next_prompt_token_count=result["prompt_token_count"])
                break
            choice = result["response"]["choices"][0]
            message = assistant_message(choice["message"])
            step = {"turn": turn, "actor": "student", "message_count_before": before,
                    "seconds": time.monotonic() - call_started, "created_at_utc": utc_now(), **result, "tool_results": []}
            record["turns"].append(step)
            record["messages"].append(message)
            record["generated_tokens"] += (len(choice["token_ids"]) if "token_ids" in choice
                                           else result["response"]["usage"]["completion_tokens"])
            if save:
                save(record)
            if choice["finish_reason"] == "length":
                limits = {"per_turn": settings["max_tokens_per_turn"], "trajectory": remaining,
                          "context": settings.get("context_budget", settings["max_model_len"]) -
                                     result["response"]["usage"]["prompt_tokens"]}
                record["binding_limits"] = [name for name, value in limits.items() if value == min(limits.values())]
                record["status"] = "response_length_limit"
                break
            if not message.get("tool_calls"):
                record["status"], record["final_answer"] = final_answer(message["content"])
                break
            if final_turn:
                record["status"] = "tool_call_after_budget"
                break
            if not run_tools(record, step, message["tool_calls"], web, settings["max_tool_calls"], stop):
                record["status"] = "interrupted"
                break
            if save:
                save(record)
        else:
            record["status"] = "assistant_turn_budget_exhausted"
    except InfrastructureError as error:
        record["status"], record["error"] = "infrastructure_error", error.details
    except Exception as error:
        # A bug in one trajectory stops that trajectory, not the run; a rerun retries it.
        record["status"], record["error"] = "error", {"type": type(error).__name__, "message": str(error),
                                                      "traceback": traceback.format_exc()}
    finally:
        record["finished_at_utc"] = utc_now()
        record["seconds"] = time.monotonic() - started
        if save:
            save(record)
    return record


def new_episode(config, task, attempt, retry=0):
    """A fresh episode record: the system prompt and the bare question, as in WebExplorer.

    The chat template adds the tool definitions to the system message. Budgets are not announced;
    when the tools run out, FINAL_STEP asks for the answer. Baseline collection, steering (student
    and teacher) and RL all start from this state.
    """
    # Reference answers stay in the artifact; only the question enters the prompt.
    return {"question_id": task["id"], "attempt": attempt, "retry": retry, "task": task,
            "created_at_utc": utc_now(), "final_answer": None, "turns": [],
            "messages": [{"role": "system", "content": config["inference"]["system_prompt"]},
                         {"role": "user", "content": task["question"]}],
            "tool_calls": 0, "generated_tokens": 0, "search_queries": 0}


def run_episode(config, task, attempt, retry, directory, student, web, stop):
    path = Path(directory) / "episodes" / f"{attempt_key(task['id'], attempt)}-r{retry}.json.gz"
    record = new_episode(config, task, attempt, retry)
    compact = config["inference"].get("compact_trace", False)
    rollout(config, record, student, web, stop, task["id"], save=None if compact else lambda r: save_json(path, r))
    if compact:
        save_json(path, record)
    return {key: record[key] for key in ("question_id", "attempt", "status")}


# ---------------------------------------------------------------------------
# Baseline collection
# ---------------------------------------------------------------------------

def retry_files(directory, suffix):
    """Index the largest retry number for each attempt in one directory traversal."""
    latest = {}
    for path in Path(directory).glob("*.json.gz"):
        key, number = path.name[:-8].rsplit(suffix, 1)
        number = int(number)
        if key not in latest or number > latest[key][0]:
            latest[key] = (number, path)
    return {key: value[1] for key, value in latest.items()}


def latest_episode(directory, question_id, attempt, files=None):
    if files is not None:
        path = files.get(attempt_key(question_id, attempt))
        return (path, load_json(path)) if path else (None, None)
    paths = list((Path(directory) / "episodes").glob(attempt_key(question_id, attempt) + "-r*.json.gz"))
    if not paths:
        return None, None
    path = max(paths, key=lambda item: int(item.name.split("-r")[-1].split(".")[0]))
    return path, load_json(path)


def selected_records(config):
    """The run's questions: the dataset split (or a named subset of it), then the offset/limit slice."""
    data = config["data"]
    records, manifest = load_dataset(data, ROOT / data["directory"], data.get("split"), data.get("subset"))
    start, count = config["baseline"]["offset"], config["baseline"]["limit"]
    if start + count > len(records):
        raise ValueError(f"Requested subset exceeds the {len(records)} available questions")
    records = records[start:start + count]
    if any(record.get("attachment") or not record["answer_available"] for record in records):
        raise ValueError("Every question needs a reference answer and no attachment (the agent only searches and browses)")
    return records, manifest


def plan(config):
    validate_config(config)
    records, _ = selected_records(config)
    result = {"student": checkpoint_path(config["models"]) or config["models"]["student"],
              "dataset": config["data"]["name"], "subset": config["data"].get("subset"),
              "corpus": config["tools"]["corpus"], "corpus_url": config["tools"]["corpus_url"],
              "questions": len(records), "first_question": records[0]["id"] if records else None,
              "attempts_per_question": config["baseline"]["attempts"], "workers": config["baseline"]["workers"],
              "endpoint": config["inference"]["base_url"]}
    for key in ("tier", "topic", "category"):
        if records and key in records[0]:
            result[key + "_counts"] = dict(sorted(Counter(str(record[key]) for record in records).items()))
    return result


def episode_row(question_id, attempt, record):
    """One row of a baseline's index.jsonl: an attempt's outcome and how it used its budgets."""
    if record is None:
        return {"question_id": question_id, "attempt": attempt, "retry": None, "status": "pending"}
    results = [result for turn in record["turns"] for result in turn["tool_results"]]
    last = record["turns"][-1]["response"] if record["turns"] else None
    usage = last.get("usage") if last else None
    context = (usage["prompt_tokens"] + usage["completion_tokens"] if usage else
               len(last["prompt_token_ids"]) + len(last["choices"][0]["token_ids"]) if last else 0)
    refs = [ref for result in results for ref in result.get("cache", [])]
    return {"cache_hits": sum(ref["cache_hit"] for ref in refs), "cache_requests": len(refs),
            "excerpt_cache_misses": sum(r.get("kind") == "excerpt" and not r["cache_hit"] for r in refs),
            "search_cache_misses": sum(r.get("kind") == "search" and not r["cache_hit"] for r in refs),
            "provider_error": (record.get("error") or {}).get("service"), "seconds": record.get("seconds"),
            "question_id": question_id, "attempt": attempt, "retry": record["retry"], "status": record["status"],
            "turns": len(record["turns"]), "tool_calls": record["tool_calls"], "search_queries": record["search_queries"],
            "browses": sum(result["name"] == "browse" for result in results),
            "blocked": sum(result["blocked"] for result in results),
            "generated_tokens": record["generated_tokens"],
            "context_tokens": context}


def frozen_episode(path, entry):
    """Read and hash the same bytes and verify the embedded slot against the caller's index."""
    payload = Path(path).read_bytes()
    episode = json.loads(gzip.decompress(payload))
    if any(episode[k] != entry[k] for k in ("question_id", "attempt", "retry")):
        raise ValueError(f"Episode identity differs from its index at {path}")
    if "status" in entry and episode["status"] != entry["status"]:
        raise ValueError(f"Episode status differs from its index at {path}")
    return episode, hashlib.sha256(payload).hexdigest()


def indexed_attempts(directory):
    """Reconcile the compact index with durable retries, opening only new or changed episodes."""
    directory = Path(directory)
    run = load_json(directory / "run.json")
    files = retry_files(directory / "episodes", "-r")
    index = directory / "index.jsonl"
    cached = {}
    if index.is_file():
        for row in read_jsonl(index):
            slot = row["question_id"], row["attempt"]
            if slot in cached:
                raise ValueError(f"Duplicate attempt {slot} in {index}")
            cached[slot] = row
    rows = []
    for question in run["question_ids"]:
        for attempt in range(run["attempts"]):
            row = cached.pop((question, attempt), {})
            key = attempt_key(question, attempt)
            path = files.pop(key, None)
            if path is None:
                if row.get("retry") is not None:
                    raise ValueError(f"Missing indexed episode {key} in {directory}")
                row = episode_row(question, attempt, None)
            else:
                stat = path.stat()
                stamp = [stat.st_ino, stat.st_size, stat.st_mtime_ns]
                if row.get("file_stamp") != stamp or path.name != f"{key}-r{row.get('retry')}.json.gz":
                    retry = int(path.name[:-8].rsplit("-r", 1)[1])
                    episode, digest = frozen_episode(path, {"question_id": question, "attempt": attempt, "retry": retry})
                    row = episode_row(question, attempt, episode)
                    row.update(file_stamp=stamp, episode_sha256=digest)
            rows.append(row)
    if cached or files:
        raise ValueError(f"Unexpected episode or index slots in {directory}")
    return rows


def summarize(directory):
    """Write index.jsonl (one row per planned attempt) and summary.json for a baseline run."""
    directory = Path(directory)
    rows = indexed_attempts(directory)
    statuses = Counter(row["status"] for row in rows)
    started = [row for row in rows if row["retry"] is not None]
    summary = {"planned_attempts": len(rows), "statuses": dict(statuses), "answered": statuses["answered"],
               **{key: sum(row[key] for row in started) for key in ("generated_tokens", "tool_calls", "search_queries", "browses", "blocked",
                                                                      "excerpt_cache_misses", "search_cache_misses")},
               "updated_at_utc": utc_now()}
    write_jsonl(directory / "index.jsonl", rows)
    save_json(directory / "summary.json", summary)
    return summary


def run_baseline(config, directory, tool_cache=None):
    """Collect student episodes, or continue a run that exists: unfinished attempts get a new retry file.

    `tool_cache` replaces the run's own cache folder with a shared one (evaluation shares one
    across all rows, so a repeated query gets the same observation).
    """
    from filelock import FileLock

    validate_config(config)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory / ".run.lock"), timeout=0):
        if not (directory / "run.json").is_file():
            tasks, manifest = selected_records(config)
            (directory / "episodes").mkdir(exist_ok=True)
            save_json(directory / "config.json", config)
            save_json(directory / "data_manifest.json", manifest)
            write_jsonl(directory / "inputs.jsonl", tasks)
            save_json(directory / "run.json", {"stage": "baseline", "created_at_utc": utc_now(),
                                               "question_ids": [t["id"] for t in tasks], "attempts": config["baseline"]["attempts"]})
        tasks = read_jsonl(directory / "inputs.jsonl")
        student, web, stop = None, None, threading.Event()
        try:
            student = Student(config, directory)
            cache = Path(tool_cache or directory / "tool_cache").resolve()
            web = WebTools(config["tools"], cache)
            identity = {"harness_sha256": json_sha256([FINAL_STEP, TOOL_SCHEMAS, EXCERPT_METHOD, "question-attempt-turn-seed-v1"])}
            if "evaluation" in config and checkpoint_path(config["models"]):
                weights = Path(checkpoint_path(config["models"]))
                identity["weights_sha256"] = weights_identity(weights)
                identity["lineage"] = training_lineage(weights)
            save_provenance(directory, "baseline", {"student_server": student.identity, "tools": web.identity,
                                                    "tool_cache": str(cache), **identity})
            by_id = {task["id"]: task for task in tasks}
            jobs = [(by_id[row["question_id"]], row["attempt"], 0 if row["retry"] is None else row["retry"] + 1)
                    for row in indexed_attempts(directory) if row["status"] in UNFINISHED]
            with ThreadPoolExecutor(max_workers=config["baseline"]["workers"]) as pool:
                try:
                    futures = [pool.submit(run_episode, config, task, attempt, retry, directory, student, web, stop)
                               for task, attempt, retry in jobs]
                    for future in as_completed(futures):
                        record = future.result()
                        print(f"{record['question_id']} attempt {record['attempt']}: {record['status']}", flush=True)
                finally:
                    stop.set()
        finally:
            if web is not None:
                web.close()
            if student is not None:
                student.close()
            summary = summarize(directory)
        return summary


def training_lineage(weights):
    """What a fine-tuned checkpoint was trained from: SFT exports `training_lineage.json` beside the
    weights; an RL run writes `lineage.json` at its checkpoint root, some levels above an exported
    step (`global_step_N/actor/huggingface`). None when neither is found below the repository."""
    weights = Path(weights).resolve()
    if (weights / "training_lineage.json").is_file():
        return load_json(weights / "training_lineage.json")
    for folder in weights.parents:
        if folder == ROOT or ROOT not in folder.parents:
            break
        if (folder / "lineage.json").is_file():
            return load_json(folder / "lineage.json")
    return None


def show_trajectory(directory, question_id, attempt=0, chatml=False, turn=-1):
    _, record = latest_episode(directory, question_id, attempt)
    if record is None:
        raise ValueError("No saved trajectory for that question and attempt")
    if chatml:
        step = record["turns"][turn]
        if "prompt_text" not in step["response"]:
            raise ValueError("Exact ChatML is available for full collection traces only")
        print(step["response"]["prompt_text"] + step["raw_assistant_text"], end="")
    else:
        print(json.dumps({key: value for key, value in record.items() if key != "turns"}, indent=2, ensure_ascii=False))
