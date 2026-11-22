"""On-policy group RL (RLOO) for the search agent on fresh DeepForge questions.

A round takes `prompts_per_round` questions from the RL pool and samples G =
`rollouts_per_prompt` complete trajectories for each one from the current policy,
with the live tools, starting from the question exactly as baseline collection
does. The judge marks each final answer, and the reward is that verdict alone:
r = 1 if correct, else 0. Advantages are leave-one-out within a question's group:

    A_i = r_i - mean_{j != i} r_j          (no std normalization)

A group whose rewards are all equal (every rollout right, or every rollout wrong)
has A = 0 for every member, so it carries no learning signal and is skipped.
Prompt and tool-observation tokens are context; only the policy's own tokens
(reasoning, tool calls, answer) are trained.

The pool is a slice of the DeepForge training split (never an evaluation
benchmark), minus the questions of an SFT buffer, so RL does not revisit states
SFT already fit. Rollouts sample at temperature 1 with no top-k/top-p, so the raw
log-probabilities vLLM returns are the sampling policy's; the trainer uses them
for its importance correction (see rl_trainer.py).

One GPU holds one large model at a time, so each round still runs as phases in
separate processes: rollout (policy vLLM server) -> grade (judge vLLM server) ->
build batch -> train (torchrun src/rl_trainer.py). Each phase records its
completion in round.json, so rerunning `main.py rl` resumes where it stopped.
"""

import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import (ROOT, UNFINISHED, Student, attempt_key, model_api_key, new_episode, rollout, server_command,
                   server_environment, utc_now)
from data import load_json, read_jsonl, save_bytes, save_json, save_provenance
from main import load_config


# Sections of the collection configuration that define the student loop, the
# training pool, tools, judge, and grading. RL inherits them unchanged so its
# rewards mean the same as in collection. The teacher section is only there
# because the judge shares the teacher's Qwen3-32B server.
INHERITED_SECTIONS = ("models", "data", "inference", "teacher", "judge", "grading", "tools")

# Rollouts sample from the raw policy: temperature 1, no top-k/top-p truncation.
# The log-probabilities vLLM returns (--logprobs-mode raw_logprobs) are then the
# probabilities the tokens were actually sampled with, which the trainer's
# importance weights rely on. Qwen3's recommended 0.6/0.95/20 stays for evaluation.
ROLLOUT_SAMPLING = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}


def validate_rl_config(rl):
    for key in ("base_config", "output", "checkpoint_output"):
        if not isinstance(rl.get(key), str) or not rl[key].strip():
            raise ValueError(f"RL requires a nonempty {key}")
    for key in ("initial_policy", "exclude_sft_data"):
        if rl.get(key) is not None and (not isinstance(rl[key], str) or not rl[key].strip()):
            raise ValueError(f"{key} must be null or a path")
    questions = rl.get("questions") or {}
    if (type(questions.get("offset")) is not int or questions["offset"] < 0
            or type(questions.get("limit")) is not int or questions["limit"] < 1):
        raise ValueError("questions needs an integer offset >= 0 and limit >= 1")
    for key in ("rollouts_per_prompt", "prompts_per_round", "epochs", "max_sequence_tokens", "rollout_workers",
                "server_start_timeout_seconds"):
        if type(rl.get(key)) is not int or rl[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    # RLOO needs at least two members per group to form a leave-one-out baseline.
    if rl["rollouts_per_prompt"] < 2:
        raise ValueError("rollouts_per_prompt must be at least 2")
    for key in ("rollout_retries", "lr_warmup_steps"):
        if type(rl.get(key)) is not int or rl[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("carry_optimizer_state", "optimizer_offload", "keep_round_policies", "keep_resume_checkpoints"):
        if type(rl.get(key)) is not bool:
            raise ValueError(f"{key} must be true or false")
    for key, positive in (("learning_rate", True), ("clip_grad", True), ("weight_decay", False)):
        value = rl.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError(f"Invalid {key}")
    if type(rl.get("tis_cap")) not in (int, float) or not math.isfinite(rl["tis_cap"]) or rl["tis_cap"] < 1:
        raise ValueError("tis_cap must be a finite number >= 1")
    if type(rl.get("max_failed_fraction")) not in (int, float) or not 0 <= rl["max_failed_fraction"] < 1:
        raise ValueError("max_failed_fraction must be in [0, 1)")
    if rl.get("lr_scheduler_type") not in ("constant", "cosine"):
        raise ValueError("lr_scheduler_type must be constant or cosine")


def load_rl_config(path, experiment=None, seed=None):
    """Return the runtime configuration: inherited collection sections + `rl`."""
    rl = load_config(path, experiment, seed)
    validate_rl_config(rl)
    base = load_json(ROOT / rl["base_config"])
    runtime = {key: json.loads(json.dumps(base[key])) for key in INHERITED_SECTIONS}
    if runtime["data"]["name"] != "deepforge":
        raise ValueError("RL trains on DeepForge; evaluation benchmarks stay out of training")
    runtime.update(experiment=rl["experiment"], seed=rl["seed"], rl=rl)
    runtime["inference"].update(ROLLOUT_SAMPLING)
    return runtime


def output_paths(runtime):
    rl = runtime["rl"]
    return (ROOT / rl["output"]).resolve(), (ROOT / rl["checkpoint_output"]).resolve()


def owned_checkpoint(runtime, path, folder):
    """Recognize only direct round exports/states owned by this RL run.

    A skipped round carries the previous policy forward, which for early rounds is
    the initial policy (the base model or an SFT export). Never infer ownership from
    a path's presence in round.json: that would delete the initial policy.
    """
    path = Path(path)
    parent = output_paths(runtime)[1] / folder
    return (not path.is_symlink() and path.resolve().parent == parent.resolve()
            and path.name.startswith("round-") and path.name[6:].isdigit())


# ---------------------------------------------------------------------------
# The question pool and the starting policy
# ---------------------------------------------------------------------------

def rl_questions(runtime):
    """The RL pool: a slice of the DeepForge training split, minus the questions in the SFT buffer.

    Returns (tasks, number excluded). The slice is explicit in the config, so RL questions can
    be kept apart from the questions used for steering collection.
    """
    from data import load_dataset

    data, rl = runtime["data"], runtime["rl"]
    records, _ = load_dataset(data, ROOT / data["directory"], data.get("split"))
    start, count = rl["questions"]["offset"], rl["questions"]["limit"]
    if start + count > len(records):
        raise ValueError(f"The RL slice exceeds the {len(records)} questions of the DeepForge split")
    pool = records[start:start + count]
    excluded = set()
    if rl.get("exclude_sft_data"):
        turns = ROOT / Path(rl["exclude_sft_data"]).expanduser() / "turns.jsonl"
        excluded = {record["source"]["question_id"] for record in read_jsonl(turns)}
    tasks = [task for task in pool if task["id"] not in excluded]
    if not tasks:
        raise ValueError("The RL pool is empty after excluding SFT questions")
    return tasks, len(pool) - len(tasks)


def initial_policy(runtime):
    """Local weights the run starts from: an exported model directory, or the pinned base student."""
    path = runtime["rl"].get("initial_policy")
    if path:
        path = (ROOT / Path(path).expanduser()).resolve()
        if not (path / "config.json").is_file():
            raise ValueError(f"{path} is not an exported model directory")
        return path
    from huggingface_hub import snapshot_download

    models = runtime["models"]
    return Path(snapshot_download(repo_id=models["student"], revision=models["student_revision"]))


# ---------------------------------------------------------------------------
# Run directory, schedule, and round state
# ---------------------------------------------------------------------------

def schedule(runtime, question_count):
    rl = runtime["rl"]
    per_epoch = math.ceil(question_count / rl["prompts_per_round"])
    return per_epoch, per_epoch * rl["epochs"]


def round_prompts(runtime, questions, round_index):
    """The question IDs of one round: each epoch visits the pool once, in a seeded order."""
    rl = runtime["rl"]
    per_epoch, _ = schedule(runtime, len(questions))
    epoch, position = divmod(round_index, per_epoch)
    order = random.Random(rl["seed"] + epoch).sample(range(len(questions)), len(questions))
    size = rl["prompts_per_round"]
    return epoch, [questions[i]["id"] for i in order[position * size:(position + 1) * size]]


def init_run(runtime, config_path):
    """Create the RL directories on the first start; a rerun continues the saved run.

    Provenance is a record: every start appends the Git state and the current RL settings
    to provenance.json, and nothing refuses to resume because code or settings changed.
    The question pool and the starting policy are fixed when the run is created.
    """
    output, checkpoints = output_paths(runtime)
    if output == checkpoints or output in checkpoints.parents or checkpoints in output.parents:
        raise ValueError("RL output and checkpoint_output must be separate directories")
    if (output / "run.json").is_file():
        save_provenance(output, "rl", {"rl_config": runtime["rl"]})
        return load_json(output / "run.json"), load_json(output / "questions.json")
    # Cleanup deletes round-* directories under checkpoint_output, so never share it with another run.
    if checkpoints.exists() and any(checkpoints.iterdir()):
        raise ValueError("checkpoint_output is not empty; choose a new RL directory")
    questions, excluded = rl_questions(runtime)
    policy = initial_policy(runtime)
    output.mkdir(parents=True, exist_ok=False)
    checkpoints.mkdir(parents=True, exist_ok=True)
    save_json(output / "config.json", runtime["rl"])
    save_json(output / "runtime.json", runtime)
    save_json(output / "questions.json", questions)
    save_provenance(output, "rl", {"rl_config": runtime["rl"]})
    run = {"stage": "rl", "created_at_utc": utc_now(), "config_path": str(config_path),
           "initial_policy": str(policy), "question_count": len(questions), "excluded_sft_questions": excluded}
    save_json(output / "run.json", run)
    return run, questions


def round_dir(runtime, round_index):
    return output_paths(runtime)[0] / f"round-{round_index:03d}"


def latest_policy(runtime, round_index):
    """Weights to serve and optimizer state to resume for `round_index` (the previous finished round)."""
    for previous in range(round_index - 1, -1, -1):
        state = load_json(round_dir(runtime, previous) / "round.json")
        if state.get("policy_path"):
            return Path(state["policy_path"]), state.get("state_path")
    return Path(load_json(output_paths(runtime)[0] / "run.json")["initial_policy"]), None


def round_state(runtime, questions, round_index):
    directory = round_dir(runtime, round_index)
    path = directory / "round.json"
    if path.is_file():
        return load_json(path)
    epoch, keys = round_prompts(runtime, questions, round_index)
    policy, state_path = latest_policy(runtime, round_index)
    directory.mkdir(parents=True, exist_ok=True)
    state = {"round": round_index, "epoch": epoch, "prompt_keys": keys, "phase": "rollout",
             "init_policy": str(policy), "init_state": state_path, "created_at_utc": utc_now()}
    save_json(path, state)
    return state


def save_round(runtime, state):
    save_json(round_dir(runtime, state["round"]) / "round.json", state)


def rollout_path(runtime, round_index, question_id, k):
    """Sample k of a question is attempt k, so its file name matches baseline episode names."""
    return round_dir(runtime, round_index) / "rollouts" / f"{attempt_key(question_id, k)}.json.gz"


# ---------------------------------------------------------------------------
# Phase 1: policy rollouts from the question
# ---------------------------------------------------------------------------

def rollout_one(runtime, round_index, task, k, student, web, stop):
    """Sample k: one complete trajectory of the current policy, started from the question.

    The seed key names the round, and `attempt` = k separates the G samples of a group. A retry
    after an infrastructure error restarts the trajectory with the same seeds.
    """
    record = None
    for retry in range(runtime["rl"]["rollout_retries"] + 1):
        record = rollout(runtime, new_episode(runtime, task, k, retry), student, web, stop,
                         f"{task['id']}:rl:r{round_index}")
        if record["status"] not in UNFINISHED or stop.is_set():
            break
    record["rl"] = {"round": round_index, "sample": k, "policy": runtime["models"]["student_served_root"]}
    record["grade"] = None
    save_json(rollout_path(runtime, round_index, task["id"], k), record)
    return record["status"]


def rollout_round(runtime, questions, state):
    from tools import WebTools

    rl = runtime["rl"]
    tasks = {task["id"]: task for task in questions}
    jobs = []
    for question_id in state["prompt_keys"]:
        for k in range(rl["rollouts_per_prompt"]):
            path = rollout_path(runtime, state["round"], question_id, k)
            if path.is_file() and load_json(path)["status"] not in UNFINISHED:
                continue
            jobs.append((question_id, k))
    if not jobs:
        return {"rollouts": 0}
    (round_dir(runtime, state["round"]) / "rollouts").mkdir(parents=True, exist_ok=True)
    student = Student(runtime, round_dir(runtime, state["round"]))
    web = WebTools(runtime["tools"], output_paths(runtime)[0] / "tool_cache")
    stop = threading.Event()
    statuses = Counter()
    try:
        with ThreadPoolExecutor(max_workers=rl["rollout_workers"]) as pool:
            futures = [pool.submit(rollout_one, runtime, state["round"], tasks[question_id], k, student, web, stop)
                       for question_id, k in jobs]
            try:
                for done, future in enumerate(as_completed(futures), 1):
                    status = future.result()
                    statuses[status] += 1
                    print(json.dumps({"round": state["round"], "rollouts_done": done, "of": len(jobs),
                                      "status": status}), flush=True)
            except BaseException:
                stop.set()
                raise
    finally:
        student.close()
        web.close()
    return dict(statuses)


# ---------------------------------------------------------------------------
# Phase 2: judge every finished rollout
# ---------------------------------------------------------------------------

def grade_round(runtime, state):
    from grading import Judge, grade

    paths = []
    for question_id in state["prompt_keys"]:
        for k in range(runtime["rl"]["rollouts_per_prompt"]):
            path = rollout_path(runtime, state["round"], question_id, k)
            if not path.is_file():
                continue
            record = load_json(path)
            if record["status"] not in UNFINISHED and (record.get("grade") or {}).get("status") != "graded":
                paths.append(path)
    if not paths:
        return {"graded": 0}
    judge = Judge(runtime)

    def grade_path(path):
        record = load_json(path)
        record["grade"] = grade(runtime, judge, record)
        save_json(path, record)
        return record["grade"]["status"]

    statuses = Counter()
    try:
        with ThreadPoolExecutor(max_workers=runtime["grading"]["workers"]) as pool:
            for future in as_completed([pool.submit(grade_path, path) for path in paths]):
                statuses[future.result()] += 1
    finally:
        judge.close()
    return dict(statuses)


# ---------------------------------------------------------------------------
# Phase 3: groups -> RLOO advantages -> packed training sequences
# ---------------------------------------------------------------------------

def rloo_advantages(rewards):
    total, n = sum(rewards), len(rewards)
    return [reward - (total - reward) / (n - 1) for reward in rewards]


def trajectory_turns(record):
    """Exact prompt/generated token IDs and vLLM's raw log-probabilities for every policy turn."""
    turns = []
    for step in record["turns"]:
        choice = step["response"]["choices"][0]
        logprobs = [entry["logprob"] for entry in choice["logprobs"]["content"]]
        if len(logprobs) != len(choice["token_ids"]) or not all(math.isfinite(value) for value in logprobs):
            raise ValueError(f"{record['question_id']}: turn {step['turn']} lacks one finite log-probability per token")
        turns.append({"prompt_token_ids": step["response"]["prompt_token_ids"],
                      "response_token_ids": choice["token_ids"], "response_logprobs": logprobs})
    return turns


def pack_turns(turns):
    """Merge consecutive turns whose next prompt extends the previous sequence.

    In a tool loop Qwen3's template re-renders earlier assistant turns exactly,
    so turn t+1's prompt usually begins with turn t's prompt + response. One
    packed sequence then trains every turn in a single forward pass instead of
    re-encoding the growing history per turn. Whenever re-rendering differs
    (e.g. after the final-step user message strips earlier reasoning), a new
    sequence starts, so the trained tokens are always the exact sampled ones.

    Each sequence carries, position by position, the loss mask (1 on generated
    tokens) and vLLM's sampling log-probability of that token (0 elsewhere).
    """
    sequences = []
    for turn in turns:
        prompt, response, logprobs = turn["prompt_token_ids"], turn["response_token_ids"], turn["response_logprobs"]
        if not prompt or not response:
            continue
        if sequences:
            current = sequences[-1]
            n = len(current["input_ids"])
            if len(prompt) >= n and prompt[:n] == current["input_ids"]:
                gap = len(prompt) - n
                current["input_ids"] += prompt[n:] + response
                current["loss_mask"] += [0] * gap + [1] * len(response)
                current["rollout_logprobs"] += [0.0] * gap + logprobs
                continue
        sequences.append({"input_ids": list(prompt) + list(response),
                          "loss_mask": [0] * len(prompt) + [1] * len(response),
                          "rollout_logprobs": [0.0] * len(prompt) + list(logprobs)})
    return sequences


def build_batch(runtime, state):
    """Group each question's G rollouts, keep the groups with reward variance, and pack them."""
    rl = runtime["rl"]
    sequences, groups, statuses = [], [], Counter()
    failed = total = format_valid = 0
    for question_id in state["prompt_keys"]:
        members = []
        for k in range(rl["rollouts_per_prompt"]):
            total += 1
            path = rollout_path(runtime, state["round"], question_id, k)
            record = load_json(path) if path.is_file() else None
            # Infrastructure and judge failures are missing labels, never wrong answers.
            if record is None or record["status"] in UNFINISHED or (record.get("grade") or {}).get("status") != "graded":
                failed += 1
                continue
            statuses[record["status"]] += 1
            format_valid += record["grade"]["format"]["valid"]
            members.append({"sample": k, "reward": float(record["grade"]["verdict"]["correct"]),
                            "turns": trajectory_turns(record)})
        rewards = [member["reward"] for member in members]
        group = {"question_id": question_id, "samples": [member["sample"] for member in members], "rewards": rewards}
        if len(members) < 2:
            group["skipped"] = "fewer_than_two_members"
        elif max(rewards) == min(rewards):
            group["skipped"] = "all_correct" if rewards[0] else "all_wrong"
        else:
            group["advantages"] = rloo_advantages(rewards)
            for member, advantage in zip(members, group["advantages"]):
                for sequence in pack_turns(member["turns"]):
                    if len(sequence["input_ids"]) > rl["max_sequence_tokens"]:
                        raise ValueError(f"{question_id}: packed sequence exceeds max_sequence_tokens")
                    sequences.append({**sequence, "advantage": advantage, "group": question_id,
                                      "sample": member["sample"]})
        groups.append(group)
    if total and failed / total > rl["max_failed_fraction"]:
        raise ValueError(f"{failed}/{total} rollouts lack a reward (infrastructure/judge errors); "
                         "fix the services and rerun to retry them")
    rewards = [reward for group in groups for reward in group["rewards"]]
    skipped = Counter(group.get("skipped") for group in groups if "skipped" in group)
    summary = {
        "groups": len(groups), "groups_used": sum("advantages" in group for group in groups),
        "all_correct_groups": skipped["all_correct"], "all_wrong_groups": skipped["all_wrong"],
        "missing_rewards": failed, "samples": len(rewards),
        "accuracy": sum(rewards) / len(rewards) if rewards else None,
        "pass_at_group": sum(any(group["rewards"]) for group in groups) / len(groups) if groups else None,
        "format_valid": format_valid / len(rewards) if rewards else None, "statuses": dict(statuses),
        "sequences": len(sequences), "policy_tokens": sum(sum(s["loss_mask"]) for s in sequences),
        "total_tokens": sum(len(s["input_ids"]) for s in sequences),
    }
    directory = round_dir(runtime, state["round"])
    save_bytes(directory / "batch.jsonl", "".join(json.dumps(s, separators=(",", ":")) + "\n" for s in sequences).encode())
    save_json(directory / "groups.json", groups)
    return summary


# ---------------------------------------------------------------------------
# Server management (one model on the GPU at a time)
# ---------------------------------------------------------------------------

def policy_server_command(runtime, model_path):
    """The student launcher, serving a local model directory instead of the Hub revision."""
    command, result, index = server_command(runtime), [], 0
    while index < len(command):
        if command[index] in ("--revision", "--tokenizer-revision"):
            index += 2
            continue
        if command[index] == "--model":
            result += ["--model", str(model_path)]
            index += 2
            continue
        result.append(command[index])
        index += 1
    return result


def judge_command(runtime):
    """The judge shares the teacher's Qwen3-32B server."""
    from teacher import teacher_command

    return teacher_command(runtime), runtime["teacher"]


class ManagedServer:
    """Start a vLLM server, wait until healthy, and stop its whole process group."""

    def __init__(self, name, command, settings, api_key, log_path, timeout):
        self.name, self.command, self.settings = name, command, settings
        self.api_key, self.log_path, self.timeout = api_key, Path(log_path), timeout
        self.root = settings["base_url"].rstrip("/")[:-3]
        self.process = None

    def healthy(self):
        import httpx

        try:
            return httpx.get(self.root + "/health", timeout=5).status_code == 200
        except httpx.HTTPError:
            return False

    def __enter__(self):
        if self.healthy():
            raise RuntimeError(f"A server already answers at {self.root}; stop it so `rl` can manage the GPU")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("ab")
        print(f"Starting {self.name} server (log: {self.log_path})", flush=True)
        # A context manager's __exit__ is not called when __enter__ fails.
        # Include startup in this guard so Ctrl-C cannot leave a model on GPU.
        try:
            self.process = subprocess.Popen(self.command, env=server_environment(self.settings, self.api_key),
                                            stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline = time.monotonic() + self.timeout
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f"{self.name} server exited during startup; see {self.log_path}")
                if self.healthy():
                    print(f"{self.name} server ready", flush=True)
                    return self
                time.sleep(5)
            raise RuntimeError(f"{self.name} server did not become healthy within {self.timeout}s")
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        if self.process is not None and self.process.poll() is None:
            for sig, wait in ((signal.SIGINT, 90), (signal.SIGTERM, 30), (signal.SIGKILL, 30)):
                try:
                    os.killpg(self.process.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    self.process.wait(timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
        self.process = None
        if getattr(self, "log", None):
            self.log.close()
        # Let the driver release GPU memory before the next model loads.
        time.sleep(5)
        return False


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def require_gpu_environment():
    from importlib.metadata import version

    from agent import VLLM_VERSION

    if sys.platform != "linux" or version("vllm").split("+", 1)[0] != VLLM_VERSION:
        raise ValueError("Use Linux and the pinned requirements-gpu.txt environment")


def rl_plan(runtime, config_path):
    """What `rl` would run, without loading a model or contacting a server."""
    questions, excluded = rl_questions(runtime)
    per_epoch, total = schedule(runtime, len(questions))
    rl, models = runtime["rl"], runtime["models"]
    return {
        "questions": len(questions), "excluded_sft_questions": excluded,
        "depth_counts": dict(sorted(Counter(str(task.get("depth")) for task in questions).items())),
        "rollouts_per_prompt": rl["rollouts_per_prompt"], "prompts_per_round": rl["prompts_per_round"],
        "rollouts_per_round": rl["rollouts_per_prompt"] * rl["prompts_per_round"],
        "rounds_per_epoch": per_epoch, "total_rounds": total,
        "initial_policy": rl["initial_policy"] or f"{models['student']}@{models['student_revision']}",
        "rollout_sampling": {key: runtime["inference"][key] for key in ROLLOUT_SAMPLING},
        "reward": "judge verdict: 1 if the final answer is correct, else 0",
        "objective": f"token-mean policy gradient, RLOO advantages, truncated importance weights (cap {rl['tis_cap']})",
        "policy_server": policy_server_command(runtime, "<policy directory>"),
        "judge_server": judge_command(runtime)[0],
        "trainer": trainer_command(config_path, 0),
    }


def trainer_command(config_path, round_index):
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1",
            str(ROOT / "src" / "rl_trainer.py"), "--config", str(Path(config_path).resolve()), "--round", str(round_index)]


def retry_phase(runtime, state):
    """Find the earliest missing result without replacing completed rollouts."""
    needs_grade = False
    for question_id in state["prompt_keys"]:
        for k in range(runtime["rl"]["rollouts_per_prompt"]):
            path = rollout_path(runtime, state["round"], question_id, k)
            record = load_json(path) if path.is_file() else None
            if record is None or record["status"] in UNFINISHED:
                return "rollout"
            needs_grade |= (record.get("grade") or {}).get("status") != "graded"
    return "grade" if needs_grade else "build"


def run_rl(config_path, experiment=None, seed=None):
    if experiment is not None or seed is not None:
        raise ValueError("Put experiment/seed in the RL config file; the trainer reads the same file")
    config_path = Path(config_path).resolve()
    runtime = load_rl_config(config_path)
    require_gpu_environment()
    rl = runtime["rl"]
    _, questions = init_run(runtime, config_path)
    _, total = schedule(runtime, len(questions))
    timeout = rl["server_start_timeout_seconds"]
    for round_index in range(total):
        state = round_state(runtime, questions, round_index)
        if state["phase"] == "done":
            continue
        if state["phase"] == "build":
            state["phase"] = retry_phase(runtime, state)
            save_round(runtime, state)
        directory = round_dir(runtime, round_index)
        print(json.dumps({"round": round_index, "of": total, "phase": state["phase"],
                          "policy": state["init_policy"]}), flush=True)
        if state["phase"] == "rollout":
            served = {**runtime, "models": {**runtime["models"], "student_served_root": state["init_policy"]}}
            command = policy_server_command(served, state["init_policy"])
            with ManagedServer("policy", command, served["inference"], model_api_key(served, "student"),
                               directory / "logs" / "policy_server.log", timeout):
                state["rollout_statuses"] = rollout_round(served, questions, state)
            state["phase"] = "grade"
            save_round(runtime, state)
        if state["phase"] == "grade":
            command, settings = judge_command(runtime)
            with ManagedServer("judge", command, settings, model_api_key(runtime, "judge"),
                               directory / "logs" / "judge_server.log", timeout):
                state["grade_statuses"] = grade_round(runtime, state)
            state["phase"] = "build"
            save_round(runtime, state)
        if state["phase"] == "build":
            try:
                state["batch"] = build_batch(runtime, state)
            except ValueError:
                state["phase"] = retry_phase(runtime, state)
                save_round(runtime, state)
                raise
            print(json.dumps({"round": round_index, "batch": state["batch"]}), flush=True)
            if state["batch"]["sequences"]:
                state["phase"] = "train"
            else:
                # No learning signal (every group agreed); keep the current policy.
                state.update(phase="done", trained=False, policy_path=state["init_policy"],
                             state_path=state["init_state"], finished_at_utc=utc_now())
            save_round(runtime, state)
        if state["phase"] == "train":
            log_path = directory / "logs" / "trainer.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Training round {round_index} (log: {log_path})", flush=True)
            with log_path.open("ab") as log:
                try:
                    subprocess.run(trainer_command(config_path, round_index), cwd=ROOT, check=True,
                                   stdout=log, stderr=subprocess.STDOUT)
                except subprocess.CalledProcessError as error:
                    raise RuntimeError(f"RL trainer exited with code {error.returncode}; see {log_path}. "
                                       "Rerun the same RL command to recover.") from None
            state = load_json(directory / "round.json")
            if state["phase"] != "done":
                raise RuntimeError(f"Trainer did not finish round {round_index}; see {log_path}")
            print(json.dumps({"round": round_index, "train": state.get("train")}), flush=True)
        cleanup_rounds(runtime, round_index)
    return finalize(runtime, total)


def cleanup_rounds(runtime, finished):
    """Keep only the newest policy export and resumable state."""
    rl = runtime["rl"]
    current = load_json(round_dir(runtime, finished) / "round.json")
    keep = {current.get("policy_path"), current.get("state_path")}
    for previous in range(finished):
        state = load_json(round_dir(runtime, previous) / "round.json")
        for field, enabled in (("policy_path", not rl["keep_round_policies"]),
                               ("state_path", not rl["keep_resume_checkpoints"])):
            path = state.get(field)
            folder = "policies" if field == "policy_path" else "states"
            if enabled and path and path not in keep and owned_checkpoint(runtime, path, folder) and Path(path).is_dir():
                shutil.rmtree(path)


def finalize(runtime, total):
    """Promote the newest trained policy to checkpoint_output/final."""
    output, checkpoints = output_paths(runtime)
    policy, state_path = latest_policy(runtime, total)
    final = checkpoints / "final"
    if policy.resolve() == final.resolve() and (final / "config.json").is_file():
        summary = {"final_model": str(final)}
    elif not owned_checkpoint(runtime, policy, "policies"):
        summary = {"final_model": None, "note": "No round produced an update; the initial policy is unchanged"}
    else:
        # Keep the last round export until promotion and all state writes have
        # succeeded. A crash during copying can then safely repeat this step.
        if not final.exists():
            partial = checkpoints / "final.partial"
            if partial.exists():
                shutil.rmtree(partial)
            shutil.copytree(policy, partial)
            partial.rename(final)
        for index in range(total):
            state = load_json(round_dir(runtime, index) / "round.json")
            if state.get("policy_path") == str(policy):
                state["policy_path"] = str(final)
                save_round(runtime, state)
        if not runtime["rl"]["keep_round_policies"]:
            shutil.rmtree(policy)
        summary = {"final_model": str(final)}
    # Perform retention on repeated finalization too, including a restart just
    # after promotion. Never remove the initial policy or an arbitrary path.
    if not runtime["rl"]["keep_resume_checkpoints"]:
        for index in range(total):
            state = load_json(round_dir(runtime, index) / "round.json")
            path = state.get("state_path")
            if path and owned_checkpoint(runtime, path, "states") and Path(path).is_dir():
                shutil.rmtree(path)
    summary["rounds"] = [load_json(round_dir(runtime, i) / "round.json").get("batch") for i in range(total)]
    save_json(output / "summary.json", summary)
    return summary
