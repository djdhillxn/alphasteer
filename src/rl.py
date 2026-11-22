"""On-policy RLOO post-training from teacher-identified drift points.

Every SFT record marks the drift turn s* of a failed student episode. RL restarts
the current policy at the clean prefix h_{s*} -- before the teacher's turn -- so
the student makes the critical decision itself, samples K complete trajectories
with the live tools, and the judge scores them with the collection reward
(correct + format_reward_weight * format_valid). Optionally, the accepted
teacher trajectory (teacher turn plus its judged-correct continuation) joins
each group as one extra, off-policy member. Advantages are leave-one-out:

    A_i = r_i - mean_{j != i} r_j          (no std normalization)

One GPU holds one large model at a time, so each round runs as phases in
separate processes: rollout (policy vLLM server) -> grade (judge vLLM server)
-> build batch -> train (torchrun src/rl_trainer.py). Each phase records its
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from agent import ROOT, Student, attempt_key, model_api_key, server_command, server_environment, utc_now
from data import file_sha256, json_sha256, load_json, read_jsonl, save_bytes, save_json, save_provenance
from main import environment_info, load_config


# Sections of the collection configuration that define the student loop,
# tools, judge, and reward. RL inherits them unchanged so rewards stay
# comparable with the steering runs that produced the SFT data.
INHERITED_SECTIONS = ("models", "training", "inference", "baseline", "teacher", "steering", "judge", "grading", "tools")
UNFINISHED = {"pending", "running", "interrupted", "infrastructure_error"}

# The configured mixed group deliberately applies the same sequence-level RLOO
# surrogate to fresh student suffixes and the saved successful steered suffix.
# The latter is a demonstration, not a fresh sample from the current policy;
# there is no separate imitation term or teacher-specific importance correction.


def validate_rl_config(rl):
    for key in ("base_config", "sft_config", "output", "checkpoint_output"):
        if not isinstance(rl.get(key), str) or not rl[key].strip():
            raise ValueError(f"RL requires a nonempty {key}")
    for key in ("rollouts_per_prompt", "prompts_per_round", "epochs", "updates_per_round",
                "max_sequence_tokens", "rollout_workers", "server_start_timeout_seconds"):
        if type(rl.get(key)) is not int or rl[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("rollout_retries", "lr_warmup_steps"):
        if type(rl.get(key, 0)) is not int or rl.get(key, 0) < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    for key in ("include_teacher_trajectory", "skip_zero_variance_groups", "carry_optimizer_state",
                "keep_round_policies", "keep_resume_checkpoints"):
        if type(rl.get(key)) is not bool:
            raise ValueError(f"{key} must be true or false")
    for key, positive in (("learning_rate", True), ("clip_ratio", True), ("clip_grad", True),
                          ("kl_coef", False), ("weight_decay", False)):
        value = rl.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError(f"Invalid {key}")
    if not 0 <= rl.get("max_failed_fraction", 0.2) < 1:
        raise ValueError("max_failed_fraction must be in [0, 1)")
    if rl["clip_ratio"] >= 1:
        raise ValueError("clip_ratio must be smaller than 1")
    if type(rl.get("optimizer_offload", True)) is not bool:
        raise ValueError("optimizer_offload must be true or false")
    if rl.get("lr_scheduler_type", "constant") not in ("constant", "cosine"):
        raise ValueError("lr_scheduler_type must be constant or cosine")
    temperature = rl.get("rollout_temperature")
    if temperature is not None and (type(temperature) not in (int, float) or not 0 < temperature <= 2):
        raise ValueError("rollout_temperature must be null or in (0, 2]")
    # RLOO needs at least two members per group to form a leave-one-out baseline.
    if rl["rollouts_per_prompt"] + int(rl["include_teacher_trajectory"]) < 2:
        raise ValueError("Use at least 2 rollouts per prompt, or 1 plus the teacher trajectory")


def load_rl_config(path, experiment=None, seed=None):
    """Return the runtime configuration: inherited collection sections + `rl`."""
    rl = load_config(path, experiment, seed)
    validate_rl_config(rl)
    base = load_json(ROOT / rl["base_config"])
    runtime = {key: json.loads(json.dumps(base[key])) for key in INHERITED_SECTIONS}
    runtime.update(experiment=rl["experiment"], seed=rl["seed"], rl=rl)
    if rl.get("rollout_temperature") is not None:
        runtime["inference"]["temperature"] = rl["rollout_temperature"]
    return runtime


def sft_paths(runtime):
    sft = load_json(ROOT / runtime["rl"]["sft_config"])
    return (ROOT / sft["data_output"]).resolve(), (ROOT / sft["checkpoint_output"] / "final").resolve()


def output_paths(runtime):
    rl = runtime["rl"]
    return (ROOT / rl["output"]).resolve(), (ROOT / rl["checkpoint_output"]).resolve()


def owned_checkpoint(runtime, path, folder):
    """Recognize only direct round exports/states owned by this RL run.

    A skipped round can carry the SFT directory forward as its policy. Never
    infer ownership from its presence in round.json: that would delete SFT.
    """
    path = Path(path)
    parent = output_paths(runtime)[1] / folder
    return (not path.is_symlink() and path.resolve().parent == parent.resolve()
            and path.name.startswith("round-") and path.name[6:].replace("-update-", "").isdigit())


def relocate(path):
    """Saved artifacts record absolute paths from the collecting machine."""
    path = Path(path)
    if path.is_file():
        return path
    parts = path.parts
    if "runs" in parts:
        index = len(parts) - 1 - parts[::-1].index("runs")
        moved = ROOT.joinpath(*parts[index:])
        if moved.is_file():
            return moved
    raise ValueError(f"Missing source artifact: {path}")


# ---------------------------------------------------------------------------
# Prompts: one per accepted teacher intervention in the SFT export
# ---------------------------------------------------------------------------

def build_prompts(runtime):
    """Index the drift points of every SFT teacher record, with integrity checks."""
    data_dir, _ = sft_paths(runtime)
    manifest = load_json(data_dir / "manifest.json")
    if manifest.get("stage") != "training_data" or file_sha256(data_dir / "turns.jsonl") != manifest.get("turns_sha256"):
        raise ValueError("SFT data changed after preparation")
    sft = load_json(ROOT / runtime["rl"]["sft_config"])
    if manifest.get("collection_config", {}).get("sources") != sft.get("sources"):
        raise ValueError("SFT sources differ from the prepared export")
    if "models" in runtime and any(runtime["models"].get(key) != manifest["student"].get(key)
                                    for key in ("student", "student_revision", "teacher", "teacher_revision")):
        raise ValueError("RL base models differ from the SFT collection models")
    prompts, seen = [], set()
    for record in read_jsonl(data_dir / "turns.jsonl"):
        if record["kind"] != "teacher":
            continue
        source = record["source"]["files"]["candidate"]
        path = relocate(source["path"])
        if file_sha256(path) != source["sha256"]:
            raise ValueError(f"Candidate artifact changed: {path}")
        candidate = load_json(path)
        if candidate.get("status") != "completed" or not (candidate.get("validation") or {}).get("accepted"):
            raise ValueError(f"SFT candidate is not an accepted intervention: {path}")
        if runtime["rl"].get("include_teacher_trajectory") and guided_member(candidate) is None:
            raise ValueError(f"No successful steered trajectory is available: {path}")
        selection = candidate["selection"]
        if (selection["prompt_token_ids"] != record["prompt_token_ids"]
                or candidate["teacher_intervention"]["response"]["choices"][0]["token_ids"] != record["response_token_ids"]):
            raise ValueError(f"SFT record does not match its candidate: {path}")
        if len(candidate["spliced_state"]["spliced_turns"]) != selection["selected_turn"] + 1:
            raise ValueError(f"Unexpected spliced state in {path}")
        key = f"{attempt_key(candidate['question_id'], candidate['attempt'])}-{source['sha256'][:8]}"
        if key in seen:
            continue
        seen.add(key)
        prompts.append({"key": key, "question_id": candidate["question_id"], "attempt": candidate["attempt"],
                        "selected_turn": selection["selected_turn"],
                        "candidate": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
                        "candidate_sha256": source["sha256"]})
    if not prompts:
        raise ValueError("The SFT export contains no teacher interventions")
    return prompts, manifest


def load_candidate(prompt):
    path = Path(prompt["candidate"])
    return load_json(path if path.is_absolute() else ROOT / path)


def guided_member(candidate):
    """Teacher turn + first judged-correct continuation, as exact per-turn tokens."""
    selection, spliced = candidate["selection"], candidate["spliced_state"]
    boundary = len(spliced["spliced_turns"])
    for continuation in candidate.get("continuations") or []:
        grade = continuation.get("grade") or {}
        if grade.get("status") == "graded" and grade["verdict"]["correct"]:
            teacher = candidate["teacher_intervention"]["response"]["choices"][0]["token_ids"]
            turns = [{"prompt_token_ids": selection["prompt_token_ids"], "response_token_ids": teacher}]
            for step in continuation["turns"][boundary:]:
                turns.append({"prompt_token_ids": step["response"]["prompt_token_ids"],
                              "response_token_ids": step["response"]["choices"][0]["token_ids"]})
            return {"kind": "teacher", "reward": float(grade["task_reward"]), "correct": True,
                    "continuation": continuation["continuation"], "turns": turns}
    return None


# ---------------------------------------------------------------------------
# Run directory, schedule, and round state
# ---------------------------------------------------------------------------

def schedule(runtime, prompt_count):
    rl = runtime["rl"]
    per_epoch = math.ceil(prompt_count / rl["prompts_per_round"])
    return per_epoch, per_epoch * rl["epochs"]


def round_prompts(runtime, prompts, round_index):
    rl = runtime["rl"]
    per_epoch, _ = schedule(runtime, len(prompts))
    epoch, position = divmod(round_index, per_epoch)
    order = random.Random(rl["seed"] + epoch).sample(range(len(prompts)), len(prompts))
    size = rl["prompts_per_round"]
    return epoch, [prompts[i]["key"] for i in order[position * size:(position + 1) * size]]


def init_run(runtime, config_path):
    """Create or resume the RL directory; settings must not change on resume."""
    output, checkpoints = output_paths(runtime)
    rl = runtime["rl"]
    prompts, manifest = build_prompts(runtime)
    _, sft_final = sft_paths(runtime)
    if not (sft_final / "config.json").is_file():
        raise ValueError(f"Missing SFT export {sft_final}; finish SFT first")
    if file_sha256(sft_final / "tokenizer.json") != manifest["tokenizer_sha256"]:
        raise ValueError("SFT export tokenizer differs from the tokenizer of the saved token IDs")
    sft = load_json(ROOT / rl["sft_config"])
    training = load_json(sft_final.parent / "training_state.json")
    if training["config_sha256"] != json_sha256(sft) or training["data_sha256"] != manifest["turns_sha256"]:
        raise ValueError("SFT checkpoint metadata does not match the configured SFT recipe and data")
    # Hash the actual export, not just its path or tokenizer: replacing weights
    # in place must not silently change the starting policy of a resumed run.
    identity = {p.name: file_sha256(p) for p in sorted(sft_final.iterdir()) if p.is_file()}
    protected = (sft_final.parent, sft_paths(runtime)[0])
    if output == checkpoints or output in checkpoints.parents or checkpoints in output.parents:
        raise ValueError("RL output and checkpoint_output must be separate directories")
    if any(p == other or p in other.parents or other in p.parents
           for p in (output, checkpoints) for other in protected):
        raise ValueError("RL directories must be separate from the SFT data and checkpoints")
    if (output / "run.json").is_file():
        run = load_json(output / "run.json")
        if run["config_sha256"] != json_sha256(rl) or run["runtime_sha256"] != json_sha256(runtime):
            raise ValueError("RL settings changed; use a new output and checkpoint_output")
        if load_json(output / "prompts.json") != prompts:
            raise ValueError("RL prompts changed; use a new output directory")
        if run["sft_data_sha256"] != manifest["turns_sha256"] or run["sft_export_sha256"] != identity:
            raise ValueError("SFT data or checkpoint changed since RL initialization")
        if load_json(checkpoints / "run.json") != run:
            raise ValueError("RL checkpoint directory belongs to a different run")
        from tools import tool_environment

        if run["tool_identity"] != tool_environment():
            raise ValueError("The reader endpoint/model changed; restore it before resuming RL")
        return run, prompts
    if checkpoints.exists() and any(checkpoints.iterdir()):
        raise ValueError("checkpoint_output is not empty; choose a new RL directory")
    from tools import tool_environment

    tool_identity = tool_environment()
    output.mkdir(parents=True, exist_ok=False)
    checkpoints.mkdir(parents=True, exist_ok=True)
    save_json(output / "config.json", rl)
    save_json(output / "runtime.json", runtime)
    save_json(output / "prompts.json", prompts)
    environment = environment_info("rl")
    save_json(output / "environment.json", environment)
    save_provenance(output, environment)
    run = {"schema_version": 1, "stage": "rl", "created_at_utc": utc_now(), "config_path": str(config_path),
           "config_sha256": json_sha256(rl), "runtime_sha256": json_sha256(runtime),
           "sft_data_sha256": manifest["turns_sha256"], "sft_final": str(sft_final),
           "sft_export_sha256": identity, "tool_identity": tool_identity,
           "prompt_count": len(prompts)}
    save_json(checkpoints / "run.json", run)
    save_json(output / "run.json", run)
    return run, prompts


def round_dir(runtime, round_index):
    return output_paths(runtime)[0] / f"round-{round_index:03d}"


def latest_policy(runtime, round_index):
    """Weights to serve and state to resume for `round_index` (previous finished round)."""
    _, sft_final = sft_paths(runtime)
    for previous in range(round_index - 1, -1, -1):
        state = load_json(round_dir(runtime, previous) / "round.json")
        if state.get("policy_path"):
            return Path(state["policy_path"]), state.get("state_path")
    return sft_final, None


def round_state(runtime, prompts, round_index):
    directory = round_dir(runtime, round_index)
    path = directory / "round.json"
    if path.is_file():
        return load_json(path)
    epoch, keys = round_prompts(runtime, prompts, round_index)
    policy, state_path = latest_policy(runtime, round_index)
    directory.mkdir(parents=True, exist_ok=True)
    state = {"round": round_index, "epoch": epoch, "prompt_keys": keys, "phase": "rollout",
             "init_policy": str(policy), "init_state": state_path, "created_at_utc": utc_now()}
    save_json(path, state)
    return state


def save_round(runtime, state):
    save_json(round_dir(runtime, state["round"]) / "round.json", state)


def rollout_path(runtime, round_index, key, k):
    return round_dir(runtime, round_index) / "rollouts" / f"{key}-k{k}.json.gz"


# ---------------------------------------------------------------------------
# Phase 1: policy rollouts from the drift prefix h_{s*}
# ---------------------------------------------------------------------------

def rollout_one(runtime, round_index, prompt, candidate, k, student, web, stop):
    from steering import run_student_continuation

    selection = candidate["selection"]
    prefix_turns = candidate["spliced_state"]["spliced_turns"][:-1]
    seed_key = f"{prompt['key']}:rl:{runtime['experiment']}:r{round_index}:k{k}"
    record = None
    for retry in range(runtime["rl"].get("rollout_retries", 2) + 1):
        record = run_student_continuation(
            config=runtime, task=candidate["task"], question_id=prompt["question_id"], attempt=prompt["attempt"],
            continuation_idx=k, initial_messages=selection["steering_messages"], initial_turns=prefix_turns,
            initial_tool_calls=selection["prefix_tool_calls"],
            initial_generated_tokens=selection["prefix_generated_tokens"],
            initial_search_queries=selection["prefix_search_queries"],
            student=student, web=web, stop=stop, seed_key=seed_key)
        if record["status"] not in UNFINISHED or stop.is_set():
            break
    record["rl"] = {"round": round_index, "prompt_key": prompt["key"], "sample": k, "retries": retry,
                    "prefix_turns": len(prefix_turns), "policy": runtime["models"].get("student_served_root")}
    record["grade"] = None
    save_json(rollout_path(runtime, round_index, prompt["key"], k), record)
    return record["status"]


def rollout_round(runtime, prompts, state):
    from tools import WebTools

    rl = runtime["rl"]
    by_key = {prompt["key"]: prompt for prompt in prompts}
    jobs = []
    for key in state["prompt_keys"]:
        for k in range(rl["rollouts_per_prompt"]):
            path = rollout_path(runtime, state["round"], key, k)
            if path.is_file() and load_json(path)["status"] not in UNFINISHED:
                continue
            jobs.append((key, k))
    if not jobs:
        return {"rollouts": 0}
    (round_dir(runtime, state["round"]) / "rollouts").mkdir(parents=True, exist_ok=True)
    candidates = {key: load_candidate(by_key[key]) for key in {key for key, _ in jobs}}
    student = Student(runtime, round_dir(runtime, state["round"]))
    web = WebTools(runtime["tools"], output_paths(runtime)[0] / "tool_cache")
    stop = threading.Event()
    statuses = {}
    try:
        with ThreadPoolExecutor(max_workers=rl["rollout_workers"]) as pool:
            futures = {pool.submit(rollout_one, runtime, state["round"], by_key[key], candidates[key], k,
                                   student, web, stop): (key, k) for key, k in jobs}
            try:
                for done, future in enumerate(as_completed(futures), 1):
                    status = future.result()
                    statuses[status] = statuses.get(status, 0) + 1
                    print(json.dumps({"round": state["round"], "rollouts_done": done, "of": len(jobs),
                                      "status": status}), flush=True)
            except BaseException:
                stop.set()
                raise
    finally:
        student.close()
        web.close()
    return statuses


# ---------------------------------------------------------------------------
# Phase 2: judge every finished rollout
# ---------------------------------------------------------------------------

def grade_record(judge, runtime, record):
    from grading import format_assessment

    weight = runtime["grading"]["format_reward_weight"]
    fmt = format_assessment(record)
    if record["status"] != "answered":
        return {"status": "graded", "method": "no_final_answer", "request": None, "response": None,
                "verdict": {"correct": False, "extracted_answer": None,
                            "reason": "No completed final answer: " + record["status"]},
                "format": fmt, "task_reward": weight * int(fmt["valid"])}
    grade = judge.evaluate(record)
    grade["format"] = fmt
    if grade["status"] == "graded":
        grade["task_reward"] = int(grade["verdict"]["correct"]) + weight * int(fmt["valid"])
    return grade


def grade_round(runtime, state):
    from grading import Judge

    paths = []
    for key in state["prompt_keys"]:
        for k in range(runtime["rl"]["rollouts_per_prompt"]):
            path = rollout_path(runtime, state["round"], key, k)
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
        record["grade"] = grade_record(judge, runtime, record)
        save_json(path, record)
        return record["grade"]["status"]

    statuses = {}
    try:
        with ThreadPoolExecutor(max_workers=runtime["grading"]["workers"]) as pool:
            for future in as_completed([pool.submit(grade_path, path) for path in paths]):
                status = future.result()
                statuses[status] = statuses.get(status, 0) + 1
    finally:
        judge.close()
    return statuses


# ---------------------------------------------------------------------------
# Phase 3: groups -> RLOO advantages -> packed training sequences
# ---------------------------------------------------------------------------

def rloo_advantages(rewards):
    total, n = sum(rewards), len(rewards)
    return [reward - (total - reward) / (n - 1) for reward in rewards]


def pack_turns(turns):
    """Merge consecutive turns whose next prompt extends the previous sequence.

    In a tool loop Qwen3's template re-renders earlier assistant turns exactly,
    so turn t+1's prompt usually begins with turn t's prompt + response. One
    packed sequence then trains every turn in a single forward pass instead of
    re-encoding the growing history per turn. Whenever re-rendering differs
    (e.g. after the final-step user message strips earlier reasoning), a new
    sequence starts, so the trained tokens are always the exact sampled ones.
    """
    sequences = []
    for turn in turns:
        prompt, response = turn["prompt_token_ids"], turn["response_token_ids"]
        if not prompt or not response:
            continue
        if sequences:
            current = sequences[-1]
            n = len(current["input_ids"])
            if len(prompt) >= n and prompt[:n] == current["input_ids"]:
                current["input_ids"] += prompt[n:] + response
                current["loss_mask"] += [0] * (len(prompt) - n) + [1] * len(response)
                continue
        sequences.append({"input_ids": list(prompt) + list(response), "loss_mask": [0] * len(prompt) + [1] * len(response)})
    return sequences


def student_member(record):
    start = record["rl"]["prefix_turns"]
    turns = [{"prompt_token_ids": step["response"]["prompt_token_ids"],
              "response_token_ids": step["response"]["choices"][0]["token_ids"]}
             for step in record["turns"][start:]]
    grade = record["grade"]
    return {"kind": "student", "sample": record["rl"]["sample"], "reward": float(grade["task_reward"]),
            "correct": bool(grade["verdict"]["correct"]), "status": record["status"], "turns": turns}


def build_batch(runtime, prompts, state):
    rl = runtime["rl"]
    by_key = {prompt["key"]: prompt for prompt in prompts}
    sequences, groups = [], []
    failed = total = 0
    for key in state["prompt_keys"]:
        members = []
        for k in range(rl["rollouts_per_prompt"]):
            total += 1
            path = rollout_path(runtime, state["round"], key, k)
            record = load_json(path) if path.is_file() else None
            # Infrastructure and judge failures are missing labels, never wrong answers.
            if record is None or record["status"] in UNFINISHED or (record.get("grade") or {}).get("status") != "graded":
                failed += 1
                continue
            members.append(student_member(record))
        if rl["include_teacher_trajectory"]:
            guided = guided_member(load_candidate(by_key[key]))
            if guided is None:
                raise ValueError(f"{key}: the requested successful steered trajectory is missing")
            members.append(guided)
        rewards = [member["reward"] for member in members]
        group = {"key": key, "rewards": rewards, "kinds": [member["kind"] for member in members],
                 "correct": [member["correct"] for member in members]}
        if len(members) < 2:
            group["skipped"] = "fewer_than_two_members"
        elif rl["skip_zero_variance_groups"] and not rl["kl_coef"] and max(rewards) == min(rewards):
            group["skipped"] = "zero_variance"
        else:
            advantages = rloo_advantages(rewards)
            group["advantages"] = advantages
            for index, (member, advantage) in enumerate(zip(members, advantages)):
                for sequence in pack_turns(member["turns"]):
                    if len(sequence["input_ids"]) > rl["max_sequence_tokens"]:
                        raise ValueError(f"{key}: packed sequence exceeds max_sequence_tokens")
                    sequences.append({**sequence, "advantage": advantage, "group": key,
                                      "member": index, "kind": member["kind"]})
        groups.append(group)
    if total and failed / total > rl.get("max_failed_fraction", 0.2):
        raise ValueError(f"{failed}/{total} rollouts lack a reward (infrastructure/judge errors); "
                         "fix the services and rerun to retry them")
    student = [r for g in groups for r, kind in zip(g["rewards"], g["kinds"]) if kind == "student"]
    correct = [c for g in groups for c, kind in zip(g["correct"], g["kinds"]) if kind == "student"]
    weight = runtime["grading"]["format_reward_weight"]
    summary = {
        "groups": len(groups), "groups_used": sum("advantages" in g for g in groups),
        "zero_variance_groups": sum(g.get("skipped") == "zero_variance" for g in groups),
        "missing_rewards": failed, "student_samples": len(student),
        "student_mean_reward": sum(student) / len(student) if student else None,
        # A reward of at least 1 means the judge marked the answer correct.
        # Use the explicit verdict even when format_reward_weight is set to 1.
        "student_accuracy": sum(correct) / len(correct) if correct else None,
        "student_pass_at_k": (sum(any(c for c, kind in zip(g["correct"], g["kinds"]) if kind == "student")
                                  for g in groups) / len(groups)) if groups else None,
        "teacher_mean_advantage": _mean([a for g in groups for a, kind in zip(g.get("advantages", []), g["kinds"])
                                         if kind == "teacher"]),
        "sequences": len(sequences), "response_tokens": sum(sum(s["loss_mask"]) for s in sequences),
        "total_tokens": sum(len(s["input_ids"]) for s in sequences), "format_reward_weight": weight,
    }
    directory = round_dir(runtime, state["round"])
    payload = "".join(json.dumps(s, separators=(",", ":")) + "\n" for s in sequences).encode()
    save_bytes(directory / "batch.jsonl", payload)
    save_json(directory / "groups.json", groups)
    summary["batch_sha256"] = file_sha256(directory / "batch.jsonl")
    summary["groups_sha256"] = file_sha256(directory / "groups.json")
    return summary


def _mean(values):
    return sum(values) / len(values) if values else None


# ---------------------------------------------------------------------------
# Server management (one model on the GPU at a time)
# ---------------------------------------------------------------------------

def policy_server_command(runtime, model_path):
    """The student launcher, serving a local fine-tuned export instead of the Hub revision."""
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
    from grading import judge_server_command, judge_shares_teacher_server

    if judge_shares_teacher_server(runtime):
        from steering import teacher_server_command

        return teacher_server_command(runtime), runtime["teacher"]
    return judge_server_command(runtime), runtime["judge"]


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
    prompts, manifest = build_prompts(runtime)
    per_epoch, total = schedule(runtime, len(prompts))
    _, sft_final = sft_paths(runtime)
    rl = runtime["rl"]
    return {
        "prompts": len(prompts), "rollouts_per_prompt": rl["rollouts_per_prompt"],
        "include_teacher_trajectory": rl["include_teacher_trajectory"],
        "rounds_per_epoch": per_epoch, "total_rounds": total,
        "group_size": rl["rollouts_per_prompt"] + int(rl["include_teacher_trajectory"]),
        "teacher_trajectories_available": sum(guided_member(load_candidate(p)) is not None for p in prompts),
        "sft_final": str(sft_final), "sft_final_exists": (sft_final / "config.json").is_file(),
        "policy_server": policy_server_command(runtime, sft_final),
        "judge_server": judge_command(runtime)[0],
        "trainer": trainer_command(config_path, 0),
        "rollout_temperature": runtime["inference"]["temperature"],
        "updates_per_round": rl["updates_per_round"], "learning_rate": rl["learning_rate"],
        "kl_coef": rl["kl_coef"], "reference_policy": str(sft_final) if rl["kl_coef"] else None,
        "objective": "sequence-level clipped RLOO; mean across groups and members; sum suffix token logprobs",
        "teacher_treatment": "same surrogate as student trajectories; no separate imitation or behavior correction",
        "training_started": False,
    }


def trainer_command(config_path, round_index):
    return [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1",
            str(ROOT / "src" / "rl_trainer.py"), "--config", str(Path(config_path).resolve()), "--round", str(round_index)]


def retry_phase(runtime, state):
    """Find the earliest missing result without replacing completed rollouts."""
    needs_grade = False
    for key in state["prompt_keys"]:
        for k in range(runtime["rl"]["rollouts_per_prompt"]):
            path = rollout_path(runtime, state["round"], key, k)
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
    run, prompts = init_run(runtime, config_path)
    output, checkpoints = output_paths(runtime)
    _, total = schedule(runtime, len(prompts))
    timeout = rl["server_start_timeout_seconds"]
    for round_index in range(total):
        state = round_state(runtime, prompts, round_index)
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
                state["rollout_statuses"] = rollout_round(served, prompts, state)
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
                state["batch"] = build_batch(runtime, prompts, state)
            except ValueError:
                state["phase"] = retry_phase(runtime, state)
                save_round(runtime, state)
                raise
            print(json.dumps({"round": round_index, "batch": state["batch"]}), flush=True)
            if state["batch"]["sequences"]:
                state["phase"] = "train"
            else:
                # No learning signal (e.g. every group agreed); keep the current policy.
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
        summary = {"final_model": None, "note": "No round produced an update; the SFT export is unchanged"}
    else:
        # Keep the last round export until promotion and all state writes have
        # succeeded. A crash during copying can then safely repeat this step.
        if not final.exists():
            partial = checkpoints / "final.partial"
            if partial.exists():
                shutil.rmtree(partial)
            shutil.copytree(policy, partial)
            partial.rename(final)
        if load_json(final / "rl_export.json") != load_json(policy / "rl_export.json"):
            raise ValueError("Existing final export differs from the last RL round")
        for index in range(total):
            state = load_json(round_dir(runtime, index) / "round.json")
            if state.get("policy_path") == str(policy):
                state["policy_path"] = str(final)
                save_round(runtime, state)
        if not runtime["rl"]["keep_round_policies"]:
            shutil.rmtree(policy)
        summary = {"final_model": str(final)}
    # Perform retention on repeated finalization too, including a restart just
    # after promotion. Never remove a source SFT directory or an arbitrary path.
    if not runtime["rl"]["keep_resume_checkpoints"]:
        for index in range(total):
            state = load_json(round_dir(runtime, index) / "round.json")
            path = state.get("state_path")
            if path and owned_checkpoint(runtime, path, "states") and Path(path).is_dir():
                shutil.rmtree(path)
    summary["rounds"] = [load_json(round_dir(runtime, i) / "round.json").get("batch") for i in range(total)]
    save_json(output / "summary.json", summary)
    return summary
