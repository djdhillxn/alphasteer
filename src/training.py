"""Prepare provenance-checked turn records and plans; never launch training here."""

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from data import file_sha256, json_sha256, load_json, save_bytes, save_json, save_provenance
from explorer import artifacts, experiment, run_chain
from main import environment_info


ROOT = Path(__file__).resolve().parents[1]


def training_record(step, prompt_ids, kind, task, source, metrics=None, teacher_logprobs=None):
    """A response is the only supervised span; history and observations are input.

    Exact token IDs avoid retokenizing ChatML or accidentally dropping reasoning.
    Behavior probabilities are raw model log probabilities from collection, not
    probabilities of the temperature/top-k sampling distribution. Preserve that
    distinction instead of promising exact off-policy importance correction.
    """
    selected = step["response"]["choices"][0]
    ids = selected.get("token_ids") or []
    old_lp = [p["logprob"] for p in (selected.get("logprobs") or {}).get("content") or []]
    if not ids or not prompt_ids or len(ids) != len(old_lp):
        raise ValueError(f"Unaligned token IDs/log probabilities: {source}")
    if teacher_logprobs is not None and len(teacher_logprobs) != len(ids):
        raise ValueError(f"Unaligned cached teacher scores: {source}")
    if not all(math.isfinite(x) for x in old_lp + (teacher_logprobs or [])):
        raise ValueError(f"Nonfinite saved log probabilities: {source}")
    return {
        "kind": kind, "task": task, "source": source,
        "prompt_token_ids": prompt_ids, "response_token_ids": ids,
        "behavior_logprobs": old_lp, "teacher_logprobs": teacher_logprobs,
        "response_mask": [1] * len(ids), "turn_metrics": metrics or {},
        "request_options": step.get("request_options"),
        "raw_assistant_text": step.get("raw_assistant_text"),
    }


def prepare_training_data(run_directory, output):
    """Export actual observations, accepted teacher turns, and successful suffixes.

    Student and teacher records remain separate. A rescued branch is not inserted
    into an original GRPO group: the intervention changes the state distribution.
    The original benchmark split and all question/attempt IDs remain unchanged.
    """
    run_directory, output = Path(run_directory).resolve(), Path(output).resolve()
    root, name = run_directory.parent, run_directory.name
    chain = run_chain(root, name)
    if chain["steering"] is None:
        raise ValueError("Supply a steering run so its acceptance gate and teacher scores are available")
    overview = experiment(root, name)
    records, groups, snapshots = [], defaultdict(list), {}
    for stage, directory in chain.items():
        saved_run = load_json(directory / "run.json")
        saved_config = load_json(directory / "config.json")
        if saved_run.get("config_sha256") != json_sha256(saved_config):
            raise ValueError(f"Saved {stage} configuration checksum mismatch")
        for filename, expected in saved_run.get("source_sha256", {}).items():
            if Path(filename).name != filename or file_sha256(directory / "source" / filename) != expected:
                raise ValueError(f"Saved {stage} source checksum mismatch: {filename}")
        snapshots[stage] = {
            "run": str(directory), "run_sha256": file_sha256(directory / "run.json"),
            "config": load_json(directory / "config.json"),
            "environment": load_json(directory / "environment.json"),
            "source_sha256": load_json(directory / "run.json").get("source_sha256"),
        }
    for question in overview["questions"]:
        loaded = artifacts(root, name, question["id"], question["attempt"])
        if loaded["warnings"]:
            raise ValueError("; ".join(loaded["warnings"]))
        episode, grade, candidate = loaded["episode"], loaded["grade"], loaded["candidate"] or {}
        if not episode or not grade or grade.get("status") != "graded":
            raise ValueError(f"Incomplete baseline/grade for {question['id']}")
        reward = grade.get("task_reward", float(grade["verdict"]["correct"]))
        groups[question["id"]].append({"attempt": question["attempt"], "reward": reward})
        selection = candidate.get("selection") or {}
        source_files = {kind: {"path": str(path), "sha256": file_sha256(path)}
                        for kind, path in loaded["files"].items() if path}
        base_source = {"question_id": question["id"], "attempt": question["attempt"],
                       "files": source_files, "correct": grade["verdict"]["correct"], "reward": reward}
        for index, step in enumerate(episode.get("turns") or []):
            scores = selection.get("teacher_turn_logprobs") or []
            metrics = selection.get("per_turn_metrics") or []
            record = training_record(
                step, step["response"]["prompt_token_ids"], "student", episode["task"],
                {**base_source, "turn": index}, metrics[index] if index < len(metrics) else None,
                scores[index] if index < len(scores) else None,
            )
            records.append(record)
        validation = candidate.get("validation") or {}
        if candidate.get("status") != "completed" or not validation.get("accepted"):
            continue
        teacher = candidate["teacher_intervention"]
        # NLL teaches the replacement under the student's clean prefix. The
        # teacher's pedagogical system prompt can differ; retain both contexts
        # and never reuse teacher probabilities as same-context student KD here.
        record = training_record(teacher, selection["prompt_token_ids"], "teacher", episode["task"],
                                 {**base_source, "turn": selection["selected_turn"]},
                                 selection["per_turn_metrics"][selection["selected_turn"]])
        record.update({"validation": validation, "methodology": selection.get("methodology") or overview["metadata"]["methodology"],
                       "teacher_prompt_token_ids": teacher["response"]["prompt_token_ids"]})
        ids = record["response_token_ids"]
        action_start = ids.index(151668) + 1 if 151668 in ids else 0
        record["action_mask"] = [0] * action_start + [1] * (len(ids) - action_start)
        records.append(record)
        boundary = len(candidate["spliced_state"]["spliced_turns"])
        for continuation in candidate.get("continuations") or []:
            if (continuation.get("grade") or {}).get("verdict", {}).get("correct") is not True:
                continue
            for step in continuation.get("turns", [])[boundary:]:
                records.append(training_record(step, step["response"]["prompt_token_ids"], "continuation", episode["task"],
                    {**base_source, "continuation": continuation["continuation"], "turn": step["turn"],
                     "correct": True, "reward": continuation["grade"].get("task_reward")}))
    counts = Counter(r["kind"] for r in records)
    manifest = {
        "schema_version": 1, "stage": "training_data", "source_run": name,
        "student": overview["configs"]["baseline"]["models"], "sources": snapshots,
        "question_ids": list(groups), "groups": dict(groups), "counts": dict(counts),
        "scored_student_turns": sum(r["kind"] == "student" and r["teacher_logprobs"] is not None for r in records),
        "max_sequence_tokens": max((len(r["prompt_token_ids"]) + len(r["response_token_ids"]) for r in records), default=0),
        "probability_semantics": "raw_model_logprobs; collection used temperature/top-k/top-p sampling",
        "full_vocabulary_teacher_logits": False, "data_regime": "offline_replay",
        "benchmark_use": "adaptation on original benchmark records; no held-out split created",
        "tokenizer_sha256": file_sha256(chain["baseline"] / "tokenizer/tokenizer.json"),
    }
    output.mkdir(parents=True, exist_ok=False)
    payload = "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records).encode()
    save_bytes(output / "turns.jsonl", payload)
    manifest["turns_sha256"] = file_sha256(output / "turns.jsonl")
    save_json(output / "manifest.json", manifest)
    environment = environment_info("training_data")
    save_json(output / "environment.json", environment)
    save_provenance(output, environment)
    return {"output": str(output), "counts": dict(counts), "scored_student_turns": manifest["scored_student_turns"],
            "training_started": False, "data_regime": "offline_replay"}


def training_plan(config, directory):
    """Validate a proposed objective without loading models or starting workers."""
    directory = Path(directory).resolve()
    manifest = load_json(directory / "manifest.json")
    if file_sha256(directory / "turns.jsonl") != manifest["turns_sha256"]:
        raise ValueError("Prepared training records changed after export")
    weights = config["objective"]
    keys = ("steering_nll", "reverse_kl_pg", "grpo")
    if any(type(weights[k]) not in (float, int) or not math.isfinite(weights[k]) or weights[k] < 0 for k in keys):
        raise ValueError("Loss coefficients must be finite and nonnegative")
    if not any(weights[k] for k in keys):
        raise ValueError("Enable at least one objective")
    for key in ("batch_size", "epochs", "max_sequence_tokens", "save_every"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not math.isfinite(config["learning_rate"]) or config["learning_rate"] <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if not 0 < config["clip_ratio"] < 1:
        raise ValueError("clip_ratio must be in (0, 1)")
    if config.get("teacher_target", "full_turn") not in ("full_turn", "action_only"):
        raise ValueError("teacher_target must be full_turn or action_only")
    if weights["steering_nll"] and not manifest["counts"].get("teacher"):
        raise ValueError("No accepted teacher turns were exported")
    if weights["reverse_kl_pg"] and not manifest["scored_student_turns"]:
        raise ValueError("No cached teacher scores were exported")
    if weights["grpo"] and any(len(group) < 2 for group in manifest["groups"].values()):
        raise ValueError("GRPO requires at least two original attempts per question; steered continuations are not substitutes")
    if (weights["reverse_kl_pg"] or weights["grpo"]) and not config.get("allow_replay_policy_surrogate", False):
        raise ValueError("Cached policy-gradient losses require explicit allow_replay_policy_surrogate=true; these are not fresh on-policy rollouts")
    notes = ["No models loaded and no optimizer update performed.",
             "Prompts and tool observations receive no loss labels.",
             "A rescue is empirical evidence, not a noise-free causal or preference label."]
    if weights["reverse_kl_pg"]:
        notes.append("KD uses detached sampled-token teacher-minus-behavior log probabilities on scored failed turns; no full-vocabulary KL is available.")
    return {"experiment": config["experiment"], "data": str(directory), "objective": weights,
            "teacher_target": config.get("teacher_target", "full_turn"), "counts": manifest["counts"],
            "backend": "verl 0.9.1 TrainingWorker / FSDP2", "data_regime": manifest["data_regime"],
            "source_student": manifest["student"], "training_started": False, "notes": notes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "plan"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training.json")
    args = parser.parse_args()
    if args.action == "prepare":
        if args.output is None:
            parser.error("prepare requires --output NEW_DIRECTORY")
        result = prepare_training_data(args.run, args.output)
    else:
        result = training_plan(load_json(args.config), args.run)
    print(json.dumps(result, indent=2, ensure_ascii=False))
