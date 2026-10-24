"""Prepare provenance-checked turn records and plans; never launch training here."""

import argparse
import json
import math
import random
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from data import file_sha256, json_sha256, load_json, read_jsonl, save_bytes, save_json, save_provenance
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
    dataset = overview["configs"]["baseline"]["data"]
    exclusions = []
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
                       "files": source_files, "correct": grade["verdict"]["correct"], "reward": reward,
                       "dataset": dataset["name"], "source_split": dataset["split"],
                       "source_revision": dataset.get("revision") or dataset.get("source_sha256")}
        exclusions.append({"dataset": dataset["name"], "source_split": dataset["split"],
                           "source_revision": base_source["source_revision"], "question_id": question["id"],
                           "task_sha256": json_sha256(episode["task"])})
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
        "datasets": [dataset], "evaluation_exclusions": exclusions,
        "collection_outcomes": overview["counts"],
    }
    save_training_export(output, records, manifest)
    return {"output": str(output), "counts": dict(counts), "scored_student_turns": manifest["scored_student_turns"],
            "training_started": False, "data_regime": "offline_replay"}


def save_training_export(output, records, manifest):
    """Write one immutable export usable by the existing planner and verl driver."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    payload = "".join(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n" for record in records).encode()
    save_bytes(output / "turns.jsonl", payload)
    manifest["turns_sha256"] = file_sha256(output / "turns.jsonl")
    save_json(output / "manifest.json", manifest)
    environment = environment_info("training_data")
    save_json(output / "environment.json", environment)
    save_provenance(output, environment)


def combine_training_data(config, output):
    """Combine curated runs without changing source questions, splits, or attempts.

    Every source is either a steering run (exported with the existing checksum
    checks) or a checksum-verified prepared dataset. Exact training records are
    deduplicated, and conflicting original/KD targets are rejected. Different
    teacher replacements remain distinct supervision. A shared original rollout
    counts once in GRPO even when multiple steering variants reference it.

    Original attempt IDs remain intact. A separate group_attempt keyed by the
    baseline episode hash distinguishes independently collected attempt 0 records
    while keeping copied instances of the same original in the same group.
    """
    sources = config.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("Collection config requires a nonempty sources list")
    if any(not isinstance(source, dict) or not isinstance(source.get("run"), str) or not source["run"].strip()
           for source in sources):
        raise ValueError("Each collection source requires an alias and a nonempty run directory")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ValueError("Collection seed must be a nonnegative integer")
    kinds = config.get("record_kinds", ["student", "teacher", "continuation"])
    if not isinstance(kinds, list) or not kinds or len(set(kinds)) != len(kinds) or set(kinds) - {"student", "teacher", "continuation"}:
        raise ValueError("record_kinds must select student, teacher, and/or continuation records")
    aliases = [source.get("alias") for source in sources]
    if any(not isinstance(alias, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", alias) for alias in aliases) or len(set(aliases)) != len(aliases):
        raise ValueError("Source aliases must be distinct nonempty letters/numbers/underscores/hyphens")
    records, seen, originals, tasks, groups = [], {}, {}, {}, defaultdict(dict)
    inputs, datasets, exclusions, duplicates = [], {}, {}, Counter()
    student = tokenizer = None
    for source in sources:
        alias = source["alias"]
        directory = (ROOT / Path(source["run"]).expanduser()).resolve()
        if (directory / "manifest.json").is_file():
            manifest = load_json(directory / "manifest.json")
            if manifest.get("stage") != "training_data" or file_sha256(directory / "turns.jsonl") != manifest.get("turns_sha256"):
                raise ValueError(f"{alias}: invalid or modified prepared training export")
            source_records = read_jsonl(directory / "turns.jsonl")
            source_kind = "prepared_export"
        elif (directory / "run.json").is_file():
            with tempfile.TemporaryDirectory(prefix="wax-curated-source-") as temporary:
                prepared = Path(temporary) / "prepared"
                prepare_training_data(directory, prepared)
                manifest = load_json(prepared / "manifest.json")
                source_records = read_jsonl(prepared / "turns.jsonl")
            source_kind = "steering_run"
        else:
            raise ValueError(f"{alias}: expected a steering run or prepared training export at {directory}")
        identity = {key: manifest["student"][key] for key in ("student", "student_revision")}
        if student is None:
            student, tokenizer = manifest["student"], manifest["tokenizer_sha256"]
        if identity != {key: student[key] for key in ("student", "student_revision")} or tokenizer != manifest["tokenizer_sha256"]:
            raise ValueError(f"{alias}: student checkpoint or tokenizer differs; do not mix 4B/8B cached token records")
        legacy_dataset = manifest.get("sources", {}).get("baseline", {}).get("config", {}).get("data")
        source_datasets = manifest.get("datasets") or ([legacy_dataset] if legacy_dataset else [])
        for dataset in source_datasets:
            datasets[json_sha256(dataset)] = dataset
        reward_lookup = {(qid, member["attempt"]): member["reward"]
                         for qid, members in manifest["groups"].items() for member in members}
        source_exclusions = list(manifest.get("evaluation_exclusions") or [])
        for record in source_records:
            origin = record["source"]
            qid, attempt = origin["question_id"], origin["attempt"]
            dataset_name = origin.get("dataset") or (legacy_dataset or {}).get("name")
            split = origin.get("source_split") or (legacy_dataset or {}).get("split")
            revision = origin.get("source_revision") or (legacy_dataset or {}).get("revision")
            if not dataset_name or not split:
                raise ValueError(f"{alias}: dataset/source split provenance is missing for {qid}")
            task_digest = json_sha256(record["task"])
            identity_key = (dataset_name, qid)
            if identity_key in tasks and tasks[identity_key] != (split, revision, task_digest):
                raise ValueError(f"{alias}: conflicting question, split, or source revision for {qid}")
            tasks[identity_key] = (split, revision, task_digest)
            source_exclusions.append({"dataset": dataset_name, "source_split": split, "source_revision": revision,
                                      "question_id": qid, "task_sha256": task_digest})
            baseline_hash = origin.get("files", {}).get("baseline", {}).get("sha256")
            if not baseline_hash:
                raise ValueError(f"{alias}: original trajectory hash is missing for {qid}")
            group_attempt = f"{attempt}:{baseline_hash}"
            lookup_attempt = origin.get("group_attempt", attempt)
            reward = reward_lookup[(qid, lookup_attempt)]
            if group_attempt in groups[qid] and groups[qid][group_attempt] != reward:
                raise ValueError(f"{alias}: conflicting original reward for {qid}")
            groups[qid][group_attempt] = reward
            if record["kind"] not in kinds:
                continue
            record["source"] = {**origin, "dataset": dataset_name, "source_split": split,
                                "source_revision": revision, "group_attempt": group_attempt,
                                "collection_alias": alias, "contributing_aliases": [alias]}
            # Selection flags are diagnostic. Other metrics, particularly w_s,
            # affect replay objectives and must not silently disagree on a shared
            # original. Select one canonical source or teacher-only export if
            # combining selector variants with different KD weights.
            payload = {key: value for key, value in record.items() if key != "source"}
            payload["turn_metrics"] = {key: value for key, value in record.get("turn_metrics", {}).items()
                                      if key not in ("is_selected", "is_futurebridge_selected")}
            digest = json_sha256({"payload": payload, "original": baseline_hash})
            if record["kind"] == "student":
                original_key = (dataset_name, qid, group_attempt, origin["turn"])
                if original_key in originals and originals[original_key] != digest:
                    raise ValueError(f"{alias}: original/KD records differ for {qid}; choose one source or record_kinds=[teacher]")
                originals[original_key] = digest
            if digest in seen:
                existing = records[seen[digest]]["source"]["contributing_aliases"]
                if alias not in existing:
                    existing.append(alias)
                duplicates[record["kind"]] += 1
                continue
            seen[digest] = len(records)
            records.append(record)
        for item in source_exclusions:
            exclusions[json_sha256(item)] = item
        inputs.append({"alias": alias, "run": str(directory), "source_kind": source_kind,
                       "manifest_sha256": json_sha256(manifest), "manifest": manifest,
                       "input_counts": dict(Counter(record["kind"] for record in source_records)),
                       "collection_outcomes": manifest.get("collection_outcomes"),
                       "source_question_count": len(manifest["groups"])})
    if not records:
        raise ValueError("No training records match the collection's record_kinds")
    random.Random(config["seed"]).shuffle(records)
    counts = dict(Counter(record["kind"] for record in records))
    dataset_counts = {name: dict(Counter(record["kind"] for record in records if record["source"]["dataset"] == name))
                      for name in sorted({record["source"]["dataset"] for record in records})}
    manifest = {"schema_version": 2, "stage": "training_data", "source_run": config.get("experiment", "curated_collection"),
                "student": student, "tokenizer_sha256": tokenizer, "sources": {item["alias"]: item for item in inputs},
                "collection_config": config, "datasets": list(datasets.values()), "evaluation_exclusions": list(exclusions.values()),
                "question_ids": list(groups), "groups": {qid: [{"attempt": attempt, "reward": reward}
                    for attempt, reward in members.items()] for qid, members in groups.items()},
                "counts": counts, "dataset_counts": dataset_counts, "duplicate_records_removed": dict(duplicates),
                "scored_student_turns": sum(record["kind"] == "student" and record["teacher_logprobs"] is not None for record in records),
                "max_sequence_tokens": max(len(record["prompt_token_ids"]) + len(record["response_token_ids"]) for record in records),
                "data_regime": "offline_replay", "full_vocabulary_teacher_logits": False,
                "probability_semantics": "raw_model_logprobs; preserve per-source sampling configurations",
                "benchmark_use": "Source benchmark splits remain unchanged; exclude all listed training/source questions from claims of held-out evaluation"}
    output = Path(output).resolve()
    save_training_export(output, records, manifest)
    save_json(output / "collection.json", config)
    return {"output": str(output), "counts": counts, "source_count": len(inputs),
            "datasets": [dataset["name"] for dataset in datasets.values()],
            "dataset_counts": dataset_counts,
            "source_summaries": [{key: value for key, value in item.items() if key != "manifest"} for item in inputs],
            "duplicate_records_removed": dict(duplicates), "evaluation_exclusion_count": len(exclusions),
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
    if weights["grpo"] and not manifest["counts"].get("student"):
        raise ValueError("GRPO requires original student records in this collection")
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
            "source_student": manifest["student"], "datasets": manifest.get("datasets", []),
            "evaluation_exclusion_count": len(manifest.get("evaluation_exclusions", [])),
            "training_started": False, "notes": notes}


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
