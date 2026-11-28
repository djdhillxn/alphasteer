"""Build the SFT buffer: turns to imitate, each in the exact context it was generated in.

A record pairs a prompt (system prompt, question, earlier turns and tool results: the exact token IDs
the model saw) with the tokens generated for that turn: reasoning, tool call or answer, and the
closing <|im_end|>. Only the generated tokens are trained. Each source has a kind:
  accepted          the accepted teacher turns of a steering run (validated turns, ours);
  interventions     every teacher turn of a steering run that completed the rescue check, accepted
                    or not (the no-gate ablation, usually with a `limit` matching the accepted count);
  correct_episodes  every turn of every correct episode in a grading run: the student's own (RFT),
                    or the teacher's when it collected the episodes as the agent (full trajectories).
"""

import json
import random
from collections import Counter
from pathlib import Path

from data import file_sha256, json_sha256, load_json, read_jsonl, save_bytes, save_json, save_provenance


ROOT = Path(__file__).resolve().parents[1]
KINDS = ("accepted", "interventions", "correct_episodes")


def steering_records(run, kind):
    """Teacher turns of one steering run (path relative to the repository).

    `interventions` keeps every candidate that completed the rescue check. Candidates stopped
    before it (teacher context exhausted, truncated teacher turn) or still pending have no
    outcome, so even the no-gate ablation leaves them out.
    """
    steering = ROOT / Path(run).expanduser()
    records = []
    for row in read_jsonl(steering / "candidates.jsonl"):
        if not (row.get("accepted") if kind == "accepted" else row["status"] == "completed"):
            continue
        candidate = load_json(steering / row["candidate_file"])
        teacher = candidate["teacher_intervention"]
        records.append({"kind": "teacher", "task": candidate["task"],
                        "source": {"run": str(run), "candidate_file": row["candidate_file"],
                                   "question_id": candidate["question_id"], "attempt": candidate["attempt"],
                                   "turn": candidate["selection"]["selected_turn"]},
                        "prompt_token_ids": candidate["prefix"]["prompt_token_ids"],
                        "response_token_ids": teacher["response"]["choices"][0]["token_ids"],
                        "raw_assistant_text": teacher["raw_assistant_text"], "validation": candidate["validation"]})
    return records


def episode_records(run):
    """Every assistant turn of every correct episode in one grading run, one record per turn.

    "teacher" is the trainer's only record type (a turn to imitate), whichever model wrote it;
    the manifest records which model that was.
    """
    grades = ROOT / Path(run).expanduser()
    records = []
    for row in read_jsonl(grades / "index.jsonl"):
        if not row["correct"]:
            continue
        episode = load_json(grades / row["episode_file"])
        for turn in episode["turns"]:
            records.append({"kind": "teacher", "task": episode["task"],
                            "source": {"run": str(run), "episode_file": row["episode_file"],
                                       "question_id": row["question_id"], "attempt": row["attempt"], "turn": turn["turn"]},
                            "prompt_token_ids": turn["response"]["prompt_token_ids"],
                            "response_token_ids": turn["response"]["choices"][0]["token_ids"],
                            "raw_assistant_text": turn["raw_assistant_text"]})
    return records


def prepare_sft_data(config, output=None):
    """Combine the configured sources into one shuffled buffer for the base config's student."""
    output = ROOT / Path(output or config["data_output"]).expanduser()
    student = load_json(ROOT / config["base_config"])["models"]
    records, seen, tokenizer, sources, usage = [], set(), None, {}, {}
    for source in config["sources"]:
        alias, kind, limit = source["alias"], source.get("kind"), source.get("limit")
        if kind not in KINDS or alias in sources:
            raise ValueError(f"Source {alias}: needs a unique alias and a kind in {', '.join(KINDS)}")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(f"Source {alias}: limit must be a positive integer")
        run = (ROOT / Path(source["run"]).expanduser()).resolve()
        if kind == "correct_episodes":
            grades, found = run, episode_records(source["run"])
        else:
            grades, found = (run / load_json(run / "run.json")["grades_directory"]).resolve(), steering_records(source["run"], kind)
            usage[source["run"]] = load_json(run / "summary.json")["usage"]
        baseline = (grades / load_json(grades / "run.json")["source_run"]).resolve()
        # Token IDs from different runs mix only under one tokenizer; the 8B student and the 32B
        # teacher share Qwen3's, so full teacher trajectories train the student unchanged.
        digest = file_sha256(baseline / "tokenizer" / "tokenizer.json")
        if tokenizer not in (None, digest):
            raise ValueError(f"Source {alias}: its baseline used a different tokenizer; one buffer needs one tokenizer")
        tokenizer = digest
        if kind == "correct_episodes":
            models = load_json(baseline / "config.json")["models"]
            writer = (models["student"], models["student_revision"])
        else:
            teacher = load_json(run / "config.json")["teacher"]
            writer = (teacher["model"], teacher["revision"])
        fresh = {}
        for record in found:
            key = json_sha256([record["prompt_token_ids"], record["response_token_ids"]])
            if key not in seen and key not in fresh:
                fresh[key] = {**record, "source": {**record["source"], "alias": alias}}
        keys = list(fresh)
        if limit is not None:
            if limit > len(keys):
                raise ValueError(f"Source {alias}: limit {limit} exceeds its {len(keys)} records")
            # A seeded shuffle, then a prefix: a smaller limit keeps a subset of a larger one's records.
            random.Random(config["seed"]).shuffle(keys)
            keys = keys[:limit]
        seen.update(keys)
        records += [fresh[key] for key in keys]
        sources[alias] = {"kind": kind, "run": source["run"], "model": writer[0], "revision": writer[1],
                          "teacher": writer != (student["student"], student["student_revision"]),
                          "available": len(fresh), "records": len(keys),
                          "generated_tokens": sum(len(fresh[key]["response_token_ids"]) for key in keys)}
    if not records:
        raise ValueError("The configured sources contain no records")
    random.Random(config["seed"]).shuffle(records)
    output.mkdir(parents=True, exist_ok=False)
    save_bytes(output / "turns.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode())
    manifest = {"stage": "training_data", "collection_config": config, "student": student, "tokenizer_sha256": tokenizer,
                "turns_sha256": file_sha256(output / "turns.jsonl"), "records": len(records),
                "per_kind": dict(Counter(sources[r["source"]["alias"]]["kind"] for r in records)), "per_source": sources,
                # Teacher tokens behind the buffer: tokens in the records that a model other than the
                # student wrote, plus each steering run's teacher prompt tokens (scoring the failed
                # trajectories; prompting its interventions). Steering usage covers the whole run,
                # also when a `limit` keeps part of it.
                "teacher_tokens": {"generated": sum(s["generated_tokens"] for s in sources.values() if s["teacher"]),
                                   "scoring_prompt": sum(u.get("teacher_scoring_prompt_tokens", 0) for u in usage.values()),
                                   "prompt": sum(u.get("teacher_prompt_tokens", 0) for u in usage.values())},
                "steering_usage": usage,
                "turns": dict(sorted(Counter(r["source"]["turn"] for r in records).items())),
                "max_sequence_tokens": max(len(r["prompt_token_ids"]) + len(r["response_token_ids"]) for r in records)}
    save_json(output / "manifest.json", manifest)
    save_provenance(output, "sft_data")
    return {"output": str(output), **{key: manifest[key] for key in
                                      ("records", "per_kind", "per_source", "teacher_tokens", "turns", "max_sequence_tokens")}}
