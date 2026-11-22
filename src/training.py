"""Build the SFT buffer: each accepted teacher turn, in the exact context the student was in.

A record pairs the student's prompt at the intervention turn s* (its system prompt, the question,
and its own earlier turns and tool results) with the teacher's generated tokens for that turn:
reasoning, tool call or answer, and the closing <|im_end|>. Only the teacher tokens are trained.
"""

import json
import random
from collections import Counter
from pathlib import Path

from data import file_sha256, json_sha256, load_json, read_jsonl, save_bytes, save_json, save_provenance


ROOT = Path(__file__).resolve().parents[1]


def accepted_interventions(run):
    """SFT records for every accepted candidate of one steering run (path relative to the repository)."""
    steering = ROOT / Path(run).expanduser()
    records = []
    for row in read_jsonl(steering / "candidates.jsonl"):
        if not row.get("accepted"):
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


def run_models(steering):
    """Student model of the baseline behind a steering run (grading → baseline)."""
    steering = Path(steering)
    grades = (steering / load_json(steering / "run.json")["grades_directory"]).resolve()
    baseline = (grades / load_json(grades / "run.json")["source_run"]).resolve()
    return load_json(baseline / "config.json")["models"], baseline


def prepare_sft_data(config, output=None):
    """Combine accepted interventions from the configured steering runs into one shuffled buffer."""
    output = ROOT / Path(output or config["data_output"]).expanduser()
    records, seen, student, tokenizer = [], set(), None, None
    for source in config["sources"]:
        models, baseline = run_models(ROOT / Path(source["run"]).expanduser())
        if student is not None and models != student:
            raise ValueError(f"{source['alias']} used a different student; one buffer needs one tokenizer and model")
        student, tokenizer = models, file_sha256(baseline / "tokenizer" / "tokenizer.json")
        for record in accepted_interventions(source["run"]):
            digest = json_sha256([record["prompt_token_ids"], record["response_token_ids"]])
            if digest not in seen:
                seen.add(digest)
                records.append({**record, "source": {**record["source"], "alias": source["alias"]}})
    if not records:
        raise ValueError("The configured steering runs contain no accepted interventions")
    random.Random(config["seed"]).shuffle(records)
    output.mkdir(parents=True, exist_ok=False)
    save_bytes(output / "turns.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode())
    manifest = {"stage": "training_data", "collection_config": config, "student": student, "tokenizer_sha256": tokenizer,
                "turns_sha256": file_sha256(output / "turns.jsonl"), "records": len(records),
                "per_source": dict(Counter(r["source"]["alias"] for r in records)),
                "selected_turns": dict(sorted(Counter(str(r["source"]["turn"]) for r in records).items())),
                "max_sequence_tokens": max(len(r["prompt_token_ids"]) + len(r["response_token_ids"]) for r in records)}
    save_json(output / "manifest.json", manifest)
    save_provenance(output, "sft_data")
    return {"output": str(output), **{key: manifest[key] for key in ("records", "per_source", "selected_turns", "max_sequence_tokens")}}
