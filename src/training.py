"""Build the SFT buffer: turns to imitate, each in the exact context it was generated in.

A record pairs a prompt (system prompt, question, earlier turns and tool results: the exact token IDs
the model saw) with the tokens generated for that turn: reasoning, tool call or answer, and the
closing <|im_end|>. Only the generated tokens are trained. Each source is a steering run of a kind:
  accepted          the accepted teacher turns (validated turns, ours);
  rescued_trajectories  all assistant turns of the matched accepted branch;
  interventions     every teacher turn that completed the rescue check, accepted or not (the SFT
                    smoke test, which needs data before anything is accepted).

Every record belongs to a group, the unit the trainer batches: a rescued branch (accepted,
rescued_trajectories) or a candidate (interventions). The two matched arms share their groups, so
they take the same optimizer steps over the same branches.

The held-out set (`heldout`) is a seeded sample of teacher turns that completed the rescue check
without being accepted, one per question and never from a question with an accepted turn. Their
questions are left out of every source, so its NLL shows how well the student imitates the teacher on
states it never trained on, at no cost to the accepted buffer.

Production buffers share a frozen, completed collection index. A smoke buffer may use finished
candidates while upstream work continues.
"""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from data import file_sha256, json_sha256, load_json, read_jsonl, save_bytes, save_json, save_provenance
from grading import TOOL_FORMAT_ERRORS
from selection import well_formed


ROOT = Path(__file__).resolve().parents[1]
KINDS = ("accepted", "rescued_trajectories", "interventions")


def target_problem(turn, prompt, max_tokens):
    """Why a saved turn cannot be a training target, or None if it can.

    A target is a whole turn (`selection.well_formed`: one think block, then <|im_end|>) that was not
    cut off, none of whose tool calls was rejected as malformed (grading's format errors), and that
    fits the trainer's sequence limit with its prompt.
    """
    choice = turn["response"]["choices"][0]
    ids = choice["token_ids"]
    if choice["finish_reason"] == "length":
        return "cut_off"
    if not well_formed(ids):
        return "malformed_turn"
    observations = [result.get("observation") for result in turn["tool_results"]]
    if any(isinstance(o, dict) and o.get("error") in TOOL_FORMAT_ERRORS for o in observations):
        return "tool_format_error"
    if len(prompt) + len(ids) > max_tokens:
        return "exceeds_context"
    return None


def teacher_record(run, row, candidate, max_tokens):
    """The teacher's turn at s* as a record, and the reason it cannot be a target (or None)."""
    # The student's saved prompt at s*: steering accepts a teacher turn only when its own rendered
    # prompt was exactly this one, so the turn trains in the context it was written in.
    intervention, prompt = candidate["teacher_intervention"], candidate["prefix"]["prompt_token_ids"]
    record = {"task": candidate["task"], "prompt_token_ids": prompt,
              "source": {"run": str(run), "candidate_file": row["candidate_file"], "question_id": candidate["question_id"],
                         "attempt": candidate["attempt"], "turn": intervention["turn"], "author": "teacher"},
              "response_token_ids": intervention["response"]["choices"][0]["token_ids"],
              "raw_assistant_text": intervention["raw_assistant_text"], "validation": candidate["validation"]}
    return record, target_problem(intervention, prompt, max_tokens)


def steering_records(run, kind, grades, max_tokens, excluded, skipped, rows):
    """Prepare the selected turns of a steering run (path relative to the repository).

    `interventions` keeps every candidate that completed the rescue check. Candidates stopped
    before it (teacher context exhausted, no teacher tool call) or still pending have no outcome, so
    they are left out. A candidate whose teacher turn cannot be a target is
    dropped whole, so the matched arms keep the same branches; a student turn of a rescued branch
    that cannot be one is dropped alone. `skipped` counts both, and the questions in `excluded`.
    """
    steering = ROOT / Path(run).expanduser()
    matched = kind in ("accepted", "rescued_trajectories")
    groups = []
    for row in rows:
        if not (row.get("accepted") if matched else row["status"] == "completed"):
            continue
        if row["question_id"] in excluded:
            skipped["heldout_question"] += 1
            continue
        candidate = load_json(steering / row["candidate_file"])
        teacher, problem = teacher_record(run, row, candidate, max_tokens)
        if problem:
            skipped["teacher_" + problem] += 1
            continue
        if not matched:
            groups.append([{**teacher, "group": f"{run}/{row['candidate_file']}"}])
            continue
        # Both arms select the lowest-numbered successful continuation. The branch starts at the turn
        # the teacher wrote: s*, or the next-ranked turn when the teacher's turn at s* was rejected.
        index = candidate["teacher_intervention"]["turn"]
        branch = min((c for c in candidate["continuations"] if c["grade"]["verdict"]["correct"]),
                     key=lambda c: c["continuation"])
        suffix = [(t["response"]["prompt_token_ids"], t["response"]["choices"][0]["token_ids"]) for t in branch["turns"]]
        digest = json_sha256([candidate["question_id"], candidate["attempt"], index, branch["continuation"],
                              teacher["prompt_token_ids"], teacher["response_token_ids"], suffix])
        teacher = {**teacher, "group": digest,
                   "source": {**teacher["source"], "continuation": branch["continuation"], "branch_sha256": digest}}
        records = [teacher]
        if kind == "rescued_trajectories":
            original = load_json(grades / candidate["source"]["episode_file"])
            records = []
            for turn in original["turns"][:index] + [None] + branch["turns"]:
                if turn is None:
                    records.append(teacher)
                    continue
                prompt = turn["response"]["prompt_token_ids"]
                problem = target_problem(turn, prompt, max_tokens)
                if problem:
                    skipped["student_" + problem] += 1
                    continue
                records.append({**teacher, "prompt_token_ids": prompt, "raw_assistant_text": turn["raw_assistant_text"],
                                "response_token_ids": turn["response"]["choices"][0]["token_ids"],
                                "source": {**teacher["source"], "turn": turn["turn"], "author": "student"}})
        groups.append(records)
    return [record for group in groups for record in group]


def heldout_records(spec, seed, max_tokens, protected, index):
    """A seeded sample of `spec["size"]` rejected teacher turns that completed the rescue check.

    One turn per question, and none from a question in `protected` (those with an accepted turn in
    a source), so excluding the held-out questions takes nothing from the accepted buffer.
    """
    steering = ROOT / Path(spec["run"]).expanduser()
    rows = [r for r in index
            if r["status"] == "completed" and not r["accepted"] and r["question_id"] not in protected]
    random.Random(f"{seed}:heldout").shuffle(rows)
    records, questions = [], set()
    for row in rows:
        if len(records) == spec["size"]:
            break
        if row["question_id"] in questions:
            continue
        record, problem = teacher_record(spec["run"], row, load_json(steering / row["candidate_file"]), max_tokens)
        if not problem:
            records.append({**record, "group": f"{spec['run']}/{row['candidate_file']}"})
            questions.add(row["question_id"])
    return records


def steering_tokenizer(run):
    """The digest of the tokenizer behind a steering run (the one its baseline saved)."""
    run = (ROOT / Path(run).expanduser()).resolve()
    grades = (run / load_json(run / "run.json")["grades_directory"]).resolve()
    return file_sha256((grades / load_json(grades / "run.json")["source_run"]).resolve() / "tokenizer" / "tokenizer.json")


def spread(values):
    values = sorted(values)
    return {"min": values[0], "median": values[len(values) // 2], "p90": values[int(0.9 * (len(values) - 1))], "max": values[-1]}


def prepare_sft_data(config, output=None):
    """Combine the configured sources into one buffer for the base config's student."""
    output = ROOT / Path(output or config["data_output"]).expanduser()
    student = load_json(ROOT / config["base_config"])["models"]
    max_tokens, spec = config["max_sequence_tokens"], config.get("heldout")
    runs = {source["run"]: ROOT / Path(source["run"]).expanduser() for source in config["sources"] + ([spec] if spec else [])}
    matched = config.get("match_buffer")
    if matched:
        snapshot = load_json(ROOT / matched / "collection.json")
    else:
        snapshot = {name: {"summary": load_json(run / "summary.json"), "rows": read_jsonl(run / "candidates.jsonl")}
                    for name, run in runs.items()}
    for name, item in snapshot.items():
        if json_sha256(item["rows"]) != item["summary"]["candidate_index_sha256"]:
            raise ValueError(f"Steering index changed during export of {name}. Rerun after the summary finishes.")
    for source in config["sources"]:
        if source["kind"] != "interventions" and not snapshot[source["run"]]["summary"]["steering_complete"]:
            raise ValueError("Production SFT requires complete collection. Finish baseline, grading and steering.")
    pending = {name: item["summary"]["failed_trajectories"] - item["summary"]["completed"]
               for name, item in snapshot.items()}
    protected = {r["question_id"] for source in config["sources"]
                 for r in snapshot[source["run"]]["rows"] if r.get("accepted")}
    heldout = heldout_records(spec, config["seed"], max_tokens, protected, snapshot[spec["run"]]["rows"]) if spec else []
    excluded = {record["source"]["question_id"] for record in heldout}
    records, seen, sources, usage = [], set(), {}, {}
    for source in config["sources"]:
        alias, kind = source["alias"], source.get("kind")
        if kind not in KINDS or alias in sources:
            raise ValueError(f"Source {alias}: needs a unique alias and a kind in {', '.join(KINDS)}")
        run, skipped = runs[source["run"]].resolve(), Counter()
        grades = (run / load_json(run / "run.json")["grades_directory"]).resolve()
        found = steering_records(source["run"], kind, grades, max_tokens, excluded, skipped, snapshot[source["run"]]["rows"])
        usage[source["run"]] = snapshot[source["run"]]["summary"]["usage"]
        teacher = load_json(run / "config.json")["teacher"]
        writer = (teacher["model"], teacher["revision"])
        fresh = {}
        for record in found:
            if record["task"]["dataset"] != "deepforge":
                raise ValueError("SFT uses DeepForge training data only")
            identity = [record["prompt_token_ids"], record["response_token_ids"]]
            if kind in ("accepted", "rescued_trajectories"):
                identity.append([record["source"]["branch_sha256"], record["source"]["turn"]])
            key = json_sha256(identity)
            if key not in seen and key not in fresh:
                fresh[key] = {**record, "source": {**record["source"], "alias": alias}}
        seen.update(fresh)
        records += list(fresh.values())
        sources[alias] = {"kind": kind, "run": source["run"], "model": writer[0], "revision": writer[1],
                          "teacher": writer != (student["student"], student["student_revision"]),
                          "tokenizer_sha256": steering_tokenizer(source["run"]),
                          "tokens_by_author": {author: sum(len(r["response_token_ids"]) for r in fresh.values()
                              if r["source"].get("author") == author) for author in ("teacher", "student")}
                          if kind == "rescued_trajectories" else {},
                          "records": len(fresh), "groups": len({r["group"] for r in fresh.values()}),
                          "excluded": dict(sorted(skipped.items())),
                          "generated_tokens": sum(len(r["response_token_ids"]) for r in fresh.values())}
    if not records:
        raise ValueError("The configured sources contain no records")
    branches = {r["source"]["branch_sha256"] for r in records if "branch_sha256" in r["source"]}
    branch_digest = json_sha256(sorted(branches)) if branches else None
    heldout_bytes = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in heldout).encode()
    heldout_digest = hashlib.sha256(heldout_bytes).hexdigest() if heldout else None
    if matched:
        parent = load_json(ROOT / matched / "manifest.json")
        if (branch_digest != parent["branches_sha256"] or len(branches) != parent["groups"]
                or heldout_digest != (parent["heldout"] or {}).get("sha256")):
            raise ValueError("Matched buffers must use identical branches and held-out questions")
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "collection.json", snapshot)
    save_bytes(output / "turns.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode())
    if heldout:
        save_bytes(output / "heldout.jsonl", heldout_bytes)
    excluded_counts = sum((Counter(s["excluded"]) for s in sources.values()), Counter())
    manifest = {"stage": "training_data", "supervised_tokens": sum(len(r["response_token_ids"]) for r in records),
                "collection_config": config, "student": student, "pending_candidates": pending,
                "turns_sha256": file_sha256(output / "turns.jsonl"), "records": len(records),
                "groups": len({r["group"] for r in records}), "excluded": dict(sorted(excluded_counts.items())),
                "per_kind": dict(Counter(sources[r["source"]["alias"]]["kind"] for r in records)), "per_source": sources,
                # Teacher tokens behind the buffer: tokens in the records that a model other than the
                # student wrote, plus what each steering run spent on the teacher: prefill scoring
                # the failed trajectories, and the prompt and completion tokens of every sampled
                # teacher turn, rejected samples included. Steering usage covers the whole run; its
                # judge tokens stay in `steering_usage`.
                "teacher_tokens": {"generated": sum(len(r["response_token_ids"]) for r in records
                                                   if sources[r["source"]["alias"]]["teacher"] and r["source"].get("author") != "student"),
                                   **{name: sum(u.get(f"teacher_{name}_tokens", 0) for u in usage.values())
                                      for name in ("scoring", "prompt", "completion")}},
                "steering_usage": usage,
                "turns": dict(sorted(Counter(r["source"]["turn"] for r in records).items())),
                "depths": dict(sorted(Counter(str(r["task"].get("depth")) for r in records).items())),
                "target_tokens": spread([len(r["response_token_ids"]) for r in records]),
                "context_tokens": spread([len(r["prompt_token_ids"]) for r in records]),
                "max_sequence_tokens": max(len(r["prompt_token_ids"]) + len(r["response_token_ids"]) for r in records),
                "heldout": {"run": spec["run"], "turns": len(heldout), "sha256": file_sha256(output / "heldout.jsonl"),
                            "question_ids_sha256": json_sha256(sorted(excluded))} if heldout else None}
    manifest["rescued_branches"] = len(branches)
    manifest["branches_sha256"] = branch_digest
    manifest["heldout_requested"] = spec["size"] if spec else 0
    manifest["heldout_actual"] = len(heldout)
    questions = {r["source"]["question_id"] for r in records}
    manifest["exported_questions"] = len(questions)
    totals = sum((Counter(value) for value in usage.values()), Counter())
    manifest["usage_per_exported_question"] = {key: value / len(questions) for key, value in totals.items()}
    planned = set()
    for run in runs.values():
        grades = run / load_json(run / "run.json")["grades_directory"]
        baseline = grades / load_json(grades / "run.json")["source_run"]
        planned.update(load_json(baseline / "run.json")["question_ids"])
    manifest["exported_per_planned_question"] = len(questions) / len(planned) if planned else None
    save_json(output / "manifest.json", manifest)
    save_provenance(output, "sft_data")
    return {"output": str(output), **{key: manifest[key] for key in
                                      ("records", "groups", "pending_candidates", "excluded", "per_kind", "per_source",
                                       "teacher_tokens", "turns", "max_sequence_tokens", "heldout")}}
