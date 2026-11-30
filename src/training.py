"""Build the SFT buffer: turns to imitate, each in the exact context it was generated in.

A record pairs a prompt (system prompt, question, earlier turns and tool results: the exact token IDs
the model saw) with the tokens generated for that turn: reasoning, tool call or answer, and the
closing <|im_end|>. Only the generated tokens are trained. Each source has a kind:
  accepted          the accepted teacher turns of a steering run (validated turns, ours);
  rescued_trajectories  all assistant turns of the matched accepted branch;
  interventions     every teacher turn of a steering run that completed the rescue check, accepted
                    or not (the no-gate ablation, usually with a `limit` matching the accepted count);
  correct_episodes  every turn of every correct episode in a grading run: the student's own (RFT),
                    or the teacher's when it collected the episodes as the agent (full trajectories).

Every record belongs to a group, the unit the trainer batches: a rescued branch (accepted,
rescued_trajectories), a candidate (interventions) or an episode (correct_episodes). The two matched
arms share their groups, so they take the same optimizer steps over the same branches.

The held-out set (`heldout`) is a seeded sample of teacher turns that completed the rescue check
without being accepted, one per question and never from a question with an accepted turn. Their
questions are left out of every source, so its NLL shows how well the student imitates the teacher on
states it never trained on, at no cost to the accepted buffer.

Every source run must be complete (`steering_complete`, or finished grading): a run cut short by a
preemption or an outage would silently shrink the buffer.
"""

import json
import random
from collections import Counter
from pathlib import Path

from data import file_sha256, json_sha256, load_json, read_jsonl, save_bytes, save_json, save_provenance
from grading import TOOL_FORMAT_ERRORS
from selection import well_formed


ROOT = Path(__file__).resolve().parents[1]
KINDS = ("accepted", "rescued_trajectories", "interventions", "correct_episodes")


def target_problem(turn, prompt, max_tokens, where):
    """Why a saved turn cannot be a training target, or None if it can.

    A target is a whole turn (`selection.well_formed`: one think block, then <|im_end|>), none of
    its tool calls was rejected as malformed (grading's format errors), and with its prompt it fits
    the trainer's sequence limit. Collection saves only turns generated to completion, so a cut-off
    turn is a bug and stops here.
    """
    choice = turn["response"]["choices"][0]
    ids = choice["token_ids"]
    if choice["finish_reason"] == "length":
        raise ValueError(f"{where}: turn {turn['turn']} was cut off; SFT sources hold complete turns only")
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
    intervention, prompt = candidate["teacher_intervention"], candidate["prefix"]["prompt_token_ids"]
    where = f"{run}/{row['candidate_file']}"
    # The teacher continued the student's own messages, and the 8B and 32B share Qwen3's chat
    # template, so its rendered prompt must be the student's saved prompt at s*: the context SFT
    # trains the turn in.
    if intervention["response"]["prompt_token_ids"] != prompt:
        raise ValueError(f"{where}: the teacher's prompt differs from the student's prompt at s*")
    record = {"task": candidate["task"], "prompt_token_ids": prompt,
              "source": {"run": str(run), "candidate_file": row["candidate_file"], "question_id": candidate["question_id"],
                         "attempt": candidate["attempt"], "turn": intervention["turn"], "author": "teacher"},
              "response_token_ids": intervention["response"]["choices"][0]["token_ids"],
              "raw_assistant_text": intervention["raw_assistant_text"], "validation": candidate["validation"]}
    return record, target_problem(intervention, prompt, max_tokens, where)


def steering_records(run, kind, grades, limit, seed, max_tokens, excluded, skipped):
    """Prepare the selected turns of a steering run (path relative to the repository).

    `interventions` keeps every candidate that completed the rescue check. Candidates stopped
    before it (teacher context exhausted, no teacher tool call) or still pending have no outcome, so
    even the no-gate ablation leaves them out. A candidate whose teacher turn cannot be a target is
    dropped whole, so the matched arms keep the same branches; a student turn of a rescued branch
    that cannot be one is dropped alone. `skipped` counts both, and the questions in `excluded`.
    """
    steering = ROOT / Path(run).expanduser()
    matched = kind in ("accepted", "rescued_trajectories")
    groups = []
    for row in read_jsonl(steering / "candidates.jsonl"):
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
                problem = target_problem(turn, prompt, max_tokens, f"{run}/{row['candidate_file']}")
                if problem:
                    skipped["student_" + problem] += 1
                    continue
                records.append({**teacher, "prompt_token_ids": prompt, "raw_assistant_text": turn["raw_assistant_text"],
                                "response_token_ids": turn["response"]["choices"][0]["token_ids"],
                                "source": {**teacher["source"], "turn": turn["turn"], "author": "student"}})
        groups.append(records)
    if matched and limit is not None:
        if limit > len(groups):
            raise ValueError("Limit exceeds the available rescued branches")
        random.Random(seed).shuffle(groups)
        groups = groups[:limit]
    return [record for group in groups for record in group]


def episode_records(run, max_tokens, excluded, skipped):
    """Every assistant turn of every correct episode in one grading run, one record per turn."""
    grades = ROOT / Path(run).expanduser()
    records = []
    for row in read_jsonl(grades / "index.jsonl"):
        if not row["correct"]:
            continue
        if row["question_id"] in excluded:
            skipped["heldout_question"] += 1
            continue
        episode = load_json(grades / row["episode_file"])
        where = f"{run}/{row['episode_file']}"
        for turn in episode["turns"]:
            prompt = turn["response"]["prompt_token_ids"]
            problem = target_problem(turn, prompt, max_tokens, where)
            if problem:
                skipped["turn_" + problem] += 1
                continue
            records.append({"task": episode["task"], "group": where, "prompt_token_ids": prompt,
                            "source": {"run": str(run), "episode_file": row["episode_file"],
                                       "question_id": row["question_id"], "attempt": row["attempt"], "turn": turn["turn"]},
                            "response_token_ids": turn["response"]["choices"][0]["token_ids"],
                            "raw_assistant_text": turn["raw_assistant_text"]})
    return records


def complete_run(run):
    """Refuse a source run that has not finished (steering) or whose grading has not (correct_episodes)."""
    summary = load_json(run / "summary.json")
    done = summary["steering_complete"] if "steering_complete" in summary else (
        summary["grading_complete"] and not summary["statuses"].get("excluded", 0))
    if not done:
        raise ValueError(f"{run} is incomplete (statuses {summary['statuses']}); resume it before preparing SFT data")


def heldout_records(spec, seed, max_tokens, protected):
    """A seeded sample of `spec["size"]` rejected teacher turns that completed the rescue check.

    One turn per question, and none from a question in `protected` (those with an accepted turn in
    a source), so excluding the held-out questions takes nothing from the accepted buffer.
    """
    steering = ROOT / Path(spec["run"]).expanduser()
    rows = [r for r in read_jsonl(steering / "candidates.jsonl")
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
    if len(records) < spec["size"]:
        raise ValueError(f"heldout: {spec['run']} has only {len(records)} usable rejected teacher turns")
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
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("max_sequence_tokens must be a positive integer")
    if spec is not None and (not isinstance(spec.get("run"), str) or type(spec.get("size")) is not int or spec["size"] < 1):
        raise ValueError("heldout needs a steering run and a positive integer size")
    runs = [ROOT / Path(source["run"]).expanduser() for source in config["sources"]] + ([ROOT / Path(spec["run"]).expanduser()] if spec else [])
    for run in runs:
        complete_run(run)
    protected = {row["question_id"] for source, run in zip(config["sources"], runs) if source.get("kind") != "correct_episodes"
                 for row in read_jsonl(run / "candidates.jsonl") if row.get("accepted")}
    heldout = heldout_records(spec, config["seed"], max_tokens, protected) if spec else []
    excluded = {record["source"]["question_id"] for record in heldout}
    records, seen, tokenizer, sources, usage = [], set(), steering_tokenizer(spec["run"]) if spec else None, {}, {}
    for source in config["sources"]:
        alias, kind, limit = source["alias"], source.get("kind"), source.get("limit")
        if kind not in KINDS or alias in sources:
            raise ValueError(f"Source {alias}: needs a unique alias and a kind in {', '.join(KINDS)}")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError(f"Source {alias}: limit must be a positive integer")
        run, skipped = (ROOT / Path(source["run"]).expanduser()).resolve(), Counter()
        if kind == "correct_episodes":
            grades, found = run, episode_records(source["run"], max_tokens, excluded, skipped)
        else:
            grades = (run / load_json(run / "run.json")["grades_directory"]).resolve()
            found = steering_records(source["run"], kind, grades, limit, config["seed"], max_tokens, excluded, skipped)
            if kind in ("accepted", "rescued_trajectories"):
                limit = None  # matched sampling took place before expanding turns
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
            if record["task"]["dataset"] != "deepforge":
                raise ValueError("SFT uses DeepForge training data only")
            identity = [record["prompt_token_ids"], record["response_token_ids"]]
            if kind in ("accepted", "rescued_trajectories"):
                identity.append([record["source"]["branch_sha256"], record["source"]["turn"]])
            key = json_sha256(identity)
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
                          "tokens_by_author": {author: sum(len(fresh[k]["response_token_ids"]) for k in keys
                              if fresh[k]["source"].get("author") == author) for author in ("teacher", "student")}
                          if kind == "rescued_trajectories" else {},
                          "available": len(fresh), "records": len(keys), "groups": len({fresh[k]["group"] for k in keys}),
                          "excluded": dict(sorted(skipped.items())),
                          "generated_tokens": sum(len(fresh[key]["response_token_ids"]) for key in keys)}
    if not records:
        raise ValueError("The configured sources contain no records")
    output.mkdir(parents=True, exist_ok=False)
    save_bytes(output / "turns.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode())
    if heldout:
        save_bytes(output / "heldout.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in heldout).encode())
    excluded_counts = sum((Counter(s["excluded"]) for s in sources.values()), Counter())
    manifest = {"stage": "training_data", "supervised_tokens": sum(len(r["response_token_ids"]) for r in records),
                "collection_config": config, "student": student, "tokenizer_sha256": tokenizer,
                "turns_sha256": file_sha256(output / "turns.jsonl"), "records": len(records),
                "groups": len({r["group"] for r in records}), "excluded": dict(sorted(excluded_counts.items())),
                "per_kind": dict(Counter(sources[r["source"]["alias"]]["kind"] for r in records)), "per_source": sources,
                # Teacher tokens behind the buffer: tokens in the records that a model other than the
                # student wrote, plus what each steering run spent on the teacher: prefill scoring
                # the failed trajectories, and the prompt and completion tokens of every sampled
                # teacher turn, rejected samples included. Steering usage covers the whole run, also
                # when a `limit` keeps part of it; its judge tokens stay in `steering_usage`.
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
    branches = {r["source"]["branch_sha256"] for r in records if "branch_sha256" in r["source"]}
    manifest["rescued_branches"] = len(branches)
    manifest["branches_sha256"] = json_sha256(sorted(branches)) if branches else None
    save_json(output / "manifest.json", manifest)
    save_provenance(output, "sft_data")
    return {"output": str(output), **{key: manifest[key] for key in
                                      ("records", "groups", "excluded", "per_kind", "per_source", "teacher_tokens", "turns",
                                       "max_sequence_tokens", "heldout")}}
