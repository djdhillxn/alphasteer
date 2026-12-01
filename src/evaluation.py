"""Run checkpoints through the search agent and export complete benchmark scores, noting any run that differs from configs/eval.json."""

import csv
import io
import math
import subprocess
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

import torch

from agent import UNFINISHED, retry_files, Endpoint, checkpoint_path, connect, model_api_key, plan, run_baseline, selected_records, summarize, utc_now
from data import dataset_settings, json_sha256, load_json, read_jsonl, save_bytes, save_json
from grading import MODEL_FAILURES, SCORER, Judge, grade_run, grading_summary, baseline_entries, latest_grade


ROOT = Path(__file__).resolve().parents[1]
# The task field each benchmark's accuracy is broken down by (a FRAMES question lists several reasoning types).
BREAKDOWN = {"frames": "reasoning_types", "gaia": "level", "browsecomp": "topic"}
BEHAVIOUR = ("tool_calls", "search_queries", "browses", "blocked", "turns", "generated_tokens", "context_tokens",
             "cache_hits", "cache_requests", "reader_chunks", "reader_cache_misses", "search_cache_misses")


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def row_config(evaluation, row):
    """The collection config of one row: the base config with the row's section overrides."""
    model = evaluation["models"][row]
    config = load_json(ROOT / evaluation["base_config"])
    for section, values in model.get("config", {}).items():
        config[section] = {**config[section], **values}
    config["evaluation"] = {"row": row, "label": model["label"], "parent": model.get("parent")}
    config["inference"]["compact_trace"] = True
    return config


def set_config(evaluation, row, name, overrides=None):
    """The config of one (row, set) baseline run; `overrides` are command-line baseline settings."""
    config, model, spec = row_config(evaluation, row), evaluation["models"][row], evaluation["sets"][name]
    config["experiment"] = f"eval-{row}-{name}"
    config["evaluation"]["set"] = name
    config["data"] = {"name": spec["dataset"], "directory": dataset_settings(spec["dataset"])["directory"],
                      **{key: spec[key] for key in ("split", "subset") if key in spec}}
    config["baseline"] = {"offset": spec.get("offset", 0), "limit": spec["limit"],
                          "attempts": spec["attempts"],
                          "workers": model.get("workers", evaluation["workers"]), **(overrides or {})}
    return config


def run_paths(evaluation, row, name):
    root = ROOT / evaluation["output"] / row
    return root / name, root / f"{name}-grades"


def attempt_rows(baseline, grades):
    """One row per planned attempt: the baseline's index row plus `correct` from the grading index.

    `correct` stays None until the attempt's latest retry has been graded.
    """
    verdicts = {}
    if (grades / "index.jsonl").is_file():
        for verdict in read_jsonl(grades / "index.jsonl"):
            key = (verdict["question_id"], verdict["attempt"])
            if key in verdicts:
                raise ValueError(f"Duplicate grade slot in {grades}")
            verdicts[key] = verdict
    rows, seen = [], set()
    for row in read_jsonl(baseline / "index.jsonl"):
        key = (row["question_id"], row["attempt"])
        if key in seen:
            raise ValueError(f"Duplicate attempt in {baseline}")
        seen.add(key)
        verdict = verdicts.get(key, {})
        graded = (row["status"] in MODEL_FAILURES | {"answered"} and row["retry"] is not None
                  and verdict.get("status") == "graded" and verdict.get("retry") == row["retry"]
                  and type(verdict.get("correct")) is bool)
        rows.append({**row, "correct": verdict["correct"] if graded else None})
    if verdicts.keys() - seen:
        raise ValueError(f"Unexpected grade slots in {grades}")
    return rows


def progress(baseline, grades, live=False):
    """Attempts a run plans, still has to generate, and still has to grade (None before it starts)."""
    if live and (baseline / "run.json").is_file():
        rows = baseline_entries(baseline)
        files = retry_files(grades / "records", "-g")
        for row in rows:
            _, grade = latest_grade(grades, row, files)
            row["correct"] = grade["verdict"]["correct"] if grade and grade["status"] == "graded" else None
    elif (baseline / "index.jsonl").is_file():
        rows = attempt_rows(baseline, grades)
    else:
        return {"planned": None, "to_generate": None, "to_grade": None}
    return {"planned": len(rows), "to_generate": sum(row["status"] in UNFINISHED for row in rows),
            "to_grade": sum(row["correct"] is None and row["status"] not in UNFINISHED for row in rows)}


def evaluation_plan(evaluation, row, overrides=None):
    """Dry run: every set's questions, attempts, run folder and progress (needs only the data)."""
    result = {}
    for name in evaluation["sets"]:
        baseline, grades = run_paths(evaluation, row, name)
        config = set_config(evaluation, row, name, overrides)
        try:
            details = {**plan(config), "prepared": True}
        except FileNotFoundError as error:
            details = {"questions": config["baseline"]["limit"], "attempts_per_question": config["baseline"]["attempts"],
                       "prepared": False, "data_error": str(error)}
        result[name] = {**details, "expected_attempts": details["questions"] * details["attempts_per_question"],
                        "run": str(baseline), **progress(baseline, grades, live=True)}
    return result


@contextmanager
def development_profile(evaluation, row, runs, enabled):
    """Time a development invocation including both servers and sample per-device VRAM."""
    if not enabled:
        yield
        return
    root = ROOT / evaluation["output"] / row
    cache = ROOT / evaluation["tool_cache"]
    def disk_bytes():
        return sum(p.stat().st_size for directory in (root, cache) for p in directory.rglob("*") if p.is_file())

    def completed():
        return sum(sum(r["correct"] is not None for r in attempt_rows(b, g))
                   for b, g in runs.values() if (b / "index.jsonl").is_file())

    stop, peaks = threading.Event(), {}
    def sample():
        while not stop.is_set():
            try:
                output = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used",
                    "--format=csv,noheader,nounits"], text=True, timeout=4, stderr=subprocess.DEVNULL)
                for line in output.splitlines():
                    gpu, memory = line.split(",")
                    peaks[gpu] = max(peaks.get(gpu, 0), int(memory))
            except (OSError, subprocess.SubprocessError, ValueError):
                return
            stop.wait(2)

    before, size, start = completed(), disk_bytes(), time.monotonic()
    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    try:
        yield
    finally:
        stop.set()
        monitor.join()
        elapsed, count = time.monotonic() - start, completed() - before
        root.mkdir(parents=True, exist_ok=True)
        profile = root / "profile.json"
        history = load_json(profile) if profile.exists() else []
        failures = Counter()
        for baseline, grades in runs.values():
            for path in (baseline / "episodes").glob("*.gz"):
                episode = load_json(path)
                if episode["status"] == "infrastructure_error":
                    failures[(episode.get("error") or {}).get("service", "unknown")] += 1
            for path in (grades / "records").glob("*.gz"):
                if load_json(path)["status"] == "judge_error":
                    failures["judge"] += 1
        history.append({"provider_error_attempts_to_date": dict(failures), "ended_at": utc_now(), "seconds": elapsed, "new_graded_attempts": count,
                        "graded_per_hour": 3600 * count / elapsed, "disk_growth_bytes": disk_bytes() - size,
                        "peak_sampled_vram_mib": peaks})
        save_json(profile, history)


def run_eval(evaluation, row, resume, overrides=None):
    """Generate and grade every set of `row` as far as the online servers allow; returns their progress."""
    runs = {name: run_paths(evaluation, row, name) for name in evaluation["sets"]}
    if not resume and any(path.exists() for paths in runs.values() for path in paths):
        raise ValueError(f"{ROOT / evaluation['output'] / row} already has runs; rerun with --resume")
    if resume:
        # A hard stop can leave durable episodes/verdicts newer than their derived indexes.
        from filelock import FileLock
        for baseline, grades in runs.values():
            for folder, subdir, refresh, lock in ((baseline, "episodes", summarize, ".run.lock"),
                                                  (grades, "records", grading_summary, ".grading.lock")):
                if not (folder / "run.json").is_file():
                    continue
                with FileLock(str(folder / lock), timeout=0):
                    index = folder / "index.jsonl"
                    stamp = index.stat().st_mtime_ns if index.exists() else -1
                    if stamp < 0 or any(p.stat().st_mtime_ns > stamp for p in (folder / subdir).glob("*.gz")):
                        refresh(folder)
    status = {name: progress(*paths) for name, paths in runs.items()}
    if all(state["to_generate"] == 0 and state["to_grade"] == 0 for state in status.values()):
        return status
    config = row_config(evaluation, row)
    student = connect(lambda: Endpoint(config["inference"], checkpoint_path(config["models"]) or config["models"]["student"],
                                       model_api_key(config, "student")))
    judge = connect(lambda: Judge(config))
    shared_server = config["inference"]["base_url"] == config["judge"]["base_url"]
    for client in (student, judge):
        if client:
            client.close()
    if not student and not judge:
        raise ValueError(f"No server is online: start `serve --model {row}` to generate or `serve-teacher` to grade")
    # Grade a completed set while the next set generates on the other GPU.
    def finish_grading(baseline, grades):
        settings = load_json((grades if (grades / "config.json").is_file() else baseline) / "config.json")
        grade_run(settings, baseline, grades, grades.exists())

    dev = all(name in evaluation["development"] for name in runs)
    with development_profile(evaluation, row, runs, dev), ThreadPoolExecutor(max_workers=1) as pool:
        previous = None
        for name, (baseline, grades) in runs.items():
            if student and progress(baseline, grades)["to_generate"] != 0:
                config = load_json(baseline / "config.json") if (baseline / "config.json").is_file() else set_config(evaluation, row, name, overrides)
                if overrides and "workers" in overrides:
                    config["baseline"]["workers"] = overrides["workers"]
                run_baseline(config, baseline, baseline.exists(), ROOT / evaluation["tool_cache"])
            if previous:
                previous.result()
            if judge and progress(baseline, grades)["to_grade"]:
                if shared_server:
                    finish_grading(baseline, grades)
                else:
                    previous = pool.submit(finish_grading, baseline, grades)
        if previous:
            previous.result()
    return {name: progress(*paths) for name, paths in runs.items()}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def mean(values):
    return sum(values) / len(values) if values else None


def pass_at(n, c, k):
    """Unbiased pass@k from n attempts with c correct (Chen et al., 2021): 1 − C(n−c, k) / C(n, k)."""
    return 1 - math.comb(n - c, k) / math.comb(n, k)


def interval(values, bootstrap):
    """Percentile bootstrap CI for the mean of per-question values: resample questions with replacement.

    Every interval uses the same seeded resamples, so two rows on the same questions are compared
    on common random draws.
    """
    if not values:
        return None
    values = torch.tensor(values, dtype=torch.float64)
    generator = torch.Generator().manual_seed(bootstrap["seed"])
    # Bound temporary memory for the full BrowseComp population.
    batches = []
    for start in range(0, bootstrap["resamples"], 256):
        size = min(256, bootstrap["resamples"] - start)
        index = torch.randint(len(values), (size, len(values)), generator=generator)
        batches.append(values[index].mean(dim=1))
    alpha = (1 - bootstrap["confidence"]) / 2
    return torch.quantile(torch.cat(batches), torch.tensor([alpha, 1 - alpha], dtype=torch.float64)).tolist()


def run_table(baseline, grades):
    """[(question ID, task, attempt rows in attempt order)] in the run's question order."""
    run = load_json(baseline / "run.json")
    inputs = read_jsonl(baseline / "inputs.jsonl")
    tasks = {task["id"]: task for task in inputs}
    if len(tasks) != len(inputs):
        raise ValueError("Duplicate saved inputs")
    if len(set(run["question_ids"])) != len(run["question_ids"]) or set(tasks) != set(run["question_ids"]):
        raise ValueError("Question manifest and inputs disagree")
    rows = defaultdict(dict)
    for row in attempt_rows(baseline, grades):
        rows[row["question_id"]][row["attempt"]] = row
    if set(rows) != set(tasks) or any(set(slots) != set(range(run["attempts"])) for slots in rows.values()):
        raise ValueError("Attempt slots differ from the run manifest")
    return [(question_id, tasks[question_id], [rows[question_id][attempt] for attempt in range(run["attempts"])])
            for question_id in run["question_ids"]]


def measure(table, window, bootstrap):
    """(summary, {question ID: Avg@k}) of one run over the attempts in `window`.

    Avg@k is the mean over questions of the fraction of correct attempts (the headline); Pass@k is
    the fraction of questions with at least one correct attempt, and pass@j for j < k uses the
    unbiased estimator. The early-wrong rate counts answers that are wrong after at most two tool
    calls: the agent quitting early, which steering is meant to fix.
    """
    attempts = [[rows[attempt] for attempt in window] for _, _, rows in table]
    flat = [row for rows in attempts for row in rows]
    if any(row["correct"] is None for row in flat):
        raise ValueError("Incomplete verdicts")
    correct = [[row["correct"] is True for row in rows] for rows in attempts]
    k, scores = len(window), [sum(row) / len(row) for row in correct]
    solved = [float(any(row)) for row in correct]
    started = [row for row in flat if row["retry"] is not None]
    behaviour = {key: mean([row[key] for row in started if key in row]) for key in BEHAVIOUR}
    behaviour["early_wrong"] = mean([row["status"] == "answered" and row["correct"] is False and row["tool_calls"] <= 2
                                     for row in flat])
    behaviour["statuses"] = dict(Counter(row["status"] for row in flat))
    summary = {"questions": len(table), "k": k, "attempts": list(window),
               "avg": mean(scores), "avg_ci": interval(scores, bootstrap),
               "pass": mean(solved), "pass_ci": interval(solved, bootstrap),
               "pass_at": [mean([pass_at(k, sum(row), j) for row in correct]) for j in range(1, k + 1)],
               "unfinished": sum(row["status"] in UNFINISHED for row in flat),
               "ungraded": sum(row["correct"] is None and row["status"] not in UNFINISHED for row in flat),
               "behaviour": behaviour}
    return summary, {question_id: score for (question_id, _, _), score in zip(table, scores)}


def breakdown(table, scores, dataset):
    """Avg@k per group of questions: FRAMES reasoning type, GAIA level, BrowseComp topic."""
    groups = defaultdict(list)
    for question_id, task, _ in table:
        for label in str(task[BREAKDOWN[dataset]]).split("|"):
            groups[label.strip()].append(scores[question_id])
    return {label: {"questions": len(values), "avg": mean(values)} for label, values in sorted(groups.items())}


def protocol(config):
    """Comparable settings, independent of which GPU or model implements the agent."""
    inference = config["inference"]
    agent = {key: inference[key] for key in ("temperature", "top_p", "top_k", "enable_thinking", "system_prompt",
             "max_tokens_per_turn", "max_generated_tokens", "max_tool_calls", "max_assistant_turns", "dtype")}
    agent["context_budget"] = inference.get("context_budget", inference["max_model_len"])
    judge = {k: config["judge"][k] for k in ("model", "revision", "temperature", "top_p", "top_k", "max_tokens")}
    return {"seed": config["seed"], "inference": agent, "tools": config["tools"], "judge": judge,
            "scorer": SCORER}


def select_sets(evaluation, name):
    if name in evaluation["development"]:
        evaluation["sets"] = {name: evaluation["development"][name]}
        evaluation["output"] = evaluation["dev_output"]
        evaluation["tool_cache"] = str(Path(evaluation["dev_output"]) / "tool_cache")
    elif name:
        if name not in evaluation["sets"]:
            raise ValueError(f"Unknown evaluation set {name}")
        evaluation["sets"] = {name: evaluation["sets"][name]}


def inspect_cell(evaluation, row, name, baseline, grades, expected, bootstrap):
    """Scores of one (row, set) run, once every planned attempt has a verdict.

    Whatever differs from configs/eval.json (questions, draws, model, protocol, grader version, tool
    environment, the checkpoint between sessions) is listed in `notes` for the report. It never
    withholds the scores: provenance is a record, not a gate (AGENTS.md).
    """
    config = load_json(baseline / "config.json")
    reference = set_config(evaluation, row, name)
    table = run_table(baseline, grades)
    run = load_json(baseline / "run.json")
    flat = [r for _, _, slots in table for r in slots]
    ids = [q for q, _, _ in table]
    digest = json_sha256(sorted((t for _, t, _ in table), key=lambda t: t["id"]))
    sessions = load_json(baseline / "provenance.json") if (baseline / "provenance.json").exists() else []
    graders = load_json(grades / "provenance.json") if (grades / "provenance.json").exists() else []
    environments = [{"reader": s.get("reader"), "cache": s.get("tool_cache"), "harness": s.get("harness_sha256")}
                    for s in sessions]
    identities = [s.get("weights_sha256", config["models"]["student_revision"]) for s in sessions]
    parents = [s.get("lineage") for s in sessions]
    notes = []
    if digest != expected or run["attempts"] != reference["baseline"]["attempts"]:
        notes.append("questions or draws differ from configs/eval.json")
    if config["models"] != reference["models"] or config["data"] != reference["data"] or protocol(config) != protocol(reference):
        notes.append("model or protocol differs from configs/eval.json")
    if any(s.get("scorer_sha256") != SCORER for s in graders):
        notes.append("graded with a different grader version")
    if any(environment != environments[0] for environment in environments):
        notes.append("tool environment changed between sessions")
    if len(set(identities)) > 1 or any(parent != parents[0] for parent in parents):
        notes.append("checkpoint changed between sessions")
    result = {"row": row, "set": name, "questions": len(table), "k": run["attempts"], "run": str(baseline),
              "complete": False, "notes": notes,
              "unfinished": sum(r["status"] in UNFINISHED for r in flat),
              "ungraded": sum(r["correct"] is None and r["status"] not in UNFINISHED for r in flat),
              "scorer_sha256": SCORER, "question_ids_sha256": json_sha256(sorted(ids)), "data_sha256": digest,
              "model": config["models"], "weights": identities[-1] if identities else None,
              "parent": parents[-1] if parents else None, "protocol": protocol(config),
              "environment": environments[-1] if environments else None,
              "sessions": [s["started_at_utc"] for s in sessions + graders],
              "verdicts_sha256": json_sha256([(r["question_id"], r["attempt"], r["retry"], r["correct"]) for r in flat])}
    if result["unfinished"] or result["ungraded"]:
        return result, {}
    summary, scores = measure(table, range(run["attempts"]), bootstrap)
    result.update(**summary, complete=True, breakdown=breakdown(table, scores, config["data"]["name"]))
    if name == "frames":
        exposed = set(dataset_settings("frames")["subsets"]["dev50"]["ids"])
        rest = [score for q, score in scores.items() if q not in exposed]
        result["outside_dev"] = {"questions": len(rest), "avg": mean(rest), "avg_ci": interval(rest, bootstrap)}
    return result, scores


def compare(evaluation, cells, scores, bootstrap):
    """Paired differences against each row's `versus` rows, on the same questions."""
    for (row, name), cell in cells.items():
        refs = evaluation["models"][row].get("versus", [])
        for other in [refs] if isinstance(refs, str) else refs:
            reference = cells.get((other, name))
            if not cell["complete"] or not reference or not reference["complete"]:
                continue
            left, right = scores[row, name], scores[other, name]
            if left.keys() == right.keys():
                delta = [v - right[q] for q, v in left.items()]
                cell.setdefault("paired", {})[other] = {"delta": mean(delta), "ci": interval(delta, bootstrap)}


def eval_report(evaluation):
    root = ROOT / evaluation["output"]
    root.mkdir(parents=True, exist_ok=True)
    bootstrap, cells, scores = evaluation["bootstrap"], {}, {}
    for name in evaluation["sets"]:
        expected = None
        for row in evaluation["models"]:
            baseline, grades = run_paths(evaluation, row, name)
            if not (baseline / "run.json").exists():
                continue
            cell = {"row": row, "set": name, "complete": False}
            try:
                if expected is None:
                    tasks, _ = selected_records(set_config(evaluation, row, name))
                    expected = json_sha256(sorted(tasks, key=lambda t: t["id"]))
                cell, scores[row, name] = inspect_cell(evaluation, row, name, baseline, grades, expected, bootstrap)
            except (ValueError, OSError, KeyError, IndexError) as error:
                cell["notes"] = [f"unreadable run: {error}"]
            cells[row, name] = cell
    # The lineage the method contrasts rest on, noted where it differs: RL arms start from the
    # evaluated SFT export, and the matched SFT arms share rescued branches and training schedule.
    for (row, name), cell in cells.items():
        parent = evaluation["models"][row].get("parent")
        reference = cells.get((parent, name), {}) if parent else {}
        if cell["complete"] and reference.get("complete") and (cell["parent"] or {}).get("parent_sha256") != reference["weights"]:
            cell["notes"].append(f"RL initialization differs from the evaluated {parent} weights")
    for name in evaluation["sets"]:
        for arm, control, field in (("sft-dense", "sft", "branches_sha256"), ("sft-dense", "sft", "schedule"),
                                    ("rl-guided", "rl-rloo", "parent_sha256")):
            left, right = cells.get((arm, name), {}), cells.get((control, name), {})
            if (left.get("complete") and right.get("complete")
                    and (left["parent"] or {}).get(field) != (right["parent"] or {}).get(field)):
                for entry in (left, right):
                    entry["notes"].append(f"{arm} and {control} differ in {field}")
    compare(evaluation, cells, scores, bootstrap)
    paper_sets = ("browsecomp", "gaia", "frames")
    rows = []
    for row in evaluation["paper_rows"]:
        entries = [cells.get((row, n), {}) for n in paper_sets]
        if all(c.get("complete") for c in entries):
            rows.append([evaluation["models"][row]["label"], *[f"{100*c['avg']:.3f}" for c in entries]])
    development = all(n in evaluation["development"] for n in evaluation["sets"])
    if not development:
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["Model", "BrowseComp-EN", "GAIA-103", "FRAMES"])
        writer.writerows(rows)
        save_bytes(root / "paper_main.csv", stream.getvalue().encode())
    report = {"generated_at_utc": utc_now(), "bootstrap": bootstrap, "results": list(cells.values()), "paper_rows": len(rows)}
    audit = root / "audit.json"
    if audit.exists():
        report["audit"] = [a for a in load_json(audit) if
                           (c := cells.get((a["row"], a["set"]))) and c["complete"]
                           and c["weights"] == a["weights"] and c["verdicts_sha256"] == a["verdicts_sha256"]]

    save_json(root / "report.json", report)
    lines = ["| Model | Set | Avg (%) | Pass (%) | Status | Notes |", "|---|---|---:|---:|---|---|"]
    for c in cells.values():
        numbers = [f"{100*c[k]:.2f}" if c["complete"] else "" for k in ("avg", "pass")]
        status = "complete" if c["complete"] else f"{c.get('unfinished', '?')} to generate, {c.get('ungraded', '?')} to grade"
        lines.append("| " + " | ".join([c["row"], c["set"], *numbers, status, "; ".join(c["notes"])]) + " |")
    save_bytes(root / "report.md", ("\n".join(lines) + "\n").encode())
    return {"report": str(root / "report.json"), "paper_rows": len(rows),
            "incomplete": [f"{r}/{n}" for (r, n), c in cells.items() if not c["complete"]],
            "notes": {f"{r}/{n}": c["notes"] for (r, n), c in cells.items() if c["notes"]}}
