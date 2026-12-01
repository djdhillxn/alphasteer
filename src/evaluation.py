"""Run checkpoints through the search agent and export complete, protocol-matched benchmark scores."""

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

from agent import UNFINISHED, attempt_key, retry_files, Endpoint, checkpoint_path, connect, model_api_key, plan, run_baseline, selected_records, summarize, utc_now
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
    """Only a fully graded, matching population contributes scores."""
    config = load_json(baseline / "config.json")
    reference = set_config(evaluation, row, name)
    table = run_table(baseline, grades)
    run = load_json(baseline / "run.json")
    result = {"row": row, "set": name, "questions": len(table), "k": run["attempts"],
              "run": str(baseline), "complete": False}
    issues = []
    ids = [q for q, _, _ in table]
    if name not in evaluation["development"]:
        canonical = dataset_settings(name)
        subset = "text103" if name == "gaia" else None
        size = canonical["subsets"][subset]["count"] if subset else canonical["expected_rows"]
        # The draws per question are each set's own (configs/eval.json), checked against the run below.
        if len(ids) != size or config["data"].get("subset") != subset or config["data"]["name"] != name:
            issues.append("requires the complete paper split")
    actual_tasks = [t for _, t, _ in table]
    actual_digest = json_sha256(sorted(actual_tasks, key=lambda t: t["id"]))
    if actual_digest != expected or run["attempts"] != reference["baseline"]["attempts"]:
        issues.append("population or attempt count differs")
    if (any(config.get("evaluation", {}).get(k) != reference["evaluation"].get(k) for k in ("row", "set", "parent")) or config["models"] != reference["models"]
            or config["data"] != reference["data"] or protocol(config) != protocol(reference)):
        issues.append("model or protocol differs")
    flat = [r for _, _, slots in table for r in slots]
    result["unfinished"] = sum(r["status"] in UNFINISHED for r in flat)
    result["ungraded"] = sum(r["correct"] is None and r["status"] not in UNFINISHED for r in flat)
    if result["unfinished"] or result["ungraded"]:
        issues.append("pending generation or grading")
    sessions = load_json(baseline / "provenance.json") if (baseline / "provenance.json").exists() else []
    graders = load_json(grades / "provenance.json") if (grades / "provenance.json").exists() else []
    if not sessions or not graders or not (grades / "config.json").exists():
        issues.append("missing serving or grading provenance")
    elif (protocol(load_json(grades / "config.json")) != protocol(reference)
          or (grades / load_json(grades / "run.json")["source_run"]).resolve() != baseline.resolve()):
        issues.append("grading source or scorer differs")
    environments = [{"reader": s.get("reader"), "cache": s.get("tool_cache"), "harness": s.get("harness_sha256")}
                    for s in sessions]
    if not environments or not all(environments[0].values()) or any(x != environments[0] for x in environments):
        issues.append("missing or mixed tool environment")
    identities = [s.get("weights_sha256", config["models"]["student_revision"]) for s in sessions]
    parents = [s.get("lineage") for s in sessions]
    if (len(set(identities)) != 1 or any(p != parents[0] for p in parents)
            or config["models"].get("checkpoint") and any(not s.get("weights_sha256") for s in sessions)
            or reference["evaluation"]["parent"] and not all(parents)):
        issues.append("missing or mixed checkpoint lineage")
    kinds = {"sft": ["accepted"], "sft-dense": ["rescued_trajectories"]}
    if row in kinds and (not all(parents) or not parents or parents[0].get("source_kinds") != kinds[row]
                         or not parents[0].get("branches_sha256") or not parents[0].get("schedule")):
        issues.append("missing matched SFT source lineage")
    if graders and any(s.get("scorer_sha256") != SCORER for s in graders):
        issues.append("grader implementation differs")
    result.update(scorer_sha256=SCORER, issues=issues, question_ids_sha256=json_sha256(sorted(ids)), data_sha256=actual_digest,
                  model=config["models"], weights=identities[0] if identities else None,
                  parent=parents[0] if parents else None, protocol=protocol(config),
                  environment=environments[0] if environments else None,
                  sessions=[s["started_at_utc"] for s in sessions + graders])
    result["verdicts_sha256"] = json_sha256([(r["question_id"], r["attempt"], r["retry"], r["correct"]) for r in flat])
    if not issues:
        # Indexes are derived summaries. Spot recovery may have left newer artifacts on disk.
        episodes = retry_files(baseline / "episodes", "-r")
        verdicts = retry_files(grades / "records", "-g")
        grades_index = read_jsonl(grades / "index.jsonl")
        actual_grades = {(r["question_id"], r["attempt"]): r for r in grades_index}
        for r in flat:
            key = attempt_key(r["question_id"], r["attempt"])
            g = actual_grades[r["question_id"], r["attempt"]]
            episode = baseline / "episodes" / f"{key}-r{r['retry']}.json.gz"
            if (episodes.get(key) != episode or not g.get("grade_file")
                    or verdicts.get(key) != grades / g["grade_file"]
                    or (grades / g["episode_file"]).resolve() != episode.resolve()):
                issues.append("indexes differ from durable attempts or verdicts; resume to rebuild")
                break
    if issues:
        return result, {}
    summary, scores = measure(table, range(run["attempts"]), bootstrap)
    result.update(**summary, complete=True, breakdown=breakdown(table, scores, config["data"]["name"]))
    if name == "frames":
        exposed = set(dataset_settings("frames")["subsets"]["dev50"]["ids"])
        rest = [score for q, score in scores.items() if q not in exposed]
        result["outside_dev"] = {"questions": len(rest), "avg": mean(rest), "avg_ci": interval(rest, bootstrap)}
    return result, scores


def compare(evaluation, cells, scores, bootstrap):
    for (row, name), cell in cells.items():
        refs = evaluation["models"][row].get("versus", [])
        for other in [refs] if isinstance(refs, str) else refs:
            reference = cells.get((other, name))
            if not cell["complete"] or not reference or not reference["complete"]:
                continue
            if cell["protocol"] != reference["protocol"] or cell["environment"] != reference["environment"]:
                continue
            if (evaluation["models"][row].get("parent") and evaluation["models"][other].get("parent")
                    and cell["parent"]["parent_sha256"] != reference["parent"]["parent_sha256"]):
                cell.setdefault("unpaired", {})[other] = "different RL initialization"
                continue
            if {row, other} == {"sft", "sft-dense"} and cell["parent"]["branches_sha256"] != reference["parent"]["branches_sha256"]:
                cell.setdefault("unpaired", {})[other] = "different rescued branches"
                continue
            if {row, other} == {"sft", "sft-dense"} and cell["parent"]["schedule"] != reference["parent"]["schedule"]:
                cell.setdefault("unpaired", {})[other] = "different training schedule"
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
                cell["issues"] = [str(error)]
            cells[row, name] = cell
    for (row, name), cell in cells.items():
        parent = evaluation["models"][row].get("parent")
        if parent and cell["complete"]:
            ref = cells.get((parent, name), {})
            expected_parent = row_config(evaluation, parent)["models"]["checkpoint"]
            lineage = cell["parent"]
            if (Path(lineage.get("parent_checkpoint", "")) != Path(expected_parent)
                    or not lineage.get("parent_sha256") or ref.get("complete") and lineage["parent_sha256"] != ref["weights"]):
                cell.update(complete=False, issues=["RL initialization differs from the designated SFT checkpoint"])
    # The two primary method contrasts require matched training data, training schedule and RL
    # initialization.
    for name in evaluation["sets"]:
        for arm, control, field in (("sft-dense", "sft", "branches_sha256"), ("sft-dense", "sft", "schedule"),
                                    ("rl-guided", "rl-rloo", "parent_sha256")):
            left, right = cells.get((arm, name), {}), cells.get((control, name), {})
            if left.get("complete") and right.get("complete") and left["parent"][field] != right["parent"][field]:
                for entry in (left, right):
                    entry.setdefault("paper_issues", []).append(f"{arm} and {control} differ in {field}")
    compare(evaluation, cells, scores, bootstrap)
    paper_sets = ("browsecomp", "gaia", "frames")
    candidates = [c for (r, n), c in cells.items() if r in evaluation["paper_rows"] and n in paper_sets and c["complete"]]
    compatible = len({json_sha256([c["environment"], c["protocol"]]) for c in candidates}) <= 1
    rows = []
    for row in evaluation["paper_rows"]:
        entries = [cells.get((row, n), {}) for n in paper_sets]
        if compatible and all(c.get("complete") and not c.get("paper_issues") for c in entries) and len({c["weights"] for c in entries}) == 1:
            rows.append([evaluation["models"][row]["label"], *[f"{100*c['avg']:.3f}" for c in entries]])
    development = all(n in evaluation["development"] for n in evaluation["sets"])
    if not development:
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["Model", "BrowseComp-EN", "GAIA-103", "FRAMES"])
        writer.writerows(rows)
        save_bytes(root / "paper_main.csv", stream.getvalue().encode())
    report = {"generated_at_utc": utc_now(), "bootstrap": bootstrap, "results": list(cells.values()),
              "paper_rows": len(rows), "compatible_protocols": compatible}
    audit = root / "audit.json"
    if audit.exists():
        report["audit"] = [a for a in load_json(audit) if
                           (c := cells.get((a["row"], a["set"]))) and c["complete"]
                           and c["weights"] == a["weights"] and c["verdicts_sha256"] == a["verdicts_sha256"]]

    save_json(root / "report.json", report)
    lines = ["| Model | Set | Avg (%) | Pass (%) | Status |", "|---|---|---:|---:|---|"]
    for c in cells.values():
        numbers = [f"{100*c[k]:.2f}" if c["complete"] else "" for k in ("avg", "pass")]
        lines.append("| " + " | ".join([c["row"], c["set"], *numbers, ", ".join(c["issues"] + c.get("paper_issues", [])) or "complete"]) + " |")
    save_bytes(root / "report.md", ("\n".join(lines) + "\n").encode())
    return {"report": str(root / "report.json"), "paper_rows": len(rows), "compatible_protocols": compatible,
            "incomplete": [f"{r}/{n}" for (r, n), c in cells.items() if not c["complete"]]}
