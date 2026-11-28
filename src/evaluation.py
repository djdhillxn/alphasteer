"""Benchmark evaluation: every row of the results tables through the collection harness, then the report.

A row is a model in `configs/eval.json`: the untrained student, the Qwen3-32B teacher as an agent,
or an SFT or RL checkpoint. A set is a benchmark split or subset with its attempts per question.
Each (row, set) pair is an ordinary baseline run followed by its grading run, so every number comes
from the same prompt, tools, budgets, seeds and judge as collection, and the explorer opens every
trajectory (`explore --runs-dir runs/eval/<row>`):

  runs/eval/<row>/<set>/          baseline: inputs, episodes, index.jsonl, provenance
  runs/eval/<row>/<set>-grades/   grading: one verdict per attempt, index.jsonl
  runs/eval/tool_cache/           shared by every row, so a repeated query gets the same results

`evaluate` advances every set of a row as far as the online servers allow: the student generates
and the judge grades. With one GPU, serve one model at a time and rerun with --resume after
switching, as for `steer`. `eval-report` computes every metric from the runs' index files.

Statistics. The unit is the question (Miller, 2024, "Adding Error Bars to Evals"): a 95% CI is a
percentile bootstrap over questions, and a row's Δ against its reference row resamples the
per-question differences, so it is paired. Attempts that never finished or were never graded
count as wrong and are reported as missing.
"""

import math
from collections import Counter, defaultdict
from pathlib import Path

import torch

from agent import UNFINISHED, Endpoint, checkpoint_path, connect, model_api_key, plan, run_baseline, utc_now
from data import dataset_settings, load_json, read_jsonl, save_bytes, save_json
from grading import Judge, grade_run


ROOT = Path(__file__).resolve().parents[1]
# The task field each benchmark's accuracy is broken down by (a FRAMES question lists several reasoning types).
BREAKDOWN = {"frames": "reasoning_types", "gaia": "level", "browsecomp": "topic", "deepforge": "depth"}
BEHAVIOUR = ("tool_calls", "search_queries", "browses", "blocked", "turns", "generated_tokens", "context_tokens")


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def row_config(evaluation, row):
    """The collection config of one row: the base config with the row's section overrides."""
    model = evaluation["models"][row]
    config = load_json(ROOT / evaluation["base_config"])
    for section, values in model.get("config", {}).items():
        config[section] = {**config[section], **values}
    config["evaluation"] = {"row": row, "label": model["label"]}
    return config


def set_config(evaluation, row, name, overrides=None):
    """The config of one (row, set) baseline run; `overrides` are command-line baseline settings."""
    config, model, spec = row_config(evaluation, row), evaluation["models"][row], evaluation["sets"][name]
    config["experiment"] = f"eval-{row}-{name}"
    config["evaluation"]["set"] = name
    config["data"] = {"name": spec["dataset"], "directory": dataset_settings(spec["dataset"])["directory"],
                      **{key: spec[key] for key in ("split", "subset") if key in spec}}
    config["baseline"] = {"offset": spec.get("offset", 0), "limit": spec["limit"],
                          "attempts": model.get("attempts", {}).get(name, spec["attempts"]),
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
        verdicts = {(row["question_id"], row["attempt"]): row for row in read_jsonl(grades / "index.jsonl")}
    rows = []
    for row in read_jsonl(baseline / "index.jsonl"):
        verdict = verdicts.get((row["question_id"], row["attempt"]), {})
        graded = verdict.get("status") == "graded" and verdict.get("retry") == row["retry"]
        rows.append({**row, "correct": verdict["correct"] if graded else None})
    return rows


def progress(baseline, grades):
    """Attempts a run plans, still has to generate, and still has to grade (None before it starts)."""
    if not (baseline / "index.jsonl").is_file():
        return {"planned": None, "to_generate": None, "to_grade": None}
    rows = attempt_rows(baseline, grades)
    return {"planned": len(rows), "to_generate": sum(row["status"] in UNFINISHED for row in rows),
            "to_grade": sum(row["correct"] is None and row["status"] not in UNFINISHED for row in rows)}


def evaluation_plan(evaluation, row, overrides=None):
    """Dry run: every set's questions, attempts, run folder and progress (needs only the data)."""
    result = {}
    for name in evaluation["sets"]:
        baseline, grades = run_paths(evaluation, row, name)
        result[name] = {**plan(set_config(evaluation, row, name, overrides)), "run": str(baseline), **progress(baseline, grades)}
    return result


def run_eval(evaluation, row, resume, overrides=None):
    """Generate and grade every set of `row` as far as the online servers allow; returns their progress."""
    runs = {name: run_paths(evaluation, row, name) for name in evaluation["sets"]}
    if not resume and any(path.exists() for paths in runs.values() for path in paths):
        raise ValueError(f"{ROOT / evaluation['output'] / row} already has runs; rerun with --resume")
    status = {name: progress(*paths) for name, paths in runs.items()}
    if all(state["to_generate"] == 0 and state["to_grade"] == 0 for state in status.values()):
        return status
    config = row_config(evaluation, row)
    student = connect(lambda: Endpoint(config["inference"], checkpoint_path(config["models"]) or config["models"]["student"],
                                       model_api_key(config, "student")))
    judge = connect(lambda: Judge(config))
    for client in (student, judge):
        if client:
            client.close()
    if not student and not judge:
        raise ValueError(f"No server is online: start `serve --model {row}` to generate or `serve-teacher` to grade")
    for name, (baseline, grades) in runs.items():
        if student and progress(baseline, grades)["to_generate"] != 0:
            # As with `baseline --resume`, a resumed run keeps its saved config.
            config = load_json(baseline / "config.json") if baseline.exists() else set_config(evaluation, row, name)
            config["baseline"].update(overrides or {})
            run_baseline(config, baseline, baseline.exists(), ROOT / evaluation["tool_cache"])
        if judge and progress(baseline, grades)["to_grade"]:
            grade_run(load_json((grades if grades.exists() else baseline) / "config.json"), baseline, grades, grades.exists())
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
    index = torch.randint(len(values), (bootstrap["resamples"], len(values)), generator=generator)
    alpha = (1 - bootstrap["confidence"]) / 2
    return torch.quantile(values[index].mean(dim=1), torch.tensor([alpha, 1 - alpha], dtype=torch.float64)).tolist()


def run_table(baseline, grades):
    """[(question ID, task, attempt rows in attempt order)] in the run's question order."""
    run = load_json(baseline / "run.json")
    tasks = {task["id"]: task for task in read_jsonl(baseline / "inputs.jsonl")}
    rows = defaultdict(dict)
    for row in attempt_rows(baseline, grades):
        rows[row["question_id"]][row["attempt"]] = row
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
    correct = [[row["correct"] is True for row in rows] for rows in attempts]
    k, scores = len(window), [sum(row) / len(row) for row in correct]
    solved = [float(any(row)) for row in correct]
    started = [row for row in flat if row["retry"] is not None]
    behaviour = {key: mean([row[key] for row in started]) for key in BEHAVIOUR}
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
    """Avg@k per group of questions: FRAMES reasoning type, GAIA level, BrowseComp topic, DeepForge depth."""
    groups = defaultdict(list)
    for question_id, task, _ in table:
        for label in str(task[BREAKDOWN[dataset]]).split("|"):
            groups[label.strip()].append(scores[question_id])
    return {label: {"questions": len(values), "avg": mean(values)} for label, values in sorted(groups.items())}


def compare(evaluation, results, scores, bootstrap):
    """Add each row's paired Δ Avg@k against its reference row (`versus`), on the questions both ran."""
    for result in results:
        reference = evaluation["models"][result["row"]].get("versus")
        common = [question_id for question_id in scores[result["row"]] if question_id in scores.get(reference, {})]
        if not common:
            continue
        differences = [scores[result["row"]][question_id] - scores[reference][question_id] for question_id in common]
        low, high = interval(differences, bootstrap)
        result["versus"] = {"row": reference, "questions": len(common), "delta": mean(differences),
                            "ci": [low, high], "significant": low > 0 or high < 0}


def hard_subset(evaluation, tables, bootstrap):
    """Accuracy on the held-out questions that the defining row (the SFT start) never solves.

    The subset is the questions it fails in all of its first k attempts. Its own score there comes
    from fresh attempts k..2k−1: re-using the defining attempts would score it 0% by construction,
    and regression to the mean would then flatter every other row.
    """
    hard = evaluation["hard"]
    k = evaluation["sets"][hard["set"]]["attempts"]
    defining = tables.get((hard["model"], hard["set"]))
    if not defining or len(defining[0][2]) < 2 * k:
        return None
    questions = {question_id for question_id, _, rows in defining if not any(row["correct"] for row in rows[:k])}
    results, scores = [], {}
    for (row, name), table in tables.items():
        if name == hard["set"]:
            window = range(k, 2 * k) if row == hard["model"] else range(min(k, len(table[0][2])))
            summary, scores[row] = measure([entry for entry in table if entry[0] in questions], window, bootstrap)
            results.append({"row": row, "label": evaluation["models"][row]["label"], **summary})
    compare(evaluation, results, scores, bootstrap)
    return {"set": hard["set"], "defined_by": hard["model"], "k": k, "questions": len(questions),
            "definition_ungraded": sum(row["correct"] is None for _, _, rows in defining for row in rows[:k]),
            "results": results}


def eval_report(evaluation):
    """Metrics of every (row, set) run under the output folder -> report.json and report.md there."""
    bootstrap, tables, results = evaluation["bootstrap"], {}, []
    for name, spec in evaluation["sets"].items():
        scores = {}
        for row, model in evaluation["models"].items():
            baseline, grades = run_paths(evaluation, row, name)
            if not (baseline / "index.jsonl").is_file():
                continue
            table = tables[row, name] = run_table(baseline, grades)
            summary, scores[row] = measure(table, range(min(spec["attempts"], len(table[0][2]))), bootstrap)
            results.append({"row": row, "label": model["label"], "set": name, **summary,
                            "breakdown": breakdown(table, scores[row], spec["dataset"])})
        compare(evaluation, [result for result in results if result["set"] == name], scores, bootstrap)
    root = ROOT / evaluation["output"]
    report = {"generated_at_utc": utc_now(), "runs": str(root), "sets": evaluation["sets"], "bootstrap": bootstrap,
              "results": results, "hard": hard_subset(evaluation, tables, bootstrap)}
    save_json(root / "report.json", report)
    save_bytes(root / "report.md", markdown(evaluation, report).encode())
    return {"report": str(root / "report.md"), "runs": len(results),
            "missing_attempts": sum(result["unfinished"] + result["ungraded"] for result in results)}


def markdown(evaluation, report):
    """report.md: one accuracy table per set and for the hard subset, then the per-group breakdowns."""
    percent = lambda value: "" if value is None else f"{100 * value:.1f}"
    span = lambda bounds: "" if bounds is None else f"[{100 * bounds[0]:.1f}, {100 * bounds[1]:.1f}]"
    number = lambda value: "" if value is None else f"{value:.1f}"
    label = lambda row: evaluation["models"][row]["label"]
    # "gaia (text103)", "deepforge (rows 7460–7959)"
    title = lambda name, spec: name + (f" ({spec['subset']})" if "subset" in spec else
                                       f" (rows {spec['offset']}–{spec['offset'] + spec['limit'] - 1})" if "offset" in spec else "")

    def table(results):
        lines = ["| Row | n | k | Avg@k | 95% CI | Pass@k | Δ Avg@k | 95% CI | vs | Tool calls | Browses | Early wrong | Missing |",
                 "|---|" + "---:|" * 12]
        for result in results:
            versus, behaviour = result.get("versus"), result["behaviour"]
            delta = f"{100 * versus['delta']:+.1f}{'†' if versus['significant'] else ''}" if versus else ""
            lines.append("| " + " | ".join([
                result["label"], str(result["questions"]), str(result["k"]), percent(result["avg"]), span(result["avg_ci"]),
                percent(result["pass"]), delta, span(versus["ci"]) if versus else "", label(versus["row"]) if versus else "",
                number(behaviour["tool_calls"]), number(behaviour["browses"]), percent(behaviour["early_wrong"]),
                str(result["unfinished"] + result["ungraded"])]) + " |")
        return lines + [""]

    lines = ["# Evaluation report", "",
             f"Generated {report['generated_at_utc']} from `{report['runs']}`. Accuracy is in %. Avg@k is the mean "
             "fraction of correct attempts per question and Pass@k the share of questions solved at least once. "
             f"95% CIs come from {report['bootstrap']['resamples']} bootstrap resamples of questions. Δ is paired "
             "against the row in `vs`; † marks a CI that excludes 0. Missing attempts (unfinished or ungraded) "
             "count as wrong. Early wrong: a wrong answer after at most two tool calls.", ""]
    for name, spec in evaluation["sets"].items():
        results = [result for result in report["results"] if result["set"] == name]
        if results:
            lines += [f"## {title(name, spec)}", ""] + table(results)
    hard = report["hard"]
    if hard:
        k = hard["k"]
        lines += [f"## {title(hard['set'], evaluation['sets'][hard['set']])}, hard subset", "",
                  f"The {hard['questions']} questions that {label(hard['defined_by'])} fails in all of its attempts 0–{k - 1} "
                  f"({hard['definition_ungraded']} of those attempts ungraded). That row is scored here on its fresh "
                  f"attempts {k}–{2 * k - 1}; every other row on attempts 0–{k - 1}.", ""] + table(hard["results"])
    for name, spec in evaluation["sets"].items():
        results = [result for result in report["results"] if result["set"] == name]
        if results:
            groups = list(results[0]["breakdown"])
            lines += [f"### {title(name, spec)}: Avg@k by {BREAKDOWN[spec['dataset']]}", "",
                      "| Row | " + " | ".join(f"{group} ({results[0]['breakdown'][group]['questions']})" for group in groups) + " |",
                      "|---|" + "---:|" * len(groups)]
            lines += ["| " + " | ".join([result["label"]] + [percent(result["breakdown"].get(group, {}).get("avg")) for group in groups]) + " |"
                      for result in results]
            lines.append("")
    return "\n".join(lines)
