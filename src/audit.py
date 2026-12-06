"""Rescore frozen answers and inspect the evidence shown to the agent. No new search requests."""

import random
import re
import string
from collections import Counter

from agent import frozen_episode
from data import dataset_settings, json_sha256, load_dataset, file_sha256, load_json, write_jsonl, save_json
from evaluation import ROOT, attempt_rows, eval_report, report_root, run_paths
from grading import SCORER, Judge
from tools import blocked_source


# Second scorers. The headline is always the BrowseComp grader (grading.GRADER_TEMPLATE), which is
# BrowseComp's own, so BrowseComp's headline is checked only by the human review. FRAMES's
# autorater asks whether the response contains the ground truth (Krishna et al., 2024), a looser
# criterion than the grader's; FRAMES_TEMPLATE states it in the grader's format and fields.
FRAMES_TEMPLATE = """Decide whether the following [response] to [question] contains the [correct_answer] below. Do not focus on exact wording: decide whether the meaning and the vital facts of the [correct_answer] are present in the [response]. Do not solve the question.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

extracted_final_answer: The answer the [response] gives. Put 'None' if it gives none.

reasoning: Explain whether the facts needed for the [correct_answer] are present in the [response].

correct: Answer 'yes' if they are present, 'no' otherwise.

confidence: The confidence score stated in the [response]. Put 100 if there is none."""
SCORERS = {
    "browsecomp": "blind human review pending",
    "browsecomp_plus": "blind human review pending",
    "frames": "FRAMES containment criterion in the grader's format",
    "dr_tulu2_finance": "Finance numeric/unit normalization with final-line extraction v1",
    "gaia": "GAIA normalization with final-line extraction v1",
}


def gaia_match(answer, reference):
    """GAIA leaderboard question_scorer semantics. Apply extraction before seeing the reference."""
    def numeric(value):
        try:
            return float(value)
        except ValueError:
            return None

    def normalize(value, punctuation):
        value = "".join(value.lower().split())
        return value.translate(str.maketrans("", "", string.punctuation)) if punctuation else value

    def matches(value, gold, punctuation):
        number = numeric(gold)
        if number is not None:
            parsed = numeric(re.sub(r"[$%,]", "", value))
            return (float("inf") if parsed is None else parsed) == number
        return normalize(value, punctuation) == normalize(gold, punctuation)

    lines = [s.strip() for s in (answer or "").splitlines() if s.strip()]
    if not lines:
        return False
    marked = [m.group(1) for line in lines if (m := re.match(r"^(?:[*]{0,2})(?:final|exact) answer\s*:\s*[*]{0,2}\s*(.+)$", line, re.I))]
    value = (marked or lines)[-1].strip().strip("*").strip()
    if numeric(reference) is None and re.search(r"[,;]", reference):
        values, gold = re.split(r"[,;]", value), re.split(r"[,;]", reference)
        return len(values) == len(gold) and all(matches(v, g, False) for v, g in zip(values, gold))
    return matches(value, reference, True)


def finance_match(answer, reference):
    """Deterministic second scorer for `dr_tulu2_finance` (numeric + unit class within rounding tolerance)."""
    def parse_quantity(text):
        low = (text or "").strip().casefold()
        unit = ("pp" if "percentage point" in low or re.search(r"\bpp\b", low)
                else "bps" if "basis point" in low or re.search(r"\bbps\b", low)
                else "%" if "%" in low or "percent" in low
                else "x" if re.search(r"\d\s*x\b", low)
                else "scalar")
        cleaned = re.sub(r"[$%,]", "", low)
        match = re.search(r"[-+]?\d+(?:\.\d+)?", cleaned)
        return (float(match.group(0)), unit) if match else (None, unit)

    lines = [s.strip() for s in (answer or "").splitlines() if s.strip()]
    if not lines:
        return False
    marked = [m.group(1) for line in lines if (m := re.match(r"^(?:[*]{0,2})(?:final|exact) answer\s*:\s*[*]{0,2}\s*(.+)$", line, re.I))]
    value = (marked or lines)[-1].strip().strip("*").strip()
    pred_num, pred_unit = parse_quantity(value)
    gold_num, gold_unit = parse_quantity(reference)
    if gold_num is not None and pred_num is not None:
        return pred_unit == gold_unit and abs(pred_num - gold_num) <= max(0.05, 0.005 * abs(gold_num))
    return normalize_question(value) == normalize_question(reference)


def normalize_question(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def leakage(episode, rules):
    """Scan only visible evidence, excluding the agent's own query echoed by search/browse."""
    question = normalize_question(episode["task"]["question"])
    signals = Counter()
    for turn in episode["turns"]:
        for result in turn["tool_results"]:
            obs = result["observation"]
            hits = [h for group in obs for h in group.get("results", [])] if isinstance(obs, list) else []
            evidence = [(h["url"], h["title"] + " " + h["snippet"]) for h in hits]
            if isinstance(obs, dict):
                evidence.extend((obs.get("url", ""), s) for s in obs.get("excerpts", []))
            for url, text in evidence:
                if blocked_source(rules, url):
                    signals["benchmark_url"] += 1
                if any(canary in text for canary in rules["page_strings"]):
                    signals["canary"] += 1
                if question and question in normalize_question(text):
                    signals["question_copy"] += 1
    return signals


def audit_identity(evaluation, cell, config, pool_digest):
    return json_sha256(["audit-v2", FRAMES_TEMPLATE, SCORER, SCORERS, evaluation["audit"],
                        config["judge"], config["seed"], config["tools"]["blocked"], pool_digest,
                        cell["data_sha256"], cell["verdicts_sha256"], cell["observed_scorers"], cell["protocol"],
                        cell["weights"], cell["parent"],
                        cell["episodes_sha256"]])


def training_pool_settings(evaluation):
    base = load_json(ROOT / evaluation["base_config"])
    return dataset_settings(base["data"]["name"])


def current_audits(evaluation, cells):
    """Reattach a saved audit only while its exact frozen inputs and rules still match."""
    root = report_root(evaluation)
    train_spec = training_pool_settings(evaluation)
    directory = ROOT / train_spec["directory"]
    try:
        entry = load_json(directory / "manifest.json")["splits"]["train"]
        pool_digest = file_sha256(directory / entry["records_file"])
    except (OSError, ValueError, KeyError):
        return []
    result = []
    for audit in load_json(root / "audit.json"):
        row, name = audit["row"], audit["set"]
        cell = cells.get((row, name), {})
        if not cell.get("complete"):
            continue
        baseline, _ = run_paths(evaluation, row, name)
        identity = audit_identity(evaluation, cell, load_json(baseline / "config.json"), pool_digest)
        if identity == audit.get("audit_sha256"):
            result.append(audit)
    return result


def audit_snapshot(evaluation, report):
    root = report_root(evaluation)
    settings = evaluation["audit"]
    train_spec = training_pool_settings(evaluation)
    pool, manifest = load_dataset(train_spec, ROOT / train_spec["directory"], "train")
    pool_digest = manifest["splits"]["train"]["records_sha256"]
    training = {}
    for task in pool:
        training.setdefault(normalize_question(task["question"]), set()).add(task["id"])
    del pool
    summaries, review, key = [], [], []
    for cell in report["results"]:
        if not cell["complete"]:
            continue
        row, name = cell["row"], cell["set"]
        baseline, grades = run_paths(evaluation, row, name)
        config = load_json(baseline / "config.json")
        dataset = config["data"]["name"]
        scorer = SCORERS[dataset]
        verdicts = attempt_rows(baseline, grades)
        if any(r["correct"] is None for r in verdicts):
            raise ValueError(f"Grades changed while auditing {row}/{name}")
        snapshot = [(r["question_id"], r["attempt"], r["retry"], r["correct"]) for r in verdicts]
        if json_sha256(snapshot) != cell["verdicts_sha256"]:
            raise ValueError(f"Verdicts changed while auditing {row}/{name}; rerun eval-audit")
        consumed = (cell["parent"] or {}).get("training_question_ids")
        consumed = set(consumed) if consumed is not None else None
        consumed_overlaps = set()
        evidence = [(r["question_id"], r["attempt"], r["episode_sha256"]) for r in verdicts]
        if json_sha256(sorted(evidence)) != cell["episodes_sha256"]:
            raise ValueError(f"Episodes changed while auditing {row}/{name}")
        # Identical slots across checkpoints, chosen independently of their outcomes.
        ordered = sorted(verdicts, key=lambda r: json_sha256([settings["seed"], r["question_id"], r["attempt"]]))
        sample = ordered if dataset in ("gaia", "dr_tulu2_finance") else ordered[:settings["sample"]]
        selected = {(r["question_id"], r["attempt"]) for r in sample}
        judge, signals, flags, overlaps, labels = None, Counter(), [], set(), []
        try:
            for r in ordered:
                q, a = r["question_id"], r["attempt"]
                episode, digest = frozen_episode(r["episode_file"], r)
                if r["episode_sha256"] != digest:
                    raise ValueError(f"Episode changed after grading {q} attempt {a}")
                question, answer, gold = episode["task"]["question"], episode["final_answer"], episode["task"]["answer"]
                training_ids = training.get(normalize_question(question))
                if training_ids:
                    overlaps.add(q)
                    if consumed is not None and not consumed.isdisjoint(training_ids):
                        consumed_overlaps.add(q)
                hits = leakage(episode, config["tools"]["blocked"])
                if hits:
                    flags.append([q, a, dict(hits)])
                    signals.update(hits)
                if (q, a) not in selected:
                    continue
                if dataset == "gaia":
                    audit = gaia_match(answer, gold)
                elif dataset == "dr_tulu2_finance":
                    audit = finance_match(answer, gold)
                elif dataset in ("browsecomp", "browsecomp_plus"):
                    audit = None
                elif episode["status"] != "answered":
                    audit = False
                else:
                    digest = json_sha256([SCORER, FRAMES_TEMPLATE, config["judge"], config["seed"], q, a, question, gold, answer])
                    cached = root / "audit-cache" / (digest + ".json")
                    if not cached.exists():
                        judge = judge or Judge(config)
                        verdict = judge.evaluate(episode, FRAMES_TEMPLATE)
                        if verdict["status"] != "graded":
                            raise ValueError(f"Audit judge failed at {q} attempt {a}. Rerun eval-audit.")
                        cached.parent.mkdir(exist_ok=True)
                        save_json(cached, verdict["verdict"])
                    audit = load_json(cached)["correct"]
                blind = json_sha256([settings["seed"], row, q, a, answer])[:20]
                labels.append(({"id": blind, "question": question, "reference": gold, "answer": answer},
                               {"id": blind, "row": row, "set": name, "question_id": q, "attempt": a,
                                "headline": r["correct"], "audit": audit}))
        finally:
            if judge:
                judge.close()
        independent = [pair for pair in labels if pair[1]["audit"] is not None]
        disagreements = [pair for pair in independent if pair[1]["headline"] != pair[1]["audit"]]
        agreements = [pair for pair in independent if pair[1]["headline"] == pair[1]["audit"]]
        rng = random.Random(settings["seed"])
        review_sample = labels if dataset in ("browsecomp", "browsecomp_plus") else disagreements + rng.sample(
            agreements, min(len(agreements), settings["agreement_sample"]))
        for public, private in review_sample:
            review.append(public)
            key.append(private)
        summaries.append({"row": row, "set": name, "weights": cell["weights"], "verdicts_sha256": cell["verdicts_sha256"],
                          "blind_review_items": len(review_sample), "sample_size": len(labels), "audited": len(independent),
                          "audit_sha256": audit_identity(evaluation, cell, config, pool_digest),
                          "audit_accuracy": sum(p[1]["audit"] for p in independent)/len(independent) if independent else None,
                          "disagreements": len(disagreements) if independent else None,
                          "disagreement_rate": len(disagreements)/len(independent) if independent else None,
                          "consumed_training_overlap_ids": sorted(consumed_overlaps) if consumed is not None else None,
                          "training_pool_overlap_ids": sorted(overlaps), "visible_evidence_signals": dict(signals),
                          "flagged_attempts": flags, "scanned_attempts": len(ordered),
                          "scorer": scorer,
                          "sample_verdicts": [private for _, private in labels]})
    for filename, rows in (("blind_review.jsonl", review), ("review_key.jsonl", key)):
        write_jsonl(root / filename, sorted(rows, key=lambda r: r["id"]))
    save_json(root / "audit.json", summaries)
    return summaries


def audit_runs(evaluation):
    return eval_report(evaluation, run_audit=audit_snapshot)
