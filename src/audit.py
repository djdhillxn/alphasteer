"""Rescore frozen answers and inspect the evidence shown to the agent. No new search requests."""

import json
import random
import re
import string
from collections import Counter

from agent import retry_files, attempt_key
from data import dataset_settings, json_sha256, load_dataset, read_jsonl, load_json, save_bytes, save_json
from evaluation import ROOT, eval_report, run_paths
from grading import Judge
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
SCORERS = {"browsecomp": "headline (BrowseComp grader)", "frames": "FRAMES containment criterion in the grader's format",
           "gaia": "GAIA normalization with final-line extraction v1"}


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


def audit_runs(evaluation):
    eval_report(evaluation)
    root = ROOT / evaluation["output"]
    report = load_json(root / "report.json")
    settings = evaluation["audit"]
    deep = dataset_settings("deepforge")
    pool, _ = load_dataset(deep, ROOT / deep["directory"], "train")
    training = {normalize_question(t["question"]) for t in pool}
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
        records = retry_files(baseline / "episodes", "-r")
        verdicts = read_jsonl(grades / "index.jsonl")
        # Identical slots across checkpoints, chosen independently of their outcomes.
        ordered = sorted(verdicts, key=lambda r: json_sha256([settings["seed"], r["question_id"], r["attempt"]]))
        sample = ordered if dataset == "gaia" else ordered[:settings["sample"]]
        selected = {(r["question_id"], r["attempt"]) for r in sample}
        judge, signals, flags, overlaps, labels = None, Counter(), [], set(), []
        try:
            for r in ordered:
                q, a = r["question_id"], r["attempt"]
                episode = load_json(records[attempt_key(q, a)])
                question, answer, gold = episode["task"]["question"], episode["final_answer"], episode["task"]["answer"]
                if normalize_question(question) in training:
                    overlaps.add(q)
                hits = leakage(episode, config["tools"]["blocked"])
                if hits:
                    flags.append([q, a, dict(hits)])
                    signals.update(hits)
                if (q, a) not in selected:
                    continue
                if dataset == "gaia":
                    audit = gaia_match(answer, gold)
                elif dataset == "browsecomp":
                    audit = r["correct"]
                elif episode["status"] != "answered":
                    audit = False
                else:
                    digest = json_sha256([FRAMES_TEMPLATE, config["judge"], config["seed"], q, a, question, gold, answer])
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
        disagreements = [pair for pair in labels if pair[1]["headline"] != pair[1]["audit"]]
        agreements = [pair for pair in labels if pair[1]["headline"] == pair[1]["audit"]]
        rng = random.Random(settings["seed"])
        for public, private in disagreements + rng.sample(agreements, min(len(agreements), settings["agreement_sample"])):
            review.append(public)
            key.append(private)
        summaries.append({"row": row, "set": name, "weights": cell["weights"], "verdicts_sha256": cell["verdicts_sha256"],
                          "audited": len(labels), "audit_accuracy": sum(p[1]["audit"] for p in labels)/len(labels),
                          "disagreements": len(disagreements), "disagreement_rate": len(disagreements)/len(labels),
                          "deepforge_exact_overlap_ids": sorted(overlaps), "visible_evidence_signals": dict(signals),
                          "flagged_attempts": flags, "scanned_attempts": len(ordered),
                          "scorer": scorer,
                          "sample_verdicts": [private for _, private in labels]})
    for filename, rows in (("blind_review.jsonl", review), ("review_key.jsonl", key)):
        save_bytes(root / filename, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(rows, key=lambda r: r["id"])).encode())
    save_json(root / "audit.json", summaries)
    eval_report(evaluation)
    return {"audit": str(root / "audit.json"), "cells": len(summaries), "blind_review_items": len(review)}
