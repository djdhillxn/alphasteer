"""Command line for offline corpora, collection (baseline → grade → steer), SFT/RL data, RL, evaluation, figures and explorer.

`collect`, `evaluate` and `rl` start and stop the servers they need on the one GPU (pipeline.py);
the single-server actions (`serve`, `serve-teacher`, `serve-embedder`, `serve-corpus`) and the
single-stage actions (`baseline`, `grade`, `steer`) are for checks by hand. A run whose output
folder exists is continued with its saved config.
"""

import argparse
import json
from pathlib import Path

from data import dataset_settings, download_dataset, load_config, load_dataset, load_json


ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ("download", "download-corpus", "index-corpus", "inspect", "serve", "serve-teacher", "serve-embedder", "serve-corpus",
           "check-tools", "check-steering", "check-rl", "collect", "baseline", "grade", "steer", "summary", "trajectory",
           "explore", "prepare-sft", "prepare-rl", "rl", "evaluate", "eval-report", "eval-audit", "figures")
DATASETS = ("openresearcher", "browsecomp_plus", "dr_tulu2_finance", "frames")
CORPORA = ("openresearcher", "browsecomp_plus", "wikipedia_en", "dr_tulu2_finance")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("overrides", nargs="*", help="`rl` only: Hydra overrides for configs/rl_mixed_rloo.yaml (key=value)")
    parser.add_argument("--config", type=Path, help="JSON settings (default configs/openresearcher.json; configs/eval.json for "
                                                    "evaluate, eval-report and serve --model; configs/figures.json for "
                                                    "figures); an existing --output run uses its saved config")
    parser.add_argument("--show-config", action="store_true", help="Print the resolved settings and stop")
    parser.add_argument("--experiment", help="Override the experiment name")
    parser.add_argument("--seed", type=int, help="Override the experiment seed")
    parser.add_argument("--set", help="One evaluation set, including frames-dev or browsecomp-plus-dev for development")
    parser.add_argument("--model", help="Row(s) of configs/eval.json: the models `evaluate` runs (comma-separated) or the one "
                                        "`serve` starts")
    parser.add_argument("--run", type=Path, help="Input run: baseline (for grade), grading (for steer), or any run (summary)")
    parser.add_argument("--output", type=Path, help="Run directory for collect, baseline, grade or steer (continued if it "
                                                    "exists), a new one for check-tools; the runs folder for evaluate and eval-report")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan or server command without running it")
    for name in ("limit", "offset", "attempts", "workers"):
        parser.add_argument("--" + name, type=int, help=f"Override baseline.{name}")
    parser.add_argument("--dataset", choices=DATASETS, help="Dataset for download/inspect")
    parser.add_argument("--corpus", choices=CORPORA, help="Corpus for download-corpus and index-corpus; serve-corpus "
                                                          "loads it before it listens")
    parser.add_argument("--max-docs", type=int, help="Optional document cap for smoke corpus builds")
    parser.add_argument("--split", choices=("train", "test", "validation", "all"), help="Split to inspect")
    parser.add_argument("--index", type=int, default=0, help="First question to inspect")
    parser.add_argument("--count", type=int, default=1, help="Number of questions to inspect")
    parser.add_argument("--question-id", help="Question for `trajectory`, e.g. openresearcher:8")
    parser.add_argument("--attempt", type=int, default=0, help="Attempt for `trajectory`")
    parser.add_argument("--chatml", action="store_true", help="`trajectory`: print one turn's exact prompt + generation")
    parser.add_argument("--turn", type=int, default=-1, help="`trajectory --chatml`: assistant turn (default: last)")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="Runs folder for the explorer")
    parser.add_argument("--port", type=int, default=8765, help="Explorer port")
    args = parser.parse_args()
    run = ROOT / args.run.expanduser() if args.run else None
    output = ROOT / args.output.expanduser() if args.output else None
    show = lambda value: print(json.dumps(value, indent=2, ensure_ascii=False))

    if args.overrides and args.action != "rl":
        parser.error(f"unexpected arguments: {' '.join(args.overrides)}")

    try:
        if args.action == "explore":
            from explorer import serve_explorer

            return serve_explorer(args.runs_dir, args.port)
        if args.action == "download-corpus":
            from corpus import corpus_settings, download_corpus

            if not args.corpus:
                raise ValueError(f"Supply --corpus ({', '.join(CORPORA)})")
            if args.dry_run:
                return show(corpus_settings(args.corpus))
            manifest = download_corpus(args.corpus, max_docs=args.max_docs)
            print(f"Prepared corpus {args.corpus} ({manifest['document_count']} documents, sha256={manifest['index_sha256'][:12]}...)")
            return show(manifest)
        if args.action == "index-corpus":
            from corpus import index_corpus

            if not args.corpus:
                raise ValueError(f"Supply --corpus ({', '.join(CORPORA)})")
            return show(index_corpus(args.corpus, args.dry_run))
        if args.action == "serve-corpus":
            from corpus import serve_corpus

            config = load_config(args.config or ROOT / "configs/openresearcher.json")
            return serve_corpus(config["tools"]["corpus_url"], config["embedder"], [args.corpus] if args.corpus else [], args.dry_run)
        if args.action == "check-rl":
            from rl_check import check_rl

            return show(check_rl())
        if args.action == "prepare-rl":
            from rl_agent import prepare_rl_data

            return show(prepare_rl_data(load_config(args.config or ROOT / "configs/rl_data.json"), output))
        if args.action == "prepare-sft":
            from sft import prepare_sft_data

            return show(prepare_sft_data(load_config(args.config or ROOT / "configs/sft.json")))
        if args.action == "figures":
            from figures import make_figures

            return show(make_figures(load_config(args.config or ROOT / "configs/figures.json")))
        if args.action in ("evaluate", "eval-report", "eval-audit") or (args.action == "serve" and args.model):
            from evaluation import eval_report, evaluation_plan, row_config, select_sets

            evaluation = load_config(args.config or ROOT / "configs/eval.json")
            if args.action in ("eval-report", "eval-audit") and args.set and args.set not in evaluation["development"]:
                raise ValueError(f"Report or audit the entire paper suite, or use --set ({', '.join(evaluation['development'])})")
            select_sets(evaluation, args.set)
            if output is not None:
                evaluation["output"] = str(output)
            rows = args.model.split(",") if args.model else []
            if any(row not in evaluation["models"] for row in rows) or (args.action == "serve" and len(rows) != 1):
                raise ValueError(f"--model must be one of: {', '.join(evaluation['models'])}"
                                 + (" (one row for serve)" if args.action == "serve" else " (comma-separated)"))
            if args.dry_run and args.action in ("eval-report", "eval-audit"):
                raise ValueError(f"{args.action} does not support --dry-run; use evaluate --dry-run to inspect progress")
            if args.action == "eval-audit":
                from audit import audit_runs
                return show(audit_runs(evaluation))
            if args.action == "eval-report":
                return show(eval_report(evaluation))
            if not rows:
                raise ValueError("Supply --model ROW[,ROW...] (rows of configs/eval.json)")
            if args.action == "serve":
                from agent import serve

                return serve(row_config(evaluation, rows[0]), args.dry_run)
            if args.offset is not None:
                raise ValueError("evaluate takes each set's offset from configs/eval.json")
            overrides = {name: getattr(args, name) for name in ("limit", "attempts", "workers") if getattr(args, name) is not None}
            if (args.limit or args.attempts) and output is None and not args.dry_run:
                raise ValueError("Use --output runs/eval-pilot for custom limits or attempts")
            if args.dry_run:
                return show({row: evaluation_plan(evaluation, row, overrides) for row in rows})
            from pipeline import evaluate

            status = evaluate(evaluation, rows, overrides)
            show(status)
            left = [f"{row}/{name}" for row, sets in status.items() for name, state in sets.items()
                    if state["to_generate"] != 0 or state["to_grade"]]
            if left:
                parser.exit(2, f"Unfinished: {', '.join(left)} (failed attempts are retried by rerunning evaluate).\n")
            return
        if args.action in ("summary", "trajectory"):
            if run is None:
                raise ValueError("Supply --run DIRECTORY")
            stage = load_json(run / "run.json")["stage"]
            if args.action == "trajectory":
                from agent import show_trajectory

                return show_trajectory(run, args.question_id, args.attempt, args.chatml, args.turn)
            if stage == "steering":
                from steering import steering_summary as summarize
            elif stage == "grading":
                from grading import grading_summary as summarize
            else:
                from agent import summarize
            return show(summarize(run))

        resume = output is not None and (output / "config.json").is_file() and args.action in ("baseline", "grade", "steer")
        config_path = output / "config.json" if resume else args.config or ROOT / "configs/openresearcher.json"
        config = load_config(config_path, args.experiment, args.seed)
        for name in ("limit", "offset", "attempts", "workers"):
            if getattr(args, name) is not None:
                config["baseline"][name] = getattr(args, name)
        if args.show_config:
            return show(config)

        if args.action in ("download", "inspect"):
            settings = dataset_settings(args.dataset) if args.dataset else config["data"]
            directory = ROOT / settings["directory"]
            if args.action == "download":
                manifest = download_dataset(settings, directory)
                print(f"Prepared {settings['name']} in {directory}: {manifest.get('record_count', manifest.get('splits'))}")
            else:
                records, _ = load_dataset(settings, directory, args.split)
                print(f"{settings['name']}: {len(records)} questions")
                for record in records[args.index:args.index + args.count]:
                    show(record)
        elif args.action == "serve":
            from agent import serve

            serve(config, args.dry_run)
        elif args.action == "serve-teacher":
            from agent import serve_teacher

            serve_teacher(config, args.dry_run)
        elif args.action == "serve-embedder":
            from agent import serve_embedder

            serve_embedder(config, args.dry_run)
        elif args.action == "collect":
            from agent import plan
            from pipeline import collect

            if args.dry_run:
                return show(plan(config))
            if output is None:
                raise ValueError("Supply collect --output RUN_DIRECTORY (grades and steering go beside it)")
            state = collect(config, output)
            show(state)
            if not state["done"]:
                parser.exit(2, "Collection stopped with work left (a round changed nothing): see the statuses above and "
                               "the candidates' errors, then rerun collect.\n")
        elif args.action == "rl":
            from pipeline import rl_server_config, train_rl

            if args.dry_run:
                return show(rl_server_config(config))
            code = train_rl(config, config_path, args.overrides)
            if code:
                parser.exit(code, f"verl exited with code {code}\n")
        elif args.action == "check-steering":
            from agent import check_steering

            if args.dry_run:
                return show({"teacher": config["teacher"]["base_url"],
                             "positions": 2, "comparisons": 40})
            result = check_steering(config)
            show(result)
            if not result["passed"]:
                parser.exit(2, "Teacher scores differ from independent teacher forcing. Inspect the server configuration.\n")
        elif args.action == "check-tools":
            from tools import check_tools

            if output is None and not args.dry_run:
                raise ValueError("Supply check-tools --output NEW_DIRECTORY")
            result = check_tools(config, output, args.dry_run)
            show(result)
            if not args.dry_run and not result["passed"]:
                parser.exit(2, "Tool check did not pass; inspect report.json before collecting.\n")
        elif args.action == "baseline":
            from agent import UNFINISHED, plan, run_baseline

            if args.dry_run:
                return show(plan(config))
            if output is None:
                raise ValueError("Supply baseline --output RUN_DIRECTORY")
            summary = run_baseline(config, output)
            show(summary)
            if any(summary["statuses"].get(status) for status in UNFINISHED):
                parser.exit(2, "Some attempts are unfinished; rerun the same command.\n")
        elif args.action == "grade":
            from grading import grade_run, grading_plan

            if resume and run is None:
                run = (output / load_json(output / "run.json")["source_run"]).resolve()
            if run is None or (output is None and not args.dry_run):
                raise ValueError("Supply grade --run BASELINE --output GRADES")
            if args.dry_run:
                return show(grading_plan(config, run))
            summary = grade_run(config, run, output)
            show(summary)
            if not summary["grading_complete"]:
                parser.exit(2, "Collection incomplete. Finish pending baselines, then grade again.\n")
        elif args.action == "steer":
            from steering import run_steering, steering_plan

            if args.dry_run:
                if run is None:
                    raise ValueError("Supply steer --run GRADES")
                return show(steering_plan(config, run))
            if output is None or (run is None and not resume):
                raise ValueError("Supply steer --run GRADES --output STEERING (--run may be left out for an existing run)")
            grades = run or (output / load_json(output / "run.json")["grades_directory"]).resolve()
            summary = run_steering(config, grades, output)
            show(summary)
            if not summary["steering_complete"]:
                parser.exit(2, f"Steering incomplete {summary['statuses']}: start the servers its phases need "
                               f"({summary['phases']}) and rerun.\n")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
