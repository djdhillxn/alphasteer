"""Command line for collection (baseline → grade → steer), SFT data, and the explorer."""

import argparse
import json
from pathlib import Path

from data import dataset_settings, download_dataset, load_dataset, load_json


ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ("download", "inspect", "serve", "serve-teacher", "check-tools", "baseline", "grade", "steer",
           "summary", "trajectory", "explore", "prepare-sft", "rl")


def load_config(path, experiment=None, seed=None):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if experiment is not None:
        config["experiment"] = experiment
    if seed is not None:
        config["seed"] = seed
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=ACTIONS)
    parser.add_argument("--config", type=Path, help="JSON settings (default configs/deepforge.json); --resume reuses the run's saved config")
    parser.add_argument("--show-config", action="store_true", help="Print the resolved settings and stop")
    parser.add_argument("--experiment", help="Override the experiment name")
    parser.add_argument("--seed", type=int, help="Override the experiment seed")
    parser.add_argument("--run", type=Path, help="Input run: baseline (for grade), grading (for steer), or any run (summary)")
    parser.add_argument("--output", type=Path, help="New output directory for baseline, grade, steer, or check-tools")
    parser.add_argument("--resume", action="store_true", help="Continue an existing --output run with its saved config")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan or server command without running it")
    for name in ("limit", "offset", "attempts", "workers"):
        parser.add_argument("--" + name, type=int, help=f"Override baseline.{name}")
    parser.add_argument("--dataset", choices=("frames", "browsecomp", "gaia", "deepforge"), help="Dataset for download/inspect")
    parser.add_argument("--split", choices=("train", "test", "validation", "all"), help="Split to inspect")
    parser.add_argument("--index", type=int, default=0, help="First question to inspect")
    parser.add_argument("--count", type=int, default=1, help="Number of questions to inspect")
    parser.add_argument("--question-id", help="Question for `trajectory`, e.g. deepforge:26663")
    parser.add_argument("--attempt", type=int, default=0, help="Attempt for `trajectory`")
    parser.add_argument("--chatml", action="store_true", help="`trajectory`: print one turn's exact prompt + generation")
    parser.add_argument("--turn", type=int, default=-1, help="`trajectory --chatml`: assistant turn (default: last)")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="Runs folder for the explorer")
    parser.add_argument("--port", type=int, default=8765, help="Explorer port")
    args = parser.parse_args()
    run = ROOT / args.run.expanduser() if args.run else None
    output = ROOT / args.output.expanduser() if args.output else None
    show = lambda value: print(json.dumps(value, indent=2, ensure_ascii=False))

    try:
        if args.action == "explore":
            from explorer import serve_explorer

            return serve_explorer(args.runs_dir, args.port)
        if args.action == "rl":
            from rl import load_rl_config, rl_plan, run_rl

            path = (args.config or ROOT / "configs/rl.json").resolve()
            runtime = load_rl_config(path)
            return show(runtime if args.show_config else rl_plan(runtime, path) if args.dry_run else run_rl(path))
        if args.action == "prepare-sft":
            from training import prepare_sft_data

            return show(prepare_sft_data(load_config(args.config or ROOT / "configs/sft.json", args.experiment, args.seed), output))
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

        if args.resume and output is None:
            raise ValueError("--resume needs --output RUN_DIRECTORY")
        config_path = output / "config.json" if args.resume else args.config or ROOT / "configs/deepforge.json"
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
            from teacher import serve_teacher

            serve_teacher(config, args.dry_run)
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
                raise ValueError("Supply baseline --output NEW_RUN_DIRECTORY")
            summary = run_baseline(config, output, args.resume)
            show(summary)
            if any(summary["statuses"].get(status) for status in UNFINISHED):
                parser.exit(2, "Some attempts are unfinished; rerun with --resume.\n")
        elif args.action == "grade":
            from grading import grade_run, grading_plan

            if run is None or (output is None and not args.dry_run):
                raise ValueError("Supply grade --run BASELINE --output GRADES")
            if args.dry_run:
                return show(grading_plan(config, run))
            summary = grade_run(config, run, output, args.resume)
            show(summary)
            if not summary["grading_complete"]:
                parser.exit(2, "Some attempts could not be graded; rerun with --resume.\n")
        elif args.action == "steer":
            from steering import run_steering, steering_plan

            if args.dry_run:
                if run is None:
                    raise ValueError("Supply steer --run GRADES")
                return show(steering_plan(config, run))
            if output is None or (run is None and not args.resume):
                raise ValueError("Supply steer --run GRADES --output STEERING (or --output STEERING --resume)")
            grades = run or (output / load_json(output / "run.json")["grades_directory"]).resolve()
            summary = run_steering(config, grades, output, args.resume)
            show(summary)
            if not summary["steering_complete"]:
                parser.exit(2, f"Pending phases remain {summary['statuses']}; switch servers (serve ↔ serve-teacher) "
                               "and rerun with --resume.\n")
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
