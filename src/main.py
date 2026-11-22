"""Plain configuration, dataset commands, and experiment setup records."""

import argparse
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path

from data import dataset_settings, download_dataset, load_dataset, load_json, save_json, save_provenance


ROOT = Path(__file__).resolve().parents[1]


def git_state():
    """Identify this repository, including whether local edits are present."""
    try:
        repository = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--show-toplevel", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()
        # An archive inside Parthenon must not inherit the parent repository's identity.
        if Path(repository[0]).resolve() != ROOT:
            return {"commit": None, "dirty": None}
        changes = subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return {"commit": repository[1], "dirty": bool(changes.strip())}
    except (FileNotFoundError, subprocess.CalledProcessError):
        # A downloaded source archive can still run without Git history.
        return {"commit": None, "dirty": None}


def load_config(path, experiment=None, seed=None):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if experiment is not None:
        config["experiment"] = experiment
    if seed is not None:
        config["seed"] = seed
    if not isinstance(config.get("experiment"), str) or not config["experiment"].strip():
        raise ValueError("experiment must be a nonempty name")
    if type(config.get("seed")) is not int or config["seed"] < 0:
        raise ValueError("seed must be a nonnegative integer")
    return config


def environment_info(stage):
    # Package metadata is enough here; importing torch or verl would initialize unused machinery.
    environment = {
        "stage": stage,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git": git_state(),
        "packages": dict(sorted(
            (package.metadata["Name"], package.version)
            for package in distributions()
            if package.metadata["Name"]
        )),
    }

    try:
        environment["gpus"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL, timeout=10,
        ).splitlines()
    except (FileNotFoundError, subprocess.SubprocessError):
        environment["gpus"] = []
    return environment


def prepare_run(config):
    output = ROOT / "runs" / datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "config.json", config)
    environment = environment_info("setup")
    save_json(output / "environment.json", environment)
    save_provenance(output, environment)
    print(f"Prepared {config['experiment']}: {output}")
    print("Saved config.json and environment.json. No models loaded or training started.")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="setup", choices=(
        "setup", "download", "inspect", "serve", "baseline", "summary", "trajectory",
        "check-tools", "serve-judge", "grade", "grade-summary",
        "serve-teacher", "steer", "steer-summary", "explore", "prepare-training", "combine-training", "prepare-sft", "rl",
    ))
    parser.add_argument("--config", type=Path, help="JSON settings; resume defaults to the saved run settings")
    parser.add_argument("--show-config", action="store_true", help="Print settings without running an action")
    parser.add_argument("--experiment", help="Override the experiment name")
    parser.add_argument("--seed", type=int, help="Override the experiment seed")
    parser.add_argument("--index", type=int, default=0, help="First question position to inspect")
    parser.add_argument("--count", type=int, default=1, help="Number of questions to inspect")
    parser.add_argument("--run", type=Path, help="Baseline or grading directory, relative to the repository or absolute")
    parser.add_argument("--output", type=Path, help="Separate directory for grading, steering, or a tool check")
    parser.add_argument("--resume", action="store_true", help="Resume baseline, grading, steering, or RL; RL also resumes automatically")
    parser.add_argument("--dry-run", action="store_true", help="Show a serving, collection, grading, steering, RL, or tool-check plan without API calls")
    for name in ("limit", "offset", "attempts", "workers"):
        parser.add_argument("--" + name, type=int, help=f"Override baseline.{name}")
    parser.add_argument("--think-weight", type=float, help="Override steering.think_weight in [0, 1] (e.g. 0.25 for 25%% reasoning / 75%% action)")
    parser.add_argument("--turn-aggregation", choices=("segment_balanced", "token_mean", "thinking_only", "action_only"), help="Override steering.turn_aggregation")
    parser.add_argument("--selection-method", choices=("drift_onset", "futurebridge_max"), help="Override steering.selection_method")
    parser.add_argument("--prefix-trust", choices=("excess", "raw", "none"), help="Override steering.prefix_trust")
    parser.add_argument("--question-id", help="Question ID for trajectory inspection, e.g. frames:0")
    parser.add_argument("--dataset", choices=("frames", "browsecomp", "gaia", "deepforge"), help="Dataset to download/inspect; does not change experiment defaults")
    parser.add_argument("--split", choices=("train", "test", "validation", "all"), help="Official split to inspect; download prepares the full configured release")
    parser.add_argument("--subset", choices=("all", "attachment_free"), default="all", help="Inspection-only GAIA file filter; not the curated 103-question text-only benchmark")
    parser.add_argument("--attempt", type=int, default=0, help="Attempt index for trajectory inspection")
    parser.add_argument("--chatml", action="store_true", help="Print the exact prompt + generated text of one saved turn")
    parser.add_argument("--turn", type=int, default=-1, help="Assistant turn to show as ChatML; default is the last turn")
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs", help="Experiment folders for the local explorer")
    parser.add_argument("--port", type=int, default=8765, help="Local explorer port (default: 8765)")
    args = parser.parse_args()

    try:
        if args.dataset and args.action not in ("download", "inspect"):
            raise ValueError("--dataset is for download/inspect only; FRAMES remains the active collection experiment")
        if args.split and args.action != "inspect":
            raise ValueError("--split selects an inspection view; download preserves every configured official split")
        if args.subset != "all" and args.action != "inspect":
            raise ValueError("--subset is an inspection-only view")
        if args.resume and args.action != "rl" and (args.action not in ("baseline", "grade", "steer") or args.run is None):
            raise ValueError("Use --resume with baseline, grade, or steer and --run DIRECTORY")
        if args.dry_run and args.action not in ("serve", "baseline", "serve-judge", "grade", "check-tools", "serve-teacher", "steer", "rl"):
            raise ValueError("--dry-run is available for serving, baseline, grading, steering, and tool checks")
        if args.action == "explore":
            from explorer import serve_explorer

            serve_explorer(args.runs_dir, args.port)
            return
        if args.action == "rl":
            from rl import load_rl_config, rl_plan, run_rl

            if (args.run is not None or args.output is not None
                    or any(getattr(args, name) is not None for name in ("limit", "offset", "attempts", "workers", "think_weight",
                                                                       "turn_aggregation", "selection_method", "prefix_trust"))):
                raise ValueError("Put RL paths and rollout settings in the RL config file")
            path = (args.config or ROOT / "configs/rl.json").resolve()
            if args.experiment is not None or args.seed is not None:
                raise ValueError("Put experiment/seed in the RL config file")
            runtime = load_rl_config(path)
            result = runtime if args.show_config else rl_plan(runtime, path) if args.dry_run else run_rl(path)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return
        if args.action in ("prepare-training", "combine-training", "prepare-sft"):
            from training import combine_training_data, prepare_sft_data, prepare_training_data

            if args.action == "prepare-sft":
                settings = load_config(args.config or ROOT / "configs/sft.json", args.experiment, args.seed)
                result = prepare_sft_data(settings, args.output)
            elif args.action == "combine-training":
                if args.config is None or args.output is None:
                    raise ValueError("Supply combine-training --config COLLECTION_JSON --output NEW_DIRECTORY")
                result = combine_training_data(load_json(args.config), ROOT / args.output.expanduser())
            elif args.run is None:
                raise ValueError("Supply --run STEERING_OR_PREPARED_DATA_DIRECTORY")
            elif args.action == "prepare-training":
                if args.output is None:
                    raise ValueError("Supply --output NEW_TRAINING_DATA_DIRECTORY")
                result = prepare_training_data(ROOT / args.run.expanduser(), ROOT / args.output.expanduser())
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return
        directory = ROOT / args.run.expanduser() if args.run is not None else None
        output = ROOT / args.output.expanduser() if args.output is not None else None
        if args.action == "grade" and (directory is None or (output is None and not args.dry_run)):
            raise ValueError("Supply grade --run BASELINE --output GRADES (output is optional for --dry-run)")
        if args.action == "steer" and (directory is None or (output is None and not args.dry_run)):
            raise ValueError("Supply steer --run GRADES --output STEERING (output is optional for --dry-run)")
        if args.resume and args.action in ("grade", "steer") and output is None:
            raise ValueError(f"{args.action} --resume requires --output DIRECTORY")
        # One configuration file describes the student, teacher, judge, tools, and dataset
        # for every collection stage. Resume still reads the run's own saved config.json.
        default_config = ROOT / "configs/default.json"
        saved_config = (output if args.action in ("grade", "steer") else directory) / "config.json" if args.resume else default_config
        config_path = args.config or saved_config
        config = load_config(config_path, args.experiment, args.seed)
        for name in ("limit", "offset", "attempts", "workers"):
            if getattr(args, name) is not None:
                if "baseline" not in config:
                    raise ValueError(f"--{name} requires a baseline configuration")
                config["baseline"][name] = getattr(args, name)
        for name in ("think_weight", "turn_aggregation", "selection_method", "prefix_trust"):
            if getattr(args, name) is not None:
                if "steering" not in config:
                    raise ValueError(f"--{name.replace('_', '-')} requires a steering configuration")
                config["steering"][name] = getattr(args, name)
        if args.show_config:
            print(json.dumps(config, indent=2, ensure_ascii=False))
        elif args.action == "setup":
            prepare_run(config)
        elif args.action in ("download", "inspect"):
            settings = dataset_settings(args.dataset) if args.dataset else config["data"]
            directory = ROOT / Path(settings["directory"]).expanduser()
            if args.action == "download":
                manifest = download_dataset(settings, directory)
                count = manifest.get("record_count", sum(s["record_count"] for s in manifest.get("splits", {}).values()))
                print(f"Prepared {count} {settings['name']} questions in {directory}")
            else:
                records, manifest = load_dataset(settings, directory, args.split)
                if args.subset == "attachment_free":
                    if settings["name"] != "gaia":
                        raise ValueError("attachment_free is only a GAIA inspection filter")
                    records = [record for record in records if record["attachment_free"]]
                if args.index < 0 or args.index >= len(records) or args.count < 1:
                    raise ValueError(f"Choose --index between 0 and {len(records) - 1} and --count at least 1")
                print(f"{settings['name']}: {len(records)} questions; source split: {args.split or settings['split']}; revision: {manifest.get('revision', manifest.get('source_revision'))}; view: {args.subset}")
                for record in records[args.index:args.index + args.count]:
                    print(json.dumps(record, indent=2, ensure_ascii=False))
        elif args.action == "check-tools":
            from tools import check_tools

            if output is None and not args.dry_run:
                raise ValueError("Supply check-tools --output NEW_DIRECTORY")
            result = check_tools(config, output, args.dry_run)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            if not args.dry_run and not result["passed"]:
                parser.exit(2, "Tool check did not pass; inspect report.json before collecting more questions.\n")
        elif args.action in ("serve-judge", "grade", "grade-summary"):
            from grading import grade_run, grading_plan, grading_summary, serve_judge

            if args.action == "serve-judge":
                # The same Qwen3-32B process grades and steers; start it once with the
                # teacher launcher so `steer` can also use it without a restart.
                serve_judge(config, args.dry_run)
            elif args.action == "grade":
                result = grading_plan(config, directory) if args.dry_run else grade_run(
                    config, directory, output, args.resume, environment_info("grading"))
                print(json.dumps(result, indent=2, ensure_ascii=False))
                if not args.dry_run and not result["grading_complete"]:
                    parser.exit(2, "Some eligible attempts could not be graded; use --resume to retry them.\n")
            else:
                target = output or directory
                if target is None:
                    raise ValueError("Supply grade-summary --output GRADES (or --run GRADES)")
                print(json.dumps(grading_summary(target), indent=2, ensure_ascii=False))
        elif args.action in ("serve-teacher", "steer", "steer-summary"):
            from steering import run_steering, serve_teacher, steering_plan, steering_summary

            if args.action == "serve-teacher":
                serve_teacher(config, args.dry_run)
            elif args.action == "steer":
                result = steering_plan(config, directory) if args.dry_run else run_steering(
                    config, directory, output, args.resume, environment_info("steering"))
                print(json.dumps(result, indent=2, ensure_ascii=False))
                if not args.dry_run and not result["steering_complete"]:
                    statuses = result.get("statuses") or {}
                    if statuses.get("awaiting_student"):
                        parser.exit(2, "Teacher phase complete (awaiting_student); switch to `serve` (student) and run `steer --resume`.\n")
                    if statuses.get("awaiting_judge"):
                        parser.exit(2, "Student continuation phase complete (awaiting_judge); switch to `serve-teacher` and run `steer --resume`.\n")
                    parser.exit(2, "Some steering candidates are incomplete; use --resume to retry them.\n")
            else:
                target = output or directory
                if target is None:
                    raise ValueError("Supply steer-summary --output STEERING (or --run STEERING)")
                print(json.dumps(steering_summary(target), indent=2, ensure_ascii=False))
        else:
            from agent import plan, run_baseline, serve, show_trajectory, summarize

            if args.action == "serve":
                serve(config, args.dry_run)
            elif args.action == "baseline":
                if args.dry_run:
                    print(json.dumps(plan(config), indent=2))
                else:
                    directory = directory or output or ROOT / "runs" / datetime.now(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S_%f")
                    print(f"Run directory: {directory}", flush=True)
                    summary = run_baseline(config, directory, args.resume, environment_info("baseline"))
                    print(json.dumps(summary, indent=2))
                    if any(summary["statuses"].get(status, 0) for status in ("pending", "running", "interrupted", "infrastructure_error")):
                        parser.exit(2, "Some attempts are incomplete; use --resume to retry them.\n")
            elif args.action == "summary":
                target = directory or output
                if target is None:
                    raise ValueError("Supply --run DIRECTORY")
                stage = load_json(target / "run.json").get("stage") if (target / "run.json").is_file() else "baseline"
                if stage == "grading":
                    from grading import grading_summary

                    print(json.dumps(grading_summary(target), indent=2, ensure_ascii=False))
                elif stage == "steering":
                    from steering import steering_summary

                    print(json.dumps(steering_summary(target), indent=2, ensure_ascii=False))
                else:
                    print(json.dumps(summarize(target), indent=2))
            elif args.action == "trajectory":
                if directory is None or args.question_id is None:
                    raise ValueError("Supply --run DIRECTORY and --question-id ID")
                show_trajectory(directory, args.question_id, args.attempt, args.chatml, args.turn)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
