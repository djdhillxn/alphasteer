"""One GPU, many servers: each stage starts the servers it needs, one after another, and stops them.

The RTX PRO 6000 (96 GB) holds the retriever's embedder beside one model at a time. Collection
keeps the embedder and the corpus server up while the student and the teacher take turns:

  student   baseline episodes, then the steered continuations of candidates in the student phase
  teacher   grading, then steering's score, teacher and judge phases

until every stage is done, or a round of both changes nothing (the run then reports what is left).
Evaluation generates each row with its own student server and grades every row with one teacher
server. RL runs verl's trainer beside the teacher, embedder and corpus servers, at the shares in
`rl_servers`. A stage whose run already exists continues it with that run's saved config; the
servers start from the config given.

vLLM checks the free GPU memory when it starts, so servers start one at a time and each must be
healthy before the next. A server's output goes to a log file; a server that exits during start-up
stops the stage with the end of its log.
"""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from agent import (UNFINISHED, embedder_command, model_api_key, run_baseline, server_command, server_environment, summarize,
                   teacher_command, validate_config)
from data import load_json, save_json
from grading import grade_run, grading_summary
from steering import run_steering, steering_summary


ROOT = Path(__file__).resolve().parents[1]
START_TIMEOUT = 3600   # seconds; a first start downloads the weights (the FP8 teacher is ~34 GB)
STOP_GRACE = 120       # seconds after SIGTERM before SIGKILL


class Server:
    """One server process in its own process group, its output in `log_dir`."""

    def __init__(self, name, command, environment, health_url, log_dir):
        self.name, self.command, self.environment, self.health_url = name, command, environment, health_url
        self.log_path = Path(log_dir) / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')}-{name}.log"
        self.process = self.log = None

    def start(self):
        endpoint = urlparse(self.health_url)
        with socket.socket() as probe:
            probe.settimeout(2)
            if probe.connect_ex((endpoint.hostname, endpoint.port)) == 0:
                raise RuntimeError(f"Port {endpoint.port} is in use, so {self.name} cannot start: stop the server there first")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("ab")
        print(f"Starting {self.name} (log: {self.log_path})", flush=True)
        self.process = subprocess.Popen(self.command, cwd=ROOT, env=self.environment, stdout=self.log,
                                        stderr=subprocess.STDOUT, start_new_session=True)

    def wait_until_healthy(self):
        import httpx

        started = time.monotonic()
        while time.monotonic() - started < START_TIMEOUT:
            if self.process.poll() is not None:
                raise RuntimeError(f"{self.name} exited with code {self.process.returncode} while starting. "
                                   f"End of {self.log_path}:\n{log_tail(self.log_path)}")
            try:
                if httpx.get(self.health_url, timeout=5, trust_env=False).status_code == 200:
                    print(f"{self.name} is up after {time.monotonic() - started:.0f} s", flush=True)
                    return
            except httpx.HTTPError:
                pass
            time.sleep(5)
        raise RuntimeError(f"{self.name} was not healthy after {START_TIMEOUT} s; see {self.log_path}")

    def group_alive(self):
        """Whether any process of the server's group is left. The server itself is reaped first
        (orphaned children are reaped by init); a group whose processes have exited but are not yet
        reaped answers EPERM on macOS, so that counts as still there."""
        self.process.poll()
        try:
            os.killpg(self.process.pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def stop(self):
        """SIGTERM the process group, SIGKILL what is left after a grace period, and return only when
        no process of the group remains: vLLM's engine runs in a child process, and the GPU memory
        is free only once it has exited."""
        for sig, grace in ((signal.SIGTERM, STOP_GRACE), (signal.SIGKILL, 60)):
            try:
                os.killpg(self.process.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
            deadline = time.monotonic() + grace
            while self.group_alive() and time.monotonic() < deadline:
                time.sleep(1)
            if not self.group_alive():
                break
        else:
            raise RuntimeError(f"{self.name}'s processes survived SIGKILL; check `nvidia-smi` before going on")
        self.process.wait()
        self.log.close()
        print(f"Stopped {self.name}", flush=True)


def log_tail(path, lines=40):
    return "\n".join(Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


@contextmanager
def running(*servers):
    """Start the servers in order, each healthy before the next, and stop them in reverse order."""
    with ExitStack() as stack:
        for server in servers:
            server.start()
            stack.callback(server.stop)
            server.wait_until_healthy()
        yield


@contextmanager
def stoppable():
    """SIGTERM or SIGHUP stop the stage as Ctrl+C does, so its servers are stopped before it exits."""
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def vllm_server(name, command, settings, api_key, log_dir):
    return Server(name, command, server_environment(settings, api_key), settings["base_url"].rstrip("/")[:-3] + "/health", log_dir)


def student_server(config, log_dir):
    return vllm_server("student", server_command(config), config["inference"], model_api_key(config, "student"), log_dir)


def teacher_server(config, log_dir):
    return vllm_server("teacher", teacher_command(config), config["teacher"], model_api_key(config, "teacher"), log_dir)


def embedder_server(config, log_dir):
    validate_config(config)
    return vllm_server("embedder", embedder_command(config), config["embedder"], None, log_dir)


def corpus_server(config, log_dir):
    """`serve-corpus` for the config's corpus, loaded (and checked against the embedder) before it listens."""
    path = Path(log_dir) / f"corpus-server-{config['tools']['corpus']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_json(path, config)
    command = [sys.executable, str(ROOT / "src/main.py"), "serve-corpus", "--config", str(path), "--corpus", config["tools"]["corpus"]]
    return Server("corpus", command, os.environ.copy(), config["tools"]["corpus_url"].rstrip("/") + "/health", log_dir)


def saved_config(directory, config):
    """The config a stage's existing run was started with, else the one given."""
    path = Path(directory) / "config.json"
    return load_json(path) if path.is_file() else config


# ---------------------------------------------------------------------------
# Collection: baseline → grade → steer
# ---------------------------------------------------------------------------

def collection_runs(output):
    output = Path(output).resolve()
    return output, output.with_name(output.name + "-grades"), output.with_name(output.name + "-steering")


def collection_state(output):
    """Each stage's progress, from the runs' own summaries, and which server has work left."""
    baseline, grades, steering = collection_runs(output)
    state = {"baseline": None, "grading": None, "steering": None}
    if (baseline / "run.json").is_file():
        state["baseline"] = summarize(baseline)["statuses"]
    if (grades / "run.json").is_file():
        summary = grading_summary(grades)
        state["grading"] = {key: summary[key] for key in ("statuses", "graded_attempts", "eligible_attempts",
                                                          "grading_complete", "failed_trajectory_count")}
    if (steering / "run.json").is_file():
        summary = steering_summary(steering)
        state["steering"] = {key: summary[key] for key in ("statuses", "phases", "steering_complete", "accepted_questions")}
    statuses, grading, steer = state["baseline"], state["grading"], state["steering"]
    baseline_open = statuses is None or any(statuses.get(status) for status in UNFINISHED)
    terminal = statuses is not None and sum(statuses.values()) > sum(statuses.get(status, 0) for status in UNFINISHED)
    to_grade = terminal and (grading is None or grading["graded_attempts"] < grading["eligible_attempts"])
    failed = grading["failed_trajectory_count"] if grading else 0
    phases = steer["phases"] if steer else ({"score": failed} if failed else {})
    state.update(
        baseline_open=baseline_open, to_grade=to_grade,
        student_work=baseline_open or phases.get("student", 0) > 0,
        teacher_work=to_grade or any(phases.get(phase, 0) for phase in ("score", "teacher", "judge")),
        done=(not baseline_open and grading is not None and grading["grading_complete"]
              and (failed == 0 or (steer is not None and steer["steering_complete"]))))
    return state


def collect(config, output, log_dir=None):
    """Collect, grade and steer the config's questions into `output` (and its -grades, -steering runs)."""
    validate_config(config)
    baseline, grades, steering = collection_runs(output)
    log_dir = Path(log_dir or baseline.with_name(baseline.name + "-logs"))
    progress = None
    with stoppable(), running(embedder_server(config, log_dir), corpus_server(config, log_dir)):
        while True:
            state = collection_state(baseline)
            snapshot = json.dumps([state[key] for key in ("baseline", "grading", "steering")], sort_keys=True)
            if state["done"] or snapshot == progress:
                return state
            progress = snapshot
            if state["student_work"]:
                with running(student_server(config, log_dir)):
                    if state["baseline_open"]:
                        run_baseline(saved_config(baseline, config), baseline)
                    if (steering / "run.json").is_file():
                        run_steering(saved_config(steering, config), grades, steering)
                state = collection_state(baseline)
            if state["teacher_work"]:
                with running(teacher_server(config, log_dir)):
                    grading = grade_run(saved_config(grades, config), baseline, grades) if state["to_grade"] else grading_summary(grades)
                    if grading["failed_trajectory_count"]:
                        run_steering(saved_config(steering, config), grades, steering)


# ---------------------------------------------------------------------------
# Evaluation: generate each row, then grade them all
# ---------------------------------------------------------------------------

def evaluate(evaluation, rows, overrides=None, log_dir=None):
    """Generate every set for each row (its own student server), then grade all of them (one teacher)."""
    from evaluation import generate_row, grade_row, progress_of, row_config, set_config

    log_dir = Path(log_dir or ROOT / evaluation["output"] / "logs")
    by_corpus = defaultdict(list)
    for name in evaluation["sets"]:
        by_corpus[set_config(evaluation, rows[0], name, overrides)["tools"]["corpus"]].append(name)
    with stoppable():
        for names in by_corpus.values():
            pending = [row for row in rows if any(state["to_generate"] != 0 for state in progress_of(evaluation, row, names).values())]
            if not pending:
                continue
            tools = set_config(evaluation, pending[0], names[0], overrides)
            with running(embedder_server(tools, log_dir), corpus_server(tools, log_dir)):
                for row in pending:
                    with running(student_server(row_config(evaluation, row), log_dir)):
                        generate_row(evaluation, row, names, overrides)
        names = list(evaluation["sets"])
        if any(state["to_grade"] for row in rows for state in progress_of(evaluation, row, names).values()):
            with running(teacher_server(row_config(evaluation, rows[0]), log_dir)):
                for row in rows:
                    grade_row(evaluation, row, names)
    return {row: progress_of(evaluation, row, list(evaluation["sets"])) for row in rows}


# ---------------------------------------------------------------------------
# RL: verl's trainer beside the teacher, embedder and corpus servers
# ---------------------------------------------------------------------------

def rl_server_config(config):
    """The collection config with RL's server shares (`rl_servers`): the teacher and embedder share
    the GPU with verl's rollout engine and, while it sleeps, the actor update."""
    return {**config, **{section: {**config[section], **values} for section, values in config["rl_servers"].items()}}


def train_rl(config, config_path, overrides, log_dir=None):
    """Run verl's trainer (configs/rl_mixed_rloo.yaml plus Hydra `overrides`) with its servers up.

    verl's workers read the collection config the servers start from (`alphasteer.base_config` and
    the reward function's `base_config`), unless an override names another.
    """
    servers = rl_server_config(config)
    validate_config(servers)
    log_dir = Path(log_dir or ROOT / "runs" / "rl-logs")
    path = os.path.relpath(Path(config_path).resolve(), ROOT)
    named = {override.split("=", 1)[0].lstrip("+~") for override in overrides}
    command = [sys.executable, "-m", "verl.trainer.main_ppo", f"--config-path={ROOT / 'configs'}", "--config-name=rl_mixed_rloo",
               *[f"{key}={path}" for key in ("alphasteer.base_config", "reward.custom_reward_function.reward_kwargs.base_config")
                 if key not in named], *overrides]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(ROOT / "src"), os.environ.get("PYTHONPATH")])),
                   "PWD": str(ROOT)}
    if servers["inference"].get("cuda_visible_devices") is not None:
        environment["CUDA_VISIBLE_DEVICES"] = servers["inference"]["cuda_visible_devices"]
    # verl's workers call the teacher without a key; the server listens on 127.0.0.1 only.
    teacher = vllm_server("teacher", teacher_command(servers), servers["teacher"], None, log_dir)
    with stoppable(), running(embedder_server(servers, log_dir), corpus_server(servers, log_dir), teacher):
        print("Starting verl: " + " ".join(command), flush=True)
        return subprocess.run(command, cwd=ROOT, env=environment).returncode
