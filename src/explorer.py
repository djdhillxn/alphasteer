"""Read-only local explorer for baseline, grading, and steering runs (standard library only).

The browser sees saved artifacts only: trajectories, the teacher's replacement turn and the
student continuations, per-turn selection scores, and per-token divergence. Run links come
from each run.json, so several steering runs can share one baseline.
"""

import argparse
import json
from collections import Counter
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from agent import attempt_key, latest_episode
from data import load_json, read_jsonl
from selection import CONTESTED, token_roles


ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(__file__).resolve().parent


def inside(root, path):
    """Keep every artifact reference inside the chosen runs folder."""
    path = Path(path).resolve()
    if not path.is_relative_to(Path(root).resolve()):
        raise ValueError("Artifact reference leaves the runs directory")
    return path


def rows(path):
    return read_jsonl(path) if path.is_file() else []


def run_chain(root, name):
    """{baseline, grading, steering} directories linked from one run, following run.json."""
    chain = {"baseline": None, "grading": None, "steering": None}
    directory = inside(root, Path(root) / name)
    while True:
        run = load_json(directory / "run.json")
        chain[run["stage"]] = directory
        if run["stage"] == "baseline":
            return chain
        # Steering and rescue-map runs point at their grading run; grading runs at their baseline.
        directory = inside(root, directory / (run["grades_directory"] if "grades_directory" in run else run["source_run"]))


def catalog(root):
    """Terminal runs only: a baseline appears through its grading or steering run."""
    runs, parents, warnings = [], set(), []
    for path in sorted(Path(root).glob("*/run.json")):
        try:
            chain = run_chain(root, path.parent.name)
            config = load_json(chain["baseline"] / "config.json")
            runs.append({"id": path.parent.name, "stage": load_json(path)["stage"],
                         "dataset": config["data"]["name"], "created_at": load_json(path).get("created_at_utc", "")})
            parents.update(p.name for p in chain.values() if p and p != path.parent)
        except (OSError, ValueError, KeyError, TypeError) as error:
            warnings.append(f"{path.parent.name}: {error}")
    runs = sorted((r for r in runs if r["id"] not in parents), key=lambda r: r["created_at"], reverse=True)
    return {"runs": runs, "warnings": warnings}


def experiment(root, name):
    chain = run_chain(root, name)
    run = load_json(chain["baseline"] / "run.json")
    tasks = {task["id"]: task for task in rows(chain["baseline"] / "inputs.jsonl")}
    grades = {(r["question_id"], r["attempt"]): r for r in rows(chain["grading"] / "index.jsonl")} if chain["grading"] else {}
    steered = {(r["question_id"], r["attempt"]): r for r in rows(chain["steering"] / "candidates.jsonl")} if chain["steering"] else {}
    questions = []
    for question_id in run["question_ids"]:
        for attempt in range(run["attempts"]):
            grade, candidate = grades.get((question_id, attempt), {}), steered.get((question_id, attempt), {})
            if grade.get("correct") is True:
                outcome = "baseline_pass"
            elif "accepted" in candidate:
                outcome = "accepted" if candidate["accepted"] else "rejected"
            elif candidate:
                outcome = "pending"
            else:
                outcome = "baseline_fail" if grade.get("correct") is False else "ungraded"
            task = tasks.get(question_id, {})
            questions.append({"id": question_id, "attempt": attempt, "question": task.get("question", ""),
                              "category": f"{task['depth']}-hop" if task.get("depth") else None, "outcome": outcome,
                              "selected_turn": candidate.get("steered_turn", candidate.get("selected_turn")), "turns": candidate.get("turns"),
                              "correct": candidate.get("correct"), "total": candidate.get("total")})
    return {"id": name, "questions": questions, "counts": dict(Counter(q["outcome"] for q in questions)),
            "paths": {stage: p.relative_to(root).as_posix() if p else None for stage, p in chain.items()},
            "summaries": {stage: load_json(p / "summary.json") for stage, p in chain.items() if p and (p / "summary.json").is_file()},
            "configs": {stage: load_json(p / "config.json") for stage, p in chain.items() if p},
            "provenance": {stage: [{key: session.get(key) for key in ("stage", "started_at_utc", "git", "servers", "reader", "student_server")}
                                   for session in load_json(p / "provenance.json")]
                           for stage, p in chain.items() if p and (p / "provenance.json").is_file()}}


def artifacts(root, name, question_id, attempt):
    """The episode, grade, and steering candidate of one question attempt."""
    chain = run_chain(root, name)
    grading, steering = chain["grading"], chain["steering"]
    row = next((r for r in rows(grading / "index.jsonl") if r["question_id"] == question_id and r["attempt"] == attempt), {}) if grading else {}
    episode_path = inside(root, grading / row["episode_file"]) if row.get("episode_file") else latest_episode(chain["baseline"], question_id, attempt)[0]
    candidate_path = steering / "candidates" / f"{attempt_key(question_id, attempt)}.json.gz" if steering else None
    return {"chain": chain, "episode": load_json(episode_path) if episode_path else None,
            "grade": load_json(inside(root, grading / row["grade_file"])) if row.get("grade_file") else None,
            "candidate": load_json(candidate_path) if candidate_path and candidate_path.is_file() else None}


def display_turn(turn):
    """Readable text of one assistant turn; token arrays load separately."""
    choice = turn["response"]["choices"][0]
    prompt = turn["response"].get("prompt_text") or ""
    header = prompt.rfind("<|im_start|>assistant\n")
    message = choice["message"]
    text = turn.get("raw_assistant_text") or "\n".join(filter(None, (message.get("reasoning"), message.get("content"))))
    return {"turn": turn["turn"], "actor": turn.get("actor", "student"), "raw_text": text,
            "generation_prefix": prompt[header:] if header >= 0 else "", "tool_calls": choice["message"].get("tool_calls") or [],
            "finish_reason": choice.get("finish_reason"), "seconds": turn.get("seconds"),
            "model": turn["response"].get("model"), "tokens": turn["response"].get("usage", {}).get("completion_tokens", len(choice.get("token_ids") or []))}


def transcript_turns(turns, messages):
    """Interleave assistant generations with the observations that followed them.

    Tool replies live in `messages`; their exact ChatML is part of the next request's
    prompt_text, which we show when it is available.
    """
    displayed = []
    for index, turn in enumerate(turns):
        item = display_turn(turn)
        following = turns[index + 1] if index + 1 < len(turns) else None
        next_prompt = (following or {}).get("response", {}).get("prompt_text") or ""
        end = following["message_count_before"] if following else len(messages)
        group = [m for m in messages[turn["message_count_before"] + 1:end]]
        names = {call["id"]: call["function"]["name"] for call in item["tool_calls"]}
        tools = [m for m in group if m["role"] == "tool"]
        others = [m for m in group if m["role"] != "tool"]
        item["following_messages"] = []
        if tools:
            expected = "<|im_start|>user" + "".join(f"\n<tool_response>\n{m['content']}\n</tool_response>" for m in tools) + "<|im_end|>\n"
            exact = expected in next_prompt
            item["following_messages"].append({"role": "tool", "names": [names.get(m["tool_call_id"], "tool") for m in tools],
                                               "raw_text": expected if exact else "\n\n".join(m["content"] for m in tools),
                                               "source": "saved_prompt" if exact else "saved_message"})
        for message in others:
            item["following_messages"].append({"role": message["role"], "names": [], "raw_text": message.get("content") or "",
                                               "source": "saved_message"})
        displayed.append(item)
    return displayed


def trajectory(root, name, question_id, attempt):
    loaded = artifacts(root, name, question_id, attempt)
    episode, candidate = loaded["episode"] or {}, loaded["candidate"] or {}
    selection = {key: value for key, value in (candidate.get("selection") or {}).items()
                 if key not in ("token_scores", "teacher_logprobs")}
    continuations, teacher = [], None
    for continuation in candidate.get("continuations", []):
        shown = transcript_turns([candidate["teacher_intervention"]] + continuation["turns"], continuation["messages"])
        teacher = teacher or shown[0]
        continuations.append({"index": continuation["continuation"], "status": continuation["status"],
                              "final_answer": continuation.get("final_answer"), "grade": continuation.get("grade"),
                              "turns": shown[1:]})
    if candidate.get("teacher_intervention") and teacher is None:
        teacher = transcript_turns([candidate["teacher_intervention"]], (candidate.get("spliced") or {}).get("messages", []))[0]
    return {"question_id": question_id, "attempt": attempt, "task": episode.get("task") or candidate.get("task"),
            "baseline": {key: episode.get(key) for key in ("status", "retry", "final_answer", "generated_tokens", "tool_calls")} if episode else None,
            "original_turns": transcript_turns(episode.get("turns", []), episode.get("messages", [])),
            "initial_prompt": (episode.get("turns") or [{}])[0].get("response", {}).get("prompt_text"),
            "grade": loaded["grade"], "selection": selection or None, "teacher": teacher,
            # The turn the teacher wrote: s*, or the next-ranked turn when its turn at s* was rejected.
            "steered_turn": (candidate.get("teacher_intervention") or {}).get("turn", selection.get("selected_turn")),
            "teacher_prompt": (candidate.get("teacher_intervention") or {}).get("response", {}).get("prompt_text"),
            "continuations": continuations, "validation": candidate.get("validation"), "candidate_status": candidate.get("status")}


@lru_cache(maxsize=4)
def vocabulary(path):
    """Token ID → text from tokenizer.json (Qwen's byte-level BPE), without the tokenizers package."""
    tokenizer = json.loads(Path(path).read_text(encoding="utf-8"))
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    codes, extra = visible[:], 0
    for byte in range(256):
        if byte not in visible:
            visible.append(byte)
            codes.append(256 + extra)
            extra += 1
    to_byte = {chr(code): byte for byte, code in zip(visible, codes)}
    words = {index: bytes(to_byte.get(ch, 63) for ch in text) for text, index in tokenizer["model"]["vocab"].items()}
    words.update({token["id"]: token["content"].encode() for token in tokenizer.get("added_tokens", [])})
    return words


def tokens(root, name, question_id, attempt, turn):
    """Per-token student/teacher log-probabilities and divergence for one original turn."""
    loaded = artifacts(root, name, question_id, attempt)
    step = loaded["episode"]["turns"][turn]
    choice = step["response"]["choices"][0]
    selection = (loaded["candidate"] or {}).get("selection") or {}
    scores = selection["token_scores"][selection["estimator"]][turn] if selection else []
    teacher = selection["teacher_logprobs"][turn] if selection else []
    words = vocabulary(str(loaded["chain"]["baseline"] / "tokenizer" / "tokenizer.json"))
    roles = token_roles(choice["token_ids"])
    tokens = []
    for i, (token, entry) in enumerate(zip(choice["token_ids"], choice["logprobs"]["content"])):
        teacher_logprob = teacher[i] if i < len(teacher) else None
        tokens.append({"text": words.get(token, b"?").decode("utf-8", "replace"), "id": token, "segment": roles[i] or "control",
                       "contested": teacher_logprob is not None and min(entry["logprob"], teacher_logprob) < CONTESTED,
                       "student_logprob": entry["logprob"], "teacher_logprob": teacher_logprob,
                       "score": scores[i] if i < len(scores) else None})
    return {"turn": turn, "estimator": selection.get("estimator"), "tokens": tokens}


def serve_explorer(runs_directory=None, port=8765):
    root = Path(runs_directory or ROOT / "runs").expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Runs directory does not exist: {root}")

    class Handler(BaseHTTPRequestHandler):
        def reply(self, payload, content_type="application/json; charset=utf-8", status=200, filename=None):
            if not isinstance(payload, bytes):
                payload = json.dumps(payload, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            try:
                url = urlsplit(self.path)
                params = {key: values[0] for key, values in parse_qs(url.query).items()}
                if url.path in ("/", "/explorer.js"):
                    name = "explorer.html" if url.path == "/" else "explorer.js"
                    return self.reply((ASSETS / name).read_bytes(), ("text/html" if url.path == "/" else "text/javascript") + "; charset=utf-8")
                if url.path == "/api/runs":
                    return self.reply(catalog(root))
                if url.path == "/api/experiment":
                    return self.reply(experiment(root, params["run"]))
                question = (params.get("run"), params.get("question"), int(params.get("attempt", 0)))
                if url.path == "/api/trajectory":
                    return self.reply(trajectory(root, *question))
                if url.path == "/api/tokens":
                    return self.reply(tokens(root, *question, int(params["turn"])))
                if url.path == "/api/artifact" and params.get("kind") in ("episode", "grade", "candidate"):
                    record = artifacts(root, *question)[params["kind"]]
                    if record is None:
                        raise ValueError("Artifact is not available")
                    return self.reply(record, filename=f"{attempt_key(question[1], question[2])}-{params['kind']}.json")
                self.reply({"error": "Not found"}, status=404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                self.reply({"error": f"{type(error).__name__}: {error}"}, status=400)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Trajectory explorer: http://127.0.0.1:{server.server_port}\nReading {root}; Ctrl+C stops it.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    serve_explorer(args.runs_dir, args.port)
