"""Supervised fine-tuning: matched buffers from steering runs, then one arm's training and export.

`prepare-sft` (src/main.py) writes one buffer per arm of configs/sft.json, all from one snapshot of
the steering runs. `torchrun --standalone --nproc-per-node=1 src/sft.py --arm ARM` trains that arm on
one GPU and exports it once as a bf16 Hugging Face model.

A record pairs a prompt (system prompt, question, earlier turns and tool results: the exact token IDs
the model saw) with the tokens generated for that turn: reasoning, tool call or answer, and the
closing <|im_end|>. Only the generated tokens are trained. Each arm takes one kind of record:
  accepted_teacher_turns   the accepted teacher turns (intervention-only SFT);
  rescued_branches         every assistant turn of the same accepted branches: the student's turns
                           before the teacher's, the teacher's, and the successful continuation (dense SFT);
  completed_teacher_turns  every teacher turn that completed the rescue check, accepted or not (the
                           smoke test, which needs data before much is accepted).

Every record belongs to a group, the unit the trainer batches: a rescued branch, or a candidate for
completed_teacher_turns. The two production arms share their groups, so they take the same optimizer
steps over the same branches.

The held-out set is a seeded sample of teacher turns that completed the rescue check without being
accepted, one per question and never from a question with an accepted turn. Their questions are left
out of every arm, so its NLL shows how well the student imitates the teacher on states it never
trained on, at no cost to the accepted buffer.
"""

import argparse
import json
import math
import os
import platform
import random
import shutil
import time
from collections import Counter
from fnmatch import fnmatch
from pathlib import Path

import torch

from data import dataset_settings, file_sha256, json_sha256, load_config, load_json, read_jsonl, write_jsonl, save_json, save_provenance
from grading import TOOL_FORMAT_ERRORS
from selection import token_roles, well_formed
from steering import baseline_directory, rescues


ROOT = Path(__file__).resolve().parents[1]
KINDS = ("accepted_teacher_turns", "rescued_branches", "completed_teacher_turns")
ROLES = ("think", "action")
# Base-snapshot files that hold weights; everything else (config, generation
# config, tokenizer, license) is copied unchanged into the exported model.
WEIGHT_FILES = ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.index.json")
MEMORY_METRICS = ("perf/max_memory_allocated_gb", "perf/max_memory_reserved_gb", "perf/cpu_memory_used_gb")


def target_problem(turn, prompt, max_tokens):
    """Why a saved turn cannot be a training target, or None if it can.

    A target is a whole turn (`selection.well_formed`: one think block, an action, then <|im_end|>) that was not
    cut off, none of whose tool calls was rejected as malformed (grading's format errors), and that
    fits `max_sequence_tokens` with its prompt.
    """
    choice = turn["response"]["choices"][0]
    ids = choice["token_ids"]
    if choice["finish_reason"] == "length":
        return "cut_off"
    if not well_formed(ids):
        return "malformed_turn"
    observations = [result.get("observation") for result in turn["tool_results"]]
    if any(isinstance(o, dict) and o.get("error") in TOOL_FORMAT_ERRORS for o in observations):
        return "tool_format_error"
    if len(prompt) + len(ids) > max_tokens:
        return "exceeds_context"
    return None


def teacher_record(run, row, candidate, max_tokens):
    """The teacher's turn at s* as a record, and the reason it cannot be a target (or None)."""
    # The student's saved prompt at s*: steering accepts a teacher turn only when its own rendered
    # prompt was exactly this one, so the turn trains in the context it was written in.
    intervention, prompt = candidate["teacher_intervention"], candidate["prefix"]["prompt_token_ids"]
    record = {"task": candidate["task"], "prompt_token_ids": prompt,
              "source": {"run": str(run), "candidate_file": row["candidate_file"], "question_id": candidate["question_id"],
                         "attempt": candidate["attempt"], "turn": intervention["turn"], "author": "teacher"},
              "response_token_ids": intervention["response"]["choices"][0]["token_ids"],
              "raw_assistant_text": intervention["raw_assistant_text"], "validation": candidate["validation"]}
    return record, target_problem(intervention, prompt, max_tokens)


def source_records(run, kind, grades, max_tokens, excluded, skipped, rows):
    """One kind of record from a steering run (path relative to the repository).

    `completed_teacher_turns` keeps every candidate that completed the rescue check. Candidates
    stopped before it (teacher rejected, no eligible turn) or still pending have no outcome, so they
    are left out. A candidate whose teacher turn cannot be a target is dropped whole, so the matched
    arms keep the same branches; a student turn of a rescued branch that cannot be one is dropped
    alone. `skipped` counts both, and the questions in `excluded`.
    """
    steering = ROOT / Path(run).expanduser()
    matched = kind != "completed_teacher_turns"
    groups = []
    for row in rows:
        if not (row.get("accepted") if matched else row["status"] == "completed"):
            continue
        if row["question_id"] in excluded:
            skipped["heldout_question"] += 1
            continue
        candidate = load_json(steering / row["candidate_file"])
        teacher, problem = teacher_record(run, row, candidate, max_tokens)
        if problem:
            skipped["teacher_" + problem] += 1
            continue
        if not matched:
            groups.append([{**teacher, "group": f"{run}/{row['candidate_file']}"}])
            continue
        # Both arms select the lowest-numbered rescuing continuation (steering.rescues). The branch starts
        # at the turn the teacher wrote: s*, or the next-ranked turn when the teacher's turn at s* was rejected.
        index = candidate["teacher_intervention"]["turn"]
        branch = min(rescues(candidate), key=lambda c: c["continuation"])
        suffix = [(t["response"]["prompt_token_ids"], t["response"]["choices"][0]["token_ids"]) for t in branch["turns"]]
        digest = json_sha256([candidate["question_id"], candidate["attempt"], index, branch["continuation"],
                              teacher["prompt_token_ids"], teacher["response_token_ids"], suffix])
        teacher = {**teacher, "group": digest,
                   "source": {**teacher["source"], "continuation": branch["continuation"], "branch_sha256": digest}}
        records = [teacher]
        if kind == "rescued_branches":
            original = load_json(grades / candidate["source"]["episode_file"])
            records = []
            for turn in original["turns"][:index] + [None] + branch["turns"]:
                if turn is None:
                    records.append(teacher)
                    continue
                prompt = turn["response"]["prompt_token_ids"]
                problem = target_problem(turn, prompt, max_tokens)
                if problem:
                    skipped["student_" + problem] += 1
                    continue
                records.append({**teacher, "prompt_token_ids": prompt, "raw_assistant_text": turn["raw_assistant_text"],
                                "response_token_ids": turn["response"]["choices"][0]["token_ids"],
                                "source": {**teacher["source"], "turn": turn["turn"], "author": "student"}})
        groups.append(records)
    return [record for group in groups for record in group]


def heldout_records(spec, seed, max_tokens, protected, rows):
    """A seeded sample of `spec["size"]` rejected teacher turns that completed the rescue check.

    One turn per question, and none from a question in `protected` (those with an accepted turn in
    a source), so excluding the held-out questions takes nothing from the accepted buffer.
    """
    steering = ROOT / Path(spec["run"]).expanduser()
    rows = [r for r in rows if r["status"] == "completed" and not r["accepted"] and r["question_id"] not in protected]
    random.Random(f"{seed}:heldout").shuffle(rows)
    records, questions = [], set()
    for row in rows:
        if len(records) == spec["size"]:
            break
        if row["question_id"] in questions:
            continue
        record, problem = teacher_record(spec["run"], row, load_json(steering / row["candidate_file"]), max_tokens)
        if not problem:
            records.append({**record, "group": f"{spec['run']}/{row['candidate_file']}"})
            questions.add(row["question_id"])
    return records


def spread(values):
    if not values:
        return None
    values = sorted(values)
    return {"min": values[0], "median": values[len(values) // 2], "p90": values[int(0.9 * (len(values) - 1))], "max": values[-1]}


def prepare_sft_data(config):
    """Write every arm's buffer from one snapshot of the steering runs, so the arms match by construction.

    A buffer is derived data: preparing again replaces each arm's buffer whole, once its new one is written.
    """
    student = load_json(ROOT / config["base_config"])["models"]
    max_tokens, spec = config["max_sequence_tokens"], config.get("heldout")
    outputs = {arm: ROOT / Path(config["buffer"].format(arm=arm)).expanduser() for arm in config["arms"]}
    snapshot = {}
    for run in dict.fromkeys(config["sources"] + ([spec["run"]] if spec else [])):
        path = ROOT / Path(run).expanduser()
        snapshot[run] = {"summary": load_json(path / "summary.json"), "rows": read_jsonl(path / "candidates.jsonl")}
        if json_sha256(snapshot[run]["rows"]) != snapshot[run]["summary"]["candidate_index_sha256"]:
            raise ValueError(f"Steering index changed during export of {run}. Rerun after the summary finishes.")
    # A run still in progress is used as it stands; what is left is recorded, never refused (AGENTS.md).
    pending = {run: item["summary"]["failed_trajectories"] - item["summary"]["completed"] for run, item in snapshot.items()}
    protected = {r["question_id"] for run in config["sources"] for r in snapshot[run]["rows"] if r.get("accepted")}
    heldout = heldout_records(spec, config["seed"], max_tokens, protected, snapshot[spec["run"]]["rows"]) if spec else []
    excluded = {record["source"]["question_id"] for record in heldout}
    usage = {run: snapshot[run]["summary"]["usage"] for run in config["sources"]}
    totals = sum((Counter(u) for u in usage.values()), Counter())
    arms = {}
    for arm, kind in config["arms"].items():
        if kind not in KINDS:
            raise ValueError(f"Arm {arm}: kind must be one of {', '.join(KINDS)}")
        records, seen, sources = [], set(), {}
        for run in config["sources"]:
            path, skipped = (ROOT / Path(run).expanduser()).resolve(), Counter()
            grades = (path / load_json(path / "run.json")["grades_directory"]).resolve()
            teacher = load_json(path / "config.json")["teacher"]
            fresh = {}
            for record in source_records(run, kind, grades, max_tokens, excluded, skipped, snapshot[run]["rows"]):
                if not dataset_settings(record["task"]["dataset"]).get("official_training_split"):
                    raise ValueError(f"SFT refuses non-training dataset {record['task']['dataset']!r}")
                identity = [record["prompt_token_ids"], record["response_token_ids"]]
                if kind != "completed_teacher_turns":
                    identity.append([record["source"]["branch_sha256"], record["source"]["turn"]])
                key = json_sha256(identity)
                if key not in seen and key not in fresh:
                    fresh[key] = record
            seen.update(fresh)
            records += fresh.values()
            sources[run] = {"model": teacher["model"], "revision": teacher["revision"],
                            "teacher": (teacher["model"], teacher["revision"]) != (student["student"], student["student_revision"]),
                            "tokenizer_sha256": file_sha256(baseline_directory(grades) / "tokenizer" / "tokenizer.json"),
                            "records": len(fresh), "groups": len({r["group"] for r in fresh.values()}),
                            "excluded": dict(sorted(skipped.items())),
                            "generated_tokens": {author: sum(len(r["response_token_ids"]) for r in fresh.values()
                                                             if r["source"]["author"] == author) for author in ("teacher", "student")}}
        arms[arm] = kind, records, sources
    results = {}
    for arm, (kind, records, sources) in arms.items():
        output = outputs[arm].with_name(outputs[arm].name + ".partial")
        shutil.rmtree(output, ignore_errors=True)
        output.mkdir(parents=True)
        write_jsonl(output / "turns.jsonl", records)
        if heldout:
            write_jsonl(output / "heldout.jsonl", heldout)
        branches = sorted({r["source"]["branch_sha256"] for r in records if "branch_sha256" in r["source"]})
        questions = {r["source"]["question_id"] for r in records}
        manifest = {"stage": "training_data", "arm": arm, "kind": kind, "config": config, "student": student,
                    "records": len(records), "groups": len({r["group"] for r in records}),
                    "supervised_tokens": sum(len(r["response_token_ids"]) for r in records),
                    "turns_sha256": file_sha256(output / "turns.jsonl"),
                    "branches_sha256": json_sha256(branches) if branches else None,
                    "excluded": dict(sorted(sum((Counter(s["excluded"]) for s in sources.values()), Counter()).items())),
                    "pending_candidates": pending, "per_source": sources,
                    # Teacher tokens behind the buffer: tokens in the records that a model other than the
                    # student wrote, plus what each steering run spent on the teacher: prefill scoring
                    # the failed trajectories, and the prompt and completion tokens of every sampled
                    # teacher turn, rejected samples included. Steering usage covers the whole run; its
                    # judge tokens stay in the run summaries under `steering`.
                    "teacher_tokens": {"generated": sum(len(r["response_token_ids"]) for r in records
                                                       if sources[r["source"]["run"]]["teacher"] and r["source"]["author"] != "student"),
                                       **{name: totals[f"teacher_{name}_tokens"] for name in ("scoring", "prompt", "completion")}},
                    "steering": {run: item["summary"] for run, item in snapshot.items()},
                    "turns": dict(sorted(Counter(r["source"]["turn"] for r in records).items())),
                    "tiers": dict(sorted(Counter(str(r["task"]["tier"]) for r in records).items())),
                    "target_tokens": spread([len(r["response_token_ids"]) for r in records]),
                    "context_tokens": spread([len(r["prompt_token_ids"]) for r in records]),
                    "max_sequence_tokens": max((len(r["prompt_token_ids"]) + len(r["response_token_ids"]) for r in records), default=0),
                    "heldout": {"run": spec["run"], "turns": len(heldout), "sha256": file_sha256(output / "heldout.jsonl"),
                                "question_ids_sha256": json_sha256(sorted(excluded))} if heldout else None,
                    "exported_questions": len(questions),
                    "usage_per_exported_question": {key: value / len(questions) for key, value in totals.items()} if questions else {}}
        save_json(output / "manifest.json", manifest)
        save_provenance(output, "sft_data")
        if outputs[arm].exists():
            shutil.rmtree(outputs[arm])
        output.rename(outputs[arm])
        results[arm] = {"buffer": str(outputs[arm]), **{key: manifest[key] for key in
                        ("kind", "records", "groups", "excluded", "teacher_tokens", "turns", "max_sequence_tokens", "heldout")}}
    return {"pending_candidates": pending, "arms": results}


def record_tensors(record):
    """Keep the prompt as context and label every token generated in the turn.

    Each turn contributes its mean token NLL (`token_weight` 1/|turn|), so longer reasoning traces do
    not automatically outweigh shorter turns. Tool observations in the prompt receive no labels;
    reasoning and tool calls both do. `think_weight` and `action_weight` average over one role's
    tokens (`selection.token_roles`) and feed only the logged split, never the loss.
    """
    prompt, response = record["prompt_token_ids"], record["response_token_ids"]
    roles = token_roles(response)

    def weights(selected):
        count = sum(selected)
        return torch.tensor([0.0] * len(prompt) + [s / count if count else 0.0 for s in selected], dtype=torch.float32)

    return {
        "input_ids": torch.tensor(prompt + response, dtype=torch.long),
        "position_ids": torch.arange(len(prompt) + len(response)),
        "loss_mask": torch.tensor([0] * len(prompt) + [1] * len(response), dtype=torch.float32),
        "token_weight": weights([1] * len(response)),
        **{f"{role}_weight": weights([r == role for r in roles]) for role in ROLES},
    }


def sft_loss(model_output, data, dp_group=None):
    """The step's mean per-turn NLL, as verl's loss function.

    verl predicts token i+1 at position i, so the weights shift one place left. Each record starts
    with a masked prompt token, so no weight rolls across records. The denominator is the number of
    records in the whole step, so summing the micro-batches' gradients averages the turns' losses.
    The metrics are this micro-batch's sums of per-turn reasoning and action NLL (`role_nll`).
    """
    from verl.utils import tensordict_utils as tu

    logprob = model_output["log_probs"]
    logprob = logprob.values() if logprob.is_nested else logprob.reshape(-1)

    def nll(key, values):
        weights = data[key]
        weights = weights.values() if weights.is_nested else weights.reshape(-1)
        return -(values * weights.roll(-1).to(values.device)).sum()

    loss = nll("token_weight", logprob) / max(float(tu.get(data, "global_batch_size")), 1)
    return loss, {role: nll(f"{role}_weight", logprob.detach()).item() for role in ROLES}


def group_batches(records, batch_size, seed, epoch):
    """One epoch's optimizer steps: ceil(groups / batch_size) steps of about `batch_size` groups each.

    A group is a rescued branch or a candidate. The matched arms share their groups, so the same seed
    gives them the same steps over the same branches: the dense arm supervises more turns per step,
    not more steps. Step sizes differ by at most one group, so no step is a small remainder that Adam
    would turn into a full-size update.
    """
    groups = {}
    for record in records:
        groups.setdefault(record["group"], []).append(record)
    keys = sorted(groups)
    order = torch.randperm(len(keys), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
    steps = math.ceil(len(keys) / batch_size)
    bounds = [step * len(keys) // steps for step in range(steps + 1)]
    return [[record for i in order[bounds[step]:bounds[step + 1]] for record in groups[keys[i]]] for step in range(steps)]


def make_batch(records, **meta):
    """A verl TensorDict of whole records; sft_loss divides by their count."""
    from verl.utils import tensordict_utils as tu
    from verl.utils.dataset.dataset_utils import DatasetPadMode, SFTTensorCollator

    samples = [record_tensors(r) for r in records]
    # get_tensordict wraps metadata in NonTensorData itself. Pass the plain list so verl's FLOP
    # counter receives token counts, rather than a second nested NonTensorData wrapper.
    return tu.get_tensordict(SFTTensorCollator(pad_mode=DatasetPadMode.NO_PADDING)(samples),
                             {"temperature": 1.0, "pad_mode": "no_padding", "global_batch_size": len(samples),
                              "global_token_num": [len(s["input_ids"]) for s in samples], **meta})


def metric_values(value):
    """Flatten veRL's nested DP and micro-batch metric lists."""
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from metric_values(item)
    elif isinstance(value, torch.Tensor):
        yield from metric_values(value.detach().item())
    elif isinstance(value, (int, float)):
        yield value
    else:
        raise TypeError(
            f"Unexpected metric value: {type(value).__name__}: "
            f"{value!r}"
        )


def scalar(value):
    """Reduce a scalar or nested metric list to one JSON number."""
    if value is None:
        return None

    values = list(metric_values(value))

    if not values:
        return None

    if not all(math.isfinite(v) for v in values):
        return None

    return sum(values) / len(values)


def role_nll(metrics, records, name):
    """Mean per-turn NLL over turns containing each role."""
    counts = Counter(
        role
        for record in records
        for role in set(
            token_roles(record["response_token_ids"])
        ) - {None}
    )

    result = {}

    for role in ROLES:
        values = list(metric_values(metrics[role]))

        # This trainer uses one record per micro-batch.
        # sft_loss reports one contribution per role,
        # including zero when that role is absent.
        if len(values) != len(records):
            raise ValueError(
                f"Unexpected {role} metric count: "
                f"{len(values)} values for "
                f"{len(records)} records; "
                f"raw metric={metrics[role]!r}"
            )

        result[f"{name}_{role}"] = (
            scalar(sum(values) / counts[role])
            if counts[role]
            else None
        )

    return result


def log_row(path, row):
    """Append one row to metrics.jsonl and echo it to the console."""
    line = json.dumps(row)
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def heldout_nll(worker, heldout):
    """Mean per-turn NLL of the held-out teacher turns under the current weights (no update), and by role."""
    from verl.utils import tensordict_utils as tu

    started = time.monotonic()
    metrics = tu.get(worker.infer_batch(make_batch(heldout, compute_loss=True)), "metrics")
    return {"heldout_nll": scalar(metrics["loss"]), **role_nll(metrics, heldout, "heldout_nll"),
            "heldout_turns": len(heldout), "seconds": round(time.monotonic() - started, 1)}


@torch.no_grad()
def export_final_model(
    module, local_model, path, lineage,
    max_shard_bytes=1 << 30,
):
    """Memory-bounded BF16 export for single-rank FSDP2."""
    import gc
    import psutil

    from torch.distributed.tensor import DTensor
    from safetensors import safe_open
    from safetensors.torch import save_file

    if torch.distributed.get_world_size() != 1:
        raise RuntimeError(
            "This exporter requires exactly one rank."
        )

    path = Path(path)
    local_model = Path(local_model)

    assert not path.exists()

    partial = path.with_name(path.name + ".partial")
    partial.mkdir(parents=True, exist_ok=False)

    # Read expected tensor names and shapes from the
    # original checkpoint, without loading its weights.
    expected = {}

    for file in sorted(local_model.glob("*.safetensors")):
        with safe_open(
            str(file), framework="pt", device="cpu"
        ) as handle:
            for key in handle.keys():
                assert key not in expected, key
                expected[key] = tuple(
                    handle.get_slice(key).get_shape()
                )

    assert expected, "Base checkpoint contains no tensors."

    # FSDP2 returns a sharded state dict, not another
    # materialized full FP32 model.
    state = module.state_dict()

    if set(state) != set(expected):
        raise RuntimeError({
            "missing": sorted(set(expected) - set(state)),
            "unexpected": sorted(set(state) - set(expected)),
        })

    # Copy configuration and tokenizer metadata.
    for source in local_model.iterdir():
        if source.is_file() and not any(
            fnmatch(source.name, pattern)
            for pattern in WEIGHT_FILES
        ):
            shutil.copy2(source, partial / source.name)

    print(
        "EXPORT START:",
        len(state), "tensors;",
        round(psutil.virtual_memory().available / 2**30, 2),
        "GiB available RAM",
        flush=True,
    )

    # Plan shards from tensor metadata only.
    groups = []
    group = []
    group_bytes = 0

    for key, tensor in state.items():
        assert tuple(tensor.shape) == expected[key], key
        assert tensor.is_floating_point(), key

        size = tensor.numel() * 2  # BF16 storage

        if group and group_bytes + size > max_shard_bytes:
            groups.append(group)
            group = []
            group_bytes = 0

        group.append(key)
        group_bytes += size

    if group:
        groups.append(group)

    weight_map = {}
    total_bytes = 0

    for i, keys in enumerate(groups, 1):

        filename = (
            f"model-{i:05d}-of-{len(groups):05d}"
            ".safetensors"
        )

        shard = {}

        for key in keys:

            tensor = state[key]

            if isinstance(tensor, DTensor):
                assert tensor.device_mesh.size() == 1
                assert not any(
                    p.is_partial()
                    for p in tensor.placements
                )
                tensor = tensor.to_local()

            # A single rank must own the complete tensor.
            assert tuple(tensor.shape) == expected[key], key

            value = tensor.detach().to(
                device="cpu",
                dtype=torch.bfloat16,
            ).contiguous()

            assert torch.isfinite(value).all().item(), key

            shard[key] = value
            weight_map[key] = filename
            total_bytes += value.numel() * value.element_size()

        save_file(
            shard,
            str(partial / filename),
            metadata={"format": "pt"},
        )

        # Verify the saved shard's structure.
        with safe_open(
            str(partial / filename),
            framework="pt",
            device="cpu",
        ) as handle:

            assert set(handle.keys()) == set(keys)

            for key in keys:
                saved = handle.get_slice(key)

                assert tuple(saved.get_shape()) == expected[key]
                assert saved.get_dtype() == "BF16"

        del shard, value, tensor
        gc.collect()

        print(
            f"EXPORT SHARD {i}/{len(groups)}:",
            filename,
            f"{(partial / filename).stat().st_size / 2**30:.3f} GiB;",
            f"{psutil.virtual_memory().available / 2**30:.2f} GiB RAM available",
            flush=True,
        )

    assert set(weight_map) == set(expected)

    save_json(
        partial / "model.safetensors.index.json",
        {
            "metadata": {"total_size": total_bytes},
            "weight_map": weight_map,
        },
    )

    save_json(
        partial / "training_lineage.json",
        lineage,
    )

    del state
    gc.collect()

    # Publish only a fully written and verified checkpoint.
    partial.rename(path)

    print(
        f"EXPORT COMPLETE: {total_bytes / 2**30:.3f} GiB",
        flush=True,
    )

    torch.distributed.barrier()


def run_training(config, arm):
    """Train one arm, delegating model/optimizer, sharding and clipping to verl, then export it.

    There are no recovery checkpoints: each would hold fp32 weights and Adam moments (~98 GB for
    8B, ~12 minutes to write), longer than most of a run. A preempted arm is rerun from the start.
    """
    buffer = ROOT / Path(config["buffer"].format(arm=arm)).expanduser()
    manifest = load_json(buffer / "manifest.json")
    records = read_jsonl(buffer / "turns.jsonl")
    heldout = read_jsonl(buffer / "heldout.jsonl") if manifest["heldout"] else []
    if not records:
        raise ValueError(f"The {arm} buffer has no records")
    if platform.system() != "Linux" or not torch.cuda.is_available():
        raise ValueError("Execution requires the Linux/CUDA environment in requirements-gpu.txt")
    if int(os.environ.get("WORLD_SIZE", 0)) != 1:
        raise ValueError("Launch with torchrun --standalone --nproc-per-node=1")
    # This driver uses one GPU. NCCL's internal Socket transport avoids needing
    # a cloud RDMA plugin for local FSDP; explicit launch settings still win.
    os.environ.setdefault("NCCL_NET", "Socket")
    os.environ.setdefault("NCCL_NET_PLUGIN", "none")
    from huggingface_hub import snapshot_download
    from verl.utils import tensordict_utils as tu
    from verl.utils.distributed import initialize_global_process_group, destroy_global_process_group
    from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig, TrainingWorkerConfig
    from verl.workers.engine_workers import TrainingWorker

    output = (ROOT / Path(config["checkpoint"].format(arm=arm)).expanduser()).resolve()
    torch.cuda.set_device(0)
    torch.manual_seed(config["seed"])
    initialize_global_process_group()
    try:
        # NCCL initializes lazily. Exercise the same CUDA broadcast used by the
        # FSDP loader before loading weights or creating an output directory.
        torch.distributed.broadcast(torch.zeros(1, device="cuda"), src=0)
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "config.json", {**config, "arm": arm})
        save_json(output / "data_manifest.json", manifest)
        save_provenance(output, "sft")
        models = manifest["student"]
        local_model = snapshot_download(repo_id=models["student"], revision=models["student_revision"])
        batch_size, groups = config["batch_size"], len({r["group"] for r in records})
        total_steps = math.ceil(groups / batch_size) * config["epochs"]
        # Linear warmup over a share of the steps, at least one whenever the share is positive.
        warmup = math.ceil(config["lr_warmup_ratio"] * total_steps)
        # Fused log-probabilities (verl's torch backend) project the hidden states onto the vocabulary
        # in 512-token float32 chunks. verl's unfused path without flash-attn (not installed) copies
        # the full [tokens, 151,936] logits and runs a bf16 log-softmax one token row at a time in
        # Python: tens of thousands of calls for a long turn, forward and backward.
        model = HFModelConfig(path=local_model, use_remove_padding=False, enable_gradient_checkpointing=True,
                              override_config={"attn_implementation": "sdpa"},
                              use_fused_kernels=True, fused_kernel_options={"impl_backend": "torch"})
        # Native FSDP2 CPU offload keeps parameters, gradients, and Adam updates
        # on the CPU between GPU computations. Merely moving optimizer state
        # between batches still allocates Adam's moments on the GPU at step().
        # Held-out scoring runs through infer_batch, whose micro-batch size has no default.
        engine = FSDPEngineConfig(strategy="fsdp2", use_dynamic_bsz=False, micro_batch_size_per_gpu=1,
                                  infer_micro_batch_size_per_gpu=1, offload_policy=config["cpu_offload"],
                                  use_torch_compile=False, seed=config["seed"])
        optimizer = FSDPOptimizerConfig(lr=config["learning_rate"], total_training_steps=total_steps,
                                        weight_decay=config["weight_decay"], clip_grad=config["clip_grad"],
                                        lr_warmup_steps=warmup, lr_scheduler_type=config["lr_scheduler_type"])
        worker = TrainingWorker(TrainingWorkerConfig(model_type="language_model", model_config=model,
                                                     engine_config=engine, optimizer_config=optimizer))
        worker.set_loss_fn(sft_loss)
        worker.reset()
        # One row per optimizer step and per held-out evaluation.
        metrics_path, step = output / "metrics.jsonl", 0
        if heldout:
            log_row(metrics_path, {"step": 0, "epoch": 0, **heldout_nll(worker, heldout)})
        for epoch in range(config["epochs"]):
            for batch, selected in enumerate(group_batches(records, batch_size, config["seed"], epoch), 1):
                started = time.monotonic()
                lr = worker.engine.optimizer.param_groups[0]["lr"]  # the rate this step's update uses
                metrics = tu.get(worker.train_batch(make_batch(selected, update_lr_scheduler=True)), "metrics")
                step += 1
                grad_norm = scalar(metrics.get("grad_norm"))
                log_row(metrics_path, {
                    "step": step, "epoch": epoch, "batch": batch,
                    "loss": scalar(metrics.get("loss")), **role_nll(metrics, selected, "loss"), "grad_norm": grad_norm, "lr": lr,
                    # verl skips the update when the gradient norm is not finite.
                    "skipped": grad_norm is None, "groups": len({r["group"] for r in selected}), "turns": len(selected),
                    "supervised_tokens": sum(len(r["response_token_ids"]) for r in selected),
                    "tokens": sum(len(r["prompt_token_ids"]) + len(r["response_token_ids"]) for r in selected),
                    "seconds": round(time.monotonic() - started, 1),
                    **{key.split("/")[-1]: scalar(metrics.get(key)) for key in MEMORY_METRICS}})
            if heldout:
                log_row(metrics_path, {"step": step, "epoch": epoch + 1, **heldout_nll(worker, heldout)})
        final = output / "final"
        lineage = {"training_question_ids": sorted({r["source"]["question_id"] for r in records}),
                   "arm": arm, "kind": manifest["kind"], "parent": manifest["student"], "optimizer_steps": step,
                   "examples": len(records), "supervised_tokens": manifest["supervised_tokens"],
                   "turns_sha256": manifest["turns_sha256"], "branches_sha256": manifest["branches_sha256"],
                   # The matched arms must share this as well as their branches (eval-report checks both).
                   "schedule": {"groups": groups, "batch_size": batch_size, "epochs": config["epochs"],
                                "optimizer_steps": total_steps, "seed": config["seed"], "learning_rate": config["learning_rate"],
                                "weight_decay": config["weight_decay"], "clip_grad": config["clip_grad"],
                                "lr_warmup_steps": warmup, "lr_scheduler_type": config["lr_scheduler_type"],
                                "heldout_sha256": (manifest["heldout"] or {}).get("sha256")}}
        # No further optimization is required.
        # Release Adam states and gradients before export.
        import gc
        import psutil

        torch.cuda.synchronize()

        print(
            "RAM available before optimizer cleanup:",
            psutil.virtual_memory().available / 2**30,
            "GiB", flush=True,
        )

        worker.engine.optimizer.zero_grad(set_to_none=True)
        worker.engine.optimizer.state.clear()

        gc.collect()
        torch.cuda.empty_cache()

        print(
            "RAM available after optimizer cleanup:",
            psutil.virtual_memory().available / 2**30,
            "GiB", flush=True,
        )

        export_final_model(
            worker.engine.module, local_model, final, lineage
        )
        print(json.dumps({"final_model": str(final)}), flush=True)
    finally:
        destroy_global_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train one SFT arm on one GPU and export it (see the module docstring).")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/sft.json")
    parser.add_argument("--arm", required=True, help="An arm of the config's `arms`")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.arm not in config["arms"]:
        parser.error(f"--arm must be one of: {', '.join(config['arms'])}")
    run_training(config, args.arm)
