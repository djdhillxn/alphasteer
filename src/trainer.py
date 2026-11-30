"""Fine-tune the student on a prepared SFT buffer (training.py) and export the trained model."""

import argparse
import json
import math
import os
import platform
import shutil
import time
from fnmatch import fnmatch
from importlib.metadata import version
from pathlib import Path

import torch

from data import json_sha256, load_json, read_jsonl, save_json, save_provenance
from main import ROOT, load_config


def validate_sft_config(config):
    """Check training settings once, when starting the trainer."""
    for key in ("data_output", "checkpoint_output"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"SFT requires a nonempty {key} directory")
    for key in ("batch_size", "epochs", "max_sequence_tokens"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    # save_every counts optimizer steps between resumable checkpoints; 0 disables them.
    if type(config.get("save_every", 0)) is not int or config.get("save_every", 0) < 0:
        raise ValueError("save_every must be a nonnegative integer (0 disables resumable checkpoints)")
    if type(config.get("max_checkpoints", 1)) is not int or config.get("max_checkpoints", 1) < 1:
        raise ValueError("max_checkpoints must be a positive integer")
    if type(config.get("keep_resume_checkpoints", False)) is not bool:
        raise ValueError("keep_resume_checkpoints must be true or false")
    for key, default in (("learning_rate", None), ("weight_decay", 0.0), ("clip_grad", 1.0)):
        value = config.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or value == 0 and key != "weight_decay":
            raise ValueError(f"Invalid {key}: expected a finite {'nonnegative' if key == 'weight_decay' else 'positive'} number")
    ratio = config.get("lr_warmup_ratio", 0.0)
    if type(ratio) not in (int, float) or not 0 <= ratio < 1:
        raise ValueError("lr_warmup_ratio must be in [0, 1)")
    if config.get("lr_scheduler_type", "constant") not in ("constant", "cosine"):
        raise ValueError("lr_scheduler_type must be constant or cosine")
    if type(config.get("cpu_offload")) is not bool:
        raise ValueError("cpu_offload must be true or false")


def load_sft_data(config):
    """Load the prepared buffer and its held-out set; refuse sequences that would need truncation."""
    directory = ROOT / Path(config["data_output"]).expanduser()
    manifest = load_json(directory / "manifest.json")
    records = read_jsonl(directory / "turns.jsonl")
    heldout = read_jsonl(directory / "heldout.jsonl") if manifest.get("heldout") else []
    if not records:
        raise ValueError("SFT requires a nonempty buffer")
    if any(len(r["prompt_token_ids"]) + len(r["response_token_ids"]) > config["max_sequence_tokens"] for r in records + heldout):
        raise ValueError("A saved sequence exceeds max_sequence_tokens; truncation would change its context")
    return manifest, records, heldout


def record_tensors(record):
    """Keep the prompt as context and label every token generated in the turn.

    Each turn contributes its mean token NLL, so longer reasoning traces do not automatically
    outweigh shorter turns. Tool observations in the prompt receive no labels; reasoning and tool
    calls both do.
    """
    prompt, response = record["prompt_token_ids"], record["response_token_ids"]
    size, prefix = len(response), len(prompt)
    return {
        "input_ids": torch.tensor(prompt + response, dtype=torch.long),
        "position_ids": torch.arange(prefix + size),
        "loss_mask": torch.tensor([0] * prefix + [1] * size, dtype=torch.float32),
        "steer_weight": torch.tensor([0] * prefix + [1 / size] * size, dtype=torch.float32),
    }


def steering_nll(logprob, weights, denominator):
    """Length-normalized NLL; weights are zero on every prompt token."""
    return -(logprob * weights).sum() / max(float(denominator), 1)


def verl_loss(model_output, data, dp_group=None):
    """Align next-token predictions and average over the full logical batch.

    verl predicts token i+1 at position i, so shift the weights one place. Each
    sequence starts with a masked prompt token, making cross-sequence rolls zero.
    Keep the full batch denominator across gradient microbatches; summing their
    gradients then equals averaging the length-normalized turn losses.
    """
    from verl.utils import tensordict_utils as tu

    logprob, weights = model_output["log_probs"], data["steer_weight"]
    logprob = logprob.values() if logprob.is_nested else logprob.reshape(-1)
    weights = weights.values() if weights.is_nested else weights.reshape(-1)
    loss = steering_nll(logprob, weights.roll(-1).to(logprob.device), tu.get(data, "global_batch_size"))
    return loss, {"steering_nll": loss.detach().item()}


def group_batches(records, batch_size, seed, epoch):
    """One epoch's optimizer steps: ceil(groups / batch_size) steps of about `batch_size` groups each.

    A group is a rescued branch, a candidate or an episode (training.py). The matched arms share
    their groups, so the same seed gives them the same steps over the same branches: the dense arm
    supervises more turns per step, not more steps. Step sizes differ by at most one group, so no
    step is a small remainder that Adam would turn into a full-size update.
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
    """A verl TensorDict of whole records; verl_loss divides by their count."""
    from verl.utils import tensordict_utils as tu
    from verl.utils.dataset.dataset_utils import DatasetPadMode, SFTTensorCollator

    samples = [record_tensors(r) for r in records]
    # get_tensordict wraps metadata in NonTensorData itself. Pass the plain list so verl's FLOP
    # counter receives token counts, rather than a second nested NonTensorData wrapper.
    return tu.get_tensordict(SFTTensorCollator(pad_mode=DatasetPadMode.NO_PADDING)(samples),
                             {"temperature": 1.0, "pad_mode": "no_padding", "global_batch_size": len(samples),
                              "global_token_num": [len(s["input_ids"]) for s in samples], **meta})


def scalar(value):
    """A verl metric as one JSON number: micro-batch lists are averaged; non-finite values become None."""
    if isinstance(value, (list, tuple)):
        value = sum(value) / len(value) if value else None
    if isinstance(value, torch.Tensor):
        value = value.item()
    return value if isinstance(value, (int, float)) and math.isfinite(value) else None


def log_row(path, row):
    """Append one row to metrics.jsonl and echo it to the console."""
    line = json.dumps(row)
    with Path(path).open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    print(line, flush=True)


def heldout_nll(worker, heldout):
    """Mean per-turn NLL of the held-out teacher turns under the current weights (no update)."""
    from verl.utils import tensordict_utils as tu

    started = time.monotonic()
    result = worker.infer_batch(make_batch(heldout, compute_loss=True))
    return {"heldout_nll": scalar(tu.get(result, "metrics")["loss"]), "heldout_turns": len(heldout),
            "seconds": round(time.monotonic() - started, 1)}


# Base-snapshot files that hold weights; everything else (config, generation
# config, tokenizer, license) is copied unchanged into the exported model.
WEIGHT_FILES = ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.index.json")
MEMORY_METRICS = ("perf/max_memory_allocated_gb", "perf/max_memory_reserved_gb", "perf/cpu_memory_used_gb")


def export_final_model(module, local_model, path, lineage):
    """Write the trained weights once as a loadable bf16 Hugging Face model.

    Training keeps fp32 master weights (verl's default model_dtype), and
    verl's own hf_model export saves that state dict as-is. Inference uses
    bf16, so casting here halves the export (~16 GB for 8B) and the directory
    loads directly in vLLM/transformers without verl's model merger. Writing to
    a partial directory and renaming keeps an interrupted export from looking
    complete.
    """
    from huggingface_hub import save_torch_state_dict
    from verl.utils.fsdp_utils import get_fsdp_full_state_dict

    state = get_fsdp_full_state_dict(module, offload_to_cpu=True, rank0_only=True)
    if torch.distributed.get_rank() == 0:
        partial = path.with_name(path.name + ".partial")
        if partial.exists():
            shutil.rmtree(partial)
        partial.mkdir(parents=True)
        for source in Path(local_model).iterdir():
            if source.is_file() and not any(fnmatch(source.name, pattern) for pattern in WEIGHT_FILES):
                shutil.copy2(source, partial / source.name)
        # Cast tensor by tensor so the fp32 copy is released as we go.
        for key in list(state):
            state[key] = state[key].to(torch.bfloat16)
        save_torch_state_dict(state, partial, max_shard_size="5GB")
        save_json(partial / "training_lineage.json", lineage)
        if path.exists():  # an export from before a resume; this one supersedes it
            shutil.rmtree(path)
        partial.rename(path)
    del state
    torch.distributed.barrier()


def run_training(config, resume_from=None):
    """Delegate model/optimizer, sharding, clipping, and checkpoints to verl."""
    validate_sft_config(config)
    manifest, records, heldout = load_sft_data(config)
    if platform.system() != "Linux" or not torch.cuda.is_available():
        raise ValueError("Execution requires the Linux/CUDA environment in requirements-gpu.txt")
    if version("verl") != "0.9.1":
        raise ValueError("This engine integration targets verl==0.9.1")
    if int(os.environ.get("WORLD_SIZE", 0)) != 1:
        raise ValueError("Launch with torchrun --standalone --nproc-per-node=1")
    # This driver uses one GPU. NCCL's internal Socket transport avoids needing
    # a cloud RDMA plugin for local FSDP; explicit launch settings still win.
    os.environ.setdefault("NCCL_NET", "Socket")
    os.environ.setdefault("NCCL_NET_PLUGIN", "none")
    from huggingface_hub import snapshot_download
    from verl.trainer.config import CheckpointConfig
    from verl.utils import tensordict_utils as tu
    from verl.utils.distributed import initialize_global_process_group, destroy_global_process_group
    from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig, TrainingWorkerConfig
    from verl.workers.engine_workers import TrainingWorker

    output = (ROOT / Path(config["checkpoint_output"]).expanduser()).resolve()
    state = {"global_step": 0, "epoch": 0, "batch": 0, "config_sha256": json_sha256(config), "data_sha256": manifest["turns_sha256"]}
    if resume_from:
        resume_from = (ROOT / Path(resume_from).expanduser()).resolve()
        if resume_from.parent != output:
            raise ValueError("Resume checkpoint must belong to checkpoint_output")
        previous = load_json(resume_from / "training_state.json")
        if any(previous[k] != state[k] for k in ("config_sha256", "data_sha256")):
            raise ValueError("Resume configuration or data changed")
        state = previous
    torch.cuda.set_device(0)
    torch.manual_seed(config["seed"])
    initialize_global_process_group()
    try:
        # NCCL initializes lazily. Exercise the same CUDA broadcast used by the
        # FSDP loader before loading weights or creating an output directory.
        torch.distributed.broadcast(torch.zeros(1, device="cuda"), src=0)
        if resume_from is None:
            output.mkdir(parents=True, exist_ok=False)
            save_json(output / "config.json", config)
            save_json(output / "data_manifest.json", manifest)
        save_provenance(output, "sft")
        models = manifest["student"]
        local_model = snapshot_download(repo_id=models["student"], revision=models["student_revision"])
        batch_size, groups = config["batch_size"], len({r["group"] for r in records})
        steps_per_epoch = math.ceil(groups / batch_size)
        total_steps = steps_per_epoch * config["epochs"]
        # Linear warmup over a share of the steps, at least one whenever the share is positive.
        warmup = math.ceil(config.get("lr_warmup_ratio", 0.0) * total_steps)
        save_every = config.get("save_every", 0)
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
                                        weight_decay=config.get("weight_decay", 0.0), clip_grad=config.get("clip_grad", 1.0),
                                        lr_warmup_steps=warmup, lr_scheduler_type=config.get("lr_scheduler_type", "constant"))
        # Resumable checkpoints exist only for crash recovery: sharded fp32
        # weights + Adam moments + scheduler/RNG (~100 GB for 8B). The usable
        # model is the single bf16 export written after training.
        resume_contents = ["model", "optimizer", "extra"]
        worker = TrainingWorker(TrainingWorkerConfig(model_type="language_model", model_config=model,
                                engine_config=engine, optimizer_config=optimizer,
                                checkpoint_config=CheckpointConfig(save_contents=resume_contents,
                                                                   load_contents=resume_contents)))
        worker.set_loss_fn(verl_loss)
        worker.reset()
        if resume_from:
            worker.load_checkpoint(str(resume_from))
            # verl's retention list is process-local; include completed saves
            # from this run so the same disk limit also applies after resume.
            completed = [path for path in output.glob("step-*")
                         if path.name[5:].isdigit() and (path / "training_state.json").is_file()]
            worker.engine.checkpoint_manager.previous_saved_paths = [
                str(path) for path in sorted(completed, key=lambda path: int(path.name[5:]))]
        # One row per optimizer step and per held-out evaluation. A resumed run repeats the
        # steps after its checkpoint; the last row for a step is the one that counts.
        metrics_path = output / "metrics.jsonl"
        if heldout and state["global_step"] == 0:
            log_row(metrics_path, {"step": 0, "epoch": 0, **heldout_nll(worker, heldout)})
        for epoch in range(state["epoch"], config["epochs"]):
            batches = group_batches(records, batch_size, config["seed"], epoch)
            first_batch = state["batch"] if epoch == state["epoch"] else 0
            for batch_index in range(first_batch, steps_per_epoch):
                selected, started = batches[batch_index], time.monotonic()
                lr = worker.engine.optimizer.param_groups[0]["lr"]  # the rate this step's update uses
                result = worker.train_batch(make_batch(selected, update_lr_scheduler=True))
                state.update(global_step=state["global_step"] + 1, epoch=epoch, batch=batch_index + 1)
                metrics = tu.get(result, "metrics")
                grad_norm = scalar(metrics.get("grad_norm"))
                log_row(metrics_path, {
                    "step": state["global_step"], "epoch": epoch, "batch": batch_index + 1,
                    "loss": scalar(metrics.get("loss")), "grad_norm": grad_norm, "lr": lr,
                    # verl skips the update when the gradient norm is not finite.
                    "skipped": grad_norm is None, "groups": len({r["group"] for r in selected}), "turns": len(selected),
                    "supervised_tokens": sum(len(r["response_token_ids"]) for r in selected),
                    "tokens": sum(len(r["prompt_token_ids"]) + len(r["response_token_ids"]) for r in selected),
                    "seconds": round(time.monotonic() - started, 1),
                    **{key.split("/")[-1]: scalar(metrics.get(key)) for key in MEMORY_METRICS}})
                if heldout and batch_index + 1 == steps_per_epoch:
                    log_row(metrics_path, {"step": state["global_step"], "epoch": epoch + 1, **heldout_nll(worker, heldout)})
                # The last step is covered by the final export, so never write
                # a resumable checkpoint that would be deleted moments later.
                if save_every and state["global_step"] % save_every == 0 and state["global_step"] < total_steps:
                    path = output / f"step-{state['global_step']}"
                    worker.save_checkpoint(str(path), global_step=state["global_step"],
                                           max_ckpt_to_keep=config.get("max_checkpoints", 1))
                    save_json(path / "training_state.json", state)
        final = output / "final"
        lineage = {"parent": manifest["student"], "optimizer_steps": state["global_step"],
                   "examples": len(records), "supervised_tokens": sum(len(r["response_token_ids"]) for r in records),
                   "turns_sha256": manifest["turns_sha256"], "source_kinds": sorted(manifest.get("per_kind", {})),
                   "rescued_branches": manifest.get("rescued_branches"), "branches_sha256": manifest.get("branches_sha256"),
                   # The matched arms must share this as well as their branches (eval-report checks both).
                   "schedule": {"groups": groups, "batch_size": batch_size, "epochs": config["epochs"],
                                "optimizer_steps": total_steps, "seed": config["seed"], "learning_rate": config["learning_rate"],
                                "weight_decay": config.get("weight_decay", 0.0), "clip_grad": config.get("clip_grad", 1.0),
                                "lr_warmup_steps": warmup, "lr_scheduler_type": config.get("lr_scheduler_type", "constant"),
                                "heldout_sha256": (manifest.get("heldout") or {}).get("sha256")}}
        export_final_model(worker.engine.module, local_model, final, lineage)
        save_json(output / "training_state.json", state)
        print(json.dumps({"final_model": str(final)}), flush=True)
        if not config.get("keep_resume_checkpoints", False):
            # Optimizer state is only needed to resume; drop it once the
            # final model is safely on disk.
            for path in output.glob("step-*"):
                if path.is_dir() and path.name[5:].isdigit():
                    shutil.rmtree(path)
    finally:
        destroy_global_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/sft.json")
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    run_training(load_config(args.config), args.resume_from)
