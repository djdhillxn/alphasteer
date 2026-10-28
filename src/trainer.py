"""Fine-tune the student on prepared teacher interventions and save checkpoints."""

import argparse
import json
import math
import os
import platform
from importlib.metadata import version
from pathlib import Path

import torch

from data import file_sha256, json_sha256, load_json, read_jsonl, save_json, save_provenance
from main import ROOT, environment_info, load_config


def validate_sft_config(config):
    """Check training settings once, when starting the trainer."""
    for key in ("data_output", "checkpoint_output"):
        if not isinstance(config.get(key), str) or not config[key].strip():
            raise ValueError(f"SFT requires a nonempty {key} directory")
    for key in ("batch_size", "epochs", "max_sequence_tokens", "save_every"):
        if type(config.get(key)) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config.get("max_checkpoints", 2)) is not int or config.get("max_checkpoints", 2) < 1:
        raise ValueError("max_checkpoints must be a positive integer")
    for key, default in (("learning_rate", None), ("weight_decay", 0.0), ("clip_grad", 1.0)):
        value = config.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or value == 0 and key != "weight_decay":
            raise ValueError(f"Invalid {key}: expected a finite {'nonnegative' if key == 'weight_decay' else 'positive'} number")
    if type(config.get("lr_warmup_steps", 0)) is not int or config.get("lr_warmup_steps", 0) < 0:
        raise ValueError("lr_warmup_steps must be a nonnegative integer")
    if config.get("lr_scheduler_type", "constant") not in ("constant", "cosine"):
        raise ValueError("lr_scheduler_type must be constant or cosine")


def load_sft_data(config):
    """Load the prepared buffer once; verify integrity and training compatibility.

    Source checksums, acceptance, and deduplication belong to data
    preparation. Here we verify the saved export has not changed and still fits
    this run, without re-exporting or consulting the original collection runs.
    """
    directory = ROOT / Path(config["data_output"]).expanduser()
    manifest = load_json(directory / "manifest.json")
    if manifest.get("stage") != "training_data" or file_sha256(directory / "turns.jsonl") != manifest.get("turns_sha256"):
        raise ValueError("Invalid or modified prepared SFT data")
    collection = manifest.get("collection_config", {})
    if config.get("sources") != collection.get("sources"):
        raise ValueError("SFT sources changed; run prepare-sft with a new data_output")
    records = read_jsonl(directory / "turns.jsonl")
    if not records or any(record["kind"] != "teacher" or not record["prompt_token_ids"]
                          or not record["response_token_ids"] for record in records):
        raise ValueError("SFT requires a nonempty buffer of full teacher interventions")
    if any(len(record["prompt_token_ids"]) + len(record["response_token_ids"]) > config["max_sequence_tokens"]
           for record in records):
        raise ValueError("A saved sequence exceeds max_sequence_tokens; truncation would change its context")
    return manifest, records


def record_tensors(record):
    """Keep the student prefix as context and label every teacher-turn token.

    Each intervention contributes its mean token NLL, so longer reasoning traces
    do not automatically outweigh shorter interventions. Tool observations in
    the prefix receive no labels; teacher reasoning and tool calls both do.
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
    """Length-normalized teacher NLL; weights are zero on every prompt token."""
    return -(logprob * weights).sum() / max(float(denominator), 1)


def verl_loss(model_output, data, dp_group=None):
    """Align next-token predictions and average over the full logical batch.

    verl predicts token i+1 at position i, so shift the weights one place. Each
    sequence starts with a masked prompt token, making cross-sequence rolls zero.
    Keep the full batch denominator across gradient microbatches; summing their
    gradients then equals averaging the length-normalized intervention losses.
    """
    from verl.utils import tensordict_utils as tu

    logprob, weights = model_output["log_probs"], data["steer_weight"]
    logprob = logprob.values() if logprob.is_nested else logprob.reshape(-1)
    weights = weights.values() if weights.is_nested else weights.reshape(-1)
    loss = steering_nll(logprob, weights.roll(-1).to(logprob.device), tu.get(data, "global_batch_size"))
    return loss, {"steering_nll": loss.detach().item()}


def run_training(config, resume_from=None):
    """Delegate model/optimizer, sharding, clipping, and checkpoints to verl."""
    validate_sft_config(config)
    manifest, records = load_sft_data(config)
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
    from verl.utils.dataset.dataset_utils import DatasetPadMode, SFTTensorCollator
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
            environment = environment_info("sft")
            save_json(output / "environment.json", environment)
            save_provenance(output, environment)
        models = manifest["student"]
        local_model = snapshot_download(repo_id=models["student"], revision=models["student_revision"])
        if file_sha256(Path(local_model) / "tokenizer.json") != manifest["tokenizer_sha256"]:
            raise ValueError("Training tokenizer differs from the one that produced these exact saved token IDs")
        batch_size = config["batch_size"]
        steps_per_epoch = math.ceil(len(records) / batch_size)
        model = HFModelConfig(path=local_model, use_remove_padding=False, enable_gradient_checkpointing=True,
                              override_config={"attn_implementation": "sdpa"})
        # Native FSDP2 CPU offload keeps parameters, gradients, and Adam updates
        # on the CPU between GPU computations. Merely moving optimizer state
        # between batches still allocates Adam's moments on the GPU at step().
        engine = FSDPEngineConfig(strategy="fsdp2", use_dynamic_bsz=False, micro_batch_size_per_gpu=1,
                                  offload_policy=config.get("optimizer_offload", True), use_torch_compile=False,
                                  seed=config["seed"])
        optimizer = FSDPOptimizerConfig(lr=config["learning_rate"], total_training_steps=steps_per_epoch * config["epochs"],
                                        weight_decay=config.get("weight_decay", 0.0), clip_grad=config.get("clip_grad", 1.0),
                                        lr_warmup_steps=config.get("lr_warmup_steps", 0),
                                        lr_scheduler_type=config.get("lr_scheduler_type", "constant"))
        worker = TrainingWorker(TrainingWorkerConfig(model_type="language_model", model_config=model,
                                engine_config=engine, optimizer_config=optimizer, checkpoint_config=CheckpointConfig()))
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
        collate = SFTTensorCollator(pad_mode=DatasetPadMode.NO_PADDING)
        for epoch in range(state["epoch"], config["epochs"]):
            order = torch.randperm(len(records), generator=torch.Generator().manual_seed(config["seed"] + epoch)).tolist()
            first_batch = state["batch"] if epoch == state["epoch"] else 0
            for batch_index in range(first_batch, steps_per_epoch):
                selected = [records[i] for i in order[batch_index * batch_size:(batch_index + 1) * batch_size]]
                samples = [record_tensors(r) for r in selected]
                # get_tensordict wraps metadata in NonTensorData itself. Pass
                # the plain list so verl's FLOP counter receives token counts,
                # rather than a second nested NonTensorData wrapper.
                batch = tu.get_tensordict(collate(samples), {"temperature": 1.0, "pad_mode": "no_padding",
                    "global_batch_size": len(selected),
                    "global_token_num": [len(s["input_ids"]) for s in samples], "update_lr_scheduler": True})
                result = worker.train_batch(batch)
                state.update(global_step=state["global_step"] + 1, epoch=epoch, batch=batch_index + 1)
                print(json.dumps({"step": state["global_step"], "metrics": str(tu.get(result, "metrics"))}), flush=True)
                if state["global_step"] % config["save_every"] == 0 or batch_index + 1 == steps_per_epoch:
                    path = output / f"step-{state['global_step']}"
                    worker.save_checkpoint(str(path), global_step=state["global_step"],
                                           max_ckpt_to_keep=config.get("max_checkpoints", 2))
                    save_json(path / "training_state.json", state)
    finally:
        destroy_global_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/sft.json")
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()
    run_training(load_config(args.config), args.resume_from)
