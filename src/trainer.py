"""Explicit opt-in verl engine scaffold for masked steering and replay losses.

The default invocation only prints a plan. No rollout collection or training is
started by importing this module. Fresh online OPD/GRPO collection is a separate
future integration; historical pilot artifacts are always labeled offline replay.
"""

import argparse
import json
import math
import os
import platform
from functools import partial
from importlib.metadata import version
from pathlib import Path

import torch

from data import file_sha256, json_sha256, load_json, read_jsonl, save_json, save_provenance
from main import environment_info
from training import ROOT, training_plan


def record_tensors(record, config, group_advantages=None):
    """Keep full context, but label only chosen assistant-generated targets.

    Action-only supervision masks the teacher's reasoning rather than deleting
    it from the causal context. Full-turn supervision includes the entire saved
    teacher generation, including every reasoning and tool-call token.
    """
    prompt, response = record["prompt_token_ids"], record["response_token_ids"]
    size, prefix = len(response), len(prompt)
    mask = record["response_mask"]
    is_teacher = record["kind"] == "teacher"
    if is_teacher and config.get("teacher_target", "full_turn") == "action_only":
        mask = record["action_mask"]
    teacher_mask = mask if is_teacher else [0] * size
    kd_mask = mask if record["kind"] == "student" and record["teacher_logprobs"] is not None else [0] * size
    trust = record.get("turn_metrics", {}).get("w_s", 1) if config.get("prefix_trusted_kd", False) else 1
    rescue_weight = record.get("validation", {}).get("rescue_rate", 1) if config.get("weight_steering_by_rescue_rate", False) else 1
    advantage = (group_advantages or {}).get((record["source"]["question_id"], record["source"].get("group_attempt", record["source"]["attempt"])), 0)
    values = {
        "input_ids": torch.tensor(prompt + response, dtype=torch.long),
        "position_ids": torch.arange(prefix + size),
        "loss_mask": torch.tensor([0] * prefix + mask, dtype=torch.float32),
        "steer_weight": torch.tensor([0] * prefix + [m * rescue_weight / max(sum(teacher_mask), 1) for m in teacher_mask]),
        "kd_weight": torch.tensor([0] * prefix + [m * trust for m in kd_mask]),
        "rl_mask": torch.tensor([0] * prefix + (mask if record["kind"] == "student" else [0] * size)),
        "behavior_lp": torch.tensor([0] * prefix + record["behavior_logprobs"], dtype=torch.float32),
        "teacher_lp": torch.tensor([0] * prefix + (record["teacher_logprobs"] or [0] * size), dtype=torch.float32),
        "outcome_advantage": torch.tensor([0] * prefix + [advantage] * size, dtype=torch.float32),
    }
    return values


def sampled_teacher_advantage(teacher_logprob, behavior_logprob):
    """Detached k1 reward for a PG surrogate, not a full-vocabulary KL tensor."""
    return (teacher_logprob - behavior_logprob).detach()


def steering_nll(logprob, weights, denominator):
    """Length-normalized teacher NLL; weights are zero on every prompt token."""
    return -(logprob * weights).sum() / max(float(denominator), 1)


def batch_normalizers(records, samples):
    """Normalize by target counts before applying trust or rescue weights.

    Prefix trust scales the KD objective; it must not also scale its denominator.
    Dividing by trusted token mass would cancel trust for a one-turn batch. Keep
    these full-batch counts unchanged across verl's gradient microbatches.
    """
    return {
        "steering_nll": sum(r["kind"] == "teacher" for r in records),
        "reverse_kl_pg": sum(s["loss_mask"].sum().item() for r, s in zip(records, samples)
                             if r["kind"] == "student" and r["teacher_logprobs"] is not None),
        "grpo": sum(s["rl_mask"].sum().item() for s in samples),
    }


def verl_loss(config, actor_config, model_output, data, dp_group=None):
    """Use verl's PPO surrogate; our boundary adds masks and steering NLL only.

    verl's engine predicts token i+1 at position i. Shift all labels one place,
    including cached log probabilities. The first token of each packed sequence
    is a masked prompt token, so the cross-sequence roll contributes zero loss.
    Full-mini-batch normalizers are retained across gradient microbatches.
    """
    from verl.trainer.ppo.core_algos import get_policy_loss_fn
    from verl.utils import tensordict_utils as tu

    if tu.get(data, "dp_size", default=1) != 1:
        raise ValueError("This initial replay scaffold supports one training GPU; distributed objective normalization needs validation")
    def flat(tensor):
        return tensor.values() if tensor.is_nested else tensor.reshape(-1)

    new_lp = flat(model_output["log_probs"])
    fields = {key: torch.roll(flat(data[key]), -1, 0).to(new_lp.device)
              for key in ("steer_weight", "kd_weight", "rl_mask", "behavior_lp", "teacher_lp", "outcome_advantage")}
    norms = tu.get(data, "objective_normalizers")
    coefficients = config["objective"]
    loss = new_lp.sum() * 0
    metrics = {}
    if coefficients["steering_nll"]:
        term = steering_nll(new_lp, fields["steer_weight"], norms["steering_nll"])
        loss = loss + coefficients["steering_nll"] * term
        metrics["steering_nll"] = term.detach().item()
    for name, mask, advantages in (
        ("reverse_kl_pg", fields["kd_weight"], sampled_teacher_advantage(fields["teacher_lp"], fields["behavior_lp"])),
        ("grpo", fields["rl_mask"], fields["outcome_advantage"].detach()),
    ):
        if not coefficients[name] or not mask.any():
            continue
        actor_config.global_batch_info.update(dp_size=1, batch_num_tokens=norms[name], global_batch_size=1, loss_scale_factor=None)
        term, _ = get_policy_loss_fn("vanilla")(
            old_log_prob=fields["behavior_lp"].unsqueeze(0), log_prob=new_lp.unsqueeze(0),
            advantages=advantages.unsqueeze(0), response_mask=mask.unsqueeze(0),
            loss_agg_mode="token-mean", config=actor_config,
        )
        loss = loss + coefficients[name] * term
        metrics[name] = term.detach().item()
    return loss, metrics


def run_training(config, directory, output, resume_from=None):
    """Delegate model/optimizer, sharding, clipping, and checkpoints to verl.

    No teacher model or web tools are loaded by this replay driver. GPU execution
    must be explicitly requested and is not implied by preparing a dataset/plan.
    """
    plan = training_plan(config, directory)
    if platform.system() != "Linux" or not torch.cuda.is_available():
        raise ValueError("Execution requires the Linux/CUDA environment in requirements-gpu.txt")
    if version("verl") != "0.9.1":
        raise ValueError("This engine integration targets verl==0.9.1")
    if int(os.environ.get("WORLD_SIZE", 1)) != 1:
        raise ValueError("Use torchrun --standalone --nproc-per-node=1 for the initial scaffold")
    from huggingface_hub import snapshot_download
    from tensordict.tensorclass import NonTensorData
    from verl.trainer.config import CheckpointConfig
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
    from verl.utils import tensordict_utils as tu
    from verl.utils.dataset.dataset_utils import DatasetPadMode, SFTTensorCollator
    from verl.utils.distributed import initialize_global_process_group, destroy_global_process_group
    from verl.utils.profiler import ProfilerConfig
    from verl.workers.config import ActorConfig, FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
    from verl.workers.engine_workers import TrainingWorker, TrainingWorkerConfig

    manifest = load_json(Path(directory) / "manifest.json")
    records = read_jsonl(Path(directory) / "turns.jsonl")
    weights = config["objective"]
    records = [r for r in records if (r["kind"] == "teacher" and weights["steering_nll"])
               or (r["kind"] == "student" and (weights["grpo"] or weights["reverse_kl_pg"] and r["teacher_logprobs"] is not None))]
    if not records:
        raise ValueError("No records match the enabled objective")
    limit = config["max_sequence_tokens"]
    if any(len(r["prompt_token_ids"]) + len(r["response_token_ids"]) > limit for r in records):
        raise ValueError("A saved sequence exceeds max_sequence_tokens; truncation would change its context")
    output = Path(output).resolve()
    if resume_from is None:
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "config.json", config)
        save_json(output / "plan.json", plan)
        environment = environment_info("training")
        save_json(output / "environment.json", environment)
        save_provenance(output, environment)
    state = {"global_step": 0, "epoch": 0, "batch": 0, "config_sha256": json_sha256(config), "data_sha256": manifest["turns_sha256"]}
    if resume_from:
        previous = load_json(Path(resume_from) / "training_state.json")
        if any(previous[k] != state[k] for k in ("config_sha256", "data_sha256")):
            raise ValueError("Resume configuration or data changed")
        state = previous
    models = manifest["student"]
    local_model = snapshot_download(repo_id=models["student"], revision=models["student_revision"])
    if file_sha256(Path(local_model) / "tokenizer.json") != manifest["tokenizer_sha256"]:
        raise ValueError("Training tokenizer differs from the one that produced these exact saved token IDs")
    torch.cuda.set_device(0)
    initialize_global_process_group()
    try:
        batch_size = config["batch_size"]
        steps_per_epoch = math.ceil(len(records) / batch_size)
        model = HFModelConfig(path=local_model, use_remove_padding=False, enable_gradient_checkpointing=True,
                              override_config={"attn_implementation": "sdpa"})
        engine = FSDPEngineConfig(strategy="fsdp2", use_dynamic_bsz=False, micro_batch_size_per_gpu=1,
                                  optimizer_offload=config.get("optimizer_offload", True), use_torch_compile=False)
        optimizer = FSDPOptimizerConfig(lr=config["learning_rate"], total_training_steps=steps_per_epoch * config["epochs"])
        worker = TrainingWorker(TrainingWorkerConfig(model_type="language_model", model_config=model,
                                engine_config=engine, optimizer_config=optimizer, checkpoint_config=CheckpointConfig(), profiler_config=ProfilerConfig()))
        actor = ActorConfig(strategy="fsdp2", ppo_micro_batch_size_per_gpu=1,
                            clip_ratio=config["clip_ratio"], clip_ratio_low=config["clip_ratio"], clip_ratio_high=config["clip_ratio"])
        worker.set_loss_fn(partial(verl_loss, config, actor))
        worker.reset()
        if resume_from:
            worker.load_checkpoint(str(Path(resume_from).resolve()))
        group_advantages = {}
        if weights["grpo"]:
            import numpy as np
            members = [(qid, attempt) for qid, attempts in manifest["groups"].items() for attempt in attempts]
            rewards = torch.tensor([[a["reward"]] for _, a in members])
            advantages, _ = compute_grpo_outcome_advantage(rewards, torch.ones_like(rewards), np.array([q for q, _ in members]))
            group_advantages = {(q, a["attempt"]): advantages[i, 0].item() for i, (q, a) in enumerate(members)}
        collate = SFTTensorCollator(pad_mode=DatasetPadMode.NO_PADDING)
        for epoch in range(state["epoch"], config["epochs"]):
            order = torch.randperm(len(records), generator=torch.Generator().manual_seed(config["seed"] + epoch)).tolist()
            first_batch = state["batch"] if epoch == state["epoch"] else 0
            for batch_index in range(first_batch, steps_per_epoch):
                selected = [records[i] for i in order[batch_index * batch_size:(batch_index + 1) * batch_size]]
                samples = [record_tensors(r, config, group_advantages) for r in selected]
                norms = batch_normalizers(selected, samples)
                batch = tu.get_tensordict(collate(samples), {"temperature": 1.0, "pad_mode": "no_padding",
                    "global_batch_size": len(selected), "objective_normalizers": norms,
                    "global_token_num": NonTensorData([len(s["input_ids"]) for s in samples]), "update_lr_scheduler": True})
                result = worker.train_batch(batch)
                state.update(global_step=state["global_step"] + 1, epoch=epoch, batch=batch_index + 1)
                print(json.dumps({"step": state["global_step"], "metrics": str(tu.get(result, "metrics"))}), flush=True)
                if state["global_step"] % config["save_every"] == 0 or batch_index + 1 == steps_per_epoch:
                    path = output / f"step-{state['global_step']}"
                    worker.save_checkpoint(str(path), global_step=state["global_step"])
                    save_json(path / "training_state.json", state)
    finally:
        destroy_global_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training.json")
    parser.add_argument("--run", type=Path, required=True, help="Prepared training-data directory")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--execute", action="store_true", help="Explicitly start GPU training; omitted by default")
    args = parser.parse_args()
    settings = load_json(args.config)
    if not args.execute:
        print(json.dumps(training_plan(settings, args.run), indent=2))
    elif args.output is None:
        parser.error("--execute requires --output")
    else:
        run_training(settings, args.run, args.output, args.resume_from)
