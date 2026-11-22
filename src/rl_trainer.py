"""Train one prepared RLOO round with verl; the driver owns serving and grading."""

import argparse
import gc
import json
import math
import os
import platform
import shutil
from importlib.metadata import version
from pathlib import Path

import torch

from data import file_sha256, json_sha256, load_json, read_jsonl, save_json
from rl import load_rl_config, output_paths, owned_checkpoint, rloo_advantages, round_dir, save_round, schedule, sft_paths
from trainer import export_final_model


def load_round_data(runtime, round_index):
    """Verify the immutable group/sequence export before loading any weights."""
    directory = round_dir(runtime, round_index)
    state = load_json(directory / "round.json")
    run = load_json(output_paths(runtime)[0] / "run.json")
    if run["runtime_sha256"] != json_sha256(runtime):
        raise ValueError("RL settings changed since the round was collected")
    if state["round"] != round_index or state["phase"] != "train":
        raise ValueError("The requested round is not ready for training")
    for filename, field in (("batch.jsonl", "batch_sha256"), ("groups.json", "groups_sha256")):
        if file_sha256(directory / filename) != state["batch"][field]:
            raise ValueError(f"Prepared RL {filename} changed")
    rows = read_jsonl(directory / "batch.jsonl")
    groups = {g["key"]: g for g in load_json(directory / "groups.json") if "advantages" in g}
    if not rows or len(rows) != state["batch"]["sequences"] or len(groups) != state["batch"]["groups_used"]:
        raise ValueError("Invalid RL sequence/group counts")
    for row in rows:
        ids, mask = row["input_ids"], row["loss_mask"]
        group = groups[row["group"]]
        member = row["member"]
        if (not ids or len(ids) != len(mask) or len(ids) > runtime["rl"]["max_sequence_tokens"]
                or mask[0] != 0 or not any(mask) or any(x not in (0, 1) for x in mask)
                or any(type(x) is not int or x < 0 for x in ids)
                or type(member) is not int or not 0 <= member < len(group["rewards"])
                or row["kind"] != group["kinds"][member]
                or row["advantage"] != group["advantages"][member]
                or not math.isfinite(row["advantage"])):
            raise ValueError("Invalid RL token masks or group membership")
    return state, rows, groups


def sequence_tensors(row, gradient=0.0, value=0.0):
    """Label only suffix actions, including reasoning and tool-call tokens.

    The prefix and all tool observations remain conditioning input. A suffix
    may span several rows; its gradient coefficient is shared across every
    response token, rather than dividing by its row or token count.
    """
    mask = torch.tensor(row["loss_mask"], dtype=torch.float32)
    return {"input_ids": torch.tensor(row["input_ids"], dtype=torch.long),
            "position_ids": torch.arange(len(row["input_ids"])), "loss_mask": mask,
            "rloo_gradient": mask * gradient, "rloo_value": mask * value}


def verl_loss(model_output, data, dp_group=None):
    """Accumulate the exact sequence-surrogate gradient one packed row at a time.

    The no-grad scoring pass sums log probabilities over the WHOLE trajectory
    before calculating its ratio, clipping decision and gradient coefficient.
    At those same weights, d min(r*A, clip(r)*A) / d log(pi) is either r*A
    or zero. Holding this coefficient fixed during gradient accumulation gives
    the same gradient as retaining every turn's graph simultaneously, with one
    optimizer step after all rows. The value term reports the actual clipped
    objective; (logp - stop_gradient(logp)) changes only its gradient.

    verl predicts token i+1 at position i. Shift both weights by one position;
    the first token of every sequence is masked, so sequence boundaries cannot
    create cross-sequence targets. No teacher-specific loss is introduced.
    """
    logp = model_output["log_probs"]
    logp = logp.values() if logp.is_nested else logp.reshape(-1)
    gradient, value = data["rloo_gradient"], data["rloo_value"]
    gradient = gradient.values() if gradient.is_nested else gradient.reshape(-1)
    value = value.values() if value.is_nested else value.reshape(-1)
    loss = ((logp - logp.detach()) * gradient.roll(-1).to(logp.device)
            + value.roll(-1).to(logp.device)).sum()
    return loss, {"rloo_loss": loss.detach().item()}


def make_batch(rows, coefficients=None, token_counts=None):
    from verl.utils import tensordict_utils as tu
    from verl.utils.dataset.dataset_utils import DatasetPadMode, SFTTensorCollator

    samples = []
    for row in rows:
        key = (row["group"], row["member"])
        gradient, value = coefficients[key] if coefficients is not None else (0.0, 0.0)
        samples.append(sequence_tensors(row, gradient, value / token_counts[key] if value else 0.0))
    return tu.get_tensordict(SFTTensorCollator(pad_mode=DatasetPadMode.NO_PADDING)(samples), {
        "temperature": 1.0, "pad_mode": "no_padding", "compute_loss": False,
        "global_token_num": [len(row["input_ids"]) for row in rows], "update_lr_scheduler": True})


def score_rows(worker, rows):
    """Return raw-model suffix log-likelihoods, using exact saved histories.

    All members, including the saved successful branch, are scored under the
    round's initial student for the proximal denominator. This is the chosen
    mixed-data surrogate, not a claim of correcting its historical behavior
    distribution or its success filter. Sampling temperature/top-k/top-p remain
    collection choices; old/current scores both use the raw model at T=1.
    """
    scores = []
    for row in rows:
        output = worker.infer_batch(make_batch([row]))
        logp = output["log_probs"]
        logp = logp.values() if logp.is_nested else logp.reshape(-1)
        mask = torch.tensor(row["loss_mask"], dtype=torch.bool).roll(-1)
        selected = logp.cpu()[mask]
        if not torch.isfinite(selected).all():
            raise ValueError("Nonfinite RL policy log probabilities")
        scores.append(selected.double().sum().item())
    return scores


def member_totals(rows, scores, groups):
    """Combine packed fragments before applying any trajectory-level operation."""
    totals = {(key, i): 0.0 for key, group in groups.items() for i in range(len(group["rewards"]))}
    for row, score in zip(rows, scores):
        totals[(row["group"], row["member"])] += score
    return totals


def objective_coefficients(rows, groups, old_scores, current_scores, reference_scores, rl):
    """Equal group/member averaging with a sequence-level clipped RLOO ratio.

    Optional KL is the standard detached sequence reward penalty relative to
    frozen SFT: r = task_reward - beta * (log pi_old - log pi_SFT). Its RLOO
    baseline is recomputed on those shaped rewards. Default beta=0 retains the
    existing correctness + format reward exactly. No length normalization or
    reward-standard-deviation normalization is applied.
    """
    old = member_totals(rows, old_scores, groups)
    current = member_totals(rows, current_scores, groups)
    reference = member_totals(rows, reference_scores, groups)
    coefficients, clipped, objective, mean_kl = {}, [], 0.0, 0.0
    for key, group in groups.items():
        size = len(group["rewards"])
        weight = 1 / (len(groups) * size)
        kls = [old[(key, i)] - reference[(key, i)] for i in range(size)] if rl["kl_coef"] else [0.0] * size
        advantages = rloo_advantages([r - rl["kl_coef"] * kl for r, kl in zip(group["rewards"], kls)])
        for i, advantage in enumerate(advantages):
            delta = current[(key, i)] - old[(key, i)]
            if not math.isfinite(delta) or delta > 80:
                raise ValueError("Trajectory ratio overflow; reduce learning_rate or updates_per_round")
            ratio = math.exp(delta)
            limited = min(max(ratio, 1 - rl["clip_ratio"]), 1 + rl["clip_ratio"])
            active = ratio <= 1 + rl["clip_ratio"] if advantage >= 0 else ratio >= 1 - rl["clip_ratio"]
            value = -min(ratio * advantage, limited * advantage) * weight
            gradient = -advantage * ratio * weight if active else 0.0
            if not math.isfinite(value) or not math.isfinite(gradient):
                raise ValueError("Nonfinite RLOO objective")
            coefficients[(key, i)] = (gradient, value)
            clipped.append(not active)
            objective += value
            mean_kl += weight * kls[i]
    return coefficients, {"objective": objective, "clip_fraction": sum(clipped) / len(clipped),
                          "mean_sequence_kl": mean_kl}


def make_worker(runtime, model_path, total_steps, forward_only=False):
    """Use the same native FSDP2/CPU-offload integration as SFT."""
    from verl.trainer.config import CheckpointConfig
    from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig, TrainingWorkerConfig
    from verl.workers.engine_workers import TrainingWorker

    rl = runtime["rl"]
    model = HFModelConfig(path=str(model_path), use_remove_padding=False, enable_gradient_checkpointing=True,
                          override_config={"attn_implementation": "sdpa"})
    engine = FSDPEngineConfig(strategy="fsdp2", forward_only=forward_only, use_dynamic_bsz=False,
                             micro_batch_size_per_gpu=1, infer_micro_batch_size_per_gpu=1,
                             offload_policy=rl.get("optimizer_offload", True), use_torch_compile=False, seed=rl["seed"])
    optimizer = FSDPOptimizerConfig(lr=rl["learning_rate"], total_training_steps=total_steps,
                                   weight_decay=rl["weight_decay"], clip_grad=rl["clip_grad"],
                                   lr_warmup_steps=rl.get("lr_warmup_steps", 0),
                                   lr_scheduler_type=rl.get("lr_scheduler_type", "constant"))
    contents = ["model", "optimizer", "extra"]
    worker = TrainingWorker(TrainingWorkerConfig(model_type="language_model", model_config=model,
                            engine_config=engine, optimizer_config=optimizer,
                            checkpoint_config=CheckpointConfig(save_contents=contents, load_contents=contents)))
    worker.set_loss_fn(verl_loss)
    worker.reset()
    return worker


def run_training(config_path, round_index):
    """Score, update, checkpoint and export exactly one collected round.

    Each train_batch is one logical update over all groups in the round. verl
    streams one packed sequence through the GPU at a time and accumulates its
    gradient. Scores are cached before the first update, so crash recovery never
    accidentally replaces the frozen old policy with partially updated weights.
    """
    runtime = load_rl_config(config_path)
    rl = runtime["rl"]
    state, rows, groups = load_round_data(runtime, round_index)
    if platform.system() != "Linux" or not torch.cuda.is_available() or version("verl") != "0.9.1":
        raise ValueError("RL training requires Linux/CUDA and the pinned verl==0.9.1 environment")
    if int(os.environ.get("WORLD_SIZE", 0)) != 1:
        raise ValueError("Launch with torchrun --standalone --nproc-per-node=1")
    os.environ.setdefault("NCCL_NET", "Socket")
    os.environ.setdefault("NCCL_NET_PLUGIN", "none")
    from verl.utils import tensordict_utils as tu
    from verl.utils.distributed import initialize_global_process_group, destroy_global_process_group

    directory = round_dir(runtime, round_index)
    checkpoints = output_paths(runtime)[1]
    cache_path = directory / "scores.json"
    identity = {"runtime_sha256": json_sha256(runtime), "batch_sha256": state["batch"]["batch_sha256"],
                "groups_sha256": state["batch"]["groups_sha256"], "round": round_index}
    progress = state.get("train_progress")
    if progress and not cache_path.is_file():
        raise ValueError("Missing frozen old-policy scores for a partially trained round")
    cache = load_json(cache_path) if cache_path.is_file() else None
    if cache and (cache["identity"] != identity or len(cache["old"]) != len(rows)
                  or len(cache["reference"]) != len(rows)
                  or not all(math.isfinite(x) for x in cache["old"] + cache["reference"])):
        raise ValueError("RL score cache differs from this round")
    prompt_count = load_json(output_paths(runtime)[0] / "run.json")["prompt_count"]
    _, rounds = schedule(runtime, prompt_count)
    total_steps = (rounds if rl["carry_optimizer_state"] else 1) * rl["updates_per_round"]
    torch.cuda.set_device(0)
    torch.manual_seed(rl["seed"] + round_index)
    initialize_global_process_group()
    try:
        torch.distributed.broadcast(torch.zeros(1, device="cuda"), src=0)
        reference = [0.0] * len(rows)
        if cache is None and rl["kl_coef"]:
            # Load the SFT anchor first and release it before loading the actor.
            # The frozen reference never occupies the GPU alongside the actor.
            worker = make_worker(runtime, sft_paths(runtime)[1], total_steps, forward_only=True)
            reference = score_rows(worker, rows)
            del worker
            gc.collect()
            torch.cuda.empty_cache()
        worker = make_worker(runtime, state["init_policy"], total_steps)
        resume = progress["state_path"] if progress else state.get("init_state") if rl["carry_optimizer_state"] else None
        global_step = 0
        if resume:
            if not owned_checkpoint(runtime, resume, "states"):
                raise ValueError("RL resume state is outside this run's checkpoint directory")
            saved = load_json(Path(resume) / "training_state.json")
            if saved["runtime_sha256"] != identity["runtime_sha256"]:
                raise ValueError("RL optimizer checkpoint settings changed")
            if progress and any(saved[k] != identity[k] for k in identity):
                raise ValueError("RL recovery checkpoint belongs to a different batch")
            if progress and saved["updates"] != progress["updates"]:
                raise ValueError("RL checkpoint/update counter mismatch")
            worker.load_checkpoint(str(resume))
            global_step = saved["global_step"]
        if cache is None:
            cache = {"identity": identity, "old": score_rows(worker, rows), "reference": reference}
            save_json(cache_path, cache)
        completed = progress["updates"] if progress else 0
        token_counts = member_totals(rows, [sum(row["loss_mask"]) for row in rows], groups)
        metrics = progress.get("metrics", {}) if progress else {}
        for update in range(completed, rl["updates_per_round"]):
            current = cache["old"] if update == 0 else score_rows(worker, rows)
            coefficients, metrics = objective_coefficients(rows, groups, cache["old"], current, cache["reference"], rl)
            result = worker.train_batch(make_batch(rows, coefficients, token_counts))
            engine_metrics = tu.get(result, "metrics")
            if any(not math.isfinite(float(engine_metrics[key])) for key in ("loss", "grad_norm")):
                raise ValueError("Nonfinite loss/gradient; the update was not committed")
            metrics["engine"] = str(engine_metrics)
            global_step += 1
            print(json.dumps({"round": round_index, "update": update + 1, "metrics": metrics}), flush=True)
            # Save to a partial directory and commit its pointer only after the
            # model, optimizer, scheduler/RNG and metadata are all on disk.
            path = checkpoints / "states" / f"round-{round_index:03d}-update-{update + 1}"
            partial = path.with_name(path.name + ".partial")
            partial.parent.mkdir(parents=True, exist_ok=True)
            if partial.exists():
                shutil.rmtree(partial)
            worker.save_checkpoint(str(partial), global_step=global_step)
            save_json(partial / "training_state.json", {**identity, "updates": update + 1, "global_step": global_step})
            if path.exists():
                shutil.rmtree(path)
            partial.rename(path)
            previous = progress["state_path"] if progress else None
            progress = {"updates": update + 1, "global_step": global_step, "state_path": str(path), "metrics": metrics}
            state["train_progress"] = progress
            save_round(runtime, state)
            if previous and not rl["keep_resume_checkpoints"] and owned_checkpoint(runtime, previous, "states"):
                shutil.rmtree(previous)
        policy = checkpoints / "policies" / f"round-{round_index:03d}"
        policy.parent.mkdir(parents=True, exist_ok=True)
        if policy.exists():
            shutil.rmtree(policy)
        export_final_model(worker.engine.module, state["init_policy"], policy)
        save_json(policy / "rl_export.json", {**identity, "updates": rl["updates_per_round"], "global_step": global_step})
        from agent import utc_now

        state.update(phase="done", trained=True, policy_path=str(policy), state_path=progress["state_path"],
                     train={"updates": rl["updates_per_round"], "global_step": global_step, "metrics": metrics},
                     finished_at_utc=utc_now())
        save_round(runtime, state)
    finally:
        destroy_global_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    args = parser.parse_args()
    run_training(args.config.resolve(), args.round)
