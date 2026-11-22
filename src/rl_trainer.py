"""Train one collected RL round with verl; the driver owns serving and grading.

Each round makes one optimizer update over all of its groups:

    loss = -(1/N) * sum_i sum_{t in policy tokens of i}  w_t * A_i * log pi_theta(y_t | h_t)

A_i is the RLOO advantage of trajectory i within its question's group, and N is
the number of policy tokens in the whole round. Dividing by the round's token
count, rather than by each trajectory's own length, gives every generated token
the same weight, so a trajectory's update does not shrink just because it is long
(Dr. GRPO, Liu et al., 2025; DAPO, Yu et al., 2025).

w_t is a truncated importance weight (TIS; Yao et al., 2025):

    w_t = min(pi_theta(y_t | h_t) / pi_vllm(y_t | h_t), C)        (no gradient through w_t)

where pi_vllm is the raw probability vLLM had when it sampled y_t. Even with the
same weights, vLLM's inference kernels and the trainer's FSDP forward compute
slightly different probabilities; w_t corrects the policy gradient for that
mismatch, and the cap C keeps a rare large ratio from dominating the update.
Rollouts sample at temperature 1 with no top-k/top-p, so pi_vllm is exactly the
sampling distribution.

With one update per round the current and old policies coincide, so a PPO ratio
would be exactly 1 and clipping could never act; none is applied.
"""

import argparse
import math
import os
import platform
import shutil
from importlib.metadata import version
from pathlib import Path

import torch

from data import load_json, read_jsonl, save_json
from rl import load_rl_config, output_paths, owned_checkpoint, round_dir, save_round, schedule
from trainer import export_final_model


def load_round_data(runtime, round_index):
    """The round's packed sequences, checked for shape errors before any weights load."""
    directory = round_dir(runtime, round_index)
    state = load_json(directory / "round.json")
    if state["round"] != round_index or state["phase"] != "train":
        raise ValueError("The requested round is not ready for training")
    rows = read_jsonl(directory / "batch.jsonl")
    if not rows:
        raise ValueError("The round has no training sequences")
    for row in rows:
        ids, mask, logprobs = row["input_ids"], row["loss_mask"], row["rollout_logprobs"]
        # The first position must be unlabeled: the loss shifts weights one place to the left.
        if (not len(ids) == len(mask) == len(logprobs) or len(ids) > runtime["rl"]["max_sequence_tokens"]
                or mask[0] != 0 or not any(mask) or not math.isfinite(row["advantage"])):
            raise ValueError(f"Invalid RL training sequence for {row['group']} sample {row['sample']}")
    return state, rows


def sequence_tensors(row, scale):
    """Per-token weights for one packed sequence.

    pg_weight is A_i / N on the policy's own tokens and 0 on prompt and tool-observation
    tokens, which stay as unlabeled context. rollout_logprob holds vLLM's sampling
    log-probability on the same positions.
    """
    mask = torch.tensor(row["loss_mask"], dtype=torch.float32)
    return {"input_ids": torch.tensor(row["input_ids"], dtype=torch.long),
            "position_ids": torch.arange(len(row["input_ids"])), "loss_mask": mask,
            "pg_weight": mask * (row["advantage"] * scale),
            "rollout_logprob": torch.tensor(row["rollout_logprobs"], dtype=torch.float32) * mask}


def policy_gradient_loss(logp, pg_weight, rollout_logprob, loss_mask, cap):
    """The TIS-weighted policy-gradient surrogate on flat, already aligned tensors.

    Its gradient is -sum_t w_t * pg_weight_t * grad log pi_theta(y_t). The (1 + logp - logp.detach())
    factor equals 1 in value and has gradient grad logp, so the reported value is
    -sum_t w_t * A_t / N: the importance-weighted mean advantage, near 0 because RLOO advantages are
    centered. Clamping the log-ratio at log(C) before exponentiating computes min(ratio, C) without
    overflow.
    """
    detached = logp.detach()
    weight = torch.exp(torch.clamp(detached - rollout_logprob, max=math.log(cap))) * loss_mask
    loss = -(weight * pg_weight * (1 + logp - detached)).sum()
    return loss, weight


def verl_loss(model_output, data, dp_group=None):
    """verl calls this once per microbatch; the 1/N inside pg_weight makes the microbatch losses sum
    to the round's loss, so gradient accumulation gives one correctly normalized update.

    verl predicts token i+1 at position i, so every per-token tensor shifts one place to the left.
    Each sequence starts with an unlabeled prompt token, so the shift never moves a weight across a
    sequence boundary.
    """
    from verl.utils import tensordict_utils as tu

    def flat(tensor):
        return tensor.values() if tensor.is_nested else tensor.reshape(-1)

    logp = flat(model_output["log_probs"])
    weight, rollout, mask = (flat(data[name]).roll(-1).to(logp.device) for name in ("pg_weight", "rollout_logprob", "loss_mask"))
    cap = tu.get(data, "tis_cap")
    loss, tis = policy_gradient_loss(logp, weight, rollout, mask, cap)
    tokens = mask.sum().clamp(min=1)
    log_ratio = (logp.detach() - rollout) * mask
    return loss, {"pg_loss": loss.detach().item(), "tis_weight_mean": (tis.sum() / tokens).item(),
                  "tis_capped_fraction": ((tis >= cap - 1e-6) * mask).sum().div(tokens).item(),
                  "trainer_minus_vllm_logprob": (log_ratio.sum() / tokens).item()}


def make_batch(rows, tis_cap):
    from verl.utils import tensordict_utils as tu
    from verl.utils.dataset.dataset_utils import DatasetPadMode, SFTTensorCollator

    # N: policy tokens in the whole round, shared by every microbatch.
    scale = 1 / sum(sum(row["loss_mask"]) for row in rows)
    samples = [sequence_tensors(row, scale) for row in rows]
    # get_tensordict wraps metadata in NonTensorData itself; pass plain values (as SFT does).
    return tu.get_tensordict(SFTTensorCollator(pad_mode=DatasetPadMode.NO_PADDING)(samples), {
        "temperature": 1.0, "pad_mode": "no_padding", "tis_cap": tis_cap, "global_batch_size": len(rows),
        "global_token_num": [len(row["input_ids"]) for row in rows], "update_lr_scheduler": True})


def make_worker(runtime, model_path, total_steps):
    """Use the same native FSDP2/CPU-offload integration as SFT."""
    from verl.trainer.config import CheckpointConfig
    from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig, TrainingWorkerConfig
    from verl.workers.engine_workers import TrainingWorker

    rl = runtime["rl"]
    model = HFModelConfig(path=str(model_path), use_remove_padding=False, enable_gradient_checkpointing=True,
                          override_config={"attn_implementation": "sdpa"})
    engine = FSDPEngineConfig(strategy="fsdp2", use_dynamic_bsz=False, micro_batch_size_per_gpu=1,
                              offload_policy=rl["optimizer_offload"], use_torch_compile=False, seed=rl["seed"])
    optimizer = FSDPOptimizerConfig(lr=rl["learning_rate"], total_training_steps=total_steps,
                                    weight_decay=rl["weight_decay"], clip_grad=rl["clip_grad"],
                                    lr_warmup_steps=rl["lr_warmup_steps"], lr_scheduler_type=rl["lr_scheduler_type"])
    contents = ["model", "optimizer", "extra"]
    worker = TrainingWorker(TrainingWorkerConfig(model_type="language_model", model_config=model,
                            engine_config=engine, optimizer_config=optimizer,
                            checkpoint_config=CheckpointConfig(save_contents=contents, load_contents=contents)))
    worker.set_loss_fn(verl_loss)
    worker.reset()
    return worker


def run_training(config_path, round_index):
    """Update the policy once on a collected round, then save its optimizer state and export it.

    The optimizer state (fp32 weights + Adam moments, ~100 GB for 8B) goes through disk only
    because each round runs in a new process; it is reloaded by the next round when
    carry_optimizer_state is on. Rerunning a crashed round repeats its single update from the
    previous round's state.
    """
    runtime = load_rl_config(config_path)
    rl = runtime["rl"]
    state, rows = load_round_data(runtime, round_index)
    if platform.system() != "Linux" or not torch.cuda.is_available() or version("verl") != "0.9.1":
        raise ValueError("RL training requires Linux/CUDA and the pinned verl==0.9.1 environment")
    if int(os.environ.get("WORLD_SIZE", 0)) != 1:
        raise ValueError("Launch with torchrun --standalone --nproc-per-node=1")
    os.environ.setdefault("NCCL_NET", "Socket")
    os.environ.setdefault("NCCL_NET_PLUGIN", "none")
    from verl.utils import tensordict_utils as tu
    from verl.utils.distributed import initialize_global_process_group, destroy_global_process_group
    from agent import utc_now

    checkpoints = output_paths(runtime)[1]
    _, rounds = schedule(runtime, load_json(output_paths(runtime)[0] / "run.json")["question_count"])
    torch.cuda.set_device(0)
    torch.manual_seed(rl["seed"] + round_index)
    initialize_global_process_group()
    try:
        torch.distributed.broadcast(torch.zeros(1, device="cuda"), src=0)
        # The learning-rate schedule spans the whole run: one optimizer step per round.
        worker = make_worker(runtime, state["init_policy"], rounds)
        global_step = 0
        if rl["carry_optimizer_state"] and state.get("init_state"):
            if not owned_checkpoint(runtime, state["init_state"], "states"):
                raise ValueError("RL resume state is outside this run's checkpoint directory")
            worker.load_checkpoint(state["init_state"])
            global_step = load_json(Path(state["init_state"]) / "training_state.json")["global_step"]
        result = worker.train_batch(make_batch(rows, rl["tis_cap"]))
        metrics = tu.get(result, "metrics")
        if any(not math.isfinite(float(metrics[key])) for key in ("loss", "grad_norm")):
            raise ValueError("Nonfinite loss/gradient; the update was not committed")
        global_step += 1
        state_path = None
        if rl["carry_optimizer_state"]:
            # Commit the state directory only once model, optimizer, scheduler/RNG and metadata are on disk.
            path = checkpoints / "states" / f"round-{round_index:03d}"
            partial = path.with_name(path.name + ".partial")
            partial.parent.mkdir(parents=True, exist_ok=True)
            for stale in (partial, path):
                if stale.exists():
                    shutil.rmtree(stale)
            worker.save_checkpoint(str(partial), global_step=global_step)
            save_json(partial / "training_state.json", {"round": round_index, "global_step": global_step})
            partial.rename(path)
            state_path = str(path)
        policy = checkpoints / "policies" / f"round-{round_index:03d}"
        policy.parent.mkdir(parents=True, exist_ok=True)
        if policy.exists():
            shutil.rmtree(policy)
        export_final_model(worker.engine.module, state["init_policy"], policy)
        save_json(policy / "rl_export.json", {"round": round_index, "global_step": global_step})
        state.update(phase="done", trained=True, policy_path=str(policy), state_path=state_path,
                     train={"global_step": global_step, "metrics": str(metrics)}, finished_at_utc=utc_now())
        save_round(runtime, state)
    finally:
        destroy_global_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--round", type=int, required=True)
    args = parser.parse_args()
    run_training(args.config.resolve(), args.round)
