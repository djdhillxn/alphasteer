# alphasteer

Training deep search agents through teacher steering (CS 769, UW–Madison). A Qwen3-8B student
answers multi-hop questions with dense corpus search and embedding-ranked excerpts from a SQLite
page store. On a failed trajectory, a Qwen3-32B teacher rewrites one turn and the student finishes
from there. Teacher turns that lead to a correct answer become SFT data. Questions and their 500K-page
corpus come from OpenResearcher. The launch evaluates on BrowseComp-Plus entirely offline.

## Setup

```bash
conda create -n alphasteer python=3.12 pip -y
conda activate alphasteer
python -m pip install -r requirements.txt        # laptop: corpora, data, explorer, dry runs, verl checks (CPU)
python -m pip install -r requirements-gpu.txt    # Linux GPU VM: vLLM, PyTorch, verl
# On each GPU host, apply once after installing the pinned wheel and before starting servers.
patch -p1 -d "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" < patches/vllm-0.24.0-prompt-support.patch
```

GPU work needs a Linux machine with an NVIDIA GPU and CUDA 12.9 (`requirements-gpu.txt` pins the
CUDA 12.9 builds of PyTorch and vLLM). Everything runs on one RTX PRO 6000 (96 GB).

## Data and offline corpora

Prepare the questions, page stores, and dense indexes once on retained storage. An optional
`HF_TOKEN` raises Hub download rate limits.

```bash
python src/main.py download --dataset openresearcher
python src/main.py download --dataset browsecomp_plus
python src/main.py download-corpus --corpus openresearcher
python src/main.py index-corpus --corpus openresearcher           # one-time 4B encoding on the GPU
python src/main.py download-corpus --corpus browsecomp_plus
python src/main.py index-corpus --corpus browsecomp_plus          # imports the published 8B vectors
```

Reuse prepared page stores and matching indexes. Rebuilding a page store also replaces its index.
See [DATASETS.md](DATASETS.md) for source pins and the disjoint collection, pilot, and RL slices.

## Checks

`collect`, `evaluate`, and `rl` start and stop their own servers. The checks run against servers
started by hand, each in its own terminal:

```bash
python src/main.py serve-embedder
python src/main.py serve-corpus --corpus openresearcher
python src/main.py check-tools --output runs/tools-check        # one search and one browse
# stop both, then
python src/main.py serve-teacher
python src/main.py check-steering                              # 40 teacher scores against teacher forcing
```

## Collect: baseline → grade → steer

`collect` keeps the embedder and corpus server up while the BF16 student and FP8 teacher/grader
take turns on one GPU. Every vLLM server (and RL's rollout engine) keeps an FP8 KV cache on vLLM's
Triton attention backend; weights and activations keep their own precision. It collects 1,000 student baselines and steers the failed trajectories.

```bash
python src/main.py collect --output runs/openresearcher-8b
python src/main.py summary --run runs/openresearcher-8b-steering
```

The teacher scores the student's saved top-20 token support to select the intervention turn, then
rewrites it and runs its tool calls. The student continues four times from that state and the grader
checks every answer. The teacher turn is accepted when a continuation is correct and its prompt kept
the teacher's tool calls and observations. After an interruption, rerun `collect` with the same
output to advance the unfinished phases.

For the pilot, use `--offset 1000 --limit 40 --output runs/pilot-openresearcher-8b`.

| Budget | Collection default |
| --- | ---: |
| Per turn / total generated tokens | 8,192 / 24,576 |
| Conversation / server context | 32,768 / 36,864 |
| vLLM scheduler batch tokens | 8,192 |
| Tool calls / assistant turns | 40 / 64 |

## Supervised fine-tuning

Two matched arms ([configs/sft.json](configs/sft.json)) train on the same rescued branches. Run them
after collection has released the GPU.

| Arm | Kind | Trains on |
| --- | --- | --- |
| `sft-intervention` | `accepted_teacher_turns` | each accepted teacher turn, in the student's exact context |
| `sft-dense` | `rescued_branches` | every assistant turn of the same rescued branches |

```bash
python src/main.py prepare-sft                                  # both arms -> runs/openresearcher-8b-<arm>/
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 src/sft.py --arm sft-intervention
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 src/sft.py --arm sft-dense    # last, if time allows
```

Each run writes `metrics.jsonl` and `final/` (bf16 Hugging Face export, 16 GB) under
`checkpoints/openresearcher-8b-<arm>/`. For the SFT smoke run, pass `--config configs/sft_smoke.json`
to `prepare-sft` and to `src/sft.py`, with `--arm sft-smoke` and `--arm sft-dense-smoke`.

## Explorer

```bash
python src/main.py explore            # http://127.0.0.1:8765, reads runs/
```

## RL

The RL launcher starts the teacher/grader, embedder, and corpus services alongside verl on one GPU.
It starts from intervention SFT and reads the 1,280-question pool in order, 64 questions a step,
with three on-policy rollouts per question. In an all-fail group, one failed rollout is steered:
the teacher writes one turn at its drift onset, and two student continuations follow.

```bash
python src/main.py check-rl
python src/main.py prepare-rl
python src/main.py rl trainer.experiment_name=smoke-mixed-rloo trainer.total_training_steps=2 \
  data.train_batch_size=4 actor_rollout_ref.actor.ppo_mini_batch_size=4 alphasteer.mixed_rloo.verify_scoring=true
python src/main.py rl                                          # or alphasteer.max_hours=16
```

The smoke run passes when `steered/skipped_model_contract` stays 0, `runs/smoke-mixed-rloo/steered/`
holds at least one steered group, and the policy is saved under `checkpoints/smoke-mixed-rloo/`
(delete it afterwards: 33 GB).

The run saves the policy (model weights only) once, after its last step. That is the last step that
fits in `alphasteer.max_hours` (12 by default, counted from start-up), or the end of the pool. To end
it earlier, `touch checkpoints/openresearcher-8b-mixed-rloo/STOP`: the current step finishes, and
the policy is saved. `stopped.json` beside the checkpoint records the reason, the steps, and the hours.

## Evaluation

Each selected row runs two draws on all 830 BrowseComp-Plus questions. The evaluation launcher
starts each selected student and grades its outputs with the shared FP8 grader. Reports from
`runs/eval` include Avg@2, Pass@2, paired comparisons, and the 780 questions outside `dev50`.

```bash
python src/main.py evaluate --model qwen3-8b,sft-intervention,rl-mixed-rloo --set browsecomp-plus
python src/main.py eval-report
python src/main.py eval-audit
```

Pass a single name to `--model` to run one row, `--dry-run` to inspect the plan, or
`--set browsecomp-plus-dev` for 50 questions with one draw.

## Figures

```bash
python src/main.py figures
```

Writes CSVs and worked-example macros into `../the_final_countdown/figures/data/`.

## Runs and provenance

Every stage folder records `config.json`, `run.json`, and `provenance.json` (Git commit, diff,
packages, GPUs, model identities, and offline `corpus_sha256`).
