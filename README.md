# alphasteer

Training deep search agents through teacher steering (CS 769, UW–Madison). A Qwen3-8B student
answers multi-hop questions with two offline web tools: `search` (local Tantivy BM25 over a static
corpus) and `browse` (local SQLite page store + deterministic Okapi BM25 passage extraction). On a
failed trajectory, a Qwen3-32B teacher rewrites one turn, the student finishes from there, and
teacher turns that lead to a correct answer become SFT data. Training questions and their 500K-page
corpus come from OpenResearcher; BrowseComp-Plus, DR-Tulu2-Finance, and FRAMES (over offline English
Wikipedia) are for evaluation. Zero external search, scraping, or reader API keys are required.

## Setup

```bash
conda create -n alphasteer python=3.12 pip -y
conda activate alphasteer
python -m pip install -r requirements.txt        # laptop: corpora, data, explorer, dry runs, verl checks (CPU)
python -m pip install -r requirements-gpu.txt    # Linux GPU VM: vLLM, PyTorch, verl
# On each GPU host, apply once after installing the pinned wheel and before starting servers.
patch -p1 -d "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" < patches/vllm-0.24.0-prompt-support.patch
```

GPU work needs a Linux machine with NVIDIA GPUs and CUDA 12.9 (`requirements-gpu.txt` pins the
CUDA 12.9 builds of PyTorch and vLLM).

## Data and offline corpora

Prepare the question splits and their offline BM25 corpora once on retained storage (all public on
Hugging Face; an optional `HF_TOKEN` raises Hub download rate limits):

```bash
python src/main.py download --dataset openresearcher
python src/main.py download --dataset browsecomp_plus
python src/main.py download --dataset dr_tulu2_finance
python src/main.py download --dataset frames
python src/main.py inspect --dataset openresearcher --index 0 --count 2

python src/main.py download-corpus --corpus openresearcher      # 500,000 docs (all gold + FineWeb distractors)
python src/main.py download-corpus --corpus browsecomp_plus     # 100,195 docs
python src/main.py download-corpus --corpus dr_tulu2_finance    # 3,939 SEC/financial docs
python src/main.py download-corpus --corpus wikipedia_en        # 6,407,814 English Wikipedia articles (FRAMES)
```

For quick laptop smoke checks, pass `--max-docs 5000` to `download-corpus`. With `serve-corpus`
running in another terminal, verify search and browse end to end:

```bash
python src/main.py serve-corpus                                 # http://127.0.0.1:8008, CPU only
python src/main.py check-tools --output runs/tools-check        # one search + browse against openresearcher
```

Source pins, decontamination rules, and disjoint SFT/RL slices (`0–999` vs `1,020–2,019`) are in
[DATASETS.md](DATASETS.md).

## Collect: baseline → grade → steer

`configs/openresearcher.json` describes every collection role: student, teacher, judge, offline
corpus tools, and steering. Start three terminals (`serve` on GPU 0 port 8000, `serve-teacher` on
GPU 1 port 8002, and `serve-corpus` on CPU port 8008), then run collection from a fourth:

```bash
python src/main.py check-steering                                    # compares 40 teacher scores against teacher forcing
python src/main.py baseline --output runs/openresearcher-8b          # 1,000 questions, one attempt each; --limit/--offset override
python src/main.py grade --run runs/openresearcher-8b --output runs/openresearcher-8b-grades
python src/main.py steer --run runs/openresearcher-8b-grades --output runs/openresearcher-8b-steering
python src/main.py summary --run runs/openresearcher-8b-steering
```

`steer` takes the failed trajectories graded so far; a later `steer --resume` picks up any graded
since. Each steering candidate (one per failed trajectory, in `candidates/`) moves through four
phases:

1. **Score.** Both models supply probabilities on each eligible turn, and the selection rule ranks
   the eligible turns, s\* first.
2. **Teacher.** The teacher writes s\*, calls the tools validly within the student's remaining
   budget (with one resample and a fallback to the next-ranked turn), and its tools run.
3. **Student.** The student continues twice from there (`continuations`).
4. **Judge.** The continuations are graded; the teacher turn is accepted if one of them is correct.

If a server goes down (a crash, or a preempted spot VM), candidates stop at the phase that needs it
and `steer` exits with code 2: restore `serve`, `serve-teacher`, and `serve-corpus` and rerun with
`--resume`. Missing corpus URLs return `page_unavailable` as a normal cached observation rather than
stopping the episode.

| Budget | Collection default |
| --- | ---: |
| Per turn / total generated tokens | 8,192 / 24,576 |
| Conversation / server context | 32,768 / 36,864 |
| vLLM scheduler batch tokens | 8,192 |
| Tool calls / assistant turns | 40 / 64 |

## Supervised fine-tuning

Two matched arms ([configs/sft.json](configs/sft.json)) fine-tune Qwen3-8B on the rescues in
`runs/openresearcher-8b-steering`:

| Arm | Kind | Trains on |
| --- | --- | --- |
| `sft-intervention` | `accepted_teacher_turns` | each accepted teacher turn, in the student's exact context |
| `sft-dense` | `rescued_branches` | every assistant turn of the same rescued branches |

Stop `serve` and `serve-teacher` before training (`serve-corpus` uses negligible RAM and may stay up
or be stopped):

```bash
python src/main.py summary --run runs/openresearcher-8b-steering
python src/main.py prepare-sft                                   # both arms -> runs/openresearcher-8b-<arm>/
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 src/sft.py --arm sft-intervention
CUDA_VISIBLE_DEVICES=1 torchrun --standalone --nproc-per-node=1 src/sft.py --arm sft-dense
```

Each run writes `metrics.jsonl` and `final/` (bf16 Hugging Face export, 16 GB) under
`checkpoints/openresearcher-8b-<arm>/`. For the Day-1 smoke test, use `--config configs/sft_smoke.json`
with `--arm sft-smoke` and `--arm sft-dense-smoke`.

## Explorer

```bash
python src/main.py explore            # http://127.0.0.1:8765, reads runs/
```

## RL

Stop standalone `serve` and `serve-teacher` before training, and keep `python src/main.py serve-corpus`
running on CPU (`127.0.0.1:8008`). verl serves the 8B actor/rollout on one GPU and the frozen 32B
judge/teacher on the other.

```bash
python src/main.py check-rl
python src/main.py prepare-rl
export PYTHONPATH="$PWD/src"
python -m verl.trainer.main_ppo --config-path="$PWD/configs" --config-name=rl_mixed_rloo \
  trainer.experiment_name=smoke-mixed-rloo trainer.total_training_steps=2 trainer.save_freq=2 \
  data.train_batch_size=4 actor_rollout_ref.actor.ppo_mini_batch_size=4 \
  alphasteer.mixed_rloo.verify_scoring=true
```

For the full 30-step run (960 questions from rows `1,020–2,019`):

```bash
PYTHONPATH="$PWD/src" python -m verl.trainer.main_ppo \
  --config-path="$PWD/configs" --config-name=rl_mixed_rloo
```

## Evaluation

Check question counts and preparation status locally:

```bash
python src/main.py evaluate --model qwen3-8b --dry-run
```

| Paper column | Population | Corpus | Draws per question | Attempts per row |
| --- | --- | --- | ---: | ---: |
| BrowseComp-Plus | 830 decrypted English test queries | `browsecomp_plus` (100,195 docs) | 1 | 830 |
| DR-Finance | 100 multi-step SEC/financial tasks | `dr_tulu2_finance` (3,939 docs) | 4 | 400 |
| FRAMES | 824 multi-hop Wikipedia questions | `wikipedia_en` (6.41M articles) | 4 | 3,296 |

A row is 4,526 attempts (18,104 across the four paper checkpoints), executed 100% offline against
`serve-corpus`.

**Development.** With `serve`, `serve-teacher`, and `serve-corpus` running:

```bash
python src/main.py evaluate --model qwen3-8b --set frames-dev
python src/main.py evaluate --model qwen3-8b --set browsecomp-plus-dev
python src/main.py eval-report --set frames-dev
python src/main.py eval-report --set browsecomp-plus-dev
```

**Paper run.** Export the RL actor once:

```bash
step=checkpoints/openresearcher-8b-mixed-rloo/global_step_30
python -m verl.model_merger merge --backend fsdp --local_dir "$step/actor" --target_dir "$step/hf"
```

Then for each row in `configs/eval.json` (`qwen3-8b`, `sft-dense`, `sft-intervention`, `rl-mixed-rloo`),
start `python src/main.py serve --model ROW` alongside `serve-teacher` and `serve-corpus`, and run:

```bash
python src/main.py evaluate --model rl-mixed-rloo
python src/main.py eval-report
python src/main.py eval-audit
```

## Figures

```bash
python src/main.py figures
```

Writes CSVs and worked-example macros into `../the_final_countdown/figures/data/`.

## Runs and provenance

Every stage folder records `config.json`, `run.json`, and `provenance.json` (Git commit, diff,
packages, GPUs, model identities, and offline `corpus_sha256`).
