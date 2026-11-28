# alphasteer

Training deep search agents through teacher steering (CS 769, UW–Madison). A Qwen3-8B student
answers multi-hop questions with two web tools: `search` (Serper) and `browse` (Jina page
reader + an LLM reader model). On a failed trajectory, a Qwen3-32B teacher rewrites one turn,
the student finishes from there, and teacher turns that lead to a correct answer become SFT
data. Training questions come from DeepForge; FRAMES, BrowseComp, and GAIA are for evaluation.

## Setup

```bash
conda create -n alphasteer python=3.12 pip -y
conda activate alphasteer
python -m pip install -r requirements.txt        # laptop: data, explorer, dry runs, verl checks (CPU)
python -m pip install -r requirements-gpu.txt    # Linux GPU VM: vLLM, PyTorch, verl
```

Tool credentials come from the environment (never from configs):

```bash
export SERPER_API_KEY=... JINA_API_KEY=...
export READER_BASE_URL='https://generativelanguage.googleapis.com/v1beta/openai/' READER_API_KEY=... READER_MODEL=...
python src/main.py check-tools --output runs/tools-check   # one live search + browse
```

GPU work needs a Linux machine with NVIDIA GPUs and CUDA 12.9 (`requirements-gpu.txt` pins the
CUDA 12.9 builds of PyTorch and vLLM).

## Data

```bash
python src/main.py download --dataset deepforge           # training pool (strict-English, depth-stratified)
python src/main.py download --dataset frames              # evaluation; also browsecomp, gaia (needs HF_TOKEN)
python src/main.py inspect --dataset deepforge --index 0 --count 2
```

Pinned releases and the evaluation subsets (GAIA `text103`, BrowseComp `sample200`) live in
`configs/datasets.json`; `download --dataset gaia` also fetches the pinned GAIA list. [DATASETS.md](DATASETS.md)
covers splits and protocols.

## Collect: baseline → grade → steer

`configs/deepforge.json` describes every collection role: student, teacher, judge, tools, and
steering. `serve` starts the student (port 8000, GPU 0). `serve-teacher` starts Qwen3-32B (port
8002, GPU 1), which handles both teacher and judge requests. Each role's GPU is its
`cuda_visible_devices`. With both servers up (one terminal each), every command runs to the end:

```bash
python src/main.py baseline --output runs/deepforge-8b --limit 100      # --offset/--attempts also work
python src/main.py grade --run runs/deepforge-8b --output runs/deepforge-8b-grades
python src/main.py steer --run runs/deepforge-8b-grades --output runs/deepforge-8b-steering
python src/main.py summary --run runs/deepforge-8b-steering
```

On a single 96 GB GPU, set all three `cuda_visible_devices` to `"0"` and serve one model at a
time: baseline with the student up, grade with the teacher up, then `steer` (rerun with `--resume`
after each server switch; see below). Stop a server with Ctrl+C and wait for `nvidia-smi` to show
free memory before starting the other.

Each steering candidate (one per failed trajectory, in `candidates/`) moves through three
phases. In the teacher phase, the teacher scores every turn and a turn s* is selected; the
teacher writes s* and its tool calls run. In the student phase, the student continues `M` times
from there. In the judge phase, each continuation is graded. `steer` advances every candidate
as far as the online servers allow. Exit code 2 means phases remain: switch servers and rerun
with `--resume`. With both servers online, one command finishes everything. Interrupted or
failed steps are redone on resume, and `--resume` always reuses the run's saved `config.json`.

### Steering settings (`steering` in the config)

| Key | Meaning |
| --- | --- |
| `estimator` | Per-token divergence. `sampled`: log π_student − log π_teacher on the token the student sampled (k1). `topk`: KL over the student's top-k tokens; the baseline must be collected with `inference.top_logprobs: 20`. |
| `selection_method` | `drift_onset` (the first upward jump in divergence, discounted by earlier drift) or `max` (most divergent turn). |
| `action_weight` | η in d = (1 − η)·reasoning + η·action. The `<think>` tags themselves are never scored. |
| `trim` | Fraction trimmed from each end of a turn segment before averaging (0 = plain mean). |
| `exclude_final_answer_turn` | If true, the student's final answer turn cannot be selected. |
| `continuations`, `acceptance_threshold` | M student continuations per teacher turn; accept when the correct fraction reaches the threshold. |

The math is in `src/selection.py`.

## Supervised fine-tuning

`configs/sft.json` lists the runs to combine (`sources`) and the training settings; `base_config`
names the student to train. Each source has a `kind`:

| Kind | Run | Records |
| --- | --- | --- |
| `accepted` | steering | the accepted teacher turns (validated turns, ours) |
| `interventions` | steering | every teacher turn that completed the rescue check (the no-gate ablation) |
| `correct_episodes` | grading | every turn of every correct episode: the student's own (RFT), or the Qwen3-32B agent's (full teacher trajectories) |

An optional `limit` keeps a fixed seeded subset (matched sizes, data-size sweeps). All sources
must share one tokenizer (the 8B and 32B do).

```bash
python src/main.py prepare-sft --config configs/sft.json
torchrun --standalone --nproc-per-node=1 src/trainer.py --config configs/sft.json
```

Each record is a prompt exactly as the model saw it, followed by the tokens it generated for that
turn. The loss is the length-normalized NLL of those generated tokens only. The final bf16 model is
written to `checkpoint_output/final`. Resume with `--resume-from checkpoint_output/step-N` (needs
`save_every`).

## Explorer

```bash
python src/main.py explore            # http://127.0.0.1:8765, reads runs/
```

It shows each trajectory with the teacher's branch and every continuation, per-turn selection
scores, and a per-token divergence heatmap. It also shows configs, provenance, and raw JSON
downloads. Standard library only, no GPU or keys.

## RL

RL runs on verl's own trainer. `src/rl.py` supplies three pieces:
- the training data (`prepare-rl`);
- the search agent as a verl agent loop, with the same prompt, tools, budgets and final-step rule
  as collection;
- the reward: 1 if the Qwen3-32B judge marks the final answer correct, with the same request as
  `grade`.

`src/guided.py` adds teacher-guided groups, the method of this project. When all 8 rollouts of
a question fail, the teacher scores one of them and the steering rule selects a turn s*. The
group is then rebuilt from the state before s*: student branches, and teacher turns followed by
student continuations. Student tokens get leave-one-out advantages within their branch set, and
a teacher turn's tokens get weight λ·max(0, Q_teacher − V_student). The module docstring has the
full method.

Two run configs share [configs/rl_common.yaml](configs/rl_common.yaml), which sets 8 rollouts per
question, token-mean loss with truncated importance weights, and the 2-GPU layout:
- [configs/rl_rloo.yaml](configs/rl_rloo.yaml): plain RLOO (the baseline);
- [configs/rl_guided.yaml](configs/rl_guided.yaml): RLOO plus guided groups.

```bash
python src/main.py prepare-rl          # configs/rl_data.json -> runs/rl-data/<name>/{train,val}.parquet
PYTHONPATH="$PWD/src" python -m verl.trainer.main_ppo --config-path="$PWD/configs" --config-name=rl_rloo
PYTHONPATH="$PWD/src" python -m verl.trainer.main_ppo --config-path="$PWD/configs" --config-name=rl_guided
```

Guided variants are overrides of `rl_guided` (give each its own `trainer.experiment_name`):

| Variant | Overrides |
| --- | --- |
| Teacher tokens trained (default) | `alphasteer.guided.teacher_weight=1.0` |
| Teacher turns as context only | `alphasteer.guided.teacher_weight=0` |
| No-teacher restart control | `alphasteer.guided.teacher_turns=0 alphasteer.guided.student_branches=8` |

Dense on-policy distillation, the KD baseline, is `rl_rloo` with `alphasteer.opd.enable=true`
(`trainer.experiment_name=deepforge-8b-rloo-opd`). The Qwen3-32B scores every finished rollout,
and β·clip(log π_teacher − log π_old) joins each student token's advantage (`alphasteer.opd.coef`,
`clip`); it logs `opd/*` metrics.

Before launching:
- Launch from the repository root with `PYTHONPATH="$PWD/src"`; the configs resolve repository
  paths with `$PWD`, and verl's processes import our modules from there.
- Export the tool credentials as for collection; rollouts search and browse live.
- Two GPUs: the 8B policy trains and generates on one (FSDP2 keeps its training state in CPU
  memory), and the Qwen3-32B judge and teacher has the other.

Any key can be overridden as `key=value`, e.g. `actor_rollout_ref.model.path=/abs/path/to/sft/final`
to start from an SFT export. Checkpoints are written every `trainer.save_freq` steps under
`checkpoints/<experiment>` (the newest two are kept), and a rerun resumes from the newest. Training
rollouts and validation generations are dumped under `runs/<experiment>/`. Guided runs also write
one JSON per all-fail question and step to `runs/<experiment>/guided/` (the selection, the teacher
turns, every member's outcome), and log `guided/*` metrics.

`requirements.txt` installs CPU PyTorch and verl on a laptop. That is enough to compose the configs
and run the agent loop, the guided worker and the reward without a GPU; vLLM and training need
the GPU machine.

## Evaluation

[configs/eval.json](configs/eval.json) defines the benchmark sets and the rows of the results
tables. Every row goes through the collection harness: the same prompt, tools, budgets, seeds and
judge, and no teacher at test time.

| Set | Questions | Attempts |
| --- | --- | --- |
| `frames` | all 824 | 2 |
| `gaia` | the 103-task text-only validation list (`text103`) | 4 |
| `browsecomp` | 200 of 1,266, a seeded topic-stratified sample (`sample200`) | 2 |
| `deepforge` | held-out rows 7,460–7,959 of the training pool | 4 (8 for `sft`) |

A row (`models`) is the untrained 8B, the Qwen3-32B as an agent, or an SFT or RL checkpoint
(`config.models.checkpoint`, served with the base model's pinned tokenizer). `versus` names the
row its paired Δ is against.

```bash
python src/main.py evaluate --model sft --dry-run     # questions per set, run folders, progress
python src/main.py serve --model sft                  # the row's student server (port 8000)
python src/main.py serve-teacher                      # the judge (port 8002)
python src/main.py evaluate --model sft               # exit 2: switch servers, rerun with --resume
python src/main.py eval-report                        # runs/eval/report.md and report.json
python src/main.py explore --runs-dir runs/eval/sft
```

- With both servers up, one `evaluate` generates and grades every set. On one GPU (every
  `cuda_visible_devices` "0"), serve the student, run `evaluate`, switch to `serve-teacher` and
  rerun with `--resume`.
- The `qwen3-32b` row runs on the judge's server (`serve-teacher`) with the student's 32,768-token
  context (`inference.context_budget`), so it generates and grades in one pass.
- `--limit`, `--attempts` and `--workers` apply to every set, e.g. a pilot:
  `evaluate --model qwen3-8b --attempts 1 --output runs/eval-pilot`.
- An RL checkpoint is first exported to Hugging Face format; then set the step in its row:

  ```bash
  python -m verl.model_merger merge --backend fsdp \
      --local_dir checkpoints/<experiment>/global_step_N/actor --target_dir checkpoints/<experiment>/global_step_N/hf
  ```

Each (row, set) is a baseline run `runs/eval/<row>/<set>/` plus its grading run
`<set>-grades/`; all rows share one tool cache (`runs/eval/tool_cache/`). The report gives Avg@k
and Pass@k with 95% CIs from a bootstrap over questions, the paired Δ against `versus`, tool use,
the early-wrong rate (wrong after at most two tool calls), breakdowns by depth, level, topic and
reasoning type, and the DeepForge hard subset: the questions the `sft` row fails in attempts 0–3,
on which `sft` is scored with attempts 4–7. Unfinished or ungraded attempts count as wrong and are
listed. [DATASETS.md](DATASETS.md) describes the sets.

## Runs and provenance

Every stage folder has `config.json`, `run.json` (links to its input run), the data, and
`provenance.json`. `provenance.json` gets one entry per start or resume: the Git commit, any
uncommitted diff, packages, GPUs, and server/reader identities. It is a record and never blocks a
resume. Runs made before the November 2026 refactor use the old format: read them with
`git checkout 016b072`.
