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

Source pins and official split definitions are in [DATASETS.md](DATASETS.md).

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

Each steering candidate (one per failed trajectory, in `candidates/`) moves through three
phases. In the teacher phase, both models score every turn of the failed trajectory and a turn
s* is selected; the teacher writes s*, which must call a tool, and its tool calls run. In the
student phase, the student continues `M` times from there. In the judge phase, each
continuation is graded. If a server goes down (a crash, or a preempted spot VM), candidates stop
at the phase that needs it and `steer` exits with code 2: restore the servers and rerun with
`--resume`. Interrupted or failed steps are redone, and `--resume` always reuses the run's saved
`config.json`.

### Steering settings (`steering` in the config)

| Key | Meaning |
| --- | --- |
| `estimator` | Per-token divergence. `topk`: reverse KL over the student's top-20 tokens, from both servers re-scoring the saved tokens (`prompt_logprobs`). `k1`: log π_student − log π_teacher on the token the student sampled, which needs only the teacher's server. |
| `selection_method` | `drift_onset` (the first upward jump in divergence, discounted by earlier drift) or `max` (most divergent turn). |
| `action_weight` | η in d = (1 − η)·reasoning + η·action, where each part is the mean over its contested tokens. |
| `continuations`, `acceptance_threshold` | M student continuations per teacher turn; accept when the correct fraction reaches the threshold. |

A turn is eligible when it has a scored token and tools are still available (not the forced
final step); the student's final answer turn is eligible. A teacher turn that answers or is cut
off is resampled once, then the candidate is rejected (`teacher_no_tool_call`). Guided RL groups
use the same rules with k1, which is unbiased there because RL samples at temperature 1. The math
is in `src/selection.py`.

## Supervised fine-tuning

`configs/sft.json` lists the runs to combine (`sources`) and the training settings; `base_config`
names the student to train. Each source has a `kind`:

| Kind | Run | Records |
| --- | --- | --- |
| `accepted` | steering | the accepted teacher turns (validated turns, ours) |
| `rescued_trajectories` | steering | every assistant turn on the same accepted branch, including the original prefix and successful continuation |
| `interventions` | steering | every teacher turn that completed the rescue check (the no-gate ablation) |
| `correct_episodes` | grading | every turn of every correct episode: the student's own (RFT), or the Qwen3-32B agent's (full teacher trajectories) |

An optional `limit` keeps a fixed seeded subset (matched sizes, data-size sweeps). All sources
must share one tokenizer (the 8B and 32B do).

```bash
python src/main.py prepare-sft --config configs/sft.json
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 src/trainer.py --config configs/sft.json
```

Preparation checks every turn before it becomes a target. It stops if the teacher's prompt differs
from the student's at s\* or if a saved turn was cut off: both mean a collection bug. It leaves out,
and counts in `manifest.json`, turns with a malformed think block, turns whose tool call the tools
rejected as malformed (grading's format errors), and sequences longer than `max_sequence_tokens`.
A candidate whose teacher turn is left out is dropped whole.

Each turn contributes its mean generated-token NLL under its exact context; prompts and tool
observations are masked. The trainer batches groups, not turns: `batch_size` rescued branches
(or candidates, or episodes) per optimizer step. For the matched dense control, use
`configs/sft_dense.json` in both commands with the same steering sources, limits and seed. Both
arms take the lowest-index successful continuation of each accepted intervention. They therefore
share their groups and take the same optimizer steps over the same branches. Dense SFT supervises
every assistant turn of a branch, the intervention-only arm only its teacher turn.

`heldout` samples teacher turns that completed the rescue check without being accepted, the same
set for both arms. Their questions are left out of every source. The trainer reports their mean
NLL before the first step and after each epoch. `checkpoint_output/metrics.jsonl` holds one row
per optimizer step and one per held-out evaluation. Step rows have the loss, gradient norm, LR,
turns, tokens, seconds, and peak GPU and CPU memory. The final bf16 export records its parent, data
and schedule (`training_lineage.json`), and `eval-report` pairs the matched arms only when both
agree.

`cpu_offload` keeps the fp32 weights, gradients and Adam states in CPU memory (FSDP2), so the 8B
trains on one GPU; GPU 1 is free meanwhile for one-GPU work such as the Qwen3-32B agent evaluation
row. Recovery checkpoints are off (`save_every: 0`): each is ~98 GB, about 11 minutes at the boot
disk's baseline throughput, longer than a short run takes to repeat. A preempted run restarts with
the same seed. For a long run, set `save_every` to the steps per epoch. To resume, add
`--resume-from <checkpoint_output>/step-N` with the newest step that has `training_state.json`.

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
python src/main.py prepare-rl          # configs/rl_data.json -> runs/rl-data/<name>/train.parquet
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

Both RL arms initialize from the intervention-only SFT export and record its weight digest in
`checkpoints/<experiment>/lineage.json`. Training uses DeepForge only. verl's required validation
loader points at the training file with initial and periodic validation disabled. Every ten steps
verl saves a recovery checkpoint and retains the newest two. Training rollouts and guided-group
diagnostics live under `runs/<experiment>/`.

`requirements.txt` installs CPU PyTorch and verl on a laptop. That is enough to compose the configs
and run the agent loop, the guided worker and the reward without a GPU; vLLM and training need
the GPU machine.

## Evaluation

Run from the AlphaSteer root with the tool credentials from [Setup](#setup). Prepare the
three releases once on retained storage. GAIA requires accepted dataset access and `HF_TOKEN`.

```bash
python src/main.py download --dataset browsecomp
python src/main.py download --dataset gaia
python src/main.py download --dataset frames
python src/main.py evaluate --model qwen3-8b --dry-run
```

| Paper column | Population | Attempts per row |
| --- | --- | ---: |
| BrowseComp-EN | 1,266 English test questions | 5,064 |
| GAIA-103 | 103 pinned text-only validation questions | 412 |
| FRAMES | 824 test questions, open web | 3,296 |

The dry run marks each local release as prepared or missing. Each policy sees the question
and the same search, browse and reader tools. The budget is 32,768 context tokens, 24,576
generated tokens, 4,096 per turn, 64 turns and 40 tool calls. Four draws use thinking enabled,
temperature 0.6, top-p 0.95, top-k 20 and common seeds per question, attempt and turn.
Qwen3-32B grades the final answer with BrowseComp's official grader template (simple-evals), on every
benchmark, at temperature zero with thinking off.

**Development.** Start the policy and shared judge in separate terminals, then run the fixed
50-question FRAMES panel from a third. Substitute the same row name in both policy commands.

```bash
python src/main.py serve --model qwen3-8b                     # GPU 0, terminal 1
python src/main.py serve-teacher                              # GPU 1, terminal 2
python src/main.py evaluate --model qwen3-8b --set frames-dev # terminal 3
python src/main.py eval-report --set frames-dev
```

The panel uses one attempt on the 50 previously explored IDs. Its outputs and tool cache live in
`runs/eval-dev/`. A row's `profile.json` records elapsed time, newly graded attempts/hour, disk
growth, provider failures and peak sampled GPU memory. The report includes search queries,
reader chunks and cache usage per attempt. For a first cost estimate, divide 8,772 by measured
graded attempts/hour and budget separately for API calls. Full BrowseComp may run longer than
the development panel.

**Paper run.** Select a checkpoint row in [configs/eval.json](configs/eval.json). SFT uses its
`final/` export. The two RL paper arms use step 30 under the default training budget. Export
each chosen actor once, for example:

```bash
step=checkpoints/deepforge-8b-guided/global_step_30
python -m verl.model_merger merge --backend fsdp --local_dir "$step/actor" --target_dir "$step/hf"
```

Restart the policy server with `serve --model ROW`, keep the judge running, then use:

```bash
python src/main.py evaluate --model rl-guided
python src/main.py eval-report
```

Use `--set browsecomp`, `--set gaia` or `--set frames` to schedule a single benchmark. After
preemption or exit code 2, restore the servers and rerun the same evaluation with `--resume`.
Finished attempts and their grades persist on disk. An interrupted generation restarts with the
same seed. For the 32B agent row, `serve-teacher` alone serves both roles. For smaller smoke runs supply a separate `--output`.

**Paper output.** `runs/eval/paper_main.csv` has one row per completed checkpoint and three
numeric accuracy percentages, ready to import into an ACL table. Avg@4 averages four binary
correctness verdicts per question, then averages questions. A budget-exhausted answerless
attempt earns zero. A pending retry or judge error leaves the cell incomplete. `report.md`
shows progress. `report.json` includes Pass@4, question-bootstrap 95% intervals, paired
differences, group breakdowns, the 774-question FRAMES sensitivity result, and provenance.
The CSV requires all three complete populations and comparable protocols. Paired differences
use the same IDs, reader and settings. The dense comparison also checks the rescued-branch digest.

**Audit.** Run `python src/main.py eval-audit` after grading, with DeepForge prepared and the
32B judge online. This reads saved trajectories. GAIA gets a second score on every attempt
using the leaderboard's number/list/string normalization. The extraction rule takes the last
explicit final/exact-answer line, otherwise the last nonempty line. On FRAMES, 50 fixed attempt
slots are rescored with FRAMES's own criterion (does the response contain the ground truth?) in
the grader's format, by the same judge. BrowseComp's headline already is its publisher's grader. `blind_review.jsonl` mixes disagreements and up to ten random
agreements per checkpoint and benchmark. Have both reviewers label independently before opening
`review_key.jsonl`. `audit.json` records disagreement rates, exact normalized DeepForge question
overlaps and suspicious visible evidence for inspection. Keep review files private. The paper
table always uses the prespecified headline judge.

## Runs and provenance

Every stage folder has `config.json`, `run.json` (links to its input run), the data, and
`provenance.json`. `provenance.json` gets one entry per start or resume: the Git commit, any
uncommitted diff, packages, GPUs, and server/reader identities. It is a record and never blocks a
resume. Runs made before the November 2026 refactor use the old format: read them with
`git checkout 016b072`.
