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

The DeepForge pool is one fixed order: 35,278 strict-English questions, one per seed entity,
shuffled within each depth and interleaved so that every 20 rows hold depths 1–4 as 3/7/7/3
(15/35/35/15). Each use reads its own range. Collection reads rows 0–1,499 (`--limit 1500`), and
RL reads rows 3,000–3,999 in order (`configs/rl_data.json`), so the two share no question or seed
entity. [DATASETS.md](DATASETS.md#training-versus-evaluation-in-this-project) lists every range.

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

`steer` reads a complete grading run only (every baseline attempt finished and graded); otherwise
it asks you to resume the baseline and grading first. Each steering candidate (one per failed
trajectory, in `candidates/`) moves through four phases:

1. **Score.** Both models score every turn of the failed trajectory, and the selection rule ranks
   the eligible turns, s\* first.
2. **Teacher.** The teacher writes s\*.
   - Its turn must be complete, well formed and call the tools validly within the student's
     remaining budget, with no more room than the student had there.
   - A turn that fails is resampled once.
   - If both samples fail, the next-ranked turn gets the same two tries. After that the candidate
     is `teacher_rejected`, with every rejected sample and its reason kept.
   - The accepted turn is saved, then its tool calls run.
3. **Student.** The student continues `M` times from there.
4. **Judge.** Each continuation is graded.

If a server goes down (a crash, or a preempted spot VM), candidates stop at the phase that needs it
and `steer` exits with code 2: restore the servers and rerun with `--resume`. Interrupted or failed
steps are redone; a tool failure after the teacher's turn reruns only the tools. `--resume` always
reuses the run's saved `config.json`. Steering uses the baseline's tokenizer and tool cache, so a
query the original trajectory issued gets the same results again.

### Rescue map

`steer --map` measures every eligible turn instead of steering s\* (STEERING_PLAN Phase C).

```bash
python src/main.py baseline --output runs/deepforge-8b-map-cohort --limit 150
python src/main.py grade --run runs/deepforge-8b-map-cohort --output runs/deepforge-8b-map-cohort-grades
python src/main.py steer --map --run runs/deepforge-8b-map-cohort-grades --output runs/deepforge-8b-map
```

The `map` config section sets the measurement:
- It covers the first `trajectories` failed trajectories, and at most `turn_cap` eligible turns of
  each: the first three, the last two, and the rest spaced evenly between.
- At each turn, `teacher_turns` teacher turns (each with the same two-sample rule) are each followed
  by `continuations` student continuations.
- Separately, `student_rollouts` rollouts start from the same state, with the student writing the
  turn itself.

The output:
- Each state is one file in `states/`, advanced by a pool of `workers`.
- `map.jsonl` has one row per (trajectory, turn): the turn's features under both estimators, its
  rank under the selection rule, and both arms' successes and trials.
- The trajectory files keep both models' top-k tables for estimators computed offline.

The map needs both servers. Resume it with `steer --map --resume --output ...`. Its turns stay out
of SFT.

### Steering settings (`steering` in the config)

| Key | Meaning |
| --- | --- |
| `estimator` | Per-token divergence. `topk`: reverse KL over the student's top-20 tokens, from both servers re-scoring the saved tokens (`prompt_logprobs`). `k1`: log π_student − log π_teacher on the token the student sampled, which needs only the teacher's server. |
| `selection_method` | `drift_onset` (the first upward jump in divergence, discounted by earlier drift) or `max` (most divergent turn). |
| `action_weight` | η in d = (1 − η)·reasoning + η·action, where each part is the mean over its contested tokens. |
| `continuations`, `acceptance_threshold` | M student continuations per teacher turn; accept when the correct fraction reaches the threshold. |

A turn is eligible when it has a scored token and tools are still available (not the forced
final step); the student's final answer turn is eligible. Guided RL groups use the same rules with
k1, which is unbiased there because RL samples at temperature 1. The math is in
`src/selection.py`.

Top-k re-scores each turn's whole sequence on the student server. vLLM rejects a prompt that fills
its context, so the student server runs at `max_model_len` 36,864 while the agent keeps its
32,768-token `context_budget`; `validate_config` enforces the gap. The servers compute prompt
log-probabilities over the full vocabulary for each scheduled chunk, memory that vLLM does not
reserve at start-up, so both use 8,192-token chunks (`max_num_batched_tokens`).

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
must share one tokenizer (the 8B and 32B do). `configs/sft_smoke.json` builds a one-epoch smoke
buffer from a small steering run (`runs/deepforge-8b-smoke-steering`), for the first VM check of
memory and timing.

```bash
python src/main.py prepare-sft --config configs/sft.json
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 src/trainer.py --config configs/sft.json
```

Preparation reads finished source runs only (`steering_complete`, or complete grading).
- **It stops** if the teacher's prompt differs from the student's at s\* or if a saved turn was cut
  off: both mean a collection bug.
- **It leaves out, and counts in `manifest.json`:**
  - turns that are not one whole think block followed by `<|im_end|>`;
  - turns whose tool call the tools rejected as malformed (grading's format errors);
  - sequences longer than `max_sequence_tokens`.
- **A candidate whose teacher turn is left out is dropped whole.**

The manifest's `teacher_tokens` counts:
- the teacher-written tokens in the buffer;
- the steering runs' teacher scoring prefill;
- the prompt and completion tokens of every teacher sample, rejected ones included.

Each turn contributes its mean generated-token NLL under its exact context; prompts and tool
observations are masked. The trainer batches groups, not turns: each epoch has
ceil(groups / `batch_size`) optimizer steps of rescued branches (or candidates, or episodes), with
step sizes that differ by at most one group. Log-probabilities use verl's fused kernels (torch
backend): float32, 512 tokens at a time, never the full vocabulary-by-sequence logits. For the matched dense control, use
`configs/sft_dense.json` in both commands with the same steering sources, limits and seed. Both
arms take the lowest-index successful continuation of each accepted intervention. They therefore
share their groups and take the same optimizer steps over the same branches. Dense SFT supervises
every assistant turn of a branch, the intervention-only arm only its teacher turn.

`heldout` samples teacher turns that completed the rescue check without being accepted, the same
set for both arms: one per question, never from a question with an accepted turn. Their questions
are left out of every source. The trainer reports their mean
NLL before the first step and after each epoch. `checkpoint_output/metrics.jsonl` holds one row
per optimizer step and one per held-out evaluation. Step rows have the loss, gradient norm, LR,
turns, tokens, seconds, and peak GPU and CPU memory. The final bf16 export records its parent, data
and schedule (`training_lineage.json`), and `eval-report` pairs the matched arms only when both
agree.

`cpu_offload` keeps the fp32 weights, gradients and Adam states in CPU memory (FSDP2), so the 8B
trains on one GPU. GPU 1 is free meanwhile: the dense control can train there at the same time
(`CUDA_VISIBLE_DEVICES=1`) if `free -g` leaves room for a second ~131 GB trainer. Recovery checkpoints are off (`save_every: 0`): each is ~98 GB, about 11 minutes at the boot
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

`src/guided.py` adds teacher-guided groups, the method of this project. When all 8 rollouts of a
question fail (all of them judged; a tool-provider or judge failure keeps the group as it is), the
teacher scores one of them and the steering rule selects a turn s*. The group is rebuilt from the
state before s*:
- 4 student branches;
- 1 teacher turn, followed by 4 student continuations.

The teacher turn must pass collection's acceptance rule: a complete, well-formed turn whose tool
calls are valid and fit the remaining budget. A turn that fails it is resampled once, then dropped,
and its slots become student branches.

Student tokens get leave-one-out advantages within their branch set. The teacher turn gets
w = max(0, Q_teacher − V_student), set only when every continuation and every student branch has a
valid outcome. It adds β · w · (its mean token NLL) to the loss, averaged over the questions of a
mini-batch: SFT's loss, applied online. The teacher's tokens stay out of the student loss. The
module docstring has the full method.

Two run configs share [configs/rl_common.yaml](configs/rl_common.yaml). It sets:
- 8 rollouts per question;
- token-mean loss with truncated importance weights, and fused log-probabilities (as in SFT);
- lr 2e-6;
- 30 steps of 32 questions, read in file order (the same questions for every arm);
- the 2-GPU layout.

The two configs:
- [configs/rl_rloo.yaml](configs/rl_rloo.yaml): plain RLOO (the baseline);
- [configs/rl_guided.yaml](configs/rl_guided.yaml): RLOO plus guided groups.

```bash
python src/main.py prepare-rl          # configs/rl_data.json -> runs/rl-data/deepforge-rl/train.parquet
PYTHONPATH="$PWD/src" python -m verl.trainer.main_ppo --config-path="$PWD/configs" --config-name=rl_rloo
PYTHONPATH="$PWD/src" python -m verl.trainer.main_ppo --config-path="$PWD/configs" --config-name=rl_guided
```

The arms, in run order. Each is a config plus overrides, with its own `trainer.experiment_name`:

| Arm | Config and overrides | Experiment |
| --- | --- | --- |
| Plain RLOO | `rl_rloo` | `deepforge-8b-rloo` |
| Guided (teacher turns imitated) | `rl_guided` | `deepforge-8b-guided` |
| Teacher turns as context only (β = 0) | `rl_guided alphasteer.guided.teacher_coef=0` | `deepforge-8b-guided-context` |

There is no separate student-only-restart arm. Each guided group already holds 4 student retries
next to the teacher's 4 continuations from the same state, so the guided run measures teacher turn
against retry itself (the signed lift Q − V).

**Smoke test.** It runs on the base model, so it can run before the SFT checkpoint exists. Run one
step of each config, then delete `checkpoints/smoke-*` and `runs/smoke-*`:

```bash
base=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
smoke="actor_rollout_ref.model.path=$base trainer.total_training_steps=1 data.train_batch_size=4 actor_rollout_ref.actor.ppo_mini_batch_size=4"
PYTHONPATH="$PWD/src" python -m verl.trainer.main_ppo --config-path="$PWD/configs" --config-name=rl_rloo $smoke trainer.experiment_name=smoke-rloo
PYTHONPATH="$PWD/src" python -m verl.trainer.main_ppo --config-path="$PWD/configs" --config-name=rl_guided $smoke trainer.experiment_name=smoke-guided
```

Expect `actor/teacher_loss` = 0 in the plain step and above 0 in the guided step, once a group was
guided and its teacher turn steered. Record both steps' stage times and peak memory on both GPUs
(the budget rule needs both arms), and the guided step's teacher drops and cap hits.
[RL_PLAN](../markdowns/RL_PLAN.md) R1 lists the rest of the smoke checks.

**Budget.** Time the first three steps of plain RLOO and of the guided arm. If the three arms
would together take more than 60 hours, every arm uses `trainer.total_training_steps=20`.

Metrics, besides verl's:
- `alphasteer/root_accuracy` is the policy's unassisted accuracy on each step's new questions. It
  counts the policy's first rollouts, including the ones a guided group replaced, so every arm
  reports the same quantity. `alphasteer/answered`, `response_cap` (stopped by verl's
  16,384-token response cap), `infrastructure_errors`, `tool_calls` and `generated_tokens` describe
  the same rollouts. `alphasteer/invalid_rows` is the share of the update's rows without a valid
  outcome (a tool-provider or judge failure); they carry no gradient.
- `compute/*`, for the compute table:
  - student trajectories;
  - freshly generated student tokens;
  - judge calls;
  - the teacher's scoring prefill and generated tokens.
- `guided/*`:
  - the all-fail and guided questions, and the skips by reason;
  - the teacher turns dropped, by reason;
  - comparisons left incomplete by an invalid rollout;
  - teacher value Q, retry value V, and their signed lift;
  - the applied teacher weight β·w, and the trained teacher tokens;
  - cap hits of retries and of continuations;
  - the share of guided groups with an active loss.
- `actor/teacher_loss`. Each guided group is also saved as one JSON under `runs/<experiment>/guided/`.

Before launching:
- Launch from the repository root with `PYTHONPATH="$PWD/src"`; the configs resolve repository
  paths with `$PWD`, and verl's processes import our modules from there.
- Export the tool credentials as for collection; rollouts search and browse live. If
  `alphasteer/invalid_rows` exceeds 0.25, a provider or the judge is failing: stop the run, fix
  the cause, and rerun the same command. verl resumes from the newest recovery checkpoint.
- Two GPUs: the 8B policy trains and generates on one (FSDP2 keeps its training state in CPU
  memory), and the Qwen3-32B judge and teacher has the other.
- Disk: each recovery checkpoint is ~98 GB, and verl keeps the newest two, so the three arms
  would keep ~590 GB of the 1,000 GB disk. After each arm, merge its final step to `hf` (see
  Evaluation), check that it loads, and delete its `global_step_*/actor` directories before the
  next arm starts.

Every RL arm initializes from the intervention-only SFT export and records its weight digest in
`checkpoints/<experiment>/lineage.json`. Training uses DeepForge only. verl's required validation
loader points at the training file with initial and periodic validation disabled. Every ten steps
verl saves a recovery checkpoint. Training rollouts and guided-group records live under
`runs/<experiment>/`.

`requirements.txt` installs CPU PyTorch and verl on a laptop. That is enough to compose the configs
and run the agent loop, the guided worker, the credit, the loss and the reward without a GPU; vLLM
and training need the GPU machine.

## Evaluation

Run from the AlphaSteer root with the tool credentials from [Setup](#setup). Prepare the
three releases once on retained storage. GAIA requires accepted dataset access and `HF_TOKEN`.

```bash
python src/main.py download --dataset browsecomp
python src/main.py download --dataset gaia
python src/main.py download --dataset frames
python src/main.py evaluate --model qwen3-8b --dry-run
```

| Paper column | Population | Draws per question | Attempts per row |
| --- | --- | ---: | ---: |
| BrowseComp-EN | 1,266 English test questions | 1 | 1,266 |
| GAIA-103 | 103 pinned text-only validation questions | 4 | 412 |
| FRAMES | 824 test questions, open web | 2 | 1,648 |

A row is 3,326 attempts. On a hard set, more questions narrow the interval more than more draws do
at the same cost, so BrowseComp runs every question once. GAIA, the smallest set, gets four draws.

The dry run marks each local release as prepared or missing. Each policy sees the question
and the same search, browse and reader tools. The budget is 32,768 context tokens, 24,576
generated tokens, 4,096 per turn, 64 turns and 40 tool calls. Every draw uses thinking enabled,
temperature 0.6, top-p 0.95, top-k 20 and common seeds per question, attempt and turn.
Qwen3-32B grades the final answer with BrowseComp's official grader template (simple-evals), on every
benchmark, at temperature zero with thinking off.

**Development.** Start the policy and shared judge in separate terminals, then run the fixed
50-question panels from a third. Substitute the same row name in every policy command.

```bash
python src/main.py serve --model qwen3-8b                          # GPU 0, terminal 1
python src/main.py serve-teacher                                   # GPU 1, terminal 2
python src/main.py evaluate --model qwen3-8b --set frames-dev      # terminal 3
python src/main.py evaluate --model qwen3-8b --set browsecomp-dev
python src/main.py eval-report --set frames-dev
python src/main.py eval-report --set browsecomp-dev
```

Each panel uses one attempt per question:
- `frames-dev`: the 50 previously explored FRAMES IDs.
- `browsecomp-dev`: 50 BrowseComp test questions, seeded and stratified by topic. It is a timing
  panel only. It prices the costliest set and decides nothing about the method.

Their outputs and tool cache live in `runs/eval-dev/`. A row's `profile.json` records elapsed
time, newly graded attempts/hour, disk growth, provider failures and peak sampled GPU memory. The
report includes search queries, reader chunks and cache usage per attempt.

For a first cost estimate of a row, divide its 1,266 BrowseComp attempts by the BrowseComp
panel's graded attempts/hour, and its other 2,060 attempts by the FRAMES panel's rate. Budget API
calls separately. If BrowseComp proves cheap enough for more draws, raise its `attempts` in
[configs/eval.json](configs/eval.json) before the first paper row runs: every row must use the
same draws.

**Paper run.** Select a checkpoint row in [configs/eval.json](configs/eval.json). SFT uses its
`final/` export. Every RL arm uses its final step: 30 under the default budget, or 20 if the
budget rule applied (then change the RL rows' `global_step_30`). Export each chosen actor once,
for example:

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
same seed. For smaller smoke runs supply a separate `--output`.

**Paper output.** `runs/eval/paper_main.csv` has one row per completed checkpoint and three
numeric accuracy percentages, ready to import into an ACL table. Avg@k averages a question's k
binary correctness verdicts (k is the set's draws), then averages questions; at k = 1 it is plain
accuracy. A budget-exhausted answerless attempt earns zero. A pending retry or judge error leaves
the cell incomplete. `report.md` shows progress. `report.json` includes Pass@k, question-bootstrap 95% intervals, paired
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
