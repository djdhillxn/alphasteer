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
# On each GPU host, apply once after installing the pinned wheel and before starting servers.
patch -p1 -d "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')" < patches/vllm-0.24.0-prompt-support.patch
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

Prepare the four releases once on retained storage. For GAIA, accept the [dataset conditions](https://huggingface.co/datasets/gaia-benchmark/GAIA) using the account that owns your read token. From the AlphaSteer root in Bash:

```bash
read -r -s -p 'Hugging Face read token: ' HF_TOKEN
printf '\n'
export HF_TOKEN
python src/main.py download --dataset gaia
unset HF_TOKEN

python src/main.py download --dataset deepforge
python src/main.py download --dataset frames
python src/main.py download --dataset browsecomp
python src/main.py inspect --dataset deepforge --index 0 --count 2
```

An existing `hf auth login` also supplies the GAIA credential. Prepared splits are checked against their recorded SHA-256 and row count on load.

Source pins and official split definitions are in [DATASETS.md](DATASETS.md).

The DeepForge pool is one fixed order: 35,278 strict-English questions, one per seed entity,
shuffled within each depth and interleaved so that within the first 21,580 rows every 20 rows hold depths 1–4 as 3/7/7/3
(15/35/35/15). Each use reads its own range. Collection reads rows 0–999 (`baseline.limit`), and
RL reads rows 3,000–3,999 in order (`configs/rl_data.json`), so the two share no question or seed
entity. [DATASETS.md](DATASETS.md#training-versus-evaluation-in-this-project) lists every range.

## Collect: baseline → grade → steer

`configs/deepforge.json` describes every collection role: student, teacher, judge, tools, and
steering. `serve` starts the student (port 8000, GPU 0). `serve-teacher` starts Qwen3-32B (port
8002, GPU 1), which handles both teacher and judge requests. Each role's GPU is its
`cuda_visible_devices`. With both servers up (one terminal each), every command runs to the end:

```bash
python src/main.py check-steering                           # compares 40 teacher scores against teacher forcing
python src/main.py baseline --output runs/deepforge-8b      # 1,000 questions, one attempt each; --limit/--offset override
python src/main.py grade --run runs/deepforge-8b --output runs/deepforge-8b-grades
python src/main.py steer --run runs/deepforge-8b-grades --output runs/deepforge-8b-steering
python src/main.py summary --run runs/deepforge-8b-steering
```

`steer` takes the failed trajectories graded so far; a later `steer --resume` picks up any graded
since. Each steering candidate (one per failed trajectory, in `candidates/`) moves through four
phases:

1. **Score.** Both models supply probabilities on each eligible turn, and the selection rule ranks
   the eligible turns, s\* first.
2. **Teacher.** The teacher writes s\*.
   - Its turn must be complete, well formed and call the tools validly within the student's
     remaining budget, with no more room than the student had there.
   - A rejected sample gets one retry. A prompt-ID mismatch pauses the candidate for repair.
   - If both samples fail, the next-ranked turn gets the same two tries. After that the candidate
     is `teacher_rejected`, with every rejected sample and its reason kept (counted in the
     summary's `teacher_rejections`).
   - The accepted turn is saved, then its tool calls run.
3. **Student.** The student continues once from there (`continuations`).
4. **Judge.** The continuation is graded; the teacher turn is accepted if it is correct.

If a server goes down (a crash, or a preempted spot VM), candidates stop at the phase that needs it
and `steer` exits with code 2: restore the servers and rerun with `--resume`. Interrupted or failed
steps are redone; a tool failure after the teacher's turn reruns only the tools. `--resume` always
reuses the run's saved `config.json`. Steering uses the baseline's tokenizer and tool cache, so a
query the original trajectory issued gets the same results again.

Only an outage stops an episode: a key, balance or rate-limit error (HTTP 401, 402, 403, 429), a
server error, or no answer at all. A query Serper rejects, a page Jina cannot read, or an empty or
filtered reader extraction is the request's own answer: the agent sees `search_failed`,
`page_unavailable` or `unreadable_page` and goes on, and the cache keeps it.

### Steering settings (`steering` in the config)

Collection stores the student's top 20 token IDs and raw log probabilities at generation.
For each eligible turn, the teacher scores those exact IDs in one prefill of the saved token
sequence. The GPU patch gathers from the normalized full-vocabulary distribution. Both models
use the same 20 bins plus one residual bin. The sampled token also supplies the contested-position
mask. A scored candidate stores the IDs and both probability tables as log probabilities.

The selector averages contested positions separately for reasoning and action (equal weights by
default) and picks the largest upward jump discounted by earlier drift. Ordinary final answers
are eligible while tools remain. Both collection and RL use this rule in `src/selection.py`.

| Budget | Collection default |
| --- | ---: |
| Per turn / total generated tokens | 8,192 / 24,576 |
| Conversation / server context | 32,768 / 36,864 |
| vLLM scheduler batch tokens | 8,192 |
| Tool calls / assistant turns | 40 / 64 |

There is one baseline attempt and one teacher-branch continuation per question that reaches
intervention. For the first 100 planned questions, an eligible intervention also gets one
student-only draw from its actual pre-intervention state. This paired control uses the same cache
and remaining budgets. Only the teacher branch determines SFT acceptance. The steering summary
reports the four paired outcomes, intervention ranks, prompt-retention checks, and yield per
planned question. `caught_up` covers currently available failures. `steering_complete` also
requires every planned baseline attempt to have a terminal outcome and grade.

## Supervised fine-tuning

Two matched arms ([configs/sft.json](configs/sft.json)) fine-tune Qwen3-8B on the rescues in
`runs/deepforge-8b-steering`:

| Arm | Kind | Trains on |
| --- | --- | --- |
| `sft-intervention` | `accepted_teacher_turns` | each accepted teacher turn, in the student's exact context |
| `sft-dense` | `rescued_branches` | every assistant turn of the same rescued branches |

- **Loss and steps.** Each turn contributes its mean token NLL; prompts and tool outputs are masked.
  A step takes `batch_size` branches, the same in both arms.
- **Held-out set.** 64 completed but rejected teacher turns, from questions neither arm trains on.
  Scored before training and after each epoch: overall, reasoning and action.
- **Buffers.** `prepare-sft` builds both from one snapshot of the steering run, finished or not
  (`pending_candidates` records the rest). Each `manifest.json` counts the turns it left out, by reason.

Set `batch_size` first: 8 branches, or 4 if `summary` reports fewer than 60 accepted. That gives
about 30 steps over 3 epochs. Stop both servers: each trainer takes one GPU and ~131 GB of CPU
memory, since FSDP2 offloads the fp32 weights, gradients and Adam states.

```bash
python src/main.py summary --run runs/deepforge-8b-steering    # once steer has stopped: refresh the index
python src/main.py prepare-sft                                   # both arms -> runs/deepforge-8b-<arm>/
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 src/sft.py --arm sft-intervention
CUDA_VISIBLE_DEVICES=1 torchrun --standalone --nproc-per-node=1 src/sft.py --arm sft-dense   # ~10 min later
```

Each run writes to `checkpoints/deepforge-8b-<arm>/`:
- `metrics.jsonl`: per step, the loss (with `loss_think` and `loss_action`), gradient norm, LR,
  tokens, seconds and peak memory; plus one row per held-out score.
- `final/`: a bf16 Hugging Face model (16 GB) with `training_lineage.json`. `serve --model <arm>`
  and RL's `model.path` load it as is.

There are no recovery checkpoints (~98 GB each): to rerun a preempted arm, delete its directory first.

Before RL, check that:
- `heldout_nll` fell;
- on FRAMES-dev (`evaluate --model sft-intervention --set frames-dev`), unparsed tool calls, empty
  answers and generated tokens did not rise over `qwen3-8b`.

**Smoke test** ([configs/sft_smoke.json](configs/sft_smoke.json)). Run it on the first VM day, once
`summary` shows ~10 completed candidates.
- `sft-smoke` trains every completed teacher turn for 4 epochs.
- `sft-dense-smoke` trains the branches accepted so far. Skip it if its buffer is empty.

Stop `baseline`, `grade` and `steer`, then both servers:

```bash
python src/main.py summary --run runs/deepforge-8b-steering
python src/main.py prepare-sft --config configs/sft_smoke.json
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 src/sft.py --config configs/sft_smoke.json --arm sft-smoke
CUDA_VISIBLE_DEVICES=1 torchrun --standalone --nproc-per-node=1 src/sft.py --config configs/sft_smoke.json --arm sft-dense-smoke
CUDA_VISIBLE_DEVICES=0 vllm serve checkpoints/deepforge-8b-sft-smoke/final --port 8010   # load check, then stop it
curl -s localhost:8010/v1/completions -H 'Content-Type: application/json' \
  -d '{"model": "checkpoints/deepforge-8b-sft-smoke/final", "prompt": "The capital of France is", "max_tokens": 8}'
```

Check that the loss falls from epoch to epoch and no step is `skipped`. Record peak GPU and CPU
memory (`free -g` while both trainers run) and seconds per record. If the manifest's
`max_sequence_tokens` is far below 32,768, memory at full length is still unmeasured. Then delete
`runs/*-smoke` and `checkpoints/*-smoke`, restart the servers, and resume collection with `--resume`.

## Explorer

```bash
python src/main.py explore            # http://127.0.0.1:8765, reads runs/
```

It shows each trajectory with the teacher's branch and every continuation, per-turn selection
scores, and a per-token divergence heatmap. It also shows configs, provenance, and raw JSON
downloads. Standard library only, no GPU or keys.

## RL

Run from the AlphaSteer root in the `alphasteer` environment. The pinned, patched vLLM
installation and tool credentials from Setup are required on GCP. Stop standalone policy and
teacher servers before training. verl serves the 8B actor/rollout on one GPU and the frozen 32B
judge/teacher on the other.

| Follow a question through training | Entry point |
| --- | --- |
| Prepare the DeepForge slice, run the student, splice the teacher, grade a final answer | [rl_agent.py](src/rl_agent.py) · `prepare_rl_data`, `AlphaSteerAgentLoop`, `compute_score` |
| Pick an eligible turn within the chosen source | [selection.py](src/selection.py) · `eligible_turns`, `scored_turn`, `select_turn` |
| Form the rollout group, assign credit, train the actor | [rl_trainer.py](src/rl_trainer.py) · `MixedRLOOAgentLoopWorker`, `assign_credit`, `training_fields`, `alphasteer_ppo_loss` |

**Method.** Four live-policy rollouts share a question. Each valid outcome receives its reward
minus the mean of the other valid outcomes. In an all-fail group with four valid outcomes,
a question-and-step seeded draw chooses one eligible failed rollout uniformly. A singleton
candidate remains eligible. The live student supplies its top 20 at each candidate assistant
position. The teacher scores those IDs and the observed token on the same prefix. Collection's
contested-position, reasoning/action and drift-onset rules choose the turn. The teacher must
produce a complete valid tool turn. One resample is allowed on a format rejection. Its tools
run once, then K student continuations share the resulting observations.

| Training signal | Positions and scale |
| --- | --- |
| Clipped RLOO | Fresh student tokens, excluding the source's pre-intervention turns. Copied prefixes, teacher turns, observations, invalid rows and padding have zero mask. |
| Teacher imitation | Once per group, mean NLL across the teacher's full turn weighted by βQ/M. Q is the fraction correct among valid continuations. M is the configured nominal questions per optimizer mini-batch. |
| Example | Four failures plus one valid rescue give each failed root −0.25, the continuation +1, and the teacher Q=1. Groups without valid continuations have no measured Q. |

The intervention-SFT export initializes RL. The RL slice starts at offset 3,000 and has 1,000
questions. The default run targets 960 of them in 30 steps of 32. The required validation
loader uses the training file with validation disabled. RL samples at temperature 1 with
unrestricted support, applies token importance weights capped at 2, and uses a 16,384-position
response cap including observations. On the forced final step a generated tool call terminates
the RL episode. Evaluation sampling and context budgets are listed below.

**Prepare and check.** Rerun `check-rl` after changing gradient masks, selector alignment, response limits, or the rollout configuration. It runs on CPU without credentials. Prepare the parquet once per slice.
The smoke uses two training steps to exercise the first weight synchronization. Use a distinct
experiment name for each fresh pilot. Set `actor_rollout_ref.model.path` to the pinned base
snapshot for an early infrastructure smoke, then verify the intended SFT parent before promotion.

```bash
python src/main.py check-rl
python src/main.py prepare-rl
export PYTHONPATH="$PWD/src"
python -m verl.trainer.main_ppo --config-path="$PWD/configs" --config-name=rl_mixed_rloo \
  trainer.experiment_name=smoke-mixed-rloo trainer.total_training_steps=2 trainer.save_freq=2 \
  data.train_batch_size=4 actor_rollout_ref.actor.ppo_mini_batch_size=4 \
  alphasteer.mixed_rloo.verify_scoring=true
```

Startup checks the model cards, selected-ID gather, returned teacher token IDs, and a known
judge verdict on the live servers. With smoke verification enabled, startup also sends a full
trajectory-length Top-20 request to both servers before web work (18,432 prompt tokens with
the default budgets). In a separate terminal during the smoke, record sampled GPU memory with
`nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv -lms 200 > prefill-memory.csv`
and stop sampling after the prefill pass message. The Ray worker log reports
`VLLM_USE_FLASHINFER_SAMPLER`, and the trainer records its value in RL provenance. Smoke verification compares the student’s sampled logprobs
and independent teacher-forced probabilities at candidate boundaries. Inspect one accepted
group under `runs/<experiment>/steered/` for exact token retention, remaining room, and mask
behavior. A natural smoke can finish without a rescue. Positive imitation loss requires positive
Q and β. Check that the exported smoke actor loads before launching the full run.

**Train and measure.** The default K is 1. Price K=2 on a separate pilot with
`alphasteer.mixed_rloo.continuations=2`. Record `steered/second_only_rescues` among `steered/valid_first_two` groups and compare requested tokens,
provider work and wall time before fixing K for the full run. Use the same override on resume.

```bash
PYTHONPATH="$PWD/src" python -m verl.trainer.main_ppo \
  --config-path="$PWD/configs" --config-name=rl_mixed_rloo
```

| Inspect after the first three production-shaped steps | What it tells you |
| --- | --- |
| `alphasteer/root_accuracy`, `early_wrong`, `response_cap`, `invalid_rows` | Unassisted behavior and lost outcomes. Investigate provider or judge failures if invalid rows exceed 0.25. |
| `steered/eligible_questions`, `steered_questions`, `no_valid_continuation`, `q_positive`, `signal_steered_questions` | Eligible, accepted and informative interventions. Names after the first in this row share the `steered/` prefix. |
| `optimizer/<index>/*`, `actor/imitation_loss`, verl gradient norm and timing | Real rows, questions, trained tokens and teacher weight per sequential optimizer batch on the configured single actor rank. Padding 129 real rows to 192 creates a third 64-row update. |
| `compute/*` | Dispatched/stored questions, padding, generation and scoring, judge requests, provider attempts, cache activity and reader usage. Request-seconds include queue time and overlap. Failed transport requests may have unknown server-side token usage. |
| GPU and host telemetry | Sample both GPUs with `nvidia-smi dmon -s pucm` and host RAM with `vmstat 1`. Record peak memory and full step wall time alongside the ledger. |

The cost figure sums per-dispatch records under `runs/<experiment>/usage/`, including completed
dispatches from repeated steps after recovery. In-flight work interrupted before a record can
be written requires the provider logs for reconciliation.

If 30 steps exceed the measured calendar budget, use the planned 20-step endpoint. Keep four
roots per question. The optional matched ordinary-RLOO control uses the same parent, questions
and evaluation with `alphasteer.mixed_rloo.enable_steering=false` and a separate experiment
name. Setting β to zero retains mixed-group credit.

**Recover and export.** The production run saves every ten steps. Rerun the same command and
experiment name after preemption and verify the restored global step. Session provenance records
the configured parent on each launch. The original lineage identifies the evaluated parent.
Allow storage for the two retained recovery checkpoints (estimated 196 GB total) plus the HF
export. The Evaluation section gives the merge, serving, evaluation and report commands.

## Evaluation

After [Data](#data), check the question counts and remaining work locally.

```bash
python src/main.py evaluate --model qwen3-8b --dry-run
```

| Paper column | Population | Draws per question | Attempts per row |
| --- | --- | ---: | ---: |
| BrowseComp-EN | 1,266 English test questions | 1 | 1,266 |
| GAIA-103 | 103 pinned text-only validation questions | 4 | 412 |
| FRAMES | 824 test questions, open web | 4 | 3,296 |

A row is 4,974 attempts, or 19,896 across the four rows. BrowseComp reports single-draw accuracy. The four-draw coverage and split-half figures use GAIA and FRAMES.

The dry run marks each local release as prepared or missing. Each policy sees the question
and the same search, browse and reader tools. The budget is 32,768 context tokens, 24,576
generated tokens, 8,192 per turn, 64 turns and 40 tool calls. Every draw uses thinking enabled,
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

The panels share `runs/eval-dev/tool_cache/`. Each panel writes its report and audit under
`runs/eval-dev/<set>/`. Its `<row>/profile.json` records elapsed
time, newly graded attempts/hour, disk growth, provider failures during that invocation and peak sampled GPU memory. The
report includes search queries, reader chunks and cache usage per attempt.

For a first cost estimate of a row, divide its 1,266 BrowseComp attempts by the BrowseComp
panel's graded attempts/hour, and its other 3,708 attempts by the FRAMES panel's rate. Budget API
calls separately.

**Paper run.** Select a checkpoint row in [configs/eval.json](configs/eval.json). SFT uses its
`final/` export. The RL run uses its final step: 30 under the default budget, or 20 if the budget
rule applied (then change the `rl-mixed-rloo` row's `global_step_30`). Export its actor once:

```bash
step=checkpoints/deepforge-8b-mixed-rloo/global_step_30
python -m verl.model_merger merge --backend fsdp --local_dir "$step/actor" --target_dir "$step/hf"
```

Restart the policy server with `serve --model ROW`, keep the judge running, then use:

```bash
python src/main.py evaluate --model rl-mixed-rloo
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
the cell incomplete, and a checkpoint enters the CSV once its three cells are complete.
`report.md` shows progress. `report.json` includes Pass@k, question-bootstrap 95% intervals,
paired differences on the same question IDs, group breakdowns, the 774-question FRAMES sensitivity
result, and provenance. Anything that differs from `configs/eval.json` (questions, draws, model,
protocol, grader version, tool environment, the matched SFT arms' branches or schedule, the RL
run's initialization) is a note beside the scores in both reports. Each expected cell has a status, including cells that have yet to start.
A missing reference dataset leaves a verification note beside the saved scores. Each paired
delta carries its own protocol and provenance notes in the JSON.

**Audit.** Run `python src/main.py eval-audit` after grading, with DeepForge prepared and the
32B judge online. This reads saved trajectories. GAIA gets a second score on every attempt
using the leaderboard's number/list/string normalization. The extraction rule takes the last
explicit final/exact-answer line, otherwise the last nonempty line. On FRAMES, 50 fixed attempt
slots are rescored with FRAMES's own criterion (does the response contain the ground truth?) in
the grader's format, by the same judge. BrowseComp sends its fixed sample directly to blind human review. Its independent accuracy and disagreement rate remain unset until independent labels exist. For GAIA and FRAMES, the blind review includes disagreements and up to ten sampled agreements per checkpoint and benchmark. Have both reviewers label independently before opening `review_key.jsonl`. The audit distinguishes exact overlap with the DeepForge pool from overlap with documented training IDs, and flags suspicious visible evidence. Keep review files private. The paper
table always uses the prespecified headline judge.

## Figures

Write the figure tables from whatever runs exist:

```bash
python src/main.py figures
```

It reads the runs named in `configs/figures.json` (steering run, SFT config, RL run and its
TensorBoard logs, evaluation config and `eval-report`'s `report.json`). It writes to the config's
`output`, `../the_final_countdown/figures/data/`: the data folder that the paper's and poster's
pgfplots sources read, beside this repository in the parthenon checkout.
- One CSV per plotted table.
- The worked examples as TeX macros (`rescue_example.tex`, `rl_example.tex`), with their records
  as JSON.
- `manifest.json`, naming every figure skipped for a missing run.

It overwrites only these files. A skipped figure keeps its previous table, and the poster's own
CSVs stay. While `synthetic.flag` is in that folder, every figure is stamped SYNTHETIC: delete it
once every table comes from real runs.

## Runs and provenance

Every stage folder has `config.json`, `run.json` (links to its input run), the data, and
`provenance.json`. `provenance.json` gets one entry per start or resume: the Git commit, any
uncommitted diff, packages, GPUs, and server/reader identities. It is a record and never blocks a
resume. Runs made before the November 2026 refactor use the old format: read them with
`git checkout 016b072`.
