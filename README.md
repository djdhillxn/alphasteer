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

```bash
python src/main.py download --dataset deepforge           # training pool (strict-English, depth-stratified)
python src/main.py download --dataset frames              # evaluation; also browsecomp, gaia (needs HF_TOKEN)
python src/main.py inspect --dataset deepforge --index 0 --count 2
```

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

`configs/sft.json` lists the runs to combine (`sources`) and the training settings; `base_config`
names the student to train. Each source has a `kind`:

| Kind | Run | Records |
| --- | --- | --- |
| `accepted` | steering | the accepted teacher turns (validated turns, ours) |
| `rescued_trajectories` | steering | every assistant turn on the same accepted branch, including the original prefix and successful continuation |
| `interventions` | steering | every teacher turn that completed the rescue check, accepted or not |

`configs/sft_smoke.json` builds a one-epoch smoke buffer of `interventions` from a small steering
run (`runs/deepforge-8b-smoke-steering`), for the first VM check of memory and timing.

```bash
python src/main.py prepare-sft --config configs/sft.json
CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc-per-node=1 src/trainer.py --config configs/sft.json
```

Prepare the sparse production buffer first. Its `collection.json` freezes the completed index.
Dense preparation reads that snapshot and verifies the matched branches, groups, and held-out
questions. The smoke configuration accepts a partial collection.
- **It leaves out, and counts in `manifest.json`:**
  - turns that are not one whole think block followed by `<|im_end|>`, or were cut off;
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
`configs/sft_dense.json` in both commands with the same steering sources and seed. Both arms use
the successful continuation of each accepted intervention. They therefore share their groups and
take the same optimizer steps over the same branches. Dense SFT supervises
every assistant turn of a branch, the intervention-only arm only its teacher turn.

`heldout` samples teacher turns that completed the rescue check without being accepted, the same
set for both arms: one per question, never from a question with an accepted turn. Their questions
are left out of every source. The trainer reports their mean
NLL before the first step and after each epoch. `checkpoint_output/metrics.jsonl` holds one row
per optimizer step and one per held-out evaluation. Step rows have the loss, gradient norm, LR,
turns, tokens, seconds, and peak GPU and CPU memory. The final bf16 export records its parent, data
and schedule (`training_lineage.json`); `eval-report` notes it if the matched arms differ.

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

`src/mixed_rloo.py` adds mixed-policy RLOO, the method of this project. The student makes 4
on-policy rollouts per question, and every group is credited leave-one-out (RLOO). When all 4
fail (all of them judged; a tool-provider or judge failure keeps the group as it is), the group is
steered:
- the live rollout policy and teacher score each eligible failed rollout with collection's top-20
  rule. The largest winning drift score selects the source, then turn divergence breaks ties,
  then a draw seeded by question and step. The group record retains each source score;
- the teacher writes turn s* in the student's exact context. The turn must pass collection's
  acceptance rule (a complete, well-formed turn whose tool calls are valid and fit the remaining
  budget); one that fails is resampled once. A turn dropped twice leaves the group as its 4
  failures;
- its tools run once. One student continuation joins the four on-policy rollouts.

Credit is RLOO over the whole group: each member's reward minus the mean reward of the others. With
all 4 on-policy rollouts failed and one steered rollout correct, each on-policy rollout gets −0.25
and the correct steered rollout +1.0. Only tokens the student sampled get this credit; a steered
rollout's copied prefix and the teacher's turn are context, and so are the source rollout's own
turns before s*, which the steered rollouts share. The teacher's turn adds β · Q · (its mean token
NLL) to the loss, averaged over the questions of a mini-batch: SFT's loss, applied online, weighted
by Q, the share of the steered rollouts that are correct. β is `imitation_coef` (1); at 0 the
teacher's turn would only place the student in a better state. The module docstring has the full
method.

[configs/rl_mixed_rloo.yaml](configs/rl_mixed_rloo.yaml) is the run. It sets:
- 4 on-policy rollouts per question, and one steered continuation in an all-fail group;
- token-mean loss with truncated importance weights, and fused log-probabilities (as in SFT);
- lr 2e-6;
- 30 steps of 32 questions, read in file order;
- the 2-GPU layout.

```bash
python src/main.py prepare-rl          # configs/rl_data.json -> runs/rl-data/deepforge-rl/train.parquet
PYTHONPATH="$PWD/src" python -m verl.trainer.main_ppo --config-path="$PWD/configs" --config-name=rl_mixed_rloo
```

verl gathers a group by question, so a steered group's 5 rollouts train together, and it pads each
step's batch to whole mini-batches with no-op rows: a step with many steered groups takes one more
optimizer update.

**Smoke test.** It runs on the base model, so it can run before the SFT checkpoint exists. Run one
step, then delete `checkpoints/smoke-*` and `runs/smoke-*`:

```bash
base=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots/b968826d9c46dd6066d109eabc6255188de91218
PYTHONPATH="$PWD/src" python -m verl.trainer.main_ppo --config-path="$PWD/configs" --config-name=rl_mixed_rloo \
  actor_rollout_ref.model.path=$base trainer.total_training_steps=1 data.train_batch_size=4 \
  actor_rollout_ref.actor.ppo_mini_batch_size=4 trainer.experiment_name=smoke-mixed-rloo
```

Expect `actor/imitation_loss` above 0 once a group was steered and one of its steered rollouts was
correct. Record the step's stage times and peak memory on both GPUs, and its teacher drops and cap
hits. The group record includes the drift score for each candidate rollout and token retention on the first steered generation.

**Budget.** Time the first three steps. If 30 steps would not fit the calendar, use
`trainer.total_training_steps=20`.

Metrics, besides verl's:
- `alphasteer/root_accuracy` is the policy's unassisted accuracy on each step's new questions: its
  on-policy rollouts. `alphasteer/answered`, `response_cap` (stopped by verl's 16,384-token
  response cap), `infrastructure_errors`, `tool_calls`, `search_queries`, `browses` and
  `generated_tokens` describe the same rollouts, as do `early_answer` (answered after at most two
  tool calls) and `early_wrong` (those judged wrong; evaluation's early-wrong rate).
  `alphasteer/invalid_rows` is the share of the update's rows without a valid outcome (a
  tool-provider or judge failure); they carry no gradient.
- `alphasteer/entropy` is the policy's token-mean entropy over its on-policy tokens before the
  step's update; `_think` and `_action` split it into reasoning and the tool call or answer after
  it (`selection.token_roles`). verl's `actor/entropy` also counts the steered rollouts.
- `compute/*`, for the compute table:
  - student trajectories;
  - freshly generated student tokens;
  - judge calls;
  - the teacher's scoring prefill and generated tokens.
- `steered/*`:
  - the all-fail and steered questions, and the skips by reason;
  - the teacher turns dropped, by reason;
  - Q, the share of steered groups with Q > 0, the applied weight β·Q, and the trained teacher
    tokens;
  - cap hits of the steered rollouts;
  - the entropy of the steered rollouts' own tokens (after the teacher turn), split the same way;
  - `steered/teacher_nll[_think|_action]`: the student's mean NLL of each teacher turn before the
    step's update (the quantity the imitation term trains), averaged over the step's turns;
  - where the step's signal comes from: the questions that train something, in ordinary groups
    and in steered groups, and the ordinary questions with every rollout correct (no signal).
- `actor/imitation_loss`. Each all-fail group is also saved as one JSON under
  `runs/<experiment>/steered/`.

Before launching:
- Launch from the repository root with `PYTHONPATH="$PWD/src"`; the config resolves repository
  paths with `$PWD`, and verl's processes import our modules from there.
- Export the tool credentials as for collection; rollouts search and browse live. If
  `alphasteer/invalid_rows` exceeds 0.25, a provider or the judge is failing: stop the run, fix
  the cause, and rerun the same command. verl resumes from the newest recovery checkpoint.
- Two GPUs: the 8B policy trains and generates on one (FSDP2 keeps its training state in CPU
  memory), and the Qwen3-32B judge and teacher has the other.
- Disk: each recovery checkpoint is ~98 GB, and verl keeps the newest two (~196 GB). Once the final
  step is merged to `hf` (see Evaluation) and loads, its `global_step_*/actor` directories can go.

The run initializes from the intervention-only SFT export and records its weight digest in
`checkpoints/<experiment>/lineage.json`. Training uses DeepForge only. verl's required validation
loader points at the training file with initial and periodic validation disabled. Every ten steps
verl saves a recovery checkpoint. Training rollouts and steered-group records live under
`runs/<experiment>/`.

`requirements.txt` installs CPU PyTorch and verl on a laptop. That is enough to compose the config
and run the agent loop, the mixed-policy worker, the credit, the loss and the reward without a GPU;
vLLM and training need the GPU machine.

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
| BrowseComp-EN | 1,266 English test questions | 4 | 5,064 |
| GAIA-103 | 103 pinned text-only validation questions | 4 | 412 |
| FRAMES | 824 test questions, open web | 4 | 3,296 |

A row is 8,772 attempts.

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

Their outputs and tool cache live in `runs/eval-dev/`. A row's `profile.json` records elapsed
time, newly graded attempts/hour, disk growth, provider failures and peak sampled GPU memory. The
report includes search queries, reader chunks and cache usage per attempt.

For a first cost estimate of a row, divide its 5,064 BrowseComp attempts by the BrowseComp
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
run's initialization) is a note beside the scores in both reports; it never withholds them.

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
