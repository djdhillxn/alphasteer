# Datasets and evaluation protocols

Releases verified against official sources and primary papers on **23 October 2026**;
the evaluation sets were added on **23 November 2026**. DeepForge is the training pool.
FRAMES, GAIA (text-only 103), BrowseComp (a 200-question sample) and a held-out DeepForge
slice are the evaluation sets (`configs/eval.json`, see "Evaluation sets" below).

## Official releases and the meaning of a benchmark score

| Dataset | Official questions and splits | Official train split | What researchers commonly evaluate | Important metadata / capabilities |
| --- | --- | --- | --- | --- |
| **FRAMES** | **824**, one `test` split | None | Full 824-question test set; explicitly identify any smaller pilot | Multi-hop factual QA; reference answers, Wikipedia links, numerical/tabular/temporal/multiple-constraint/post-processing labels. [Official release](https://huggingface.co/datasets/google/frames-benchmark) |
| **BrowseComp (English)** | **1,266**, public test release | None | Full English test release; some papers use named checkpoint-development subsets | Hard-to-find factual answers requiring persistent browsing. Publisher distributes an obfuscated CSV with problem, answer, topic and canary. This is distinct from BrowseComp-ZH, BrowseComp-Plus and multimodal variants. [Publisher](https://openai.com/index/browsecomp/), [official loader](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/browsecomp_eval.py) |
| **GAIA 2023** | **466**: **165 validation**, **301 test** in the current leaderboard/release convention | None | Full validation 165; official hidden-answer test 301; or a specified **103-question text-only validation subset** in many search-agent papers | Three difficulty levels; browsing, reasoning, computation and multimodal/file tasks. Validation answers are accessible after the gate; test answers remain hidden. [Dataset card](https://huggingface.co/datasets/gaia-benchmark/GAIA), [official split denominators](https://huggingface.co/spaces/gaia-benchmark/leaderboard/blob/main/app.py), [103-question protocol example](https://arxiv.org/html/2509.06501v1#S4.SS1) |
| **DeepForge-QA (OffSeeker)** | **66,003** raw QA pairs (`deepforge-qa.jsonl`) | **Yes** (`train`: **35,672** strict-English rows; **8,160** Phase-1 1-hop/2-hop-skewed stratified prefix) | Training pool for multi-hop search/browse agents (e.g., 6k English QA in SSPO; 66k in OffSeeker) | Entity-graph multi-hop QA with reasoning `depth` $\in \{1,2,3,4\}$, `entity`, `original_question`, and `extra_info.transition_path`. Disjoint from FRAMES, BrowseComp, and GAIA. [Official release](https://huggingface.co/datasets/OffSeeker/DeepForge), [OffSeeker paper](https://arxiv.org/abs/2601.18467) |

GAIA's original paper discusses a 166/300 division, whereas the current official
leaderboard explicitly uses 165/301. Our pins and count checks follow the released
leaderboard convention. The level-specific configurations are views of the same
tasks, not additional datasets to concatenate.

GAIA's level 1/2/3 counts are **53/86/26** in validation and **93/159/49** in
test. [Official leaderboard constants](https://huggingface.co/spaces/gaia-benchmark/leaderboard/blob/main/app.py).

An unqualified “GAIA score” does not identify its evaluation set. Full validation,
the curated text-only subset, and hidden-answer test scores are different results.
Our `attachment_free` inspection flag only checks whether an attached file exists.
The curated subset is pinned separately as `text103`: WebThinker's released list
(`data/GAIA/dev.json` at commit `991ff7775231823b2059e2409e2d9ff70c144932`, SHA256
`f3b0d1ac…7b09`), which WebShaper, WebExplorer, SSPO, OffSeeker and MiroThinker report
as "GAIA". It has 103 validation tasks at levels 39/52/12, none with an attachment;
the download checks all three properties against the official release. We keep every
GAIA record and asset rather than discarding tasks.

## Training versus evaluation in this project

The proposed “take each dataset's training split” step cannot be applied directly
to these three releases: none supplies the ordinary supervised train split being
assumed. Downloading reference answers does not turn a test split into a training
split.

This project therefore trains on DeepForge alone and keeps FRAMES, BrowseComp and
GAIA for evaluation. The October FRAMES pilots were collection and selector
experiments; their interventions never enter an SFT buffer, because a checkpoint
trained on benchmark questions measures adaptation to exposed records, not held-out
generalization.

DeepForge itself is partitioned by contiguous slices of the stratified training
split (`stratified_index`). The slices are disjoint, which was checked by question ID:

| Rows | Use |
| --- | --- |
| 0–1,499 | SFT collection (baseline → grade → steer), planned |
| 3,000–3,999 | RL training questions (`configs/rl_data.json`) |
| 7,460–7,959 | evaluation held-out set (DF-HO, `configs/eval.json`) |
| 7,960–8,159 | RL validation (DF-val), used for every training decision |

All of them lie inside the 8,160-row prefix, so each has the 40/50/10% depth-1/2/3 mix.

Because DeepForge, FRAMES and BrowseComp copies are on the web, the search and browse
tools block Hugging Face, URLs that name a benchmark or DeepForge, and pages carrying
BrowseComp's canary (`tools.blocked` in `configs/deepforge.json`). This applies to
collection, RL and evaluation alike. Each tool result records how many sources it withheld.
Mirrors the list does not name can still get through, so evaluation traces still need the
leakage audit planned in EVAL_PLAN §4.1 (parthenon).

Relevant examples of how other work separates the roles:

- **Search-R1** merges NQ and HotpotQA training sets and evaluates their
  test/validation sets plus five other QA datasets. It uses a fixed Wikipedia
  corpus, E5 retrieval and Exact Match; its main suite does **not** provide
  FRAMES/BrowseComp/GAIA results. It is an RL/search-method reference, not a
  directly comparable live-web score on our three benchmarks.
  [Paper §4](https://arxiv.org/html/2503.09516v5#S4).
- **SSPO** uses approximately 4k cold-start trajectories and approximately 6k
  DeepForge questions for on-policy training, then evaluates BrowseComp,
  text-only GAIA and FRAMES. It is especially relevant because it uses
  teacher/student disagreement for step weighting on incorrect trajectories.
  Its synchronized self-teacher with evidence anchors differs from our frozen
  larger teacher and accepted corrective replacements.
  [Paper §4.1](https://arxiv.org/html/2608.12764v1#S4.SS1).
- **WebExplorer** synthesizes training QA; **WebSailor** constructs SailorFog-QA.
  Their use of a benchmark's difficulty/style does not imply the benchmark has a
  train split. [WebExplorer](https://arxiv.org/html/2509.06501v1),
  [WebSailor](https://arxiv.org/html/2507.02592v1).

## Reference results near our model scale

All entries are **author-reported percentages**, not local reproductions. Dashes
mean not reported in the cited result. This is a targeted reference table, not a
claim that every row uses an identical scaffold or constitutes today's universal
state of the art.

| Model / training stage | Backbone or nominal scale | BrowseComp EN | GAIA | FRAMES | Evaluation qualifications and primary source |
| --- | --- | ---: | ---: | ---: | --- |
| WebSailor-7B | Qwen2.5-7B | 6.7 | 37.9 | — | GAIA text-only 103; reported pass@1 with nonzero sampling and LLM judge. [Table 1](https://arxiv.org/html/2507.02592v1#S5.SS2) |
| WebExplorer-8B SFT | Qwen3-8B | 7.9 | 43.7 | 72.6 | GAIA text-only 103; Avg@4, DeepSeek-V3 judge; 128K context/up to 100 tool turns. [Table 2 and setup](https://arxiv.org/html/2509.06501v1#S4) |
| WebExplorer-8B RL | Qwen3-8B | 15.7 | 50.0 | 75.7 | Same reporting protocol as the preceding row. [Table 2](https://arxiv.org/html/2509.06501v1#S4) |
| SSPO cold start | Qwen3-8B | 11.7 | 44.8 | 67.2 | Text-only GAIA; Avg@4; same-scaffold comparison below. [Table 3](https://arxiv.org/html/2608.12764v1#S4.SS2) |
| SSPO GRPO | Qwen3-8B | 13.6 | 47.3 | 69.8 | Outcomes from the paper's own GRPO training. [Table 3](https://arxiv.org/html/2608.12764v1#S4.SS2) |
| SSPO | Qwen3-8B | 15.7 | 49.3 | 73.0 | Comparable self-distillation method; its result does not exceed WebExplorer on every column. [Table 3](https://arxiv.org/html/2608.12764v1#S4.SS2) |
| AgentCPM-Explore | Qwen3-4B-Thinking-2507, post-trained | 24.1 | 63.9 | 82.7 | Strong 4B-family reference; includes a Qwen3-14B summarizer. Different checkpoint/scaffold from our original Qwen3-4B. [Table 1 and §3.3](https://arxiv.org/html/2602.06485v1#S3) |
| MiroThinker-v1.0-8B | Qwen3-8B | 31.1 ± 1.6 | 66.4 ± 3.2 | 80.6 ± 0.5 | GAIA text-only 103; Avg@8 on GAIA, Avg@3 on BC/FRAMES; 256K context, up to 600 turns. [Table 1 / §6.1](https://arxiv.org/html/2511.11793v1#S6) |
| IterSynth-8B | Qwen3-8B | 30.9 | 55.3 | — | Recent September 2026 reference; GAIA text-only 103. Reported BC figure includes its “not attempted” resampling strategy; BC without that strategy is 25.7. [Table 1 and Appendix J](https://arxiv.org/html/2609.29444v1) |
| ABSeeker | **Qwen3.5-4B** | 37.3 / 55.3 | 81.6 | — | August 2026 small-model frontier reference; BC without/with context management. Three-run mean, up to 200 calls, 256K context with up to five discard-all rounds for BC. GAIA labeled text-only; exact membership should be checked before reproducing. This is a newer backbone than ours. [Table 2 / Appendix B](https://arxiv.org/html/2608.05102v1) |

Source discrepancy worth retaining: WebExplorer's comparison table lists GAIA
33.0 for WebSailor-7B, while WebSailor's own Table 1 lists 37.9 (33.0 is its 3B
row). The table above uses the originating paper's value; do not silently combine
the two reports.

For our immediate related-work discussion, prioritize **SSPO** for the
distillation mechanism, **WebExplorer** for the search scaffold, and
**AgentCPM-Explore** for a nearby 4B checkpoint. MiroThinker, IterSynth and
ABSeeker show why a 2025 small-model result should not be called current SOTA.
ABSeeker's 4B size alone does not make its newer backbone and inference budget a
matched comparison with our 32K-context/40-tool-call pilot.

## Metrics and comparability

- **Accuracy / one attempt:** fraction of questions answered correctly under the
  stated inference budget.
- **Avg@k:** mean correctness across k attempts; estimates ordinary sampled
  performance with lower variance.
- **Pass@k:** probability of at least one success in k attempts. It benefits from
  more inference attempts and is not interchangeable with Avg@k.
- **Our accepted-intervention fraction:** proportion of failed baseline
  candidates meeting the configured continuation-success threshold. This is
  training-data yield, not an unassisted trained-model benchmark score.

Official GAIA uses normalized answer matching in its leaderboard scoring,
whereas several cited search-agent papers use an LLM judge even on GAIA.
BrowseComp uses answer-equivalence judging; FRAMES results also depend on the
evaluation setup. Record the judge/scorer and reference-answer handling rather
than assuming a shared percentage implies an identical protocol.
[GAIA scoring implementation](https://huggingface.co/spaces/gaia-benchmark/leaderboard/blob/main/scorer.py),
[BrowseComp evaluator](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/browsecomp_eval.py).

When comparing runs, record dataset revision, exact IDs/split/subset, checkpoint,
prompt, search provider, page reader/model, context and output limits, tool budget,
sampling/repeats, judge and scoring rule, infrastructure failures, and evaluation
date. Live-web evidence changes over time. Search access to benchmark answer
repositories is another evaluation-design concern; downloading data locally
does not implement a tool-level benchmark-answer filter.

## What is implemented

- `configs/datasets.json` pins the FRAMES revision, the official BrowseComp CSV
  SHA256, GAIA commit `682dd723ee1e1697e00360edccf2366dc8418dd9`, and
  `OffSeeker/DeepForge` commit `b8f29ea655f1e3e82cc3adcfc6eaa872e087ed6c`
  (`deepforge-qa.jsonl` SHA256
  `cadd4dba6de03c745c67e7fe482180a1c809b36de596df87f299a9fcfb3d8882`). It also defines
  the two evaluation subsets: GAIA `text103` (the list's URL at its commit, SHA256 and
  count) and BrowseComp `sample200` (size, stratification field and seed).
- Every dataset has the same manifest format: source-file checksums plus the checksum
  and count of the normalized `questions*.jsonl`, verified on every load. A changed pin
  or DeepForge stratification asks for a fresh `download`.
- FRAMES preparation keeps the TSV's IDs, answers, Wikipedia links and reasoning-type
  labels.
- DeepForge preparation downloads `deepforge-qa.jsonl` directly via `hf_hub_download`
  (avoiding Hugging Face's schema-cast failure across the repo's separate QA, SFT,
  and DPO files). Of the **66,003** raw rows (`questions-all.jsonl`), **16,882**
  have non-English question/answer text and **13,449** have English question/answer
  text backed by bilingual/non-English entity graphs or scraped web properties.
  The remaining **35,672** strictly English rows (`1: 3,265`, `2: 14,030`,
  `3: 14,729`, `4: 3,648`) form `questions.jsonl` (`split="train"`), deterministically
  shuffled per depth (`seed: 42`) and interleaved using the Phase-1 20-question schedule
  `[1, 2, 1, 2, 3, 1, 2, 1, 2, 2, 1, 2, 1, 2, 3, 1, 2, 1, 2, 2]` (`40%` Depth-1,
  `50%` Depth-2, `10%` Depth-3, `0%` Depth-4; `8 : 10 : 2 : 0` per 20-question block)
  across the first **8,160** questions (`408` full 20-question blocks), with all
  Depth-4 questions deferred to the tail of the split.
- BrowseComp preparation retains the encrypted CSV plus decoded JSONL with
  stable release-row IDs, every original field, and `topic` (the release's
  `problem_topic`). Its 1.20 MB CSV checksum is
  `7b24471cd5b3eb2a46830a14802b5c029ea62f488ff75a0f88af7923d1454abf`. `sample200`
  gives each of the 10 topics its proportional share of 200 (largest remainders get
  the rounding) and draws them with one seeded generator. The result is: TV shows &
  movies 33, Other 31, Science & technology 27, Art 20, History 20, Sports 20, Music
  18, Geography 11, Video games 11, Politics 9.
- GAIA preparation retains both full splits, raw Parquet, the dataset card and
  attachments. It needs `HF_TOKEN` after accepting the official access gate.
  Test-answer placeholders become `answer: null` with
  `answer_available: false`; original values remain in `source_record`.
  Attachments are downloaded as inert files, never executed or extracted.
  Official repository storage is about 0.1 GB; this is not a web-page cache or
  model-weight download. The download also fetches the `text103` list. It checks
  the list's checksum, that the list names 103 validation tasks, and that none
  has an attachment.
- Collection and evaluation refuse questions with an attachment or without a reference
  answer (`agent.selected_records`): the agent can only search and browse, and the
  judge needs the reference.
- Raw assets and normalized records stay under ignored `data/`; GAIA's
  non-crawlable/private distribution condition still applies.

## Evaluation sets

`configs/eval.json` defines the sets and the rows; the README gives the commands.
Every row uses the collection agent unchanged:
- 32,768-token context, at most 40 tool calls, thinking on;
- T 0.6, top-p 0.95, top-k 20;
- the same seed per (question, attempt, turn);
- the Qwen3-32B judge with the training-reward prompt.

| Set | Questions | Attempts | Why |
| --- | --- | --- | --- |
| FRAMES | all 824 | 2 | The full test set, as published |
| GAIA `text103` | 103 | 4 | The literature's subset. It is small, so attempts matter. |
| BrowseComp `sample200` | 200 of 1,266 | 2 | Near the floor at 32K context, and each episode is long. Fixed subsets are common for ablations and checkpoints. |
| DeepForge held-out | rows 7,460–7,959 | 4 (8 for the SFT start) | In-distribution; it defines the hard subset |

**Metrics.**
- Avg@k is the headline. Pass@k and the unbiased pass@j are also reported.
- 95% CIs come from 10,000 bootstrap resamples of questions.
- Each row gets a paired Δ against its reference row.
- Unfinished or ungraded attempts count as wrong and are listed.

**Hard subset.** The DeepForge hard subset is the questions the SFT start fails in its
first four attempts. That row is scored there on attempts 4–7, so the selection does not
lower its own score. The published results above use 128K–256K context and 100–600 turns,
so they are context, not comparisons.

### Verification boundary

- All 1,266 BrowseComp decoded questions and answers matched the publisher's decoder
  (October). `sample200` is deterministic and has the counts above.
- FRAMES was re-prepared locally in the shared format: 824 rows.
- **The real gated GAIA release was not downloaded locally.** The download and the
  `text103` checks ran on a synthetic release built around WebThinker's real list:
  - the list gave 103 tasks at levels 39/52/12 with no attachments;
  - a listed task with an attachment was rejected, and so were a listed task missing
    from the split and the wrong split.
- The DeepForge slices in the table above are disjoint by question ID.
- The evaluation harness was checked against fake vLLM servers; no real model has been
  evaluated with it yet.
