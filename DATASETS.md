# Datasets and evaluation protocols

Verified against official releases and primary papers on **23 October 2026**.
FRAMES remains the active collection experiment. BrowseComp and GAIA are prepared
for download and inspection; no new model experiment or training was started.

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
Our `attachment_free` inspection filter only checks whether an attached file
exists; it is **not** a reconstruction of the curated 103-question subset.
Attachment-free questions can still require capabilities beyond search/browse.
We preserve all GAIA records/assets instead of silently discarding such tasks.

## Training versus evaluation in this project

The proposed “take each dataset's training split” step cannot be applied directly
to these three releases: none supplies the ordinary supervised train split being
assumed. Downloading reference answers does not turn a test split into a training
split.

The current 50-question FRAMES study is a legitimate collection/selector pilot on
benchmark questions. If its accepted interventions train a checkpoint, subsequent
performance on those questions measures adaptation to exposed benchmark records.
Teacher replacements, successful continuations, and the source questions all
belong to the training provenance. Merely excluding a particular failed rollout
while retaining the same question under another attempt does not create held-out
question evaluation.

For paper-style generalization claims, reserve evaluation questions before
training and keep them out of teacher-target collection and tuning. A distinct
training pool or an explicitly declared custom partition is a later research
choice; **this change introduces neither a new training-question source nor an
automatic split**. An evaluation after removing exposed questions must be labeled
as that remaining subset, rather than reported as the untouched full benchmark.

The exporter records `evaluation_exclusions` with original question IDs, source
splits, source revisions, and task hashes. For combined exports these cover all
source questions, conservatively including questions from a source whose
particular record types were filtered out. This records overlap; it does not yet
implement a separate official benchmark-evaluation runner or enforce an
evaluation partition for the user.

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

- `configs/datasets.json` pins the existing FRAMES revision, the official
  BrowseComp CSV SHA256, GAIA commit
  `682dd723ee1e1697e00360edccf2366dc8418dd9`, and `OffSeeker/DeepForge` commit
  `b8f29ea655f1e3e82cc3adcfc6eaa872e087ed6c` (`deepforge-qa.jsonl` SHA256
  `cadd4dba6de03c745c67e7fe482180a1c809b36de596df87f299a9fcfb3d8882`).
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
  Depth-4 questions deferred to the tail of the split. Ready collection configs are in
  `configs/deepforge-100.json`, `configs/deepforge-100-action75.json`, and
  `configs/deepforge-3000.json`.
- BrowseComp preparation retains the encrypted CSV plus decoded JSONL with
  stable release-row IDs and every original field. Its 1.20 MB CSV checksum is
  `7b24471cd5b3eb2a46830a14802b5c029ea62f488ff75a0f88af7923d1454abf`.
- GAIA preparation retains both full splits, raw Parquet, the dataset card and
  attachments. It needs `HF_TOKEN` after accepting the official access gate.
  Test-answer placeholders become `answer: null` with
  `answer_available: false`; original values remain in `source_record`.
  Attachments are downloaded as inert files, never executed or extracted.
  Official repository storage is about 0.1 GB; this is not a web-page cache or
  model-weight download.
- Local manifests verify source/normalized checksums and split counts. Raw
  assets and normalized records stay under ignored `data/`; GAIA's
  non-crawlable/private distribution condition still applies.
- `combine-training` accepts steering-run directories or prepared exports.
  The existing exporter keeps original student records for optional KD/GRPO,
  accepted teacher targets, and correct new student continuation turns.
  `record_kinds` can select accepted teacher records alone.
- Collections require the same student checkpoint/revision and tokenizer.
  Exact training records are deduplicated; conflicting original/KD metrics
  fail clearly. Original attempts retain their IDs; a separate episode-hash
  group key distinguishes independent rollouts whose attempt numbers coincide.
  Identical original trajectories referenced by multiple runs do not become
  extra GRPO samples.
- Records are deterministically shuffled. This does not impose equal dataset
  weighting: larger sources contribute more records. Manifests report source
  outcomes, per-dataset/per-kind counts, deduplication and evaluation exclusions.
  The existing trainer consumes this format and shuffles each training epoch.

### Verification boundary

All 1,266 BrowseComp decoded questions/answers matched the publisher's decoder
in a temporary directory, including checksum rejection and cached preparation.
GAIA's format/authentication path was exercised with synthetic Parquet and
attachment fixtures; **the real gated release was not downloaded locally**.
The real FRAMES export contains **132 student, 14 accepted teacher, and 38 correct
continuation turns**. Duplicate-source combination, synthetic cross-dataset
mixing, independent attempt grouping, model mismatch rejection and CPU group
labels were checked without optimizer updates. README contains the runnable
commands. New benchmark collection, GAIA modality tools, official evaluation
adapters, dataset balancing and GPU training remain future work.
