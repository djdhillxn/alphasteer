# Datasets, offline corpora, and evaluation protocols

`OpenResearcher` supplies training questions and its dedicated 500,000-document offline web corpus. The current launch evaluates on `BrowseComp-Plus`. `DR-Tulu2-Finance` and `FRAMES` remain held-out dataset definitions; their corpora have no dense index. See the [evaluation guide](README.md#evaluation).

## Official releases and offline search corpora

| Dataset | Official questions and splits | Official train split | Paired offline corpus (`data/corpora/`) | Important metadata and capabilities |
| --- | --- | --- | --- | --- |
| **OpenResearcher** | **6,102** MiroVerse research tasks (`OpenResearcher/OpenResearcher-Corpus-Gold-Doc`) | **Yes** (`train`: **2,367** strict-English, single-line concise-answer rows with at least one non-empty gold web page) | **`openresearcher`**: **500,000** web pages (~9,175 gold pages + seeded FineWeb distractors from `OpenResearcher/OpenResearcher-Corpus` shards 0–3) | Stratified across 4 `pass_rate` tiers (`3 : 3 : 2 : 12` per 20 rows across the first 2,000 rows). Excluded (`excluded_query_ids`): query `4609` for 5-gram overlap with BrowseComp; queries `422`, `516` and `1195`, whose problem is stated only in an attached recording. MiroVerse's trailing `\boxed{}` instruction is stripped from 774 questions; the record keeps the original in `question_original`. [Gold-doc release](https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Corpus-Gold-Doc), [corpus release](https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Corpus) |
| **BrowseComp-Plus** | **830** decrypted English test queries (`Tevatron/browsecomp-plus`) | None | **`browsecomp_plus`**: **100,195** human-verified web pages (`Tevatron/browsecomp-plus-corpus`) | Fixed-corpus counterpart to BrowseComp-EN, eliminating live-web API drift. Topics (`Art`, `History`, etc.) are joined from the pinned official BrowseComp CSV. [Queries](https://huggingface.co/datasets/Tevatron/browsecomp-plus), [corpus](https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus) |
| **DR-Tulu2-Finance** | **100** multi-step SEC/financial QA tasks (`allenai/dr-tulu2-finance`) | Held out (`official_training_split: false`) | **`dr_tulu2_finance`**: **3,939** full-text SEC EDGAR filings and press releases (`corpus/part-00000.parquet`) | Multi-step numerical and financial reasoning (`Percentage`, `Spread / basis points`, `Multiple / ratio`, `Currency / numeric`). [Official release](https://huggingface.co/datasets/allenai/dr-tulu2-finance) |
| **FRAMES** | **824**, one `test` split (`google/frames-benchmark`) | None | **`wikipedia_en`**: **6,407,814** English Wikipedia articles (`wikimedia/wikipedia`, `20231101.en`) | Multi-hop factual QA grounded in English Wikipedia (`reasoning_types` labels). [FRAMES](https://huggingface.co/datasets/google/frames-benchmark), [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) |

The earlier live-web sets (`deepforge` for training; `browsecomp` and `gaia` for evaluation) are removed. Runs made with them are read by checking out their recorded commit (the last is `82386d7`).

## Training versus evaluation in this project

Collection, the pilot and RL read disjoint slices of `OpenResearcher`'s 2,367-row `train` split, interleaved with the 20-row tier schedule `[4, 1, 4, 2, 4, 4, 3, 4, 1, 4, 2, 4, 4, 3, 4, 1, 4, 2, 4, 4]` (`3 : 3 : 2 : 12` across `GPT-OSS-120B` `pass_rate` tiers 1–4 across the first **2,000** rows):

| Use | Rows | Tiers 1 / 2 / 3 / 4 | Offline corpus |
| --- | --- | --- | --- |
| SFT collection (one baseline per question) | 0–999 | 150 / 150 / 100 / 600 | `openresearcher` |
| Collection pilot | 1,000–1,039 | 6 / 6 / 4 / 24 | `openresearcher` |
| RL pool (`configs/rl_data.json`), read in order | 1,040–2,319 | 200 / 145 / 134 / 801 | `openresearcher` |
| Unused | 2,320–2,366 | 38 / 0 / 0 / 9 | — |

RL reads the pool 64 questions a step until its time budget ends (README). Six steps take rows 1,040–1,423 (tiers 58 / 58 / 38 / 230); rows from 2,000 on follow no tier schedule, and a run reaches them only after 15 steps.

The tier is the pass rate of `GPT-OSS-120B`, OpenResearcher's own teacher, not of our student: tier 1 is 0, tier 2 ≤ 0.4, tier 3 ≤ 0.8, tier 4 above. The steering summary reports acceptance per tier (`completed_by_tier`, `accepted_by_tier`).

Gold pages make a question's evidence searchable; they do not prove it solvable. Of the 2,367 kept questions, 1,951 (82.4%) keep every scraped gold page and 204 keep only one.

Strict corpus isolation:
- SFT collection, steering, and RL query **only** `openresearcher`.
- BrowseComp-Plus uses its own corpus during evaluation. Cache keys include the corpus identity and, for search and excerpt ranking, the retriever identity.
- One blocklist (`blocked` in `configs/datasets.json`) withholds Hugging Face domains, URLs naming any benchmark or training release, and pages carrying BrowseComp's canary: from the training questions' gold pages, from the training corpus, and from every search and browse result.

Contamination audit (Dec 6), all 6,102 OpenResearcher questions against BrowseComp's 1,266 (BrowseComp-Plus's 830 are a subset):
- **N-grams:** only query 4609 shares most of its 5-grams with a BrowseComp question (containment 0.67), and it is excluded. The next highest containment is 0.25, a single shared phrase. Other shared 5-grams are boilerplate ("what is the name of", "national register of historic places"). On 8-grams, no other question reaches 0.2.
- **Paraphrase screen:** the highest IDF-weighted word overlap of a kept question with any BrowseComp question is 0.15.
- **Shared answers:** 136 questions (73 kept) share a normalized answer with a BrowseComp question. These are short common answers ("4", "1960", "Romania"), and no pair's questions overlap by more than 0.06.

## Offline tool architecture

The corpus server uses the configured Qwen3 embedder for search queries and page windows. The
OpenResearcher index uses locally encoded 0.6B vectors (2,048-token limit). BrowseComp-Plus imports the published 8B
vectors. Both indexes are loaded into system RAM.

- **Search** ranks pages by cosine similarity and returns up to 10 hits with titles, URLs, and snippets.
- **Browse** looks up page text in SQLite and ranks overlapping 400-word windows with the same embedder. It returns up to three merged excerpts in document order.

## Metrics and comparability

- **Avg@2** measures mean correctness across the two BrowseComp-Plus draws per question.
- **Pass@2** measures the fraction of BrowseComp-Plus questions with at least one correct draw.
- **Outside dev50:** the 50 `dev50` questions are run first to measure time, so every report also gives the other 780.
- **Provenance** records corpus, retriever, excerpt method, and blocklist identities in each run.
