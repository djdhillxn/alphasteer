# Datasets, offline corpora, and evaluation protocols

`OpenResearcher` supplies training questions and its dedicated 500,000-document offline web corpus. `BrowseComp-Plus`, `DR-Tulu2-Finance`, and `FRAMES` (over offline English Wikipedia) form the zero-API evaluation suite; see the [evaluation guide](README.md#evaluation).

## Official releases and offline search corpora

| Dataset | Official questions and splits | Official train split | Paired offline corpus (`data/corpora/`) | Important metadata and capabilities |
| --- | --- | --- | --- | --- |
| **OpenResearcher** | **6,102** MiroVerse research tasks (`OpenResearcher/OpenResearcher-Corpus-Gold-Doc`) | **Yes** (`train`: **2,370** strict-English, single-line concise-answer rows with verified non-empty gold web pages) | **`openresearcher`**: **500,000** web pages (~9,175 gold pages + seeded FineWeb distractors from `OpenResearcher/OpenResearcher-Corpus` shards 0–3) | Stratified across 4 `pass_rate` tiers (`3 : 3 : 2 : 12` per 20 rows across the first 2,020 rows). Query `4609` is excluded for 5-gram overlap with BrowseComp. MiroVerse's trailing `\boxed{}` instruction is stripped from 774 questions; the record keeps the original in `question_original`. [Gold-doc release](https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Corpus-Gold-Doc), [corpus release](https://huggingface.co/datasets/OpenResearcher/OpenResearcher-Corpus) |
| **BrowseComp-Plus** | **830** decrypted English test queries (`Tevatron/browsecomp-plus`) | None | **`browsecomp_plus`**: **100,195** human-verified web pages (`Tevatron/browsecomp-plus-corpus`) | Fixed-corpus counterpart to BrowseComp-EN, eliminating live-web API drift. Topics (`Art`, `History`, etc.) are joined from the pinned official BrowseComp CSV. [Queries](https://huggingface.co/datasets/Tevatron/browsecomp-plus), [corpus](https://huggingface.co/datasets/Tevatron/browsecomp-plus-corpus) |
| **DR-Tulu2-Finance** | **100** multi-step SEC/financial QA tasks (`allenai/dr-tulu2-finance`) | Held out (`official_training_split: false`) | **`dr_tulu2_finance`**: **3,939** full-text SEC EDGAR filings and press releases (`corpus/part-00000.parquet`) | Multi-step numerical and financial reasoning (`Percentage`, `Spread / basis points`, `Multiple / ratio`, `Currency / numeric`). [Official release](https://huggingface.co/datasets/allenai/dr-tulu2-finance) |
| **FRAMES** | **824**, one `test` split (`google/frames-benchmark`) | None | **`wikipedia_en`**: **6,407,814** English Wikipedia articles (`wikimedia/wikipedia`, `20231101.en`) | Multi-hop factual QA grounded in English Wikipedia (`reasoning_types` labels). [FRAMES](https://huggingface.co/datasets/google/frames-benchmark), [Wikipedia](https://huggingface.co/datasets/wikimedia/wikipedia) |

The earlier live-web sets (`deepforge` for training; `browsecomp` and `gaia` for evaluation) are removed. Runs made with them are read by checking out their recorded commit (the last is `82386d7`).

## Training versus evaluation in this project

SFT collection and RL read disjoint slices of `OpenResearcher`'s 2,370-row `train` split, interleaved with the 20-row tier schedule `[4, 1, 4, 2, 4, 4, 3, 4, 1, 4, 2, 4, 4, 3, 4, 1, 4, 2, 4, 4]` (`3 : 3 : 2 : 12` across `GPT-OSS-120B` `pass_rate` tiers 1–4 across the first **2,020** rows):

| Use | Rows | Tiers 1 / 2 / 3 / 4 | Offline corpus |
| --- | --- | --- | --- |
| SFT collection (one attempt per question) | 0–999 | 150 / 150 / 100 / 600 | `openresearcher` (500K docs) |
| Unused reserve | 1,000–1,019 & 2,020–2,369 | 95 / 3 / 38 / 234 | — |
| RL file (`configs/rl_data.json`), read in order; 30-step run uses rows 1,020–1,979 | 1,020–2,019 | 150 / 150 / 100 / 600 | `openresearcher` (500K docs) |

Strict corpus isolation:
- SFT collection, steering, and RL query **only** `openresearcher`.
- `browsecomp_plus`, `dr_tulu2_finance`, and `wikipedia_en` are mounted **only** during their respective evaluation runs (`configs/eval.json`), and every `tool_cache` entry keys on `(corpus, corpus_sha256)` so shared evaluation caches never cross-contaminate benchmarks.
- One blocklist (`blocked` in `configs/datasets.json`) withholds Hugging Face domains, URLs naming any benchmark or training release, and pages carrying BrowseComp's canary: from the training questions' gold pages, from the training corpus, and from every search and browse result.

## Offline tool architecture

Every stage (`baseline`, `steer`, `evaluate`, and `verl` RL) talks to `python src/main.py serve-corpus` (`127.0.0.1:8008`), backed by:
- **Search (`search`):** Rust `tantivy` inverted BM25 index over URL tokens (`0.5x`), title (`2.0x`), and Porter-stemmed body (`1.0x`), returning top-10 `{title, url, snippet}` hits in ~2–15 ms on CPU (`0 GB` GPU memory).
- **Browse (`browse`):** Thread-safe read-only SQLite page lookup (`url` and canonicalized `norm_url`) paired with deterministic Okapi BM25 ($k_1 = 1.5, b = 0.75$) over overlapping 400-word windows (`80`-word overlap), returning up to 3 merged excerpts in document order with original Markdown tables and newlines intact.

## Metrics and comparability

- **Accuracy / one attempt:** fraction of questions answered correctly under the stated inference budget (`BrowseComp-Plus`, $k = 1$).
- **Avg@k:** mean correctness across $k$ attempts (`DR-Tulu2-Finance` and `FRAMES`, $k = 4$).
- **Pass@k:** probability of at least one success in $k$ attempts.
- **Provenance:** `WebTools` records `corpus`, `corpus_sha256`, `corpus_documents`, the excerpt method (`offline-bm25-okapi-v1`), and the blocklist's digest (`blocked_sha256`) in every run's `provenance.json`.
