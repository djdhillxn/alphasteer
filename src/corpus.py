"""Offline corpora: SQLite page stores, dense Qwen3-Embedding indexes, and the local corpus server.

Each prepared corpus lives under `data/corpora/<name>/`:
  pages.sqlite   compressed full text keyed by doc_num, source docid, exact URL and canonical URL
  manifest.json  pinned upstream revisions, document count and content digest (`download-corpus`)
  dense/         the corpus's retriever index (`index-corpus`): embeddings.npy (float32, unit norm,
                 one row per embedded page), doc_nums.npy (each row's page) and manifest.json

Search is exact cosine search over every page embedding: a flat inner-product index over unit
vectors, as BrowseComp-Plus searches its corpus with FAISS. As Qwen3-Embedding and BrowseComp-Plus
do, a query carries the web-search instruction (QUERY_INSTRUCTION), a page carries none, and every
sequence ends with <|endoftext|>, the token the model pools. `browse` ranks a page's overlapping
word windows against its query with the same model.

One `serve-corpus` process keeps each corpus's embeddings in CPU memory, reads pages from SQLite,
and asks the `serve-embedder` vLLM server (config section `embedder`) to embed queries and windows,
so collection threads and verl's Ray workers share one index.
"""

import hashlib
import json
import os
import pickle
import random
import re
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import zlib
from collections import OrderedDict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse, urlsplit

import numpy as np

from data import blocked_rules, blocked_source, dataset_registry, file_sha256, json_sha256, load_json, save_json


ROOT = Path(__file__).resolve().parents[1]
FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
WORD_SPAN_RE = re.compile(r"\S+")
TOKEN_RE = re.compile(r"[a-z0-9]+")
MAX_STORED_CHARS = 750_000
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "he", "her", "his",
    "how", "in", "is", "it", "its", "of", "on", "or", "that", "the", "their", "there", "these", "they",
    "this", "to", "was", "were", "what", "when", "where", "which", "who", "whom", "why", "with",
})
# Qwen3-Embedding's query prompt for web search: its sentence-transformers `query` prompt, which
# BrowseComp-Plus's searcher also prepends. Pages and browse windows are embedded without a prompt.
QUERY_INSTRUCTION = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"
QUERY_MAX_TOKENS = 512        # BrowseComp-Plus's query length (Tevatron `query_max_len`)
WINDOW_MAX_TOKENS = 1024      # a 400-word browse window is about 550 tokens; a longer one is cut
CHARS_PER_TOKEN_BOUND = 12    # text is cut to 12 characters per allowed token before tokenizing
WINDOW_CACHE_BYTES = 2 * 1024 ** 3   # window embeddings kept per corpus, newest first
EMBED_REQUEST_INPUTS = 64     # sequences per /v1/embeddings request
# `index-corpus` has the GPU to itself.
ENCODE_BATCH_PAGES = 1024
ENCODE_ENGINE = {
    "gpu_memory_utilization": 0.45,
    "max_num_seqs": 128,
    "max_num_batched_tokens": 16384,
    "enforce_eager": True,
    "enable_chunked_prefill": False,
}


def corpus_settings(name):
    registry = dataset_registry()
    corpora = registry.get("corpora", {})
    if name not in corpora:
        raise ValueError(f"Unknown corpus: {name!r} (expected one of {', '.join(corpora)})")
    return {"name": name, **corpora[name]}


def retriever_settings(name):
    """The embedding model and index source a corpus is searched with (`retriever` in datasets.json)."""
    settings = corpus_settings(name)
    if "retriever" not in settings:
        raise ValueError(f"Corpus {name} has no retriever in configs/datasets.json, so it cannot be searched")
    return settings["retriever"]


def valid_http_url(value):
    if not isinstance(value, str) or not value.strip():
        return False
    parsed = urlparse(value.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.hostname) and not parsed.username and not parsed.password


def ensure_url(raw_url, corpus_name, docid):
    """Guarantee every stored page carries an HTTP(S) URL accepted by `tools.public_url`."""
    candidate = (raw_url or "").strip()
    if valid_http_url(candidate):
        return candidate
    if candidate and "://" not in candidate and valid_http_url("https://" + candidate):
        return "https://" + candidate
    safe_host = re.sub(r"[^a-z0-9-]", "-", corpus_name.casefold()).strip("-") or "corpus"
    return f"https://{safe_host}.corpus.local/doc/{docid}"


def canonical_url(url):
    """Normalize scheme, host case, percent-encoding, trailing slash, and fragments for fallback lookup."""
    try:
        parts = urlsplit((url or "").strip())
    except ValueError:
        return (url or "").strip()
    host = (parts.hostname or "").rstrip(".").casefold()
    port = f":{parts.port}" if parts.port and parts.port not in (80, 443) else ""
    path = unquote(parts.path or "/")
    if host.endswith("wikipedia.org") and path.startswith("/wiki/"):
        path = "/wiki/" + path[6:].replace(" ", "_")
    if len(path) > 1:
        path = path.rstrip("/")
    query = f"?{parts.query}" if parts.query else ""
    return f"https://{host}{port}{path}{query}"


def extract_title_and_body(text, url, explicit_title=None):
    """Strip optional YAML frontmatter (BrowseComp-Plus) and derive a concise title when absent."""
    raw = (text or "").strip()
    meta_title = None
    match = FRONTMATTER_RE.match(raw[:4096])
    if match:
        header = match.group(1)
        raw = raw[match.end():].strip() or raw
        for line in header.splitlines():
            if line.casefold().startswith("title:"):
                meta_title = line.split(":", 1)[1].strip().strip("\"'")
                break
    raw = raw[:MAX_STORED_CHARS]
    title = (explicit_title or meta_title or "").strip()
    if not title and raw:
        first_line = next((line.strip().lstrip("#").strip() for line in raw.splitlines() if line.strip()), "")
        if 0 < len(first_line) <= 180:
            title = first_line
    if not title:
        path = unquote(urlsplit(url).path).strip("/")
        title = path.rsplit("/", 1)[-1].replace("_", " ").replace("-", " ") if path else url
    return title[:240], raw


def snippet_terms(text):
    """Casefolded alphanumeric terms plus 5-character stems: what a snippet window is matched on."""
    words = [tok for tok in TOKEN_RE.findall((text or "").casefold()) if tok not in STOPWORDS]
    return words + [tok[:5] for tok in words if len(tok) >= 6]


def make_snippet(text, query, max_chars=300):
    """A search result's snippet: the ~45-word window near the start of the page sharing the most
    query terms, as a web search engine shows the matching text under each result."""
    clean = " ".join((text or "")[:24000].split())
    if len(clean) <= max_chars:
        return clean
    q_terms = set(snippet_terms(query))
    if not q_terms:
        return clean[:max_chars].rsplit(" ", 1)[0] + "..."
    words = clean.split()
    window, stride = 45, 25
    best_score, best_start = -1, 0
    for start in range(0, max(1, len(words) - window + 1), stride):
        overlap = len(q_terms & set(snippet_terms(" ".join(words[start:start + window]))))
        if overlap > best_score:
            best_score, best_start = overlap, start
    snippet = " ".join(words[best_start:best_start + window])
    if len(snippet) > max_chars:
        snippet = snippet[:max_chars].rsplit(" ", 1)[0]
    prefix = "..." if best_start > 0 else ""
    suffix = "..." if best_start + window < len(words) else ""
    return f"{prefix}{snippet}{suffix}"


def page_windows(text, window_words, overlap_words, max_page_words):
    """(windows, spans, truncated, raw): overlapping word windows (first word, end word, text) of a page.

    Windows are sliced at the page's own character offsets (`WORD_SPAN_RE`), so Markdown tables,
    headings and newlines survive. A page of at most window + overlap words is one window.
    """
    raw = (text or "").strip()
    spans, truncated = [], False
    for index, match in enumerate(WORD_SPAN_RE.finditer(raw)):
        if index >= max_page_words:
            truncated = True
            break
        spans.append(match.span())
    if not spans:
        return [], spans, truncated, raw
    if len(spans) <= window_words + overlap_words:
        return [(0, len(spans), raw[spans[0][0]:spans[-1][1]])], spans, truncated, raw
    windows = []
    for start in range(0, len(spans), max(1, window_words - overlap_words)):
        end = min(len(spans), start + window_words)
        windows.append((start, end, raw[spans[start][0]:spans[end - 1][1]]))
        if end >= len(spans):
            break
    return windows, spans, truncated, raw


def merged_excerpts(windows, spans, raw, chosen):
    """The chosen windows in page order, overlapping ones merged, so no line is shown twice."""
    merged = []
    for index in sorted(chosen):
        start, end, _ = windows[index]
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return [raw[spans[start][0]:spans[end - 1][1]] for start, end in merged]


# ---------------------------------------------------------------------------
# Embeddings: the retriever's tokenizer and the serve-embedder client
# ---------------------------------------------------------------------------

def retriever_tokenizer(retriever):
    """The retriever model's tokenizer at its pinned revision.

    Its post-processor ends every sequence with <|endoftext|>, the token Qwen3-Embedding pools
    (last-token pooling); a tokenizer without it would silently embed the wrong position.
    """
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    path = hf_hub_download(retriever["model"], "tokenizer.json", revision=retriever["revision"],
                           token=os.environ.get("HF_TOKEN") or False)
    tokenizer = Tokenizer.from_file(path)
    end = tokenizer.token_to_id("<|endoftext|>")
    if end is None or tokenizer.encode("probe").ids[-1] != end:
        raise ValueError(f"{retriever['model']}: its tokenizer must end every sequence with <|endoftext|>")
    return tokenizer


def token_ids(tokenizer, texts, max_tokens):
    """Each text's token IDs, cut to `max_tokens` from the start with the final <|endoftext|> kept
    (what Hugging Face truncation gives with this post-processor). Queries, windows and pages all
    reach the embedder as token IDs, so they share one tokenization."""
    encodings = tokenizer.encode_batch([text[:max_tokens * CHARS_PER_TOKEN_BOUND] for text in texts])
    return [encoding.ids if len(encoding.ids) <= max_tokens else encoding.ids[:max_tokens - 1] + encoding.ids[-1:]
            for encoding in encodings]


def unit_rows(vectors):
    vectors = np.asarray(vectors, dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class Embedder:
    """Client to `serve-embedder` (vLLM's OpenAI `/v1/embeddings`); it refuses a server running
    another model than the corpus's retriever."""

    def __init__(self, settings, retriever):
        import httpx

        self.base = settings["base_url"].rstrip("/")
        self.retries = settings["retries"]
        self.http = httpx.Client(timeout=settings["timeout_seconds"], trust_env=False)
        try:
            models = self.call(lambda: self.http.get(self.base + "/models"))["data"]
        except BaseException:
            self.http.close()
            raise
        served = [model["id"] for model in models if retriever["model"] in (model.get("root"), model["id"])]
        if len(served) != 1:
            self.http.close()
            raise ValueError(f"{self.base} serves {[model.get('root') for model in models]}, not {retriever['model']}: "
                             "start serve-embedder with this corpus's config")
        self.model = served[0]

    def call(self, request):
        """A JSON response; transport errors and server errors are retried, a rejected request is not."""
        import httpx

        for attempt in range(self.retries + 1):
            try:
                response = request()
                response.raise_for_status()
                return response.json()
            except httpx.HTTPError as error:
                rejected = isinstance(error, httpx.HTTPStatusError) and error.response.status_code < 500
                if rejected or attempt == self.retries:
                    raise
                time.sleep(2 ** attempt)

    def embed(self, sequences):
        """Unit-norm float32 embeddings, one row per token-ID sequence."""
        rows = []
        for start in range(0, len(sequences), EMBED_REQUEST_INPUTS):
            body = {"model": self.model, "input": sequences[start:start + EMBED_REQUEST_INPUTS]}
            data = self.call(lambda: self.http.post(self.base + "/embeddings", json=body))["data"]
            rows.extend(item["embedding"] for item in sorted(data, key=lambda item: item["index"]))
        return unit_rows(rows)

    def close(self):
        self.http.close()


# ---------------------------------------------------------------------------
# Page store and dense index construction
# ---------------------------------------------------------------------------

def build_corpus_index(name, directory, documents, sources_meta, extra_manifest=None, expected=None):
    """Stream `(docid, url, title, text)` records into `pages.sqlite` atomically.

    Rebuilding the pages replaces the whole corpus directory, its dense index included, because the
    index rows refer to these doc_nums. A count different from `expected` is recorded and printed.
    """
    directory = Path(directory).resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".build-{name}-", dir=str(directory.parent)))
    try:
        conn = sqlite3.connect(str(staging / "pages.sqlite"))
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("CREATE TABLE pages (doc_num INTEGER PRIMARY KEY, docid TEXT NOT NULL, url TEXT UNIQUE NOT NULL, "
                     "norm_url TEXT NOT NULL, title TEXT NOT NULL, ztext BLOB NOT NULL)")
        seen_urls = set()
        digest = hashlib.sha256()
        batch = []
        count = 0
        for docid, raw_url, explicit_title, raw_text in documents:
            body_raw = (raw_text or "").strip()
            if not body_raw:
                continue
            base_url = ensure_url(raw_url, name, docid)
            url = base_url if base_url not in seen_urls else f"{base_url}#doc={docid}"
            seen_urls.add(url)
            title, body = extract_title_and_body(body_raw, url, explicit_title)
            if not body:
                continue
            batch.append((count, str(docid), url, canonical_url(base_url), title, zlib.compress(body.encode("utf-8"), level=3)))
            digest.update(f"{count}\t{docid}\t{url}\t{len(body)}\n".encode("utf-8"))
            count += 1
            if len(batch) >= 4096:
                conn.executemany("INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?)", batch)
                conn.commit()
                batch.clear()
        if batch:
            conn.executemany("INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?)", batch)
            conn.commit()
        conn.execute("CREATE INDEX idx_pages_norm_url ON pages(norm_url)")
        conn.commit()
        conn.close()
        if count < 1:
            raise ValueError(f"Corpus {name} produced zero valid documents")
        manifest = {"format_version": 2, "name": name, "document_count": count, "expected_documents": expected,
                    "index_sha256": digest.hexdigest(), "sources": sources_meta,
                    "prepared_at_utc": datetime.now(timezone.utc).isoformat(), **(extra_manifest or {})}
        if expected is not None and count != expected:
            print(f"Warning: corpus {name} has {count} documents, expected {expected} (recorded in its manifest)", file=sys.stderr)
        save_json(staging / "manifest.json", manifest)
        if directory.exists():
            shutil.rmtree(directory)
        staging.rename(directory)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def finish_index(directory, staging, retriever, extra):
    """Hash the index files, write the dense manifest and put `staging` in place as `dense/`."""
    digest = hashlib.sha256()
    for name in ("embeddings.npy", "doc_nums.npy"):
        with open(staging / name, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
    pages = load_json(directory / "manifest.json")
    embedded = len(np.load(staging / "doc_nums.npy", mmap_mode="r"))
    manifest = {"format_version": 1, **{key: retriever[key] for key in ("model", "revision", "dimension", "max_document_tokens")},
                "query_instruction": QUERY_INSTRUCTION, "documents_embedded": embedded,
                "corpus_documents": pages["document_count"], "missing_documents": pages["document_count"] - embedded,
                "corpus_index_sha256": pages["index_sha256"], "index_sha256": digest.hexdigest(),
                "prepared_at_utc": datetime.now(timezone.utc).isoformat(), **extra}
    if manifest["missing_documents"]:
        print(f"Warning: {manifest['missing_documents']} pages have no embedding and cannot be found by search "
              "(recorded in dense/manifest.json)", file=sys.stderr)
    save_json(staging / "manifest.json", manifest)
    (staging / "progress.json").unlink(missing_ok=True)
    target = directory / "dense"
    if target.exists():
        shutil.rmtree(target)
    staging.rename(target)
    return manifest


def encode_index(directory, retriever):
    """Embed every page with the retriever model on the GPU (vLLM's pooling runner, offline).

    Pages are read in doc_num order, cut to `max_document_tokens` (BrowseComp-Plus embeds its pages
    up to 4,096 tokens), and embedded in batches. Each batch is written to `dense.partial/` with the
    progress, so a preempted run resumes at the next batch.
    """
    # The same engine settings as the servers (agent.server_environment).
    os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "0")
    from vllm import LLM
    from vllm.inputs import TokensPrompt

    pages = load_json(directory / "manifest.json")
    total, limit = pages["document_count"], retriever["max_document_tokens"]
    partial = directory / "dense.partial"
    identity = {"model": retriever["model"], "revision": retriever["revision"], "max_document_tokens": limit,
                "corpus_index_sha256": pages["index_sha256"]}
    progress = load_json(partial / "progress.json") if (partial / "progress.json").is_file() else None
    if progress is None or progress["identity"] != identity:
        shutil.rmtree(partial, ignore_errors=True)
        partial.mkdir(parents=True)
        np.lib.format.open_memmap(partial / "embeddings.npy", mode="w+", dtype=np.float32,
                                  shape=(total, retriever["dimension"])).flush()
        progress = {"identity": identity, "next_doc_num": 0, "pages": 0, "tokens": 0, "seconds": 0.0}
        save_json(partial / "progress.json", progress)
    embeddings = np.lib.format.open_memmap(partial / "embeddings.npy", mode="r+")
    tokenizer = retriever_tokenizer(retriever)
    llm = LLM(model=retriever["model"], revision=retriever["revision"], runner="pooling", convert="embed",
              dtype="bfloat16", max_model_len=limit + 1, **ENCODE_ENGINE)
    conn = sqlite3.connect(f"file:{directory / 'pages.sqlite'}?mode=ro", uri=True)
    try:
        while progress["pages"] < total:
            started = time.monotonic()
            rows = conn.execute("SELECT doc_num, ztext FROM pages WHERE doc_num >= ? ORDER BY doc_num LIMIT ?",
                                (progress["next_doc_num"], ENCODE_BATCH_PAGES)).fetchall()
            if not rows:
                break
            ids = token_ids(tokenizer, [zlib.decompress(ztext).decode("utf-8") for _, ztext in rows], limit)
            print(
                f"EMBED START: {len(ids)} documents, "
                f"{sum(map(len, ids)):,} tokens, "
                f"{sum(len(x) == limit for x in ids)} documents at token limit",
                flush=True,
            )
            embed_started = time.monotonic()
            outputs = llm.embed([TokensPrompt(prompt_token_ids=sequence) for sequence in ids], use_tqdm=True)
            print(f"EMBED COMPLETE: {time.monotonic() - embed_started:.2f}s", flush=True)
            assert len(outputs) == len(rows)
            embeddings[[doc_num for doc_num, _ in rows]] = unit_rows([output.outputs.embedding for output in outputs])
            embeddings.flush()
            progress.update(next_doc_num=rows[-1][0] + 1, pages=progress["pages"] + len(rows),
                            tokens=progress["tokens"] + sum(map(len, ids)), seconds=progress["seconds"] + time.monotonic() - started)
            save_json(partial / "progress.json", progress)
            left = (total - progress["pages"]) * progress["seconds"] / progress["pages"]
            print(f"{progress['pages']}/{total} pages, {progress['tokens'] / progress['seconds']:,.0f} tokens/s, "
                  f"about {left / 3600:.1f} h left", flush=True)
    finally:
        conn.close()
    del embeddings
    np.save(partial / "doc_nums.npy", np.arange(total, dtype=np.int64))
    return finish_index(directory, partial, retriever, {"source": "encoded", "tokens": progress["tokens"],
                                                        "seconds": round(progress["seconds"], 1)})


class _ArrayUnpickler(pickle.Unpickler):
    """Read a published `(embeddings, docids)` pickle without running code from it.

    Unpickling can call any function the stream names, so only NumPy's array reconstruction,
    `ndarray` and `dtype` may be named (all a Tevatron index shard holds); anything else is refused.
    """
    _reconstruct = np.zeros(1).__reduce__()[0]
    ALLOWED = {("numpy.core.multiarray", "_reconstruct"): _reconstruct,
               ("numpy._core.multiarray", "_reconstruct"): _reconstruct,
               ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"Refusing {module}.{name} in a published index")
        return self.ALLOWED[(module, name)]


def import_index(settings, directory, retriever):
    """Align the corpus's published embeddings (`retriever.prebuilt`) to our pages by source docid.

    BrowseComp-Plus publishes the flat indexes its paper searches (Tevatron's encoder, pages up to
    4,096 tokens, normalized). The rows are normalized again (a no-op for unit vectors).
    """
    spec = retriever["prebuilt"]
    cache = directory.parent / ".sources" / f"{settings['name']}-index"
    conn = sqlite3.connect(f"file:{directory / 'pages.sqlite'}?mode=ro", uri=True)
    try:
        by_docid = {docid: doc_num for doc_num, docid in conn.execute("SELECT doc_num, docid FROM pages")}
    finally:
        conn.close()
    blocks, doc_nums, files, unmatched, norms = [], [], {}, 0, []
    for filename in spec["files"]:
        path = _hf_file(spec["repo_id"], spec["revision"], filename, cache)
        files[filename] = file_sha256(path)
        with open(path, "rb") as handle:
            vectors, lookup = _ArrayUnpickler(handle).load()
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != retriever["dimension"] or len(vectors) != len(lookup):
            raise ValueError(f"{filename}: expected {len(lookup)} x {retriever['dimension']} embeddings, got {vectors.shape}")
        keep = [index for index, docid in enumerate(lookup) if str(docid) in by_docid]
        unmatched += len(lookup) - len(keep)
        norms.append(np.linalg.norm(vectors[keep], axis=1))
        blocks.append(vectors[keep])
        doc_nums.extend(by_docid[str(lookup[index])] for index in keep)
    doc_nums = np.asarray(doc_nums, dtype=np.int64)
    order = np.argsort(doc_nums, kind="stable")
    doc_nums, first = np.unique(doc_nums[order], return_index=True)
    vectors = unit_rows(np.concatenate(blocks)[order][first])
    norms = np.concatenate(norms)
    if unmatched:
        print(f"Warning: {unmatched} published rows name no page of {settings['name']} (recorded)", file=sys.stderr)
    staging = directory / "dense.partial"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir()
    np.save(staging / "embeddings.npy", vectors)
    np.save(staging / "doc_nums.npy", doc_nums)
    return finish_index(directory, staging, retriever, {
        "source": {"repo_id": spec["repo_id"], "revision": spec["revision"], "files": files},
        "unmatched_published_rows": unmatched, "duplicate_published_rows": int(len(order) - len(first)),
        "published_norm_range": [round(float(norms.min()), 6), round(float(norms.max()), 6)]})


def index_corpus(name, dry_run=False):
    """Build `dense/` for a prepared corpus: download its published index, else embed every page."""
    settings, retriever = corpus_settings(name), retriever_settings(name)
    directory = ROOT / settings["directory"]
    plan = {"corpus": name, "retriever": retriever,
            "method": "download the published index" if "prebuilt" in retriever else "embed every page on the GPU"}
    if dry_run:
        return plan
    if not (directory / "manifest.json").is_file():
        raise FileNotFoundError(f"Prepare the pages first: python src/main.py download-corpus --corpus {name}")
    return import_index(settings, directory, retriever) if "prebuilt" in retriever else encode_index(directory, retriever)


# ---------------------------------------------------------------------------
# Reader
# ---------------------------------------------------------------------------

class CorpusIndex:
    """One prepared corpus: pages from SQLite, its dense index in CPU memory, and the embedder."""

    def __init__(self, directory, retriever, embedder):
        self.directory = Path(directory).resolve()
        name = self.directory.name
        if not (self.directory / "manifest.json").is_file():
            raise FileNotFoundError(f"Corpus is not prepared at {self.directory}; run: python src/main.py download-corpus --corpus {name}")
        if not (self.directory / "dense" / "manifest.json").is_file():
            raise FileNotFoundError(f"Corpus {name} has no dense index; run: python src/main.py index-corpus --corpus {name}")
        self.manifest = load_json(self.directory / "manifest.json")
        self.dense = load_json(self.directory / "dense" / "manifest.json")
        if (self.dense["model"], self.dense["revision"]) != (retriever["model"], retriever["revision"]):
            raise ValueError(f"{name}'s index was built with {self.dense['model']}, not the configured {retriever['model']}: "
                             "rerun index-corpus")
        # Resident rather than memory-mapped: under RL's memory pressure a mapped index could be
        # evicted and read back from disk mid-search.
        self.embeddings = np.load(self.directory / "dense" / "embeddings.npy")
        self.doc_nums = np.load(self.directory / "dense" / "doc_nums.npy")
        self.db_uri = f"file:{self.directory / 'pages.sqlite'}?mode=ro"
        self._local = threading.local()
        self.tokenizer = retriever_tokenizer(retriever)
        self.embedder = embedder
        self.windows, self.window_bytes, self.window_lock = OrderedDict(), 0, threading.Lock()
        self.probe_result = self.probe()

    def _conn(self):
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.db_uri, uri=True, check_same_thread=False)
            self._local.conn = conn
        return conn

    def probe(self):
        """Whether the live embedder reproduces the index: it embeds the first indexed page again and
        records the cosine to that page's stored row and the row's rank among all rows (1 = nearest).

        An index embedded here must come back at a cosine of about 1 (bf16 noise only), so a cosine
        below 0.99 is warned about. BrowseComp-Plus's published rows embed each page with the YAML
        frontmatter (title, date) that `extract_title_and_body` strips, so there the cosine is lower by
        design and only the rank is held: any rank above 1 is warned about. Both are recorded in the
        corpus info.
        """
        doc_num = int(self.doc_nums[0])
        (ztext,) = self._conn().execute("SELECT ztext FROM pages WHERE doc_num = ?", (doc_num,)).fetchone()
        ids = token_ids(self.tokenizer, [zlib.decompress(ztext).decode("utf-8")], self.dense["max_document_tokens"])
        scores = self.embeddings @ self.embedder.embed(ids)[0]
        result = {"doc_num": doc_num, "cosine": round(float(scores[0]), 6), "rank": int((scores > scores[0]).sum()) + 1}
        if result["rank"] > 1 or (self.dense["source"] == "encoded" and result["cosine"] < 0.99):
            print(f"Warning: the embedder may not reproduce {self.directory.name}'s index: page {doc_num} comes back at "
                  f"cosine {result['cosine']}, rank {result['rank']}", file=sys.stderr)
        return result

    def info(self):
        retriever = {key: self.dense[key] for key in ("model", "revision", "dimension", "max_document_tokens", "query_instruction",
                                                      "documents_embedded", "index_sha256", "source")}
        return {**self.manifest, "retriever": {**retriever, "probe": self.probe_result},
                "retriever_sha256": json_sha256(retriever)}

    def query_vector(self, query):
        return self.embedder.embed(token_ids(self.tokenizer, [QUERY_INSTRUCTION + query.strip()], QUERY_MAX_TOKENS))[0]

    def search(self, query, k=10):
        """The k pages whose embeddings are most similar to the query's, best first."""
        if not (query or "").strip():
            return []
        scores = self.embeddings @ self.query_vector(query)
        k = max(1, min(int(k), len(scores)))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.lexsort((top, -scores[top]))]  # best first; equal scores in index order
        doc_nums = [int(self.doc_nums[row]) for row in top]
        placeholders = ",".join("?" for _ in doc_nums)
        rows = {doc_num: (url, title, zlib.decompress(ztext).decode("utf-8")) for doc_num, url, title, ztext in self._conn().execute(
            f"SELECT doc_num, url, title, ztext FROM pages WHERE doc_num IN ({placeholders})", doc_nums)}
        return [{"title": rows[doc_num][1], "url": rows[doc_num][0], "snippet": make_snippet(rows[doc_num][2], query),
                 "score": round(float(scores[row]), 6)} for row, doc_num in zip(top, doc_nums) if doc_num in rows]

    def get_page(self, url):
        conn = self._conn()
        row = conn.execute("SELECT url, title, ztext FROM pages WHERE url = ?", ((url or "").strip(),)).fetchone()
        if row is None:
            row = conn.execute("SELECT url, title, ztext FROM pages WHERE norm_url = ? ORDER BY doc_num LIMIT 1",
                               (canonical_url(url),)).fetchone()
        if row is None:
            return {"found": False, "url": url, "title": "", "text": None}
        resolved_url, title, ztext = row
        return {"found": True, "url": resolved_url, "title": title, "text": zlib.decompress(ztext).decode("utf-8")}

    def window_vectors(self, key, texts):
        """Embeddings of a page's windows, kept in a per-corpus cache (a page is browsed many times)."""
        with self.window_lock:
            if key in self.windows:
                self.windows.move_to_end(key)
                return self.windows[key]
        vectors = self.embedder.embed(token_ids(self.tokenizer, texts, WINDOW_MAX_TOKENS))
        with self.window_lock:
            if key not in self.windows:
                self.windows[key] = vectors
                self.window_bytes += vectors.nbytes
                while self.window_bytes > WINDOW_CACHE_BYTES and len(self.windows) > 1:
                    self.window_bytes -= self.windows.popitem(last=False)[1].nbytes
        return vectors

    def excerpts(self, url, query, count, window_words, overlap_words, max_page_words):
        """The `count` windows of the page most similar to the query, in page order and merged where
        they overlap. A page of one window comes back whole."""
        page = self.get_page(url)
        if not page["found"]:
            return {"found": False, "url": url}
        windows, spans, truncated, raw = page_windows(page["text"], window_words, overlap_words, max_page_words)
        result = {"found": True, "url": page["url"], "title": page["title"], "chunks": len(windows), "truncated": truncated}
        if len(windows) <= 1:
            return {**result, "excerpts": [window[2] for window in windows]}
        vectors = self.window_vectors((page["url"], window_words, overlap_words, max_page_words), [window[2] for window in windows])
        scores = vectors @ self.query_vector(query)
        chosen = np.lexsort((np.arange(len(scores)), -scores))[:count].tolist()
        return {**result, "excerpts": merged_excerpts(windows, spans, raw, chosen)}


# ---------------------------------------------------------------------------
# Upstream corpus builders
# ---------------------------------------------------------------------------

def _hf_file(repo_id, revision, filename, cache_dir):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download

    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"{repo_id}: corpus revision must be a full 40-char commit hash")
    path = Path(hf_hub_download(repo_id=repo_id, repo_type="dataset", revision=revision, filename=filename,
                                local_dir=cache_dir, token=os.environ.get("HF_TOKEN") or False))
    return path


def download_openresearcher_corpus(settings, directory, max_docs=None):
    """Build the 500K-doc OpenResearcher training corpus (all gold docs + FineWeb distractors)."""
    import pyarrow.parquet as pq

    target = int(max_docs or settings["target_documents"])
    raw_dir = Path(directory).parent / ".sources" / "openresearcher"
    gold_spec, dist_spec = settings["gold_source"], settings["distractor_source"]
    blocked = blocked_rules()

    gold_cache = ROOT / gold_spec.get("directory", "data/openresearcher")
    gold_file = _hf_file(gold_spec["repo_id"], gold_spec["revision"], gold_spec["filename"], gold_cache)
    gold_docs = {}
    pf_gold = pq.ParquetFile(gold_file)
    for batch in pf_gold.iter_batches(batch_size=512, columns=["query_id", "gold_docs"]):
        for row in batch.to_pylist():
            for pos, gd in enumerate(row["gold_docs"] or []):
                url = (gd.get("url") or "").strip()
                text = (gd.get("text") or "").strip()
                if not text or not valid_http_url(url) or blocked_source(blocked, url, text):
                    continue
                norm = canonical_url(url)
                if norm not in gold_docs:
                    gold_docs[norm] = (f"gold-{row['query_id']}-{pos}", url, None, text)

    if target < len(gold_docs):
        # Take the deterministic prefix before shuffling so row 0 (`tool_check`) stays in laptop smoke builds.
        rng_smoke = random.Random(settings["seed"])
        items = list(gold_docs.values())[:target]
        rng_smoke.shuffle(items)
        return build_corpus_index(
            settings["name"], directory, items,
            {"gold": {"repo_id": gold_spec["repo_id"], "revision": gold_spec["revision"], "sha256": file_sha256(gold_file)}},
            {"gold_documents": len(items), "distractor_documents": 0, "smoke_subset": True},
        )

    distractors = []
    seen_norms = set(gold_docs)
    shard_hashes = {}
    for shard_name in dist_spec["shards"]:
        if len(gold_docs) + len(distractors) >= target:
            break
        shard_path = _hf_file(dist_spec["repo_id"], dist_spec["revision"], shard_name, raw_dir / "distractors")
        shard_hashes[shard_name] = file_sha256(shard_path)
        pf = pq.ParquetFile(shard_path)
        for batch in pf.iter_batches(batch_size=4096, columns=["docid", "url", "text"]):
            for row in batch.to_pylist():
                url = (row.get("url") or "").strip()
                text = (row.get("text") or "").strip()
                if not text or not valid_http_url(url) or blocked_source(blocked, url, text):
                    continue
                norm = canonical_url(url)
                if norm in seen_norms:
                    continue
                seen_norms.add(norm)
                distractors.append((f"fw-{row['docid']}", url, None, text))
                if len(gold_docs) + len(distractors) >= target:
                    break
            if len(gold_docs) + len(distractors) >= target:
                break

    combined = list(gold_docs.values()) + distractors
    rng = random.Random(settings["seed"])
    rng.shuffle(combined)
    return build_corpus_index(
        settings["name"], directory, combined,
        {
            "gold": {"repo_id": gold_spec["repo_id"], "revision": gold_spec["revision"], "sha256": file_sha256(gold_file)},
            "distractors": {"repo_id": dist_spec["repo_id"], "revision": dist_spec["revision"], "shards": shard_hashes},
        },
        {"gold_documents": len(gold_docs), "distractor_documents": len(distractors), "smoke_subset": max_docs is not None},
        expected=None if max_docs else settings["target_documents"],
    )


def download_browsecomp_plus_corpus(settings, directory, max_docs=None):
    """Build the 100,195-doc BrowseComp-Plus evaluation corpus."""
    import pyarrow.parquet as pq

    raw_dir = Path(directory).parent / ".sources" / "browsecomp_plus"
    shards = [f"data/train-{i:05d}-of-{settings['num_shards']:05d}.parquet" for i in range(settings["num_shards"])]
    shard_hashes = {}

    def stream():
        emitted = 0
        for shard_name in shards:
            shard_path = _hf_file(settings["repo_id"], settings["revision"], shard_name, raw_dir)
            shard_hashes[shard_name] = file_sha256(shard_path)
            pf = pq.ParquetFile(shard_path)
            for batch in pf.iter_batches(batch_size=2048, columns=["docid", "url", "text"]):
                for row in batch.to_pylist():
                    yield str(row["docid"]), row["url"], None, row["text"]
                    emitted += 1
                    if max_docs is not None and emitted >= max_docs:
                        return

    return build_corpus_index(settings["name"], directory, stream(),
                              {"repo_id": settings["repo_id"], "revision": settings["revision"], "shards": shard_hashes},
                              {"smoke_subset": max_docs is not None},
                              expected=None if max_docs else settings["expected_documents"])


def download_wikipedia_corpus(settings, directory, max_docs=None):
    """Stream English Wikipedia (`20231101.en`, ~6.41M articles) into SQLite with low RAM."""
    import pyarrow.parquet as pq

    raw_dir = Path(directory).parent / ".sources" / "wikipedia_en"
    prefix = settings["subset_dir"]
    shards = [f"{prefix}/train-{i:05d}-of-{settings['num_shards']:05d}.parquet" for i in range(settings["num_shards"])]
    shard_hashes = {}

    def stream():
        emitted = 0
        for shard_name in shards:
            shard_path = _hf_file(settings["repo_id"], settings["revision"], shard_name, raw_dir)
            shard_hashes[shard_name] = file_sha256(shard_path)
            pf = pq.ParquetFile(shard_path)
            for batch in pf.iter_batches(batch_size=4096, columns=["id", "url", "title", "text"]):
                for row in batch.to_pylist():
                    yield str(row["id"]), row["url"], row["title"], row["text"]
                    emitted += 1
                    if max_docs is not None and emitted >= max_docs:
                        return

    return build_corpus_index(settings["name"], directory, stream(),
                              {"repo_id": settings["repo_id"], "revision": settings["revision"], "shards": shard_hashes},
                              {"smoke_subset": max_docs is not None},
                              expected=None if max_docs else settings["expected_documents"])


def download_finance_corpus(settings, directory, max_docs=None):
    """Build the 3,939-doc SEC/financial corpus for `dr_tulu2_finance`."""
    import pyarrow.parquet as pq

    raw_dir = Path(directory).parent / ".sources" / "dr_tulu2_finance"
    parquet_path = _hf_file(settings["repo_id"], settings["revision"], settings["filename"], raw_dir)
    source_sha = file_sha256(parquet_path)

    def stream():
        emitted = 0
        pf = pq.ParquetFile(parquet_path)
        for batch in pf.iter_batches(batch_size=1024, columns=["id", "url", "contents"]):
            for row in batch.to_pylist():
                yield str(row["id"]), row["url"], None, row["contents"]
                emitted += 1
                if max_docs is not None and emitted >= max_docs:
                    return

    return build_corpus_index(
        settings["name"], directory, stream(),
        {"repo_id": settings["repo_id"], "revision": settings["revision"], "filename": settings["filename"], "sha256": source_sha},
        {"smoke_subset": max_docs is not None},
        expected=None if max_docs else settings["expected_documents"],
    )


def download_corpus(name, max_docs=None):
    settings = corpus_settings(name)
    directory = ROOT / settings["directory"]
    builders = {
        "openresearcher": download_openresearcher_corpus,
        "browsecomp_plus": download_browsecomp_plus_corpus,
        "wikipedia_en": download_wikipedia_corpus,
        "dr_tulu2_finance": download_finance_corpus,
    }
    if name not in builders:
        raise ValueError(f"Unsupported corpus: {name}")
    return builders[name](settings, directory, max_docs=max_docs)


# ---------------------------------------------------------------------------
# Local HTTP corpus server (`serve-corpus`)
# ---------------------------------------------------------------------------

class _CorpusPool:
    """Thread-safe loader of prepared corpora, each with an embedder client checked against its retriever."""

    def __init__(self, embedder):
        self.embedder = embedder
        self._lock = threading.Lock()
        self._loaded = {}

    def get(self, name):
        with self._lock:
            if name not in self._loaded:
                settings = corpus_settings(name)
                retriever = retriever_settings(name)
                embedder = Embedder(self.embedder, retriever)
                try:
                    self._loaded[name] = CorpusIndex(ROOT / settings["directory"], retriever, embedder)
                except BaseException:
                    embedder.close()
                    raise
                print(f"Loaded {name}: {self._loaded[name].dense['documents_embedded']} pages embedded with "
                      f"{retriever['model']} (probe: {self._loaded[name].probe_result})", flush=True)
            return self._loaded[name]

    def status(self):
        with self._lock:
            return {name: index.manifest["document_count"] for name, index in sorted(self._loaded.items())}


class _HighBacklogServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


def serve_corpus(endpoint, embedder, preload=(), dry_run=False):
    """Serve every prepared corpus on `endpoint`, embedding through the `embedder` settings.

    The `preload` corpora are loaded (and checked against the live embedder) before the server
    listens, so its /health answers only once they can be searched; any other corpus loads on its
    first request.
    """
    import httpx

    parsed = urlparse(endpoint)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError("serve-corpus expects a local http://127.0.0.1:PORT URL")
    host, port = parsed.hostname, parsed.port or 8008
    if dry_run:
        print(f"{sys.executable} src/main.py serve-corpus  # http://{host}:{port}, embeddings from {embedder['base_url']}, "
              f"loading {', '.join(preload) or 'corpora on first use'}")
        return

    pool = _CorpusPool(embedder)
    for name in preload:
        pool.get(name)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def _send(self, code, payload):
            body = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _answer(self, produce):
            try:
                return self._send(200, produce())
            except FileNotFoundError as error:
                return self._send(404, {"error": "corpus_not_prepared", "message": str(error)})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
                return self._send(400, {"error": "bad_request", "message": str(error)})
            except httpx.HTTPError as error:
                return self._send(503, {"error": "embedder_unavailable", "message": f"{type(error).__name__}: {error}"})
            except Exception as error:
                print(f"Error serving {self.path}: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                return self._send(500, {"error": "server_error", "message": f"{type(error).__name__}: {error}"})

        def do_GET(self):
            parts = [p for p in urlsplit(self.path).path.split("/") if p]
            if parts == ["health"]:
                return self._send(200, {"status": "ok", "loaded_corpora": pool.status()})
            if len(parts) == 3 and parts[0] == "corpora" and parts[2] == "info":
                return self._answer(lambda: pool.get(parts[1]).info())
            return self._send(404, {"error": "not_found"})

        def do_POST(self):
            parts = [p for p in urlsplit(self.path).path.split("/") if p]
            if len(parts) != 3 or parts[0] != "corpora" or parts[2] not in ("search", "page", "excerpts"):
                return self._send(404, {"error": "not_found"})

            def produce():
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                corpus = pool.get(parts[1])
                if parts[2] == "search":
                    return {"hits": corpus.search(payload.get("query", ""), payload.get("results", 10)), "corpus": parts[1]}
                if parts[2] == "page":
                    return {**corpus.get_page(payload.get("url", "")), "corpus": parts[1]}
                return {**corpus.excerpts(payload["url"], payload["query"], payload["excerpts"], payload["window_words"],
                                          payload["overlap_words"], payload["max_page_words"]), "corpus": parts[1]}

            return self._answer(produce)

    server = _HighBacklogServer((host, port), Handler)
    print(f"Serving offline corpora on http://{host}:{port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
