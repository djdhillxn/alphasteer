"""Offline BM25 search, SQLite page store, deterministic excerpt extraction, and local HTTP corpus server.

Each prepared corpus lives under `data/corpora/<name>/` with three artifacts:
  tantivy/       inverted BM25 index over URL tokens (0.5x), title (2.0x), and stemmed body (1.0x)
  pages.sqlite   compressed full-text store keyed by doc_num, exact URL, and canonicalized URL
  manifest.json  pinned upstream revisions, document count, and content digest for run provenance

One `serve-corpus` process memory-maps `tantivy/` and opens `pages.sqlite` read-only on localhost,
so collection threads and verl Ray workers share one index with zero GPU memory or external APIs.
"""

import hashlib
import json
import math
import os
import random
import re
import shutil
import sqlite3
import sys
import tempfile
import threading
import zlib
from collections import Counter
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse, urlsplit

from data import blocked_rules, blocked_source, dataset_registry, file_sha256, json_sha256, load_json, save_json


ROOT = Path(__file__).resolve().parents[1]
FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
WORD_SPAN_RE = re.compile(r"\S+")
TOKEN_RE = re.compile(r"[a-z0-9]+")
OPERATOR_RE = re.compile(r"\b(?:site|filetype|intitle|inurl):(\S+)", re.I)
LONG_ALNUM_RE = re.compile(r"[A-Za-z0-9]{128,}")
MAX_STORED_CHARS = 750_000
MAX_INDEX_CHARS = 500_000
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "he", "her", "his",
    "how", "in", "is", "it", "its", "of", "on", "or", "that", "the", "their", "there", "these", "they",
    "this", "to", "was", "were", "what", "when", "where", "which", "who", "whom", "why", "with",
})


def corpus_settings(name):
    registry = dataset_registry()
    corpora = registry.get("corpora", {})
    if name not in corpora:
        raise ValueError(f"Unknown corpus: {name!r} (expected one of {', '.join(corpora)})")
    return {"name": name, **corpora[name]}


def valid_http_url(value):
    if not isinstance(value, str) or not value.strip():
        return False
    parsed = urlparse(value.strip())
    return parsed.scheme in ("http", "https") and bool(parsed.hostname) and not parsed.username and not parsed.password


def ensure_url(raw_url, corpus_name, docid):
    """Guarantee every indexed document carries an HTTP(S) URL accepted by `tools.public_url`."""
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


def bm25_tokens(text):
    """Casefolded alphanumeric terms plus 5-char stems for lightweight morphological matching."""
    words = [tok for tok in TOKEN_RE.findall((text or "").casefold()) if tok not in STOPWORDS]
    stems = [tok[:5] for tok in words if len(tok) >= 6]
    return words + stems


def make_snippet(text, query, max_chars=300):
    """Pick a ~45-word window near the start of `text` with highest query-term overlap."""
    clean = " ".join((text or "")[:24000].split())
    if len(clean) <= max_chars:
        return clean
    q_terms = set(bm25_tokens(query))
    if not q_terms:
        return clean[:max_chars].rsplit(" ", 1)[0] + "..."
    words = clean.split()
    window, stride = 45, 25
    best_score, best_start = -1, 0
    for start in range(0, max(1, len(words) - window + 1), stride):
        chunk = " ".join(words[start:start + window])
        overlap = len(q_terms & set(bm25_tokens(chunk)))
        if overlap > best_score:
            best_score, best_start = overlap, start
    snippet = " ".join(words[best_start:best_start + window])
    if len(snippet) > max_chars:
        snippet = snippet[:max_chars].rsplit(" ", 1)[0]
    prefix = "..." if best_start > 0 else ""
    suffix = "..." if best_start + window < len(words) else ""
    return f"{prefix}{snippet}{suffix}"


def extract_excerpts(text, query, max_excerpts=3, window_words=400, overlap_words=80, max_page_words=120000):
    """Mode A deterministic reader: rank overlapping word-bounded spans with Okapi BM25.

    Slicing via `WORD_SPAN_RE` offsets preserves original Markdown tables, headings, and newlines
    while bounding total excerpt size. Adjacent or overlapping top windows are merged in document
    order so the agent sees contiguous passages without repeated lines.
    """
    raw = (text or "").strip()
    if not raw:
        return {"excerpts": [], "chunks": 0, "truncated": False}
    spans = []
    for index, match in enumerate(WORD_SPAN_RE.finditer(raw)):
        if index >= max_page_words:
            truncated = True
            break
        spans.append(match.span())
    else:
        truncated = False
    if not spans:
        return {"excerpts": [], "chunks": 0, "truncated": False}
    if len(spans) <= window_words + overlap_words:
        return {"excerpts": [raw[spans[0][0]:spans[-1][1]]], "chunks": 1, "truncated": truncated}

    stride = max(1, window_words - overlap_words)
    windows = []
    for start in range(0, len(spans), stride):
        end = min(len(spans), start + window_words)
        windows.append((start, end, raw[spans[start][0]:spans[end - 1][1]]))
        if end >= len(spans):
            break

    q_tokens = bm25_tokens(query)
    if not q_tokens:
        return {"excerpts": [windows[0][2]], "chunks": len(windows), "truncated": truncated}

    doc_tokens = [Counter(bm25_tokens(win_text)) for _, _, win_text in windows]
    lengths = [sum(counts.values()) or 1 for counts in doc_tokens]
    avg_len = sum(lengths) / len(lengths)
    q_unique = sorted(set(q_tokens))
    df = {term: sum(term in counts for counts in doc_tokens) for term in q_unique}
    n_docs = len(windows)
    idf = {term: math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5)) for term in q_unique}
    q_norm = " ".join(TOKEN_RE.findall((query or "").casefold()))
    numbers = [tok for tok in re.findall(r"\d+(?:[.,]\d+)?%?", (query or "").casefold())]

    k1, b = 1.5, 0.75
    scored = []
    for idx, ((start, end, win_text), counts, dl) in enumerate(zip(windows, doc_tokens, lengths)):
        score = 0.0
        for term in q_unique:
            tf = counts.get(term, 0)
            if tf:
                score += idf[term] * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_len))
        low = win_text.casefold()
        if len(q_norm) >= 4 and q_norm in " ".join(TOKEN_RE.findall(low)):
            score += 2.0
        for num in numbers:
            if num in low:
                score += 1.0
        scored.append((score, -idx, idx))

    scored.sort(reverse=True)
    if scored[0][0] <= 0.0:
        # Even when no query term matches, show the page lead so the agent sees what page it opened.
        return {"excerpts": [windows[0][2]], "chunks": len(windows), "truncated": truncated}

    chosen = sorted(idx for score, _, idx in scored[:max_excerpts] if score > 0.0)
    merged = []
    for idx in chosen:
        w_start, w_end, _ = windows[idx]
        if merged and w_start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], w_end))
        else:
            merged.append((w_start, w_end))
    excerpts = [raw[spans[s][0]:spans[e - 1][1]] for s, e in merged]
    return {"excerpts": excerpts, "chunks": len(windows), "truncated": truncated}


# ---------------------------------------------------------------------------
# Tantivy + SQLite index construction and reader
# ---------------------------------------------------------------------------

def tantivy_schema():
    import tantivy

    builder = tantivy.SchemaBuilder()
    builder.add_integer_field("doc_num", stored=True, indexed=False)
    builder.add_text_field("url", stored=False, tokenizer_name="default")
    builder.add_text_field("title", stored=False, tokenizer_name="en_stem")
    builder.add_text_field("body", stored=False, tokenizer_name="en_stem")
    return builder.build()


def sanitize_search_query(query):
    """Turn search operators (`site:sec.gov`) into searchable URL/text tokens."""
    return OPERATOR_RE.sub(r"\1", query or "").strip()


class CorpusIndex:
    """Thread-safe reader over one prepared corpus directory (`tantivy/` + `pages.sqlite`)."""

    def __init__(self, directory):
        import tantivy

        self.directory = Path(directory).resolve()
        manifest_path = self.directory / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Corpus is not prepared at {self.directory}; run: python src/main.py download-corpus --corpus {self.directory.name}")
        self.manifest = load_json(manifest_path)
        self.index = tantivy.Index.open(str(self.directory / "tantivy"))
        self.index.reload()
        self.db_uri = f"file:{self.directory / 'pages.sqlite'}?mode=ro"
        self._local = threading.local()

    def _conn(self):
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.db_uri, uri=True, check_same_thread=False)
            self._local.conn = conn
        return conn

    def close(self):
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def search(self, query, k=10):
        cleaned = sanitize_search_query(query)
        if not cleaned:
            return []
        searcher = self.index.searcher()
        parsed, _ = self.index.parse_query_lenient(
            cleaned, ["title", "body", "url"], field_boosts={"title": 2.0, "body": 1.0, "url": 0.5}
        )
        raw_hits = searcher.search(parsed, max(1, int(k))).hits
        if not raw_hits:
            return []
        doc_nums = [int(searcher.doc(address)["doc_num"][0]) for _, address in raw_hits]
        placeholders = ",".join("?" for _ in doc_nums)
        rows = {
            doc_num: (url, title, zlib.decompress(ztext).decode("utf-8"))
            for doc_num, url, title, ztext in self._conn().execute(
                f"SELECT doc_num, url, title, ztext FROM pages WHERE doc_num IN ({placeholders})", doc_nums
            )
        }
        hits = []
        for doc_num in doc_nums:
            if doc_num in rows:
                url, title, text = rows[doc_num]
                hits.append({"title": title, "url": url, "snippet": make_snippet(text, query)})
        return hits

    def get_page(self, url):
        conn = self._conn()
        row = conn.execute("SELECT url, title, ztext FROM pages WHERE url = ?", ((url or "").strip(),)).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT url, title, ztext FROM pages WHERE norm_url = ? ORDER BY doc_num LIMIT 1",
                (canonical_url(url),),
            ).fetchone()
        if row is None:
            return {"found": False, "url": url, "title": "", "text": None}
        resolved_url, title, ztext = row
        return {"found": True, "url": resolved_url, "title": title, "text": zlib.decompress(ztext).decode("utf-8")}


def build_corpus_index(name, directory, documents, sources_meta, extra_manifest=None):
    """Stream `(docid, url, title, text)` records into `tantivy/` + `pages.sqlite` atomically."""
    import tantivy

    directory = Path(directory).resolve()
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".build-{name}-", dir=str(directory.parent)))
    try:
        tantivy_dir = staging / "tantivy"
        tantivy_dir.mkdir(parents=True, exist_ok=True)
        index = tantivy.Index(tantivy_schema(), path=str(tantivy_dir))
        # 256 MB of indexing memory per thread: fewer, larger segments in the 6.4M-article Wikipedia build.
        threads = max(1, min(16, os.cpu_count() or 2))
        writer = index.writer(heap_size=threads * 256_000_000, num_threads=threads)

        db_path = staging / "pages.sqlite"
        conn = sqlite3.connect(str(db_path))
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("CREATE TABLE pages (doc_num INTEGER PRIMARY KEY, url TEXT UNIQUE NOT NULL, norm_url TEXT NOT NULL, title TEXT NOT NULL, ztext BLOB NOT NULL)")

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
            norm = canonical_url(base_url)
            title, body = extract_title_and_body(body_raw, url, explicit_title)
            if not body:
                continue
            indexed_body = LONG_ALNUM_RE.sub(" ", body[:MAX_INDEX_CHARS])
            writer.add_document(tantivy.Document(doc_num=count, url=url[:2048], title=title, body=indexed_body))
            ztext = zlib.compress(body.encode("utf-8"), level=3)
            batch.append((count, url, norm, title, ztext))
            digest.update(f"{count}\t{url}\t{len(body)}\n".encode("utf-8"))
            count += 1
            if len(batch) >= 4096:
                conn.executemany("INSERT INTO pages VALUES (?, ?, ?, ?, ?)", batch)
                conn.commit()
                batch.clear()
        if batch:
            conn.executemany("INSERT INTO pages VALUES (?, ?, ?, ?, ?)", batch)
            conn.commit()
            batch.clear()
        conn.execute("CREATE INDEX idx_pages_norm_url ON pages(norm_url)")
        conn.commit()
        conn.close()

        writer.commit()
        writer.wait_merging_threads()
        if count < 1:
            raise ValueError(f"Corpus {name} produced zero valid documents")

        manifest = {
            "format_version": 1,
            "name": name,
            "document_count": count,
            "index_sha256": digest.hexdigest(),
            "sources": sources_meta,
            "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
            **(extra_manifest or {}),
        }
        save_json(staging / "manifest.json", manifest)
        if directory.exists():
            shutil.rmtree(directory)
        staging.rename(directory)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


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
    if max_docs is None and len(combined) != settings["target_documents"]:
        raise ValueError(f"Expected {settings['target_documents']} OpenResearcher corpus docs, assembled {len(combined)}")
    rng = random.Random(settings["seed"])
    rng.shuffle(combined)
    return build_corpus_index(
        settings["name"], directory, combined,
        {
            "gold": {"repo_id": gold_spec["repo_id"], "revision": gold_spec["revision"], "sha256": file_sha256(gold_file)},
            "distractors": {"repo_id": dist_spec["repo_id"], "revision": dist_spec["revision"], "shards": shard_hashes},
        },
        {"gold_documents": len(gold_docs), "distractor_documents": len(distractors), "smoke_subset": max_docs is not None},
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

    manifest = build_corpus_index(settings["name"], directory, stream(),
                                  {"repo_id": settings["repo_id"], "revision": settings["revision"], "shards": shard_hashes},
                                  {"smoke_subset": max_docs is not None})
    if max_docs is None and manifest["document_count"] != settings["expected_documents"]:
        raise ValueError(f"Expected {settings['expected_documents']} BrowseComp-Plus docs, indexed {manifest['document_count']}")
    return manifest


def download_wikipedia_corpus(settings, directory, max_docs=None):
    """Stream English Wikipedia (`20231101.en`, ~6.41M articles) into Tantivy + SQLite with low RAM."""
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

    manifest = build_corpus_index(settings["name"], directory, stream(),
                                  {"repo_id": settings["repo_id"], "revision": settings["revision"], "shards": shard_hashes},
                                  {"smoke_subset": max_docs is not None})
    if max_docs is None and manifest["document_count"] != settings["expected_documents"]:
        raise ValueError(f"Expected {settings['expected_documents']} Wikipedia articles, indexed {manifest['document_count']}")
    return manifest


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

    manifest = build_corpus_index(
        settings["name"], directory, stream(),
        {"repo_id": settings["repo_id"], "revision": settings["revision"], "filename": settings["filename"], "sha256": source_sha},
        {"smoke_subset": max_docs is not None},
    )
    if max_docs is None and manifest["document_count"] != settings["expected_documents"]:
        raise ValueError(f"Expected {settings['expected_documents']} finance corpus docs, indexed {manifest['document_count']}")
    return manifest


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
    """Lazy thread-safe loader of prepared corpora under `data/corpora/`."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self._lock = threading.Lock()
        self._loaded = {}

    def get(self, name):
        with self._lock:
            if name not in self._loaded:
                settings = corpus_settings(name)
                self._loaded[name] = CorpusIndex(ROOT / settings["directory"])
            return self._loaded[name]

    def status(self):
        with self._lock:
            return {name: idx.manifest["document_count"] for name, idx in sorted(self._loaded.items())}


class _HighBacklogServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128


def serve_corpus(endpoint="http://127.0.0.1:8008", dry_run=False):
    parsed = urlparse(endpoint)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError("serve-corpus expects a local http://127.0.0.1:PORT URL")
    host, port = parsed.hostname, parsed.port or 8008
    if dry_run:
        print(f"{sys.executable} src/main.py serve-corpus --corpus-url http://{host}:{port}")
        return

    pool = _CorpusPool(ROOT / "data/corpora")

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

        def do_GET(self):
            parts = [p for p in urlsplit(self.path).path.split("/") if p]
            try:
                if parts == ["health"]:
                    return self._send(200, {"status": "ok", "loaded_corpora": pool.status()})
                if len(parts) == 3 and parts[0] == "corpora" and parts[2] == "info":
                    return self._send(200, pool.get(parts[1]).manifest)
                return self._send(404, {"error": "not_found"})
            except FileNotFoundError as error:
                return self._send(404, {"error": "corpus_not_prepared", "message": str(error)})
            except (ValueError, KeyError) as error:
                return self._send(400, {"error": "bad_request", "message": str(error)})

        def do_POST(self):
            parts = [p for p in urlsplit(self.path).path.split("/") if p]
            if len(parts) != 3 or parts[0] != "corpora" or parts[2] not in ("search", "page"):
                return self._send(404, {"error": "not_found"})
            try:
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
                corpus = pool.get(parts[1])
                if parts[2] == "search":
                    hits = corpus.search(payload.get("query", ""), payload.get("results", 10))
                    return self._send(200, {"hits": hits, "corpus": parts[1]})
                page = corpus.get_page(payload.get("url", ""))
                return self._send(200, {**page, "corpus": parts[1]})
            except FileNotFoundError as error:
                return self._send(404, {"error": "corpus_not_prepared", "message": str(error)})
            except (ValueError, KeyError, json.JSONDecodeError) as error:
                return self._send(400, {"error": "bad_request", "message": str(error)})

    server = _HighBacklogServer((host, port), Handler)
    print(f"Serving offline corpora on http://{host}:{port} (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
