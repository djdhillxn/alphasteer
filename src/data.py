"""File helpers, run provenance, and the benchmark/training dataset downloads."""

import ast
import base64
import csv
import gzip
import hashlib
import json
import os
import platform
import random
import re
import subprocess
import tempfile
from collections import Counter
from contextlib import contextmanager
from functools import lru_cache
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


@contextmanager
def atomic_writer(path):
    """Replace a completed file atomically, so interrupted writes leave no partial record."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            yield handle
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_bytes(path, content):
    with atomic_writer(path) as handle:
        handle.write(content)


def save_json(path, content):
    compressed = Path(path).suffix == ".gz"
    payload = (json.dumps(content, indent=None if compressed else 2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    save_bytes(path, gzip.compress(payload, compresslevel=3, mtime=0) if compressed else payload)


def load_json(path):
    payload = Path(path).read_bytes()
    return json.loads(gzip.decompress(payload) if Path(path).suffix == ".gz" else payload)


def load_config(path, experiment=None, seed=None):
    """A JSON config, with the command line's experiment name and seed applied."""
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if experiment is not None:
        config["experiment"] = experiment
    if seed is not None:
        config["seed"] = seed
    return config


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, records):
    """Stream rows to a temporary file and publish the complete JSONL atomically."""
    with atomic_writer(path) as handle:
        for row in records:
            handle.write((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def json_sha256(content):
    payload = json.dumps(content, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@lru_cache(maxsize=128)
def _shard_sha256(path, inode, size, modified_ns):
    # A single evaluation process visits the same weight shards for each benchmark.
    return file_sha256(path)


def weights_identity(directory):
    """Content identity of a local Hugging Face checkpoint, independent of its mount path."""
    files = sorted(Path(directory).glob("*.safetensors"))
    if not files:
        raise ValueError(f"No exported safetensors weights in {directory}")
    shards = {}
    for path in files:
        stat = path.stat()
        shards[path.name] = _shard_sha256(path, stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return json_sha256(shards)


def git_state():
    """Commit and uncommitted diff of this repository (None outside a Git checkout)."""
    root = Path(__file__).resolve().parents[1]
    try:
        top, commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "--show-toplevel", "HEAD"],
                                              text=True, stderr=subprocess.DEVNULL).split()
        if Path(top).resolve() != root:
            return {"commit": None}
        diff = subprocess.check_output(["git", "-C", str(root), "diff", "HEAD"], text=True, stderr=subprocess.DEVNULL)
        untracked = subprocess.check_output(["git", "-C", str(root), "ls-files", "--others", "--exclude-standard", "src", "configs"],
                                            text=True, stderr=subprocess.DEVNULL).split()
        return {"commit": commit, "dirty": bool(diff or untracked), "diff": diff, "untracked": untracked}
    except (FileNotFoundError, subprocess.CalledProcessError, ValueError):
        return {"commit": None}


def save_provenance(directory, stage, extra=None):
    """Append this session to provenance.json: Git state, environment, and any server identities.

    This is a record, never a gate. Resuming after editing code simply adds a new session, so a
    run can always be traced back to `git checkout <commit>` plus the saved diff.
    """
    try:
        gpus = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                                       text=True, stderr=subprocess.DEVNULL, timeout=10).splitlines()
    except (FileNotFoundError, subprocess.SubprocessError):
        gpus = []
    path = Path(directory) / "provenance.json"
    sessions = load_json(path) if path.is_file() else []
    sessions.append({"stage": stage, "started_at_utc": datetime.now(timezone.utc).isoformat(), "git": git_state(),
                     "python": platform.python_version(), "platform": platform.platform(), "gpus": gpus,
                     "packages": dict(sorted((d.metadata["Name"], d.version) for d in distributions() if d.metadata["Name"])),
                     **(extra or {})})
    save_json(path, sessions)


def read_frames(path, settings):
    """Preserve source IDs and reference fields; do not create new dataset splits."""
    records = []
    seen_ids = set()
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        required = {"", "Prompt", "Answer", "wiki_links", "reasoning_types"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("FRAMES TSV is missing required columns")

        for line, row in enumerate(reader, start=2):
            # The original TSV's unnamed first column is its question identifier.
            source_id = row[""].strip()
            question = row["Prompt"].strip()
            answer = row["Answer"].strip()
            if not source_id or not question or not answer:
                raise ValueError(f"Missing ID, question, or answer on TSV line {line}")
            question_id = f"frames:{source_id}"
            if question_id in seen_ids:
                raise ValueError(f"Duplicate question ID: {question_id}")

            # This column contains Python list literals, not JSON or executable code.
            links = ast.literal_eval(row["wiki_links"])
            if not isinstance(links, list) or not all(isinstance(link, str) for link in links):
                raise ValueError(f"Invalid reference links for {question_id}")

            records.append({"id": question_id, "dataset": "frames", "source_split": "test",
                            "source_revision": settings["revision"], "question": question, "answer": answer,
                            "answer_available": True, "wiki_links": links,
                            "reasoning_types": row["reasoning_types"].strip()})
            seen_ids.add(question_id)

    if not records:
        raise ValueError("FRAMES source contains no questions")
    return records


def download_frames(settings, directory):
    """Use the Hub's downloader and cache, pinned to one immutable source revision."""
    if not re.fullmatch(r"[0-9a-f]{40}", settings["revision"]):
        raise ValueError("FRAMES revision must be a full Hugging Face commit hash")

    from huggingface_hub import hf_hub_download

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files = (settings["filename"], "README.md")
    for filename in files:
        hf_hub_download(repo_id=settings["repo_id"], repo_type="dataset", revision=settings["revision"],
                        filename=filename, local_dir=directory, token=False)
    records = read_frames(directory / settings["filename"], settings)
    if len(records) != settings["expected_rows"]:
        raise ValueError(f"Expected {settings['expected_rows']} questions, received {len(records)}")
    prepared = directory / "questions.jsonl"
    write_jsonl(prepared, records)
    manifest = {"format_version": 2, "name": "frames", "repo_id": settings["repo_id"], "revision": settings["revision"],
                "split": "test", "source_files": {name: file_sha256(directory / name) for name in files},
                "records_file": prepared.name, "records_sha256": file_sha256(prepared), "record_count": len(records),
                "official_training_split": False, "prepared_at_utc": datetime.now(timezone.utc).isoformat()}
    # Write the manifest last: readers verify it against the completed data files.
    save_json(directory / "manifest.json", manifest)
    return manifest


def dataset_registry():
    return load_json(Path(__file__).resolve().parents[1] / "configs/datasets.json")


def dataset_settings(name):
    """Read download choices without changing the active experiment configuration.

    Official revisions and split sizes live in plain JSON. The registry is for
    preparation/inspection; adding a download adapter does not silently enable a
    new benchmark's modalities or replace its official evaluation protocol.
    """
    registry = dataset_registry()
    if name not in registry["datasets"]:
        raise ValueError(f"Unknown dataset: {name}")
    return registry["datasets"][name]


def blocked_rules():
    """The benchmark-source filters, one list for data preparation, corpus builds, the agent's tools and the audit."""
    return dataset_registry()["blocked"]


def blocked_source(rules, url, text=""):
    """Match a visible URL or text against the configured benchmark-source filters."""
    host = (urlparse(url).hostname or "").rstrip(".").casefold()
    return (any(host == domain or host.endswith("." + domain) for domain in rules["domains"])
            or any(part in url.casefold() for part in rules["url_substrings"])
            or any(part in text for part in rules["page_strings"]))


def decrypt_browsecomp(ciphertext, canary):
    """Use the official SHA256-derived repeated-key XOR release convention.

    This is the benchmark publisher's contamination-obfuscation format, not a
    credential mechanism. Retain the original ciphertext and canary in the raw
    source and source_record; only the decoded question reaches a future solver.
    """
    encrypted = base64.b64decode(ciphertext, validate=True)
    key = hashlib.sha256(canary.encode("utf-8")).digest()
    return bytes(value ^ key[index % len(key)] for index, value in enumerate(encrypted)).decode("utf-8")


NON_ENGLISH_SCRIPT_RE = re.compile(
    r"[\u0400-\u052f\u0590-\u08ff\u0900-\u109f\u1700-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]"
)


# Sentences MiroVerse appends to some questions (774 of the kept ones). The agent is asked for no
# answer format and the judge reads free text, so a question keeps only its content and the record
# keeps the original beside it.
FORMAT_INSTRUCTIONS = (
    "You should follow the format instruction in the requestion strictly and wrap the final answer in \\boxed{}.",
    "The answer must be suitable for wrapping in \\boxed{}.",
)
# MiroVerse also ends 26 questions with a note naming an Excel or audio file "associated with this
# task" (14 pass the other filters). The offline agent has no such file and only searches and
# browses, so the note goes too; on the audio questions it sits before the `\boxed{}` instruction.
# Three of them (422, 516, 1195) state their problem only in the recording and are excluded
# (`excluded_query_ids`); the other 11 are answerable from their text.
ATTACHMENT_NOTE = re.compile(r"\s*Note: An? (?:Excel|audio) file '[^']*' is associated with this task\. "
                             r"You may use available tools to read its content if necessary\.\Z")


def agent_question(original):
    """The question as the agent sees it: `original` without MiroVerse's appended instructions."""
    question = original
    for sentence in FORMAT_INSTRUCTIONS:
        if question.endswith(sentence):
            question = question[:-len(sentence)].rstrip()
            break
    return ATTACHMENT_NOTE.sub("", question)


def strip_boxed(answer):
    text = (answer or "").strip()
    match = re.fullmatch(r"\\boxed\{(.*)\}", text, flags=re.S)
    return match.group(1).strip() if match else text


def stratify_tier_records(records, settings):
    """Deterministically interleave OpenResearcher questions across GPT-OSS-120B pass-rate tiers 1..4."""
    schedule = [int(tier) for tier in settings["tier_schedule"]]
    if not schedule or any(tier not in (1, 2, 3, 4) for tier in schedule):
        raise ValueError("OpenResearcher tier_schedule must be a non-empty list of tiers in 1..4")
    schedule_counts = Counter(schedule)
    by_tier = {1: [], 2: [], 3: [], 4: []}
    for row in sorted(records, key=lambda item: int(item["source_row"])):
        by_tier[int(row["tier"])].append({**row, "source_split": "train"})
    actual_tiers = {str(tier): len(by_tier[tier]) for tier in (1, 2, 3, 4)}
    if actual_tiers != settings["tier_counts"]:
        raise ValueError(f"OpenResearcher tier counts {actual_tiers} differ from pinned {settings['tier_counts']}")
    rng = random.Random(settings["stratification_seed"])
    for tier in (1, 2, 3, 4):
        rng.shuffle(by_tier[tier])
    cursors = {1: 0, 2: 0, 3: 0, 4: 0}
    full_blocks = min(
        len(by_tier[tier]) // count
        for tier, count in schedule_counts.items()
        if count > 0
    )
    train_records = []
    for _ in range(full_blocks):
        for tier in schedule:
            item = dict(by_tier[tier][cursors[tier]])
            item["stratified_index"] = len(train_records)
            train_records.append(item)
            cursors[tier] += 1
    stratified_prefix_rows = len(train_records)
    if "stratified_prefix_rows" in settings and stratified_prefix_rows != settings["stratified_prefix_rows"]:
        raise ValueError(f"Expected {settings['stratified_prefix_rows']} stratified prefix rows, built {stratified_prefix_rows}")
    active_tiers = [tier for tier in (1, 2, 3, 4) if schedule_counts[tier] > 0]
    while any(cursors[tier] < len(by_tier[tier]) for tier in active_tiers):
        for tier in schedule:
            if cursors[tier] < len(by_tier[tier]):
                item = dict(by_tier[tier][cursors[tier]])
                item["stratified_index"] = len(train_records)
                train_records.append(item)
                cursors[tier] += 1
    for tier in (1, 2, 3, 4):
        while cursors[tier] < len(by_tier[tier]):
            item = dict(by_tier[tier][cursors[tier]])
            item["stratified_index"] = len(train_records)
            train_records.append(item)
            cursors[tier] += 1
    if len(train_records) != settings["expected_rows"]:
        raise ValueError(f"Expected {settings['expected_rows']} OpenResearcher train rows, built {len(train_records)}")
    return train_records, {"tier_counts": actual_tiers, "stratified_prefix_rows": stratified_prefix_rows}


def read_openresearcher(path, settings):
    """Curate strict-English, concise-answer OpenResearcher questions backed by non-empty gold docs.

    Why filter `gold_docs`:
        In upstream `OpenResearcher/OpenResearcher-Corpus-Gold-Doc` (6,102 MiroVerse tasks), some
        scraped gold URLs returned empty bodies. Every kept question has at least one valid,
        non-empty, unblocked HTTP(S) gold page in the offline 500K-page corpus. That makes its
        evidence searchable; it does not prove the question solvable, since a question can need
        pages that were not scraped (DATASETS.md).

    `excluded_query_ids` maps a query ID to its reason, recorded as `excluded_<reason>`: 4609
    shares a 5-gram with a BrowseComp question, and three audio questions need their recording.

    The question drops a trailing `\\boxed{}` instruction (`FORMAT_INSTRUCTIONS`) and a trailing
    attachment note (`ATTACHMENT_NOTE`); the record keeps the original in `question_original`, and
    duplicates are found on the question as the agent sees it.
    """
    import pyarrow.parquet as pq
    from tools import public_url

    excluded = {int(qid): reason for qid, reason in settings["excluded_query_ids"].items()}
    max_words = int(settings["max_answer_words"])
    blocked = blocked_rules()
    pf = pq.ParquetFile(path)
    all_records, eligible, seen_questions, filter_counts = [], [], set(), Counter()
    for batch in pf.iter_batches(batch_size=512):
        for row in batch.to_pylist():
            qid = int(row["query_id"])
            original = (row.get("query") or "").strip()
            question = agent_question(original)
            answer = strip_boxed(row.get("answer"))
            pass_rate = float(row.get("pass_rate") or 0.0)
            tier = 1 if pass_rate == 0.0 else 2 if pass_rate <= 0.4 else 3 if pass_rate <= 0.8 else 4
            valid_gds = [
                gd for gd in (row.get("gold_docs") or [])
                if public_url((gd.get("url") or "").strip()) and (gd.get("text") or "").strip()
                and not blocked_source(blocked, (gd.get("url") or "").strip(), gd.get("text") or "")
            ]
            if qid in excluded:
                status = "excluded_" + excluded[qid]
            elif not question or not answer or "\n" in answer or not (1 <= len(answer.split()) <= max_words):
                status = "long_or_multiline_answer"
            elif NON_ENGLISH_SCRIPT_RE.search(f"{question} {answer}"):
                status = "non_en"
            elif not valid_gds:
                status = "missing_gold_doc"
            else:
                norm_q = " ".join(re.findall(r"\w+", question.casefold()))
                if norm_q in seen_questions:
                    status = "duplicate_question"
                else:
                    seen_questions.add(norm_q)
                    status = "kept"
            filter_counts[status] += 1
            record = {
                "id": f"openresearcher:{qid}",
                "source_row": qid,
                "dataset": "openresearcher",
                "source_split": "all",
                "source_revision": settings["revision"],
                "question": question,
                "answer": answer,
                "answer_available": bool(answer),
                "pass_rate": pass_rate,
                "tier": tier,
                "gold_doc_count": len(valid_gds),
                "filter_status": status,
            }
            if question != original:
                record["question_original"] = original
            all_records.append(record)
            if status == "kept":
                eligible.append({**record, "source_split": "train"})
    if len(all_records) != settings["raw_expected_rows"]:
        raise ValueError(f"Expected {settings['raw_expected_rows']} raw OpenResearcher rows, found {len(all_records)}")
    train_records, stats = stratify_tier_records(eligible, settings)
    return train_records, all_records, {"filter_counts": dict(filter_counts), **stats}


def download_openresearcher(settings, directory):
    """Download the pinned OpenResearcher gold-doc release and build the stratified training split."""
    if not re.fullmatch(r"[0-9a-f]{40}", settings["revision"]):
        raise ValueError("OpenResearcher revision must be a full 40-character Hugging Face commit hash")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / settings["filename"]
    readme = directory / "README.md"
    if not source.is_file() or file_sha256(source) != settings["source_sha256"] or not readme.is_file():
        from huggingface_hub import hf_hub_download

        for filename in (settings["filename"], "README.md"):
            hf_hub_download(repo_id=settings["repo_id"], repo_type="dataset", revision=settings["revision"],
                            filename=filename, local_dir=directory, token=os.environ.get("HF_TOKEN") or False)
    if file_sha256(source) != settings["source_sha256"]:
        raise ValueError("Downloaded OpenResearcher source SHA256 differs from its pinned checksum")
    train_records, all_records, stats = read_openresearcher(source, settings)
    prepared_train = directory / "questions.jsonl"
    prepared_all = directory / "questions-all.jsonl"
    write_jsonl(prepared_train, train_records)
    write_jsonl(prepared_all, all_records)
    splits = {
        "train": {
            "records_file": prepared_train.name,
            "records_sha256": file_sha256(prepared_train),
            "record_count": len(train_records),
            "answers_available": True,
            "stratified_prefix_rows": stats["stratified_prefix_rows"],
            "tier_counts": stats["tier_counts"],
        },
        "all": {
            "records_file": prepared_all.name,
            "records_sha256": file_sha256(prepared_all),
            "record_count": len(all_records),
            "answers_available": True,
            "filter_counts": stats["filter_counts"],
        },
    }
    manifest = {
        "format_version": 2,
        "name": "openresearcher",
        "repo_id": settings["repo_id"],
        "revision": settings["revision"],
        "split": "train",
        "source_files": {settings["filename"]: file_sha256(source), "README.md": file_sha256(readme)},
        "records_file": prepared_train.name,
        "records_sha256": splits["train"]["records_sha256"],
        "record_count": len(train_records),
        "raw_record_count": len(all_records),
        "max_answer_words": settings["max_answer_words"],
        "excluded_query_ids": dict(settings["excluded_query_ids"]),
        "stratification_seed": settings["stratification_seed"],
        "tier_schedule": list(settings["tier_schedule"]),
        "stratified_prefix_rows": stats["stratified_prefix_rows"],
        "tier_counts": stats["tier_counts"],
        "filter_counts": stats["filter_counts"],
        "splits": splits,
        "official_training_split": True,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_json(directory / "manifest.json", manifest)
    return manifest


def download_browsecomp_plus(settings, directory):
    """Download and decrypt the 830-query BrowseComp-Plus benchmark and attach official topics."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    if not re.fullmatch(r"[0-9a-f]{40}", settings["revision"]):
        raise ValueError("BrowseComp-Plus revision must be a full 40-character Hugging Face commit hash")
    directory = Path(directory)
    raw_dir = directory / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    shards = [f"data/test-{i:05d}-of-{settings['num_shards']:05d}.parquet" for i in range(settings["num_shards"])]
    for filename in (*shards, "README.md"):
        hf_hub_download(repo_id=settings["repo_id"], repo_type="dataset", revision=settings["revision"],
                        filename=filename, local_dir=raw_dir, token=os.environ.get("HF_TOKEN") or False)

    # Reuse the 1.2 MB official BrowseComp CSV (if already downloaded) to attach each query's topic.
    topic_csv = raw_dir / "browse_comp_test_set.csv"
    sibling_csv = Path(__file__).resolve().parents[1] / "data/browsecomp/browse_comp_test_set.csv"
    if not topic_csv.is_file() or file_sha256(topic_csv) != settings["topic_source_sha256"]:
        if sibling_csv.is_file() and file_sha256(sibling_csv) == settings["topic_source_sha256"]:
            save_bytes(topic_csv, sibling_csv.read_bytes())
        else:
            with urlopen(settings["topic_source_url"], timeout=60) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != settings["topic_source_sha256"]:
                raise ValueError("Official BrowseComp topic CSV checksum changed")
            save_bytes(topic_csv, payload)
    topics_by_question = {}
    with topic_csv.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            decoded_q = decrypt_browsecomp(row["problem"], row["canary"]).strip()
            topics_by_question[decoded_q] = row["problem_topic"]

    records, seen = [], set()
    for filename in shards:
        table = pq.read_table(raw_dir / filename, columns=["query_id", "query", "answer"])
        for row in table.to_pylist():
            qid = str(row["query_id"]).strip()
            if not qid or qid in seen:
                raise ValueError(f"Invalid or duplicate BrowseComp-Plus query_id: {qid!r}")
            seen.add(qid)
            question = decrypt_browsecomp(row["query"], settings["canary"]).strip()
            answer = decrypt_browsecomp(row["answer"], settings["canary"]).strip()
            if not question or not answer:
                raise ValueError(f"Empty decoded BrowseComp-Plus question/answer for {qid}")
            records.append({
                "id": f"browsecomp_plus:{qid}",
                "source_id": qid,
                "dataset": "browsecomp_plus",
                "source_split": "test",
                "topic": topics_by_question.get(question, "Other"),
                "question": question,
                "answer": answer,
                "answer_available": True,
                "source_revision": settings["revision"],
            })
    if len(records) != settings["expected_rows"]:
        raise ValueError(f"Expected {settings['expected_rows']} BrowseComp-Plus rows, found {len(records)}")
    prepared = directory / "questions.jsonl"
    write_jsonl(prepared, records)
    source_files = {f"raw/{name}": file_sha256(raw_dir / name) for name in (*shards, "README.md", topic_csv.name)}
    manifest = {
        "format_version": 2,
        "name": "browsecomp_plus",
        "repo_id": settings["repo_id"],
        "revision": settings["revision"],
        "split": "test",
        "source_files": source_files,
        "records_file": prepared.name,
        "records_sha256": file_sha256(prepared),
        "record_count": len(records),
        "official_training_split": False,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_json(directory / "manifest.json", manifest)
    return manifest


def finance_category(answer):
    low = (answer or "").casefold()
    if "point" in low or "bps" in low or "basis" in low:
        return "Spread / basis points"
    if "%" in low or "percent" in low:
        return "Percentage"
    if re.search(r"\d\s*x\b", low) or "multiple" in low or "ratio" in low:
        return "Multiple / ratio"
    return "Currency / numeric"


def download_dr_tulu2_finance(settings, directory):
    """Download the 100-question `allenai/dr-tulu2-finance` benchmark (held out from training)."""
    from huggingface_hub import hf_hub_download

    if not re.fullmatch(r"[0-9a-f]{40}", settings["revision"]):
        raise ValueError("dr_tulu2_finance revision must be a full 40-character Hugging Face commit hash")
    directory = Path(directory)
    raw_dir = directory / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    source = raw_dir / settings["filename"]
    readme = raw_dir / "README.md"
    if not source.is_file() or file_sha256(source) != settings["source_sha256"] or not readme.is_file():
        for filename in (settings["filename"], "README.md"):
            hf_hub_download(repo_id=settings["repo_id"], repo_type="dataset", revision=settings["revision"],
                            filename=filename, local_dir=raw_dir, token=os.environ.get("HF_TOKEN") or False)
    if file_sha256(source) != settings["source_sha256"]:
        raise ValueError("Downloaded dr_tulu2_finance SHA256 differs from its pinned checksum")
    records, seen = [], set()
    for row in read_jsonl(source):
        source_id = str(row.get("id") or "").strip()
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if not source_id or source_id in seen or not question or not answer:
            raise ValueError(f"Invalid or duplicate dr_tulu2_finance row: {source_id!r}")
        seen.add(source_id)
        records.append({
            "id": f"dr_tulu2_finance:{source_id}",
            "source_id": source_id,
            "dataset": "dr_tulu2_finance",
            "source_split": "train",
            "category": finance_category(answer),
            "question": question,
            "answer": answer,
            "answer_available": True,
            "source_revision": settings["revision"],
        })
    if len(records) != settings["expected_rows"]:
        raise ValueError(f"Expected {settings['expected_rows']} dr_tulu2_finance rows, found {len(records)}")
    prepared = directory / "questions.jsonl"
    write_jsonl(prepared, records)
    manifest = {
        "format_version": 2,
        "name": "dr_tulu2_finance",
        "repo_id": settings["repo_id"],
        "revision": settings["revision"],
        "split": "test",
        "source_files": {f"raw/{settings['filename']}": file_sha256(source), "raw/README.md": file_sha256(readme)},
        "records_file": prepared.name,
        "records_sha256": file_sha256(prepared),
        "record_count": len(records),
        "official_training_split": False,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_json(directory / "manifest.json", manifest)
    return manifest


def download_dataset(settings, directory):
    """Dispatch preparation only; no student, teacher, judge, or optimizer starts."""
    adapters = {
        "openresearcher": download_openresearcher,
        "browsecomp_plus": download_browsecomp_plus,
        "dr_tulu2_finance": download_dr_tulu2_finance,
        "frames": download_frames,
    }
    if settings["name"] not in adapters:
        raise ValueError(f"Unsupported dataset: {settings['name']}")
    return adapters[settings["name"]]({**dataset_settings(settings["name"]), **settings}, directory)


def load_dataset(settings, directory, split=None, subset=None):
    """A prepared split (or a subset of it), checked against the configured release.

    `download` verifies every source against its pinned checksum, and the prepared counts against
    their pins, once. Loading compares the prepared manifest with the configured release (and
    stratification settings), which catches a stale preparation without re-hashing the sources on
    every run. A subset is defined in the dataset registry: the fixed IDs of a development panel (`dev50`).
    """
    # Merge canonical registry pins so experiment configs do not need to duplicate every split constant.
    settings = {**dataset_settings(settings["name"]), **settings}
    name, split = settings["name"], split or settings["split"]
    spec = settings.get("subsets", {}).get(subset) if subset else None
    if subset and (spec is None or spec.get("split", split) != split):
        raise ValueError(f"{name} has no subset {subset!r} of its {split} split")
    directory = Path(directory)
    if not (directory / "manifest.json").is_file():
        raise FileNotFoundError(f"{name} is not prepared; run: python src/main.py download --dataset {name}")
    manifest = load_json(directory / "manifest.json")
    release = {"openresearcher": {"revision": settings.get("revision"), "stratification_seed": settings.get("stratification_seed"),
                                  "tier_schedule": list(settings.get("tier_schedule", [])),
                                  "max_answer_words": settings.get("max_answer_words")},
               "browsecomp_plus": {"revision": settings.get("revision")},
               "dr_tulu2_finance": {"revision": settings.get("revision")},
               "frames": {"revision": settings.get("revision")}}[name]
    if manifest.get("format_version") != 2 or manifest.get("name") != name or any(manifest.get(k) != v for k, v in release.items()):
        raise ValueError(f"Prepared {name} differs from the configured release; download it again")
    entry = manifest["splits"].get(split) if "splits" in manifest else (manifest if split == manifest["split"] else None)
    if entry is None:
        raise ValueError(f"{name} has no prepared {split} split")
    digest, records = hashlib.sha256(), []
    with (directory / entry["records_file"]).open("rb") as handle:
        for line in handle:
            digest.update(line)
            if line.strip():
                records.append(json.loads(line))
    if len(records) != entry["record_count"] or digest.hexdigest() != entry["records_sha256"]:
        raise ValueError(f"Prepared {name} {split} differs from its manifest; download it again")
    if spec:
        by_id = {r["id"]: r for r in records}
        records = [by_id[q] for q in spec["ids"]]
    return records, manifest
