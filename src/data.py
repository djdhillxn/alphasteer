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
import unicodedata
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


def decrypt_browsecomp(ciphertext, canary):
    """Use the official SHA256-derived repeated-key XOR release convention.

    This is the benchmark publisher's contamination-obfuscation format, not a
    credential mechanism. Retain the original ciphertext and canary in the raw
    source and source_record; only the decoded question reaches a future solver.
    """
    encrypted = base64.b64decode(ciphertext, validate=True)
    key = hashlib.sha256(canary.encode("utf-8")).digest()
    return bytes(value ^ key[index % len(key)] for index, value in enumerate(encrypted)).decode("utf-8")


def read_browsecomp(path, settings):
    """Preserve every official CSV field and use stable release-row identities."""
    result = []
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"problem", "answer", "problem_topic", "canary"}.issubset(reader.fieldnames or []):
            raise ValueError("BrowseComp CSV is missing required release fields")
        for index, row in enumerate(reader):
            if not row["canary"]:
                raise ValueError(f"Missing BrowseComp canary on row {index}")
            question = decrypt_browsecomp(row["problem"], row["canary"])
            answer = decrypt_browsecomp(row["answer"], row["canary"])
            if not question.strip() or not answer.strip():
                raise ValueError(f"Empty decoded BrowseComp question/answer on row {index}")
            result.append({"id": f"browsecomp:{index}", "source_row": index,
                           "dataset": "browsecomp", "source_split": "test", "topic": row["problem_topic"],
                           "question": question, "answer": answer, "answer_available": True,
                           "source_revision": settings["source_sha256"], "source_record": row})
    if len(result) != settings["expected_rows"]:
        raise ValueError(f"Expected {settings['expected_rows']} BrowseComp rows, found {len(result)}")
    return result


def download_browsecomp(settings, directory):
    """Pin the publisher's mutable CSV URL by its independently verified SHA256."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "browse_comp_test_set.csv"
    if not source.is_file() or file_sha256(source) != settings["source_sha256"]:
        with urlopen(settings["url"], timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != settings["source_sha256"]:
            raise ValueError("Official BrowseComp release checksum changed; review the release before updating its pin")
        save_bytes(source, payload)
    records = read_browsecomp(source, settings)
    prepared = directory / "questions.jsonl"
    write_jsonl(prepared, records)
    manifest = {"format_version": 2, "name": "browsecomp", "split": "test",
                "source_url": settings["url"], "source_revision": settings["source_sha256"],
                "decoder_reference": settings["decoder_reference"],
                "source_files": {source.name: file_sha256(source)},
                "records_file": prepared.name, "records_sha256": file_sha256(prepared),
                "record_count": len(records), "official_training_split": False,
                "prepared_at_utc": datetime.now(timezone.utc).isoformat()}
    save_json(directory / "manifest.json", manifest)
    return manifest


def read_gaia_metadata(path, settings, split, raw_directory):
    """Normalize the official Parquet table without executing dataset-supplied code.

    Test answers are hidden by the publisher: represent them as unavailable and
    keep the original placeholder in source_record. Attachments stay on disk as
    inert assets; downloading a .py or archive never executes or extracts it.
    Attachment-free is a mechanical file filter, not the literature's curated
    text-only list; that list is the `text103` subset (`gaia_subset`).
    """
    import pyarrow.parquet as parquet

    rows = parquet.read_table(path).to_pylist()
    if len(rows) != settings["split_counts"][split]:
        raise ValueError(f"GAIA {split}: expected {settings['split_counts'][split]} rows, found {len(rows)}")
    records, seen = [], set()
    for row in rows:
        if not {"task_id", "Question", "Level", "Final answer", "file_name"}.issubset(row):
            raise ValueError("GAIA metadata lacks required official columns")
        task_id, question = row["task_id"], row["Question"]
        if not isinstance(task_id, str) or not task_id or task_id in seen or not isinstance(question, str) or not question.strip():
            raise ValueError("GAIA metadata contains an invalid or duplicate task")
        seen.add(task_id)
        answer = row["Final answer"] if split == "validation" else None
        if split == "validation" and (not isinstance(answer, str) or not answer.strip() or answer.strip() == "?"):
            raise ValueError(f"GAIA validation answer is unavailable for {task_id}")
        filename = row.get("file_name") or ""
        if not isinstance(filename, str) or (filename and (Path(filename).name != filename or filename in (".", ".."))):
            raise ValueError(f"Unsafe GAIA attachment name for {task_id}")
        attachment = f"{settings['release']}/{split}/{filename}" if filename else None
        if attachment and not (Path(raw_directory) / attachment).is_file():
            raise ValueError(f"Missing GAIA attachment for {task_id}: {attachment}")
        records.append({"id": f"gaia:{task_id}", "source_id": task_id, "dataset": "gaia",
                        "source_split": split, "source_revision": settings["revision"],
                        "question": question, "answer": answer, "answer_available": split == "validation",
                        "level": str(row["Level"]), "attachment": "raw/" + attachment if attachment else None,
                        "attachment_free": not bool(filename), "source_record": row})
    return records


def download_gaia(settings, directory):
    """Download the gated official release with the active Hub credential.

    Keep both official splits and every attachment referenced by the release.
    Credentials are supplied by the environment or Hub login, never written to
    manifests. The dataset's own gate must be accepted on Hugging Face first.
    """
    from huggingface_hub import HfApi, get_token, snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    token = get_token()
    if not token:
        raise ValueError("Set HF_TOKEN or run hf auth login after accepting access at https://huggingface.co/datasets/gaia-benchmark/GAIA")
    if not re.fullmatch(r"[0-9a-f]{40}", settings["revision"]):
        raise ValueError("GAIA revision must be a full immutable Hugging Face commit")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "raw"
    try:
        info = HfApi().dataset_info(settings["repo_id"], revision=settings["revision"], token=token)
        files = [entry.rfilename for entry in info.siblings if entry.rfilename == "README.md" or
                 any(entry.rfilename.startswith(f"{settings['release']}/{split}/") and
                     (not Path(entry.rfilename).name.startswith("metadata.") or Path(entry.rfilename).name == "metadata.parquet")
                     for split in settings["split_counts"])]
        if any(Path(name).is_absolute() or ".." in Path(name).parts for name in files):
            raise ValueError("GAIA release contains an unsafe relative path")
        snapshot_download(repo_id=settings["repo_id"], repo_type="dataset", revision=settings["revision"],
                          allow_patterns=files, local_dir=raw, token=token)
    except HfHubHTTPError as error:
        status = getattr(getattr(error, "response", None), "status_code", None)
        advice = "Check your read token and GAIA access." if status in (401, 403) else "Retry the download or check the pinned release."
        raise ValueError(f"Official GAIA download failed (HTTP {status}). {advice}") from None
    splits, records = {}, {}
    for split in settings["split_counts"]:
        records[split] = read_gaia_metadata(raw / settings["release"] / split / "metadata.parquet", settings, split, raw)
        prepared = directory / f"questions-{split}.jsonl"
        write_jsonl(prepared, records[split])
        splits[split] = {"records_file": prepared.name, "records_sha256": file_sha256(prepared),
                         "record_count": len(records[split]), "answers_available": split == "validation",
                         "attachment_free_count": sum(row["attachment_free"] for row in records[split])}
    source_files = {f"raw/{name}": file_sha256(raw / name) for name in sorted(files)}
    for name, subset in settings["subsets"].items():
        # A published task list, pinned by commit URL and checksum like the BrowseComp CSV.
        path = directory / f"{name}.json"
        if not path.is_file() or file_sha256(path) != subset["sha256"]:
            with urlopen(subset["url"], timeout=60) as response:
                payload = response.read()
            if hashlib.sha256(payload).hexdigest() != subset["sha256"]:
                raise ValueError(f"The GAIA {name} list changed at its source; review it before updating its pin")
            save_bytes(path, payload)
        gaia_subset(records[subset["split"]], path, subset)
        source_files[path.name] = file_sha256(path)
    manifest = {"format_version": 2, "name": "gaia", "repo_id": settings["repo_id"],
                "revision": settings["revision"], "release": settings["release"], "splits": splits,
                "subsets": sorted(settings["subsets"]), "source_files": source_files,
                "official_training_split": False, "redistribution": "Private or gated storage only; see official dataset card",
                "prepared_at_utc": datetime.now(timezone.utc).isoformat()}
    save_json(directory / "manifest.json", manifest)
    return manifest


def gaia_subset(records, path, subset):
    """The tasks of a published GAIA list (a JSON list of GAIA rows with `task_id`), in official order.

    `text103` is the text-only validation list released with WebThinker, which most search-agent
    papers report as "GAIA". Every listed task must be in the split and have no attachment.
    """
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != subset["sha256"]:
        raise ValueError("GAIA subset checksum differs from its release")
    rows = json.loads(raw)
    listed = {row["task_id"] for row in rows}
    if len(rows) != len(listed):
        raise ValueError("Duplicate GAIA subset ID")
    chosen = [record for record in records if record["source_id"] in listed]
    if len(listed) != subset["count"] or len(chosen) != subset["count"] or any(record["attachment"] for record in chosen):
        raise ValueError(f"{Path(path).name} must list {subset['count']} attachment-free GAIA {subset['split']} tasks")
    if dict(Counter(str(r["level"]) for r in chosen)) != subset["levels"]:
        raise ValueError("Unexpected GAIA text103 level counts")
    return chosen


NON_ENGLISH_SCRIPT_RE = re.compile(
    r"[\u0400-\u052f\u0590-\u08ff\u0900-\u109f\u1700-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff]"
)


def stratify_deepforge_records(records, settings):
    """Deterministically stratify strict-English DeepForge records across depths 1..4."""
    schedule = [int(depth) for depth in settings["depth_schedule"]]
    if not schedule or any(depth not in (1, 2, 3, 4) for depth in schedule):
        raise ValueError("DeepForge depth_schedule must be a non-empty list of depths in 1..4")
    schedule_counts = Counter(schedule)
    by_depth = {1: [], 2: [], 3: [], 4: []}
    for row in sorted(records, key=lambda item: int(item["source_row"])):
        by_depth[int(row["depth"])].append({**row, "source_split": "train"})
    actual_depths = {str(depth): len(by_depth[depth]) for depth in (1, 2, 3, 4)}
    if actual_depths != settings["depth_counts"]:
        raise ValueError(f"DeepForge strict-English depth counts {actual_depths} differ from pinned {settings['depth_counts']}")
    rng = random.Random(settings["stratification_seed"])
    for depth in (1, 2, 3, 4):
        rng.shuffle(by_depth[depth])
    cursors = {1: 0, 2: 0, 3: 0, 4: 0}
    full_blocks = min(
        len(by_depth[depth]) // count
        for depth, count in schedule_counts.items()
        if count > 0
    )
    train_records = []
    for _ in range(full_blocks):
        for depth in schedule:
            item = dict(by_depth[depth][cursors[depth]])
            item["stratified_index"] = len(train_records)
            train_records.append(item)
            cursors[depth] += 1
    stratified_prefix_rows = len(train_records)
    if "stratified_prefix_rows" in settings and stratified_prefix_rows != settings["stratified_prefix_rows"]:
        raise ValueError(f"Expected {settings['stratified_prefix_rows']} stratified prefix rows, built {stratified_prefix_rows}")
    active_depths = [depth for depth in (1, 2, 3, 4) if schedule_counts[depth] > 0]
    while any(cursors[depth] < len(by_depth[depth]) for depth in active_depths):
        for depth in schedule:
            if cursors[depth] < len(by_depth[depth]):
                item = dict(by_depth[depth][cursors[depth]])
                item["stratified_index"] = len(train_records)
                train_records.append(item)
                cursors[depth] += 1
    for depth in (1, 2, 3, 4):
        while cursors[depth] < len(by_depth[depth]):
            item = dict(by_depth[depth][cursors[depth]])
            item["stratified_index"] = len(train_records)
            train_records.append(item)
            cursors[depth] += 1
    if len(train_records) != settings["expected_rows"]:
        raise ValueError(f"Expected {settings['expected_rows']} strict-English DeepForge rows, built {len(train_records)}")
    return train_records, {"depth_counts": actual_depths, "stratified_prefix_rows": stratified_prefix_rows}


def read_deepforge(path, settings):
    """Normalize OffSeeker/DeepForge QA and build the stratified English training pool.

    The upstream repository (OffSeeker/DeepForge) bundles deepforge-qa.jsonl (~66K QA
    pairs), deepforge-sft.jsonl, and deepforge-dpo.jsonl into a single root directory
    with incompatible schemas, which causes Hugging Face's default dataset builder to
    fail with a cast error. Reading deepforge-qa.jsonl directly from its pinned commit
    bypasses that schema conflict while preserving every release row.

    Language filtering:
        OffSeeker synthesized tasks across both English and Chinese web graphs. Some
        rows have English question/answer text translated from Chinese entity graphs
        or Chinese scraped web properties (`extra_info.entity_dict`), which cannot be
        resolved reliably through English search queries alone. A record is admitted
        to the strict English training pool (`language == "en"`) only when zero CJK,
        Cyrillic, Arabic, Indic, or Thai script characters appear in `question`,
        `answer`, `original_question`, `entity`, `extra_info.transition_path`, or any
        scraped property string in `extra_info.entity_dict`.

    One question per seed entity:
        Rows whose seed `entity` matches after NFKC normalization and casefolding, ignoring
        punctuation and spacing ("Korea's Got Talent" = "Korea’s Got Talent"), start from
        the same graph node. Only the first by source row enters the pool, so no two index
        ranges of it (SFT collection, RL) share a seed entity, and neither stage needs an
        exclusion list.

    Depth stratification:
        Within each depth bucket (1..4), questions are deterministically shuffled using
        `stratification_seed` and interleaved using the 20-row `depth_schedule` (SSPO's
        15 : 35 : 35 : 15 ratio), so that any contiguous `offset`/`limit` slice has the
        same depth mix. Depth labels the synthesis path, not how hard a question is for a
        given model. The interleaved prefix ends when the scarcest depth runs out
        (`stratified_prefix_rows`); the remaining rows continue the pattern without it.

    Compact task payload:
        The raw `extra_info.entity_dict` (~7 KB of scraped entity descriptions per row)
        remains on disk in `deepforge-qa.jsonl` and is intentionally omitted from the
        per-question task dict so episode checkpoints and `turns.jsonl` stay compact
        and never carry unredacted synthesis graph dumps.
    """
    required = {"question", "answer", "original_question", "entity", "depth", "extra_info", "source"}
    all_records, strict_en_records, seen_questions, language_counts = [], [], set(), Counter()
    with Path(path).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                raise ValueError(f"Blank line in DeepForge source at row {index}")
            row = json.loads(line)
            if not isinstance(row, dict) or not required.issubset(row):
                raise ValueError(f"DeepForge row {index} is missing required columns")
            question = str(row["question"] or "").strip()
            answer = str(row["answer"] or "").strip()
            original_question = str(row["original_question"] or "").strip()
            entity = str(row["entity"] or "").strip()
            depth = row["depth"]
            extra = row["extra_info"]
            if not question or not answer or not original_question or not entity:
                raise ValueError(f"Empty question, answer, original_question, or entity on DeepForge row {index}")
            if type(depth) is not int or depth not in (1, 2, 3, 4):
                raise ValueError(f"Invalid DeepForge depth on row {index}: {depth!r}")
            if question in seen_questions:
                raise ValueError(f"Duplicate DeepForge question on row {index}")
            seen_questions.add(question)
            if not isinstance(extra, dict) or not isinstance(extra.get("transition_path"), list) or not isinstance(extra.get("entity_dict"), dict):
                raise ValueError(f"Invalid DeepForge extra_info structure on row {index}")
            transition_path = [str(node) for node in extra["transition_path"]]
            entity_dict = extra["entity_dict"]
            properties_text = " ".join(
                " ".join(str(prop) for prop in info.get("properties", []))
                for info in entity_dict.values() if isinstance(info, dict)
            )
            qa_text = f"{question} {answer} {original_question}"
            graph_text = f"{entity} {' '.join(transition_path)} {properties_text}"
            if NON_ENGLISH_SCRIPT_RE.search(qa_text):
                language = "non_en"
            elif NON_ENGLISH_SCRIPT_RE.search(graph_text):
                language = "en_bilingual_graph"
            else:
                language = "en"
            language_counts[language] += 1
            base_record = {
                "id": f"deepforge:{index}",
                "source_row": index,
                "dataset": "deepforge",
                "source_split": "all",
                "source_revision": settings["revision"],
                "question": question,
                "answer": answer,
                "answer_available": True,
                "original_question": original_question,
                "entity": entity,
                "depth": depth,
                "language": language,
                "transition_path": transition_path,
                "entity_count": len(entity_dict),
            }
            all_records.append(base_record)
            if language == "en":
                strict_en_records.append({**base_record, "source_split": "train"})
    if len(all_records) != settings["raw_expected_rows"]:
        raise ValueError(f"Expected {settings['raw_expected_rows']} raw DeepForge rows, found {len(all_records)}")
    seeds, pool = set(), []
    for record in strict_en_records:
        seed = " ".join(re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFKC", record["entity"]).casefold()).split())
        if seed not in seeds:
            seeds.add(seed)
            pool.append(record)
    train_records, stats = stratify_deepforge_records(pool, settings)
    return train_records, all_records, {"language_counts": dict(language_counts),
                                        "seed_entity_duplicates": len(strict_en_records) - len(pool), **stats}


def download_deepforge(settings, directory):
    """Download deepforge-qa.jsonl from its pinned commit and write stratified splits.

    Use hf_hub_download on the specific JSONL file rather than datasets.load_dataset
    so the sibling SFT and DPO files are neither downloaded nor schema-merged. If the
    raw file already exists on disk with its pinned SHA256, reuse it without a
    redundant 477 MB network transfer.
    """
    if settings["name"] != "deepforge":
        raise ValueError("Expected deepforge dataset settings")
    if not re.fullmatch(r"[0-9a-f]{40}", settings["revision"]):
        raise ValueError("DeepForge revision must be a full 40-character Hugging Face commit hash")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / settings["filename"]
    readme = directory / "README.md"
    if not source.is_file() or file_sha256(source) != settings["source_sha256"] or not readme.is_file():
        from huggingface_hub import hf_hub_download

        for filename in (settings["filename"], "README.md"):
            hf_hub_download(
                repo_id=settings["repo_id"],
                repo_type="dataset",
                revision=settings["revision"],
                filename=filename,
                local_dir=directory,
                token=os.environ.get("HF_TOKEN") or False,
            )
    if file_sha256(source) != settings["source_sha256"]:
        raise ValueError("Downloaded DeepForge source SHA256 differs from its pinned checksum")
    train_records, all_records, stats = read_deepforge(source, settings)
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
            "depth_counts": stats["depth_counts"],
            "seed_entity_duplicates": stats["seed_entity_duplicates"],
        },
        "all": {
            "records_file": prepared_all.name,
            "records_sha256": file_sha256(prepared_all),
            "record_count": len(all_records),
            "answers_available": True,
            "language_counts": stats["language_counts"],
        },
    }
    manifest = {
        "format_version": 2,
        "name": "deepforge",
        "repo_id": settings["repo_id"],
        "revision": settings["revision"],
        "split": "train",
        "source_files": {
            source.name: file_sha256(source),
            readme.name: file_sha256(readme),
        },
        "records_file": prepared_train.name,
        "records_sha256": splits["train"]["records_sha256"],
        "record_count": len(train_records),
        "raw_record_count": len(all_records),
        "stratification_seed": settings["stratification_seed"],
        "depth_schedule": list(settings["depth_schedule"]),
        "stratified_prefix_rows": stats["stratified_prefix_rows"],
        "depth_counts": stats["depth_counts"],
        "seed_entity_duplicates": stats["seed_entity_duplicates"],
        "language_counts": stats["language_counts"],
        "splits": splits,
        "official_training_split": True,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    save_json(directory / "manifest.json", manifest)
    return manifest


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
        scraped gold URLs returned empty bodies. Admitting only rows with at least one valid,
        non-empty, unblocked HTTP(S) gold document guarantees every training question in both SFT
        and RL is solvable inside the offline 500K-document corpus. Query 4609 is excluded for
        5-gram overlap with BrowseComp.
    """
    import pyarrow.parquet as pq
    from tools import blocked_source, public_url

    excluded = {int(qid) for qid in settings.get("excluded_query_ids", [])}
    max_words = int(settings["max_answer_words"])
    blocked = settings["blocked"]
    pf = pq.ParquetFile(path)
    all_records, eligible, seen_questions, filter_counts = [], [], set(), Counter()
    for batch in pf.iter_batches(batch_size=512):
        for row in batch.to_pylist():
            qid = int(row["query_id"])
            question = (row.get("query") or "").strip()
            answer = strip_boxed(row.get("answer"))
            pass_rate = float(row.get("pass_rate") or 0.0)
            tier = 1 if pass_rate == 0.0 else 2 if pass_rate <= 0.4 else 3 if pass_rate <= 0.8 else 4
            valid_gds = [
                gd for gd in (row.get("gold_docs") or [])
                if public_url((gd.get("url") or "").strip()) and (gd.get("text") or "").strip()
                and not blocked_source(blocked, (gd.get("url") or "").strip(), gd.get("text") or "")
            ]
            if qid in excluded:
                status = "excluded_benchmark_overlap"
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
        "excluded_query_ids": list(settings["excluded_query_ids"]),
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
        "browsecomp": download_browsecomp,
        "gaia": download_gaia,
        "deepforge": download_deepforge,
    }
    if settings["name"] not in adapters:
        raise ValueError(f"Unsupported dataset: {settings['name']}")
    return adapters[settings["name"]]({**dataset_settings(settings["name"]), **settings}, directory)


def load_dataset(settings, directory, split=None, subset=None):
    """A prepared split (or a subset of it), checked against the configured release.

    `download` verifies every source against its pinned checksum, and the prepared counts against
    their pins, once. Loading compares the prepared manifest with the configured release (and
    stratification settings), which catches a stale preparation without re-hashing the sources on
    every run. A subset is defined in the dataset registry: a published GAIA task list, or the
    fixed IDs of a development panel (`dev50`).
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
               "frames": {"revision": settings.get("revision")},
               "gaia": {"revision": settings.get("revision"), "release": settings.get("release")},
               "browsecomp": {"source_revision": settings.get("source_sha256")},
               "deepforge": {"revision": settings.get("revision"), "stratification_seed": settings.get("stratification_seed"),
                             "depth_schedule": list(settings.get("depth_schedule", []))}}[name]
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
    if spec and "ids" in spec:
        by_id = {r["id"]: r for r in records}
        records = [by_id[q] for q in spec["ids"]]
    elif spec:
        records = gaia_subset(records, directory / f"{subset}.json", spec)
    return records, manifest
