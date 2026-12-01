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
from functools import lru_cache
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path
from urllib.request import urlopen


def save_bytes(path, content):
    """Replace a completed file atomically, so interrupted writes leave no partial record."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_json(path, content):
    compressed = Path(path).suffix == ".gz"
    payload = (json.dumps(content, indent=None if compressed else 2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
    save_bytes(path, gzip.compress(payload, compresslevel=3, mtime=0) if compressed else payload)


def load_json(path):
    payload = Path(path).read_bytes()
    return json.loads(gzip.decompress(payload) if Path(path).suffix == ".gz" else payload)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_question_records(path, records):
    """Write normalized records atomically while retaining full original fields."""
    payload = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records)
    save_bytes(path, payload.encode("utf-8"))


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
    write_question_records(prepared, records)
    manifest = {"format_version": 2, "name": "frames", "repo_id": settings["repo_id"], "revision": settings["revision"],
                "split": "test", "source_files": {name: file_sha256(directory / name) for name in files},
                "records_file": prepared.name, "records_sha256": file_sha256(prepared), "record_count": len(records),
                "official_training_split": False, "prepared_at_utc": datetime.now(timezone.utc).isoformat()}
    # Write the manifest last: readers verify it against the completed data files.
    save_json(directory / "manifest.json", manifest)
    return manifest


def dataset_settings(name):
    """Read download choices without changing the active experiment configuration.

    Official revisions and split sizes live in plain JSON. The registry is for
    preparation/inspection; adding a download adapter does not silently enable a
    new benchmark's modalities or replace its official evaluation protocol.
    """
    registry = load_json(Path(__file__).resolve().parents[1] / "configs/datasets.json")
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
    write_question_records(prepared, records)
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
    """Download the gated official release with explicit environment authentication.

    Keep both official splits and every attachment referenced by the release.
    Authentication stays in HF_TOKEN, never in settings, normalized rows, or
    manifests. The dataset's own gate must be accepted on Hugging Face first.
    """
    from huggingface_hub import HfApi, snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise ValueError("GAIA requires HF_TOKEN after accepting access at https://huggingface.co/datasets/gaia-benchmark/GAIA")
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
        raise ValueError(f"Official GAIA download failed (HTTP {status}); check HF_TOKEN and accept the dataset gate. No mirror is used.") from None
    splits, records = {}, {}
    for split in settings["split_counts"]:
        records[split] = read_gaia_metadata(raw / settings["release"] / split / "metadata.parquet", settings, split, raw)
        prepared = directory / f"questions-{split}.jsonl"
        write_question_records(prepared, records[split])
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
    listed = {row["task_id"] for row in json.loads(Path(path).read_text(encoding="utf-8"))}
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
    write_question_records(prepared_train, train_records)
    write_question_records(prepared_all, all_records)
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


def download_dataset(settings, directory):
    """Dispatch preparation only; no student, teacher, judge, or optimizer starts."""
    adapters = {
        "frames": download_frames,
        "browsecomp": download_browsecomp,
        "gaia": download_gaia,
        "deepforge": download_deepforge,
    }
    if settings["name"] not in adapters:
        raise ValueError(f"Unsupported dataset: {settings['name']}")
    return adapters[settings["name"]]({**dataset_settings(settings["name"]), **settings}, directory)


def load_dataset(settings, directory, split=None, subset=None):
    """Verify local source and normalized checksums before returning a named split (or subset of it).

    A subset is defined in the dataset registry: a published GAIA task list, or the fixed IDs of a
    development panel (FRAMES and BrowseComp `dev50`).
    """
    # Merge canonical registry pins so experiment configs do not need to duplicate every split constant.
    settings = {**dataset_settings(settings["name"]), **settings}
    split = split or settings["split"]
    spec = settings.get("subsets", {}).get(subset) if subset else None
    if subset and (spec is None or spec.get("split", split) != split):
        raise ValueError(f"{settings['name']} has no subset {subset!r} of its {split} split")
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{settings['name']} is not prepared; run: python src/main.py download --dataset {settings['name']}")
    manifest = load_json(manifest_path)
    if manifest.get("format_version") != 2 or manifest.get("name") != settings["name"]:
        raise ValueError(f"Prepared {settings['name']} identity/format differs from settings; download it again")
    if settings["name"] == "frames":
        if split != "test" or manifest.get("repo_id") != settings["repo_id"] or manifest.get("revision") != settings["revision"]:
            raise ValueError("FRAMES supplies only the pinned official test split")
        entry, expected_count = manifest, settings["expected_rows"]
    elif settings["name"] == "gaia":
        if manifest.get("repo_id") != settings["repo_id"] or manifest.get("revision") != settings["revision"] or manifest.get("release") != settings["release"]:
            raise ValueError("Prepared GAIA release differs from configured source")
        if split not in settings["split_counts"] or split not in manifest["splits"]:
            raise ValueError("GAIA split must be validation or test; there is no official train split")
        entry = manifest["splits"][split]
        expected_count = settings["split_counts"][split]
    elif settings["name"] == "browsecomp":
        if (split != "test" or manifest.get("source_revision") != settings["source_sha256"]
                or manifest.get("source_files", {}).get("browse_comp_test_set.csv") != settings["source_sha256"]):
            raise ValueError("BrowseComp supplies only the pinned official test release")
        entry, expected_count = manifest, settings["expected_rows"]
    elif settings["name"] == "deepforge":
        if (manifest.get("repo_id") != settings["repo_id"]
                or manifest.get("revision") != settings["revision"]
                or manifest.get("source_files", {}).get(settings["filename"]) != settings["source_sha256"]
                or manifest.get("depth_counts") != settings["depth_counts"]
                or manifest.get("stratification_seed") != settings["stratification_seed"]
                or manifest.get("depth_schedule") != list(settings["depth_schedule"])
                or manifest.get("stratified_prefix_rows") != settings["stratified_prefix_rows"]):
            raise ValueError("Prepared DeepForge release or stratification differs from the configuration; download it again")
        if split not in ("train", "all") or split not in manifest.get("splits", {}):
            raise ValueError("DeepForge split must be train (strict-English stratified) or all (full release)")
        entry = manifest["splits"][split]
        expected_count = settings["expected_rows"] if split == "train" else settings["raw_expected_rows"]
    else:
        raise ValueError("Unsupported prepared dataset")
    for filename, expected in manifest["source_files"].items():
        path = (directory / filename).resolve()
        if not path.is_relative_to(directory.resolve()) or file_sha256(path) != expected:
            raise ValueError(f"Dataset source checksum/path mismatch: {filename}")
    filename = entry["records_file"]
    if Path(filename).name != filename or file_sha256(directory / filename) != entry["records_sha256"]:
        raise ValueError("Prepared question records checksum/path mismatch")
    records = read_jsonl(directory / filename)
    if len(records) != expected_count or entry["record_count"] != expected_count:
        raise ValueError("Prepared question count differs from the pinned official split")
    if len({row["id"] for row in records}) != len(records) or any(row.get("source_split") != split for row in records):
        raise ValueError("Prepared questions have duplicate IDs or incorrect source splits")
    if settings["name"] == "deepforge" and split == "train":
        schedule = settings["depth_schedule"]
        if any(records[index].get("depth") != schedule[index % len(schedule)] for index in range(settings["stratified_prefix_rows"])):
            raise ValueError("Prepared DeepForge train split violates the configured depth schedule")
    if spec and "ids" in spec:
        by_id = {r["id"]: r for r in records}
        records = [by_id[q] for q in spec["ids"]]
        if len(set(spec["ids"])) != len(records):
            raise ValueError("Duplicate development IDs")
    elif spec:
        records = gaia_subset(records, directory / f"{subset}.json", spec)
    return records, manifest
