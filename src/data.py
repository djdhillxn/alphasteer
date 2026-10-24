"""Download FRAMES and expose readable question records for later student runs."""

import ast
import base64
import csv
import gzip
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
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


def json_sha256(content):
    payload = json.dumps(content, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def steering_methodology(config):
    """Resolve collection choices once and persist them beside measured results."""
    settings = config.get("steering", {})
    return {
        "selection_method": settings.get("selection_method", "drift_onset"),
        "estimator": settings.get("estimator", "k3"),
        "turn_aggregation": settings.get("turn_aggregation", "segment_balanced"),
        "think_weight": settings.get("think_weight", 0.5),
        "use_candidate_baseline_floor": settings.get("use_candidate_baseline_floor", True),
        "prefix_trust": settings.get("prefix_trust", "excess"),
        "teacher_thinking_enabled": config.get("teacher", {}).get("enable_thinking"),
        "thinking_fallback": config.get("teacher", {}).get("thinking_fallback", "retry_without_thinking"),
        "strip_teacher_reasoning_for_student": settings.get("strip_teacher_reasoning_for_student", True),
        "continuations": settings.get("continuations"),
        "acceptance_threshold": settings.get("acceptance_threshold"),
    }


def reasoning_info(step, passed_message=None):
    """Distinguish permission to think, actual reasoning, and student visibility.

    Tag tokens can exist around an empty scratchpad. Count nonempty text
    separately; no missing reasoning is inferred or manufactured from markers.
    """
    step = step or {}
    selected = ((step.get("response") or {}).get("choices") or [{}])[0]
    message = selected.get("message") or {}
    text = message.get("reasoning") or message.get("reasoning_content") or ""
    raw = step.get("raw_assistant_text") or ""
    if not text and "<think>" in raw and "</think>" in raw:
        text = raw.split("<think>", 1)[1].split("</think>", 1)[0]
    ids = selected.get("token_ids") or []
    return {
        "requested": (step.get("request_options") or {}).get("chat_template_kwargs", {}).get("enable_thinking"),
        "has_reasoning": bool(text.strip()), "reasoning_characters": len(text.strip()),
        "tokens_through_think_end": ids.index(151668) + 1 if 151668 in ids else None,
        "passed_to_student": bool(((passed_message or {}).get("reasoning") or (passed_message or {}).get("reasoning_content") or "").strip()),
        "fallback_used": bool(step.get("thinking_fallback_used")),
        "generated_tokens": len(ids),
    }


def save_provenance(directory, environment):
    """Save restorable runtime sources even when the recorded Git commit is dirty.

    Active experiment settings are already stored in config.json. Copy runtime
    Python, browser assets, and dependency lists without including data or keys.
    Existing per-stage source/ snapshots remain intact for resume validation.
    """
    directory = Path(directory)
    root = Path(__file__).resolve().parents[1]
    files = sorted(p for p in (root / "src").iterdir() if p.suffix in (".py", ".js", ".html"))
    files += sorted(root.glob("requirements*.txt"))
    manifest = {"git": environment.get("git"), "files": {}}
    for source in files:
        relative = source.relative_to(root)
        target = directory / "code" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        save_bytes(target, source.read_bytes())
        manifest["files"][relative.as_posix()] = file_sha256(target)
    save_json(directory / "provenance.json", manifest)
    return manifest


def read_frames(path):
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

            records.append({
                "id": question_id,
                "question": question,
                "answer": answer,
                "wiki_links": links,
                "reasoning_types": row["reasoning_types"].strip(),
            })
            seen_ids.add(question_id)

    if not records:
        raise ValueError("FRAMES source contains no questions")
    return records


def download_frames(settings, directory):
    """Use the Hub's downloader and cache, pinned to one immutable source revision."""
    if settings["name"] != "frames":
        raise ValueError("Only the FRAMES adapter is implemented")
    if not re.fullmatch(r"[0-9a-f]{40}", settings["revision"]):
        raise ValueError("data.revision must be a full Hugging Face commit hash")

    from huggingface_hub import hf_hub_download

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for filename in (settings["filename"], "README.md"):
        hf_hub_download(
            repo_id=settings["repo_id"],
            repo_type="dataset",
            revision=settings["revision"],
            filename=filename,
            local_dir=directory,
            token=False,
        )

    source = directory / settings["filename"]
    records = read_frames(source)
    if len(records) != settings["expected_rows"]:
        raise ValueError(f"Expected {settings['expected_rows']} questions, received {len(records)}")

    prepared = directory / "questions.jsonl"
    content = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    save_bytes(prepared, content.encode("utf-8"))
    manifest = {
        "format_version": 1,
        "name": settings["name"],
        "repo_id": settings["repo_id"],
        "revision": settings["revision"],
        "split": settings["split"],
        "source_file": settings["filename"],
        "source_sha256": file_sha256(source),
        "records_file": prepared.name,
        "records_sha256": file_sha256(prepared),
        "record_count": len(records),
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    # Write the manifest last: readers verify it against both completed data files.
    save_json(directory / "manifest.json", manifest)
    return manifest


def load_frames(settings, directory):
    """Load downloaded questions locally, checking their recorded source and contents."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("FRAMES is not prepared; run: python src/main.py download")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key in ("name", "repo_id", "revision", "split"):
        if manifest.get(key) != settings[key]:
            raise ValueError(f"Downloaded {key} differs from configuration; download the configured source")
    if manifest.get("format_version") != 1 or manifest.get("source_file") != settings["filename"]:
        raise ValueError("Downloaded source or record format differs; download again")
    if manifest.get("records_file") != "questions.jsonl":
        raise ValueError("Unexpected records file in the FRAMES manifest")

    source = directory / settings["filename"]
    prepared = directory / "questions.jsonl"
    if file_sha256(source) != manifest["source_sha256"]:
        raise ValueError("FRAMES source checksum differs from its manifest; download again")
    if file_sha256(prepared) != manifest["records_sha256"]:
        raise ValueError("Prepared questions checksum differs from its manifest; download again")
    with prepared.open(encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    if len(records) != manifest["record_count"] or len(records) != settings["expected_rows"]:
        raise ValueError("FRAMES question count differs from the manifest or configuration")
    return records, manifest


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
        if not {"problem", "answer", "canary"}.issubset(reader.fieldnames or []):
            raise ValueError("BrowseComp CSV is missing required release fields")
        for index, row in enumerate(reader):
            if not row["canary"]:
                raise ValueError(f"Missing BrowseComp canary on row {index}")
            question = decrypt_browsecomp(row["problem"], row["canary"])
            answer = decrypt_browsecomp(row["answer"], row["canary"])
            if not question.strip() or not answer.strip():
                raise ValueError(f"Empty decoded BrowseComp question/answer on row {index}")
            result.append({"id": f"browsecomp:{index}", "source_row": index,
                           "dataset": "browsecomp", "source_split": "test",
                           "question": question, "answer": answer, "answer_available": True,
                           "source_revision": settings["source_sha256"], "source_record": row})
    if len(result) != settings["expected_rows"]:
        raise ValueError(f"Expected {settings['expected_rows']} BrowseComp rows, found {len(result)}")
    return result


def write_question_records(path, records):
    """Write normalized records atomically while retaining full original fields."""
    payload = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in records)
    save_bytes(path, payload.encode("utf-8"))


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
    103-question text-only GAIA evaluation protocol.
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
    splits = {}
    for split in settings["split_counts"]:
        records = read_gaia_metadata(raw / settings["release"] / split / "metadata.parquet", settings, split, raw)
        prepared = directory / f"questions-{split}.jsonl"
        write_question_records(prepared, records)
        splits[split] = {"records_file": prepared.name, "records_sha256": file_sha256(prepared),
                         "record_count": len(records), "answers_available": split == "validation",
                         "attachment_free_count": sum(row["attachment_free"] for row in records)}
    manifest = {"format_version": 2, "name": "gaia", "repo_id": settings["repo_id"],
                "revision": settings["revision"], "release": settings["release"], "splits": splits,
                "source_files": {f"raw/{name}": file_sha256(raw / name) for name in sorted(files)},
                "official_training_split": False, "redistribution": "Private or gated storage only; see official dataset card",
                "prepared_at_utc": datetime.now(timezone.utc).isoformat()}
    save_json(directory / "manifest.json", manifest)
    return manifest


def download_dataset(settings, directory):
    """Dispatch preparation only; no student, teacher, judge, or optimizer starts."""
    adapters = {"frames": download_frames, "browsecomp": download_browsecomp, "gaia": download_gaia}
    if settings["name"] not in adapters:
        raise ValueError(f"Unsupported dataset: {settings['name']}")
    return adapters[settings["name"]](settings, directory)


def load_dataset(settings, directory, split=None):
    """Verify local source and normalized checksums before returning a named split."""
    split = split or settings["split"]
    if settings["name"] == "frames":
        if split != settings["split"]:
            raise ValueError("FRAMES supplies only its official test split")
        return load_frames(settings, directory)
    directory = Path(directory)
    manifest = load_json(directory / "manifest.json")
    if manifest.get("format_version") != 2 or manifest.get("name") != settings["name"]:
        raise ValueError("Prepared dataset identity/format differs from settings")
    if settings["name"] == "gaia":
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
    return records, manifest
