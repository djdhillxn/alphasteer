"""Download FRAMES and expose readable question records for later student runs."""

import ast
import csv
import gzip
import hashlib
import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path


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
