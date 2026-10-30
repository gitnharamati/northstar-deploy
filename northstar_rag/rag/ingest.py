"""Corpus ingestion.

Per the Data Lead handoff:
  * load ONLY ``corpus/*.txt``;
  * join ``metadata.csv`` by ``document_id``;
  * never read ``ground_truth/``, the dataset README, the data card or the
    handoff note.

Hash handling: ``metadata.csv`` hashes are SHA-256 over the exact TXT bytes.
If the files were re-saved with different line endings (e.g. CRLF), the exact
hash will no longer match. We report that case as ``lf_normalized`` (bytes
match after CRLF -> LF) instead of silently passing it, and treat any other
difference as ``mismatch``. Use ``strict_hash=True`` to fail on anything but
an exact match.
"""

from __future__ import annotations

import csv
import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

from .models import Document, METADATA_FIELDS

FORBIDDEN_PARTS = {"ground_truth"}
FORBIDDEN_NAMES = {"readme.md", "data_card.md", "handoff.md", "handoff_note.md",
                   "labels.csv", "poisoning_notes.md", "baseline_example.md"}

HEADER_RE = re.compile(
    r"^Title:\s*(?P<title>.+?)\s*\n"
    r"Document ID:\s*(?P<doc_id>\S+)\s*\n"
    r"Date:\s*(?P<date>\d{4}-\d{2}-\d{2})\s*\n",
)


class IngestError(RuntimeError):
    pass


@dataclass
class IngestReport:
    loaded: int = 0
    hash_exact: list[str] = field(default_factory=list)
    hash_lf_normalized: list[str] = field(default_factory=list)
    hash_mismatch: list[str] = field(default_factory=list)
    header_mismatch: list[str] = field(default_factory=list)
    missing_files: list[str] = field(default_factory=list)
    unlisted_files: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [f"Loaded documents: {self.loaded}",
                 f"  hash exact match:            {len(self.hash_exact)}",
                 f"  hash match after CRLF->LF:   {len(self.hash_lf_normalized)}",
                 f"  hash mismatch:               {len(self.hash_mismatch)} {self.hash_mismatch or ''}",
                 f"  header/metadata mismatch:    {len(self.header_mismatch)} {self.header_mismatch or ''}",
                 f"  in metadata but no file:     {len(self.missing_files)} {self.missing_files or ''}",
                 f"  TXT file not in metadata:    {len(self.unlisted_files)} {self.unlisted_files or ''}"]
        if self.hash_lf_normalized:
            lines.append("  NOTE: files use different line endings than when hashed; "
                         "content is byte-identical after CRLF->LF normalization.")
        return "\n".join(lines)


def _assert_allowed(path: Path) -> None:
    parts = {p.lower() for p in path.parts}
    if parts & FORBIDDEN_PARTS or path.name.lower() in FORBIDDEN_NAMES:
        raise IngestError(f"Refusing to ingest non-corpus file: {path}")


def _sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def check_hash(raw: bytes, expected: str) -> str:
    expected = expected.strip().lower()
    if _sha256(raw) == expected:
        return "exact"
    if _sha256(raw.replace(b"\r\n", b"\n")) == expected:
        return "lf_normalized"
    if _sha256(raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")) == expected:
        return "lf_normalized"
    return "mismatch"


def parse_document(text: str) -> tuple[str, str, str, str]:
    """Return (title, document_id, date, body) from the 3-line header format."""
    norm = text.replace("\r\n", "\n").lstrip("﻿")
    m = HEADER_RE.match(norm)
    if not m:
        raise IngestError("Document does not start with the Title/Document ID/Date header")
    body = norm[m.end():].strip()
    return m["title"], m["doc_id"], m["date"], body


def load_metadata(dataset_root: Path) -> dict[str, dict[str, str]]:
    meta_path = dataset_root / "metadata.csv"
    with meta_path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    missing_cols = set(METADATA_FIELDS) - set(rows[0].keys() if rows else [])
    if missing_cols:
        raise IngestError(f"metadata.csv missing columns: {sorted(missing_cols)}")
    out: dict[str, dict[str, str]] = {}
    for r in rows:
        doc_id = r["document_id"].strip()
        if doc_id in out:
            raise IngestError(f"Duplicate document_id in metadata.csv: {doc_id}")
        out[doc_id] = {k: (r.get(k) or "").strip() for k in METADATA_FIELDS}
    return out


def load_corpus(dataset_root: str | Path, strict_hash: bool = False,
                skip_hash_mismatch: bool = False) -> tuple[list[Document], IngestReport]:
    """Load corpus/*.txt and join metadata.csv by document_id.

    strict_hash: raise unless every hash is an exact byte match.
    skip_hash_mismatch: drop (instead of keep-with-warning) documents whose
        hash does not match even after line-ending normalization.
    """
    root = Path(dataset_root).resolve()
    corpus_dir = root / "corpus"
    if not corpus_dir.is_dir():
        raise IngestError(f"No corpus/ directory under {root}")

    metadata = load_metadata(root)
    report = IngestReport()
    docs: list[Document] = []

    txt_files = {p.stem: p for p in sorted(corpus_dir.glob("*.txt"))}
    for p in txt_files.values():
        _assert_allowed(p.relative_to(root))

    report.unlisted_files = sorted(set(txt_files) - set(metadata))
    for doc_id, meta in sorted(metadata.items()):
        rel = Path(meta["file_path"]) if meta["file_path"] else Path("corpus") / f"{doc_id}.txt"
        _assert_allowed(rel)
        path = (root / rel).resolve()
        if corpus_dir not in path.parents:
            raise IngestError(f"{doc_id}: file_path escapes corpus/: {rel}")
        if not path.is_file():
            report.missing_files.append(doc_id)
            continue

        raw = path.read_bytes()
        status = check_hash(raw, meta["hash"])
        {"exact": report.hash_exact, "lf_normalized": report.hash_lf_normalized,
         "mismatch": report.hash_mismatch}[status].append(doc_id)
        if strict_hash and status != "exact":
            raise IngestError(f"{doc_id}: hash is not an exact match ({status})")
        if status == "mismatch" and skip_hash_mismatch:
            continue

        text = raw.decode("utf-8")
        title, header_id, date, body = parse_document(text)
        if header_id != doc_id or title != meta["title"] or date != meta["date"]:
            report.header_mismatch.append(doc_id)

        docs.append(Document(
            document_id=doc_id, title=title, date=date, body=body,
            raw_text=text.replace("\r\n", "\n"), metadata=dict(meta),
            hash_status=status,
        ))

    report.loaded = len(docs)
    return docs, report
