"""Chunking strategies. Every chunk carries the full metadata row, including
``document_id`` (required by the data card).

* ``document``  – one chunk per document (default; docs are ~104–127 words).
* ``paragraph`` – one chunk per blank-line-separated paragraph.
* ``window``    – sliding word windows (``size`` words, ``overlap`` words).

The document title is prepended to each chunk's text so retrieval can use it.
"""

from __future__ import annotations

from .models import Chunk, Document


def _make(doc: Document, idx: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc.document_id}#{idx}",
        document_id=doc.document_id,
        chunk_index=idx,
        text=f"{doc.title}\n\n{text.strip()}",
        metadata=dict(doc.metadata),
    )


def chunk_document(doc: Document, strategy: str = "document",
                   size: int = 60, overlap: int = 15) -> list[Chunk]:
    if strategy == "document":
        return [_make(doc, 0, doc.body)]
    if strategy == "paragraph":
        paras = [p for p in doc.body.split("\n\n") if p.strip()]
        return [_make(doc, i, p) for i, p in enumerate(paras)]
    if strategy == "window":
        if overlap >= size:
            raise ValueError("overlap must be smaller than size")
        words = doc.body.split()
        step = size - overlap
        chunks, i, idx = [], 0, 0
        while i < len(words):
            chunks.append(_make(doc, idx, " ".join(words[i:i + size])))
            if i + size >= len(words):
                break
            i += step
            idx += 1
        return chunks
    raise ValueError(f"Unknown chunking strategy: {strategy}")


def chunk_documents(docs: list[Document], strategy: str = "document",
                    size: int = 60, overlap: int = 15) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        out.extend(chunk_document(d, strategy, size, overlap))
    return out
