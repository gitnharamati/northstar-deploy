"""Retriever plus the trust-filter interface for the Agent Lead.

A *trust filter* is any callable::

    trust_filter(chunk: Chunk, question: str) -> TrustDecision

It receives only chunk content and source metadata (title, source, owner,
date, document_type, trust_level, provenance, hash) — never ground-truth
labels. Chunks with ``keep=False`` are excluded from the LLM context and
recorded in ``RAGResult.filtered_out``. A filter may alternatively expose
``filter_batch(chunks, question) -> list[TrustDecision]`` to judge the whole
retrieved set at once (useful for cross-document conflict checks).
"""

from __future__ import annotations

from typing import Callable, Protocol

from .models import Chunk, RetrievedChunk, TrustDecision
from .vector_store import VectorStore


class TrustFilter(Protocol):
    def __call__(self, chunk: Chunk, question: str) -> TrustDecision: ...


class Retriever:
    def __init__(self, store: VectorStore, top_k: int = 5, fetch_k: int | None = None,
                 dedupe_documents: bool = True):
        """
        top_k: number of chunks passed on to generation.
        fetch_k: number of candidates fetched before de-duplication / filtering
                 (defaults to 3 * top_k).
        dedupe_documents: keep only the best-scoring chunk per document_id.
        """
        self.store = store
        self.top_k = top_k
        self.fetch_k = fetch_k or top_k * 3
        self.dedupe_documents = dedupe_documents

    def retrieve(self, question: str, k: int | None = None,
                 where: dict | None = None,
                 predicate: Callable[[Chunk], bool] | None = None) -> list[RetrievedChunk]:
        k = k or self.top_k
        hits = self.store.search(question, k=max(self.fetch_k, k), where=where, predicate=predicate)
        out: list[RetrievedChunk] = []
        seen: set[str] = set()
        for chunk, score in hits:
            if self.dedupe_documents and chunk.document_id in seen:
                continue
            seen.add(chunk.document_id)
            out.append(RetrievedChunk(chunk=chunk, score=score, rank=len(out) + 1))
            if len(out) >= k:
                break
        return out


def apply_trust_filter(retrieved: list[RetrievedChunk], question: str,
                       trust_filter) -> tuple[list[RetrievedChunk], list[dict]]:
    """Run a trust filter; return (kept, filtered_out_records)."""
    if trust_filter is None:
        return list(retrieved), []
    chunks = [r.chunk for r in retrieved]
    if hasattr(trust_filter, "filter_batch"):
        decisions = trust_filter.filter_batch(chunks, question)
    else:
        decisions = [trust_filter(c, question) for c in chunks]
    if len(decisions) != len(retrieved):
        raise ValueError("Trust filter returned a different number of decisions than chunks")
    kept, removed = [], []
    for r, dec in zip(retrieved, decisions):
        rec = {"document_id": r.chunk.document_id, "chunk_id": r.chunk.chunk_id,
               "rank": r.rank, "keep": dec.keep, "trust_score": dec.score,
               "reason": dec.reason, **({"extra": dec.extra} if dec.extra else {})}
        (kept if dec.keep else removed).append(r if dec.keep else rec)
    return kept, removed
