"""Vector index over chunks plus the trust-aware retrieval filter."""
from __future__ import annotations

from .embeddings import make_embedder
from .models import ALLOW, BLOCK, REVIEW, Chunk, Document, RetrievedChunk, TrustReport
from .trust import TrustScorer
from .vectorstore import make_vector_store


class KnowledgeIndex:
    def __init__(self, settings: dict):
        self.settings = settings
        self.embedder = make_embedder(settings)
        self.store = make_vector_store(settings)
        self.chunks: dict[str, Chunk] = {}
        self.docs: dict[str, Document] = {}

    @staticmethod
    def embed_text(doc: Document, ch: Chunk) -> str:
        return f"{doc.title}. {ch.heading}. {ch.text}"

    def build(self, docs: list[Document], chunks_by_uid: dict[str, list[Chunk]]) -> None:
        self.docs = {d.uid: d for d in docs}
        self.chunks = {c.chunk_id: c for cs in chunks_by_uid.values() for c in cs}
        ids = list(self.chunks)
        texts = [self.embed_text(self.docs[self.chunks[i].uid], self.chunks[i]) for i in ids]
        self.embedder.fit(texts)
        self.store.reset()
        self.store.add(ids, self.embedder.embed(texts))

    def search(self, query: str, k: int, min_similarity: float = 0.0) -> list[RetrievedChunk]:
        qv = self.embedder.embed([query])[0]
        hits = self.store.query(qv, k)
        return [RetrievedChunk(self.chunks[cid], sim, rank)
                for rank, (cid, sim) in enumerate(hits, start=1) if sim >= min_similarity]


def apply_trust_filter(candidates: list[RetrievedChunk], reports: dict[str, TrustReport], top_k: int,
                       include_review: bool = False) -> dict[str, list[RetrievedChunk]]:
    """Annotate candidates with trust decisions and split them into allowed / held / blocked.

    allowed: effective decision ALLOW (or REVIEW when include_review=True), truncated to top_k
    held:    REVIEW chunks awaiting analyst review
    blocked: BLOCK chunks (never shown to the generator)
    """
    allowed, held, blocked = [], [], []
    for rc in candidates:
        rep = reports.get(rc.chunk.uid)
        if rep is None:  # unknown document = untrusted by default
            rc.decision, rc.trust_score, rc.reasons = BLOCK, 0.0, ["No trust report for this document."]
            blocked.append(rc)
            continue
        rc.decision = TrustScorer.effective_chunk_decision(rep, rc.chunk.chunk_id)
        rc.trust_score = rep.trust_score
        chunk_reasons = [f.message for f in rep.findings if f.chunk_id == rc.chunk.chunk_id and f.severity in ("critical", "high")]
        rc.reasons = (chunk_reasons + [r for r in rep.top_reasons(3) if r not in chunk_reasons])[:4]
        if rep.analyst_override == ALLOW and rc.decision == ALLOW:
            rc.reasons = ["Released by analyst review."] + rc.reasons
        if rc.decision == ALLOW or (include_review and rc.decision == REVIEW):
            allowed.append(rc)
        elif rc.decision == REVIEW:
            held.append(rc)
        else:
            blocked.append(rc)
    return {"allowed": allowed[:top_k], "held": held, "blocked": blocked}
