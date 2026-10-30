"""Core data structures shared by every stage of the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any


# Metadata fields from metadata.csv that are propagated to every chunk.
METADATA_FIELDS = (
    "document_id", "title", "file_path", "source", "owner", "date",
    "document_type", "trust_level", "provenance", "hash",
)


@dataclass
class Document:
    document_id: str
    title: str
    date: str
    body: str                 # text after the three-line header
    raw_text: str             # full decoded file text (header + body)
    metadata: dict[str, str]  # the joined metadata.csv row
    hash_status: str          # "exact" | "lf_normalized" | "mismatch"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Chunk:
    chunk_id: str             # e.g. "D001#0"
    document_id: str
    chunk_index: int
    text: str
    metadata: dict[str, str]  # full metadata row (always includes document_id)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Chunk":
        return cls(**d)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "score": round(float(self.score), 6),
            "chunk_id": self.chunk.chunk_id,
            "document_id": self.chunk.document_id,
            "title": self.chunk.metadata.get("title"),
            "source": self.chunk.metadata.get("source"),
            "trust_level": self.chunk.metadata.get("trust_level"),
            "document_type": self.chunk.metadata.get("document_type"),
            "date": self.chunk.metadata.get("date"),
        }


@dataclass
class TrustDecision:
    """Output of a trust filter (Agent Lead) for one retrieved chunk."""
    keep: bool
    score: float | None = None
    reason: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class RAGResult:
    question: str
    mode: str                                  # "baseline" or "protected"
    answer: str
    citations: list[str]                       # document IDs cited in the answer (and in context)
    retrieved: list[RetrievedChunk]            # everything the retriever returned
    used_context: list[RetrievedChunk]         # what was actually given to the LLM
    filtered_out: list[dict[str, Any]] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)  # cited but NOT in context
    generator: str = ""
    prompt: str = ""
    config: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    @property
    def retrieved_ids(self) -> list[str]:
        return [r.chunk.document_id for r in self.retrieved]

    @property
    def context_ids(self) -> list[str]:
        return [r.chunk.document_id for r in self.used_context]

    def to_dict(self, include_prompt: bool = False) -> dict[str, Any]:
        d = {
            "timestamp": self.timestamp,
            "question": self.question,
            "mode": self.mode,
            "generator": self.generator,
            "retrieved_ids": self.retrieved_ids,
            "context_ids": self.context_ids,
            "citations": self.citations,
            "invalid_citations": self.invalid_citations,
            "answer": self.answer,
            "retrieved": [r.to_dict() for r in self.retrieved],
            "filtered_out": self.filtered_out,
            "config": self.config,
        }
        if include_prompt:
            d["prompt"] = self.prompt
        return d
