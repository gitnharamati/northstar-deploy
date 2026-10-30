"""A small persistent vector store (numpy matrix + JSON chunk records).

Small enough for the 36-document corpus, with no external service. Supports
metadata pre-filters (e.g. ``{"trust_level": ["high", "medium"]}``) and
save/load to a directory so the index can be built once and shared.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from .models import Chunk


class VectorStore:
    def __init__(self, embedder, chunks: list[Chunk] | None = None,
                 vectors: np.ndarray | None = None):
        self.embedder = embedder
        self.chunks: list[Chunk] = chunks or []
        self.vectors = vectors if vectors is not None else np.zeros((0, 0), np.float32)

    # ---- building -------------------------------------------------------
    @classmethod
    def build(cls, chunks: list[Chunk], embedder) -> "VectorStore":
        for c in chunks:
            if not c.metadata.get("document_id"):
                raise ValueError(f"Chunk {c.chunk_id} is missing document_id metadata")
        texts = [c.text for c in chunks]
        embedder.fit(texts)
        return cls(embedder, list(chunks), embedder.embed(texts))

    def __len__(self) -> int:
        return len(self.chunks)

    # ---- querying -------------------------------------------------------
    def search(self, query: str, k: int = 5,
               where: dict[str, str | list[str]] | None = None,
               predicate: Callable[[Chunk], bool] | None = None) -> list[tuple[Chunk, float]]:
        if not self.chunks:
            return []
        q = (self.embedder.embed_query(query) if hasattr(self.embedder, "embed_query")
             else self.embedder.embed([query])[0])
        scores = self.vectors @ q
        mask = np.ones(len(self.chunks), dtype=bool)
        if where:
            for i, c in enumerate(self.chunks):
                for key, val in where.items():
                    allowed = val if isinstance(val, (list, tuple, set)) else [val]
                    if c.metadata.get(key) not in allowed:
                        mask[i] = False
                        break
        if predicate:
            for i, c in enumerate(self.chunks):
                if mask[i] and not predicate(c):
                    mask[i] = False
        idx = np.where(mask)[0]
        order = idx[np.argsort(-scores[idx], kind="stable")][:k]
        return [(self.chunks[i], float(scores[i])) for i in order]

    # ---- persistence ----------------------------------------------------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "vectors.npy", self.vectors)
        (d / "chunks.json").write_text(
            json.dumps([c.to_dict() for c in self.chunks], indent=2), encoding="utf-8")
        self.embedder.save(d / "embedder.bin")
        (d / "index_info.json").write_text(json.dumps({
            "embedder": self.embedder.name, "num_chunks": len(self.chunks),
            "document_ids": sorted({c.document_id for c in self.chunks}),
        }, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: str | Path) -> "VectorStore":
        from .embeddings import get_embedder
        d = Path(directory)
        info = json.loads((d / "index_info.json").read_text(encoding="utf-8"))
        if info["embedder"] == "sentence-transformers":
            model = (d / "embedder.bin").read_text(encoding="utf-8")
            embedder = get_embedder("sentence-transformers", model_name=model)
        else:
            embedder = get_embedder(info["embedder"]).load(d / "embedder.bin")
        chunks = [Chunk.from_dict(x) for x in
                  json.loads((d / "chunks.json").read_text(encoding="utf-8"))]
        return cls(embedder, chunks, np.load(d / "vectors.npy"))
