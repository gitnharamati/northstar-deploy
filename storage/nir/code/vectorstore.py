"""Vector store back-ends behind one small interface: add(), query(), reset().

NumpyVectorStore is the default (exact cosine search, zero dependencies). Chroma and FAISS
adapters are provided for teams that want to demonstrate a "real" vector database; both are
optional imports and fall back to NumPy if the package is missing.
"""
from __future__ import annotations

import numpy as np


class NumpyVectorStore:
    name = "numpy"

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._ids: list[str] = []
        self._mat: np.ndarray | None = None

    def add(self, ids: list[str], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        self._ids.extend(ids)
        self._mat = vectors if self._mat is None else np.vstack([self._mat, vectors])

    def query(self, vector: np.ndarray, k: int) -> list[tuple[str, float]]:
        if self._mat is None or not self._ids:
            return []
        sims = self._mat @ np.asarray(vector, dtype=np.float32).ravel()
        k = min(k, len(self._ids))
        top = np.argsort(-sims, kind="stable")[:k]
        return [(self._ids[i], float(sims[i])) for i in top]

    def __len__(self) -> int:
        return len(self._ids)


class FaissVectorStore(NumpyVectorStore):
    name = "faiss"

    def __init__(self) -> None:
        import faiss  # optional dependency
        self._faiss = faiss
        super().__init__()

    def reset(self) -> None:
        self._ids = []
        self._index = None

    def add(self, ids, vectors) -> None:
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if self._index is None:
            self._index = self._faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)
        self._ids.extend(ids)

    def query(self, vector, k):
        if self._index is None:
            return []
        q = np.ascontiguousarray(np.asarray(vector, dtype=np.float32).reshape(1, -1))
        sims, idx = self._index.search(q, min(k, len(self._ids)))
        return [(self._ids[i], float(s)) for s, i in zip(sims[0], idx[0]) if i >= 0]


class ChromaVectorStore:
    name = "chroma"

    def __init__(self) -> None:
        import chromadb  # optional dependency
        self._client = chromadb.Client()
        self.reset()

    def reset(self) -> None:
        try:
            self._client.delete_collection("ragshield")
        except Exception:
            pass
        self._col = self._client.create_collection("ragshield", metadata={"hnsw:space": "cosine"})
        self._n = 0

    def add(self, ids, vectors) -> None:
        self._col.add(ids=list(ids), embeddings=[list(map(float, v)) for v in vectors])
        self._n += len(ids)

    def query(self, vector, k):
        if self._n == 0:
            return []
        res = self._col.query(query_embeddings=[list(map(float, vector))], n_results=min(k, self._n))
        return [(i, 1.0 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0])]

    def __len__(self) -> int:
        return self._n


def make_vector_store(settings: dict):
    backend = settings.get("vector_store", {}).get("backend", "numpy")
    try:
        if backend == "faiss":
            return FaissVectorStore()
        if backend == "chroma":
            return ChromaVectorStore()
    except Exception as exc:
        print(f"[ragshield] {backend} unavailable ({exc}); falling back to NumPy vector store.")
    return NumpyVectorStore()
