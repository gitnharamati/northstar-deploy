"""Embedding back-ends.

* TfidfEmbedder (default): fully offline, deterministic, no model download. Good enough for a
  50-document corpus and makes the evaluation reproducible on any laptop.
* SentenceTransformerEmbedder: dense embeddings (e.g. BAAI/bge-small-en-v1.5). Enable with
  `embedding.backend: sentence-transformers` after `pip install sentence-transformers`.
"""
from __future__ import annotations

import numpy as np


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        self._vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english",
                                    token_pattern=r"(?u)\b[\w\-\./]{2,}\b", min_df=1)
        self._fitted = False

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        self._vec.fit(texts)
        self._fitted = True
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder must be fitted on the corpus first.")
        m = self._vec.transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return m / norms


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from sentence_transformers import SentenceTransformer  # optional dependency
        self._model = SentenceTransformer(model_name)
        self.name = f"st:{model_name}"

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        return self  # pre-trained; nothing to fit

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def make_embedder(settings: dict):
    cfg = settings.get("embedding", {})
    backend = cfg.get("backend", "tfidf")
    if backend == "sentence-transformers":
        try:
            return SentenceTransformerEmbedder(cfg.get("model", "BAAI/bge-small-en-v1.5"))
        except Exception as exc:  # missing package or model download failure
            print(f"[ragshield] sentence-transformers unavailable ({exc}); falling back to TF-IDF.")
    return TfidfEmbedder()
