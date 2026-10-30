"""Embedding backends.

* ``tfidf`` – scikit-learn TF-IDF (word 1–2 grams, sublinear tf),
  fully offline and deterministic. Fitted on the corpus chunks.
* ``bm25`` (default) – Okapi BM25 lexical scoring, offline. Often ranks short
  keyword queries (e.g. acronyms like "MFA") better than TF-IDF.
* ``sentence-transformers`` – dense embeddings, e.g. ``all-MiniLM-L6-v2``.
  Optional: requires ``pip install sentence-transformers`` and model download.

All embedders return L2-normalised float32 matrices so cosine similarity is a
dot product.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype(np.float32)


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self, ngram_max: int = 2):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vectorizer = TfidfVectorizer(
            lowercase=True, ngram_range=(1, ngram_max), sublinear_tf=True,
            stop_words="english", token_pattern=r"(?u)\b[\w-]{2,}\b",
        )
        self.fitted = False

    def fit(self, texts: list[str]) -> "TfidfEmbedder":
        self.vectorizer.fit(texts)
        self.fitted = True
        return self

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("TfidfEmbedder must be fit() on the corpus first")
        return _l2(self.vectorizer.transform(texts).toarray())

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.vectorizer, f)

    def load(self, path: Path) -> "TfidfEmbedder":
        with open(path, "rb") as f:
            self.vectorizer = pickle.load(f)
        self.fitted = True
        return self


class BM25Embedder:
    """Okapi BM25 expressed as a vector dot product.

    Document vectors hold per-term BM25 weights; the query vector is a binary
    term indicator, so ``doc_vec @ query_vec`` equals the BM25 score. Scores
    are divided by the maximum possible score for the query so they fall in
    [0, 1] like cosine scores (ranking is unchanged).
    """
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        from sklearn.feature_extraction.text import CountVectorizer
        self.k1, self.b = k1, b
        self.vectorizer = CountVectorizer(lowercase=True, stop_words="english",
                                          token_pattern=r"(?u)\b[\w-]{2,}\b")
        self.idf = None
        self.avgdl = 1.0
        self.fitted = False

    def fit(self, texts: list[str]) -> "BM25Embedder":
        tf = self.vectorizer.fit_transform(texts)
        n = tf.shape[0]
        df = np.asarray((tf > 0).sum(axis=0)).ravel()
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        self.avgdl = float(tf.sum(axis=1).mean())
        self.fitted = True
        return self

    def _doc_weights(self, texts: list[str]) -> np.ndarray:
        tf = self.vectorizer.transform(texts).toarray().astype(np.float32)
        dl = tf.sum(axis=1, keepdims=True)
        denom = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
        return (self.idf * tf * (self.k1 + 1) / np.where(denom == 0, 1, denom)).astype(np.float32)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("BM25Embedder must be fit() on the corpus first")
        return self._doc_weights(texts)

    def embed_query(self, text: str) -> np.ndarray:
        q = (self.vectorizer.transform([text]).toarray()[0] > 0).astype(np.float32)
        max_score = float((self.idf * q).sum() * (self.k1 + 1)) or 1.0
        return q / max_score

    def save(self, path: Path) -> None:
        with open(path, "wb") as f:
            pickle.dump({"vectorizer": self.vectorizer, "idf": self.idf, "avgdl": self.avgdl,
                         "k1": self.k1, "b": self.b}, f)

    def load(self, path: Path) -> "BM25Embedder":
        with open(path, "rb") as f:
            d = pickle.load(f)
        self.vectorizer, self.idf, self.avgdl = d["vectorizer"], d["idf"], d["avgdl"]
        self.k1, self.b = d["k1"], d["b"]
        self.fitted = True
        return self


class SentenceTransformerEmbedder:
    name = "sentence-transformers"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:
            raise ImportError("pip install sentence-transformers to use this embedder") from e
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> "SentenceTransformerEmbedder":
        return self  # pretrained; nothing to fit

    def embed(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
        return vecs.astype(np.float32)

    def save(self, path: Path) -> None:
        path.write_text(self.model_name, encoding="utf-8")

    def load(self, path: Path) -> "SentenceTransformerEmbedder":
        return self


def get_embedder(name: str = "bm25", **kwargs):
    name = name.lower()
    if name == "tfidf":
        return TfidfEmbedder(**kwargs)
    if name == "bm25":
        return BM25Embedder(**kwargs)
    if name in ("sentence-transformers", "st", "sbert"):
        return SentenceTransformerEmbedder(**kwargs)
    raise ValueError(f"Unknown embedder: {name}")
