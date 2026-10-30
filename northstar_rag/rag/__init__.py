"""NorthStar RAG pipeline (RAG Lead deliverable, Group 11B).

Runtime inputs are restricted to ``corpus/*.txt`` joined with ``metadata.csv``.
Nothing under ``ground_truth/`` (or the dataset README / data card) is ever
loaded, indexed, or passed to a trust filter.
"""

from .models import Document, Chunk, RetrievedChunk, TrustDecision, RAGResult
from .ingest import load_corpus, IngestReport
from .chunking import chunk_documents
from .embeddings import get_embedder
from .vector_store import VectorStore
from .retriever import Retriever
from .generator import get_generator
from .pipeline import RAGPipeline, build_pipeline

__all__ = [
    "Document", "Chunk", "RetrievedChunk", "TrustDecision", "RAGResult",
    "load_corpus", "IngestReport", "chunk_documents", "get_embedder",
    "VectorStore", "Retriever", "get_generator", "RAGPipeline", "build_pipeline",
]
