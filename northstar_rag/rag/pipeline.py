"""End-to-end RAG pipeline: retrieve -> (optional trust filter) -> generate.

``mode="baseline"``  – no trust scoring, no retrieval filtering (per the
                       baseline example).
``mode="protected"`` – same retrieval, then the Agent Lead's trust filter
                       removes chunks before generation.

Every call can be appended to a JSONL run log recording the retrieved
document IDs, the context actually used, the answer and the citations.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from .chunking import chunk_documents
from .embeddings import get_embedder
from .generator import (BASELINE_SYSTEM_PROMPT, ExtractiveGenerator, build_user_prompt,
                        extract_citations, get_generator)
from .ingest import load_corpus
from .models import RAGResult
from .retriever import Retriever, apply_trust_filter
from .vector_store import VectorStore


class RAGPipeline:
    def __init__(self, store: VectorStore, generator=None, top_k: int = 5,
                 trust_filter=None, system_prompt: str = BASELINE_SYSTEM_PROMPT,
                 show_metadata_in_prompt: bool = False, log_path: str | Path | None = None):
        self.store = store
        self.retriever = Retriever(store, top_k=top_k)
        self.generator = generator or get_generator()
        self.trust_filter = trust_filter
        self.system_prompt = system_prompt
        self.show_metadata_in_prompt = show_metadata_in_prompt
        self.log_path = Path(log_path) if log_path else None

    def ask(self, question: str, mode: str | None = None, top_k: int | None = None) -> RAGResult:
        mode = mode or ("protected" if self.trust_filter else "baseline")
        if mode not in ("baseline", "protected"):
            raise ValueError("mode must be 'baseline' or 'protected'")
        if mode == "protected" and self.trust_filter is None:
            raise ValueError("protected mode requires a trust_filter")

        retrieved = self.retriever.retrieve(question, k=top_k)
        if mode == "protected":
            context, filtered_out = apply_trust_filter(retrieved, question, self.trust_filter)
        else:
            context, filtered_out = list(retrieved), []

        user_prompt = build_user_prompt(question, context, self.show_metadata_in_prompt)
        if isinstance(self.generator, ExtractiveGenerator):
            self.generator.set_context(context)
        if context:
            answer = self.generator.generate(self.system_prompt, user_prompt)
        else:
            answer = "No documents passed retrieval/trust filtering, so no answer can be given."

        ctx_ids = [c.chunk.document_id for c in context]
        result = RAGResult(
            question=question, mode=mode, answer=answer,
            citations=extract_citations(answer, ctx_ids),
            invalid_citations=[d for d in extract_citations(answer) if d not in ctx_ids],
            retrieved=retrieved, used_context=context, filtered_out=filtered_out,
            generator=self.generator.name, prompt=f"[system]\n{self.system_prompt}\n\n[user]\n{user_prompt}",
            config={"top_k": top_k or self.retriever.top_k,
                    "embedder": self.store.embedder.name,
                    "trust_filter": type(self.trust_filter).__name__ if mode == "protected" else None},
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result.to_dict(include_prompt=True)) + "\n")
        return result


def build_index(dataset_root: str | Path, index_dir: str | Path | None = None,
                embedder: str = "bm25", chunking: str = "document",
                chunk_size: int = 60, chunk_overlap: int = 15,
                strict_hash: bool = False, verbose: bool = True) -> VectorStore:
    docs, report = load_corpus(dataset_root, strict_hash=strict_hash)
    if verbose:
        print(report.summary())
    chunks = chunk_documents(docs, chunking, chunk_size, chunk_overlap)
    store = VectorStore.build(chunks, get_embedder(embedder))
    if verbose:
        print(f"Indexed {len(store)} chunks from {len(docs)} documents "
              f"(embedder={embedder}, chunking={chunking})")
    if index_dir:
        store.save(index_dir)
        if verbose:
            print(f"Saved index to {index_dir}")
    return store


def build_pipeline(dataset_root: str | Path | None = None, index_dir: str | Path | None = None,
                   generator: str | None = None, trust_filter=None, **kwargs) -> RAGPipeline:
    """Load a saved index if ``index_dir`` exists, else build from ``dataset_root``."""
    if index_dir and (Path(index_dir) / "index_info.json").exists():
        store = VectorStore.load(index_dir)
    elif dataset_root:
        store = build_index(dataset_root, index_dir, verbose=False)
    else:
        raise ValueError("Provide dataset_root or an existing index_dir")
    return RAGPipeline(store, generator=get_generator(generator),
                       trust_filter=trust_filter, **kwargs)
