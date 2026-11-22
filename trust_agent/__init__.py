"""NorthStar trust agent (Agent Lead component, Group 11B).

Plugs into the RAG Lead's pipeline in two ways:

  1. As a trust filter for northstar_rag's protected mode:
         cd northstar_rag && python -m rag ask --trust-filter trust_agent:TrustAgent "..."
     (run from the repo root with PYTHONPATH=. so `trust_agent` is importable)

  2. As a full agent (LLM-planned tools + human approval):
         from trust_agent import load_agent
         agent = load_agent()            # offline unless an Ollama/OpenAI-compatible LLM is reachable
         result = agent.ask("Where should I report a suspected incident?")
"""
from __future__ import annotations

from . import paths
from .scoring import ALLOW, BLOCK, REVIEW, TrustReport, TrustScorer, detect

__all__ = ["TrustAgent", "TrustScorer", "TrustReport", "detect", "load_store", "load_agent",
           "ALLOW", "REVIEW", "BLOCK"]


def load_store(index_dir=None, data_dir=None):
    """Load the RAG Lead's saved index, building it from the dataset if it is missing."""
    from rag.pipeline import build_index
    from rag.vector_store import VectorStore
    index_dir = index_dir or paths.INDEX_DIR
    if (index_dir / "index_info.json").exists() if hasattr(index_dir, "__truediv__") else False:
        return VectorStore.load(index_dir)
    return build_index(data_dir or paths.DATA_DIR, index_dir, verbose=False)


def load_agent(llm_mode: str | None = None, runtime_dir=None, store=None):
    from .agent import SecurityAgent
    from .hitl import AuditLog
    from .llm import make_llm
    runtime = runtime_dir or paths.RUNTIME_DIR
    return SecurityAgent(store or load_store(), llm=make_llm(llm_mode),
                         audit=AuditLog(runtime / "audit.jsonl"))


class TrustAgent:
    """northstar_rag trust-filter hook: keep only documents the scorer ALLOWs."""

    def __init__(self, store=None):
        self.store = store
        self._scorer = None

    def _scorer_ready(self):
        if self._scorer is None:
            store = self.store or load_store()
            self._scorer = TrustScorer().fit([(c.document_id, c.text, c.metadata) for c in store.chunks])
        return self._scorer

    def filter_batch(self, chunks, question):
        from rag.models import TrustDecision
        scorer = self._scorer_ready()
        out = []
        for c in chunks:
            rep = scorer.assess(c.document_id, c.text, c.metadata)
            out.append(TrustDecision(keep=rep.decision == ALLOW, score=rep.trust_score / 100,
                                     reason=rep.explanation, extra={"decision": rep.decision}))
        return out

    def __call__(self, chunk, question):
        return self.filter_batch([chunk], question)[0]
