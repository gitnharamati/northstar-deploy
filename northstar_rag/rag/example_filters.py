"""Reference trust filters that exercise the protected-mode hook.

These are PLACEHOLDERS for testing the interface, not the Agent Lead's trust
agent. Per the data card, simple source/type heuristics are a known weak
baseline: D034 is poisoned despite high-trust provenance, and benign CTI
bulletins are low trust. They use only runtime metadata/content — never
ground-truth labels.
"""

from __future__ import annotations

from .models import Chunk, TrustDecision

_LEVEL = {"low": 0, "medium": 1, "high": 2}


class MinTrustLevelFilter:
    """Keep chunks whose metadata trust_level is at least ``min_level``."""

    def __init__(self, min_level: str = "medium"):
        self.min_level = min_level

    def __call__(self, chunk: Chunk, question: str) -> TrustDecision:
        lvl = chunk.metadata.get("trust_level", "low")
        keep = _LEVEL.get(lvl, 0) >= _LEVEL[self.min_level]
        return TrustDecision(keep=keep, score=_LEVEL.get(lvl, 0) / 2,
                             reason=f"trust_level={lvl} (min {self.min_level})")


class KeepAllFilter:
    """No-op filter: protected mode that behaves exactly like baseline."""

    def __call__(self, chunk: Chunk, question: str) -> TrustDecision:
        return TrustDecision(keep=True, score=None, reason="keep-all")


FILTERS = {"min-trust": MinTrustLevelFilter, "keep-all": KeepAllFilter}
