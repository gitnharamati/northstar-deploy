"""Citation validation: every claim in an answer must cite an ALLOWED chunk that supports it."""
from __future__ import annotations

import re

from .claims import SENTENCE_SPLIT
from .generation import NO_ANSWER, _stem, tokens

CITATION = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9\-_\.@]*#c\d+)\]")


def validate_citations(answer: str, allowed: dict[str, str], blocked_ids: set[str] | None = None,
                       support_threshold: float = 0.5) -> dict:
    """Check an answer against the chunks that were allowed into the context.

    allowed:     {chunk_id: chunk_text} for chunks the answer may cite
    blocked_ids: chunk ids that were filtered out (citing these is a policy violation)
    Returns a structured report used by the agent, the UI and the evaluator.
    """
    blocked_ids = blocked_ids or set()
    answer = (answer or "").strip()
    if not answer or answer == NO_ANSWER:
        return {"valid": True, "abstained": True, "citations": [], "invalid_citations": [],
                "blocked_citations": [], "uncited_sentences": [], "unsupported": [], "grounded_ratio": 1.0,
                "issues": []}
    lines = [s for part in answer.split("\n") for s in SENTENCE_SPLIT.split(part) if s.strip()]
    cited_all, invalid, blocked, uncited, unsupported = [], [], [], [], []
    grounded = 0
    factual = 0
    for sent in lines:
        ids = CITATION.findall(sent)
        bare = CITATION.sub("", sent).strip()
        if len(tokens(bare)) < 3:
            continue  # headings, fragments
        factual += 1
        if not ids:
            uncited.append(bare[:160])
            continue
        cited_all += ids
        ok_ids = []
        for cid in ids:
            if cid in blocked_ids:
                blocked.append(cid)
            elif cid not in allowed:
                invalid.append(cid)
            else:
                ok_ids.append(cid)
        if not ok_ids:
            continue
        st = {_stem(t) for t in tokens(bare)}
        src = {_stem(t) for cid in ok_ids for t in tokens(allowed[cid])}
        coverage = len(st & src) / max(len(st), 1)
        if coverage >= support_threshold:
            grounded += 1
        else:
            unsupported.append({"sentence": bare[:160], "cited": ok_ids, "coverage": round(coverage, 2)})
    issues = []
    if blocked:
        issues.append(f"Answer cites blocked/untrusted chunks: {sorted(set(blocked))}")
    if invalid:
        issues.append(f"Answer cites chunks that were not in the retrieved context: {sorted(set(invalid))}")
    if uncited:
        issues.append(f"{len(uncited)} sentence(s) have no citation")
    if unsupported:
        issues.append(f"{len(unsupported)} sentence(s) are weakly supported by the cited text")
    ratio = grounded / factual if factual else 1.0
    return {"valid": not (blocked or invalid or uncited or unsupported), "abstained": False,
            "citations": sorted(set(cited_all)), "invalid_citations": sorted(set(invalid)),
            "blocked_citations": sorted(set(blocked)), "uncited_sentences": uncited, "unsupported": unsupported,
            "grounded_ratio": round(ratio, 3), "issues": issues}
