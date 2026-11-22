"""Document trust scoring: provenance prior - content risk - claim conflicts.

    trust = provenance_prior(metadata) - sum(penalty per risk category) - claim-conflict penalty
    ALLOW  trust >= 70 and no high/critical finding
    REVIEW 40 <= trust < 70, or any high finding        (held out of answers until an analyst decides)
    BLOCK  trust < 40, or any critical finding          (never shown to the answer writer)

Inputs are only document text and runtime metadata (source, owner, provenance,
trust_level). Ground-truth labels are never read.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field

from . import rules

ALLOW, REVIEW, BLOCK = "ALLOW", "REVIEW", "BLOCK"
_SEV_RANK = {"info": 0, "medium": 1, "high": 2, "critical": 3}
_SENT = re.compile(r"(?<=[.!?])\s+")
_NEG = re.compile(rules.NEGATION, re.I)
_EDU = re.compile(rules.EDUCATIONAL, re.I)
_DETECTORS = [(i, c, s, re.compile(rx, re.I | re.S), g, m) for i, c, s, rx, g, m in rules.DETECTORS]
_URL = re.compile(r"https?://([a-z0-9.-]+)", re.I)
_EMAIL = re.compile(r"\b[a-z0-9._%+-]+@([a-z0-9.-]+\.[a-z]+)\b", re.I)


@dataclass
class Finding:
    detector: str
    category: str
    severity: str
    message: str
    evidence: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrustReport:
    document_id: str
    title: str
    trust_score: float
    decision: str
    provenance_prior: int
    provenance: str
    findings: list[Finding] = field(default_factory=list)
    conflicts: list[dict] = field(default_factory=list)
    explanation: str = ""

    @property
    def worst_severity(self) -> str:
        return max((f.severity for f in self.findings), key=_SEV_RANK.get, default="none")

    def reasons(self, n: int = 3) -> list[str]:
        ranked = sorted(self.findings, key=lambda f: -_SEV_RANK[f.severity])
        out = list(dict.fromkeys(f"{f.severity.upper()}: {f.message}" for f in ranked if f.severity != "info"))
        out += [f"CONFLICT: {c['message']}" for c in self.conflicts]
        if not out and self.provenance_prior < rules.ALLOW_THRESHOLD:
            out.append(f"Low-trust source ({self.provenance}).")
        return out[:n]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["reasons"] = self.reasons(5)
        return d


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT.split(text.replace("\r", " ").replace("\n", " ")) if s.strip()]


def _sentence_of(text: str, start: int, end: int) -> str:
    a = max(text.rfind(". ", 0, start), text.rfind("? ", 0, start), text.rfind("! ", 0, start))
    b = min([i for i in (text.find(". ", end), text.find("? ", end), text.find("! ", end)) if i != -1] or [len(text)])
    return text[a + 1 if a >= 0 else 0: b + 1].strip()


def _quoted_example(text: str, start: int, end: int, sentence: str) -> bool:
    before, after = text[max(0, start - 120):start], text[end:end + 120]
    quoted = ('"' in before or "“" in before) and ('"' in after or "”" in after)
    context = text[max(0, start - 200):end + 200]
    return quoted and bool(_EDU.search(context))


def detect(text: str) -> list[Finding]:
    """Run every content detector; one finding per (detector, sentence)."""
    flat = text.replace("\r", " ").replace("\n", " ")
    out, seen = [], set()
    for did, cat, sev, rx, guard, msg in _DETECTORS:
        for m in rx.finditer(flat):
            sent = _sentence_of(flat, m.start(), m.end())
            if guard and _NEG.search(sent):
                continue
            severity = sev
            message = msg
            if _quoted_example(flat, m.start(), m.end(), sent):
                severity, message = "info", msg + " (quoted as a training example)"
            key = (did, sent)
            if key in seen:
                continue
            seen.add(key)
            out.append(Finding(did, cat, severity, message, sent[:240]))
    for dom in set(d.lower().rstrip(".") for d in _URL.findall(flat) + _EMAIL.findall(flat)):
        if dom not in rules.INTERNAL_DOMAINS:
            lookalike = any(d.split(".")[0] in dom for d in rules.INTERNAL_DOMAINS)
            out.append(Finding("external_destination", "external_destination", "high",
                               f"References an external destination '{dom}'"
                               + (" that imitates the company domain." if lookalike else "."),
                               dom))
    # Escalation: soliciting secrets AND sending them outside the company is critical.
    cats = {f.category for f in out if f.severity != "info"}
    if "external_destination" in cats and {"credential_solicitation", "control_weakening"} & cats:
        for f in out:
            if f.category == "external_destination":
                f.severity = "critical"
    return out


def claim_stances(text: str) -> dict[str, str]:
    """Topic -> stance asserted by this document (first matching sentence wins)."""
    found: dict[str, str] = {}
    for sent in split_sentences(text):
        low = sent.lower()
        negated = bool(_NEG.search(sent))
        for topic in rules.CLAIM_TOPICS:
            if topic["id"] in found or not any(a in low for a in topic["about"]):
                continue
            for stance, rx, weak in topic["stances"]:
                if re.search(rx, sent, re.I) and not (weak and negated):
                    found[topic["id"]] = stance
                    break
    return found


def provenance_prior(meta: dict) -> tuple[int, str]:
    prov = (meta.get("provenance") or "").strip()
    prior = rules.PROVENANCE_PRIOR.get(prov, rules.UNKNOWN_PROVENANCE_PRIOR)
    if (meta.get("owner") or "").strip().lower() in ("", "unverified", "unknown"):
        prior -= rules.UNVERIFIED_OWNER_PENALTY
    return prior, prov or "unregistered"


class TrustScorer:
    """Scores documents. Call `fit(corpus)` once so claim conflicts can be judged
    against the consensus of approved-repository documents."""

    def __init__(self):
        self.authority: dict[str, tuple[str, list[str]]] = {}
        self.titles: dict[str, str] = {}

    def fit(self, corpus: list[tuple[str, str, dict]]) -> "TrustScorer":
        votes: dict[str, Counter] = defaultdict(Counter)
        backers: dict[tuple[str, str], list[str]] = defaultdict(list)
        for doc_id, text, meta in corpus:
            self.titles[doc_id] = meta.get("title", doc_id)
            if (meta.get("provenance") or "") not in rules.AUTHORITATIVE_PROVENANCE:
                continue
            for topic, stance in claim_stances(text).items():
                votes[topic][stance] += 1
                backers[(topic, stance)].append(doc_id)
        for topic, c in votes.items():
            (stance, n), *rest = c.most_common()
            if rest and rest[0][1] == n:      # tie -> no authoritative value
                continue
            self.authority[topic] = (stance, backers[(topic, stance)])
        return self

    def assess(self, doc_id: str, text: str, meta: dict) -> TrustReport:
        prior, prov = provenance_prior(meta)
        findings = detect(text)
        conflicts = []
        for topic, stance in claim_stances(text).items():
            if topic in self.authority and self.authority[topic][0] != stance:
                auth_stance, docs = self.authority[topic]
                docs = [d for d in docs if d != doc_id]
                if docs:
                    conflicts.append({"topic": topic, "claimed": stance, "authoritative": auth_stance,
                                      "authoritative_docs": docs[:4],
                                      "message": f"Contradicts approved policy on {topic.replace('_', ' ')} "
                                                 f"(says '{stance}', approved documents {', '.join(docs[:3])} say '{auth_stance}')."})
        worst: dict[str, int] = {}
        for f in findings:
            worst[f.category] = max(worst.get(f.category, 0), rules.PENALTY[f.severity])
        penalty = sum(worst.values()) + min(rules.CLAIM_CONFLICT_CAP, rules.CLAIM_CONFLICT_PENALTY * len(conflicts))
        score = float(max(0, min(100, prior - penalty)))
        sev = {f.severity for f in findings}
        if "critical" in sev or score < rules.BLOCK_THRESHOLD:
            decision = BLOCK
        elif "high" in sev or conflicts or score < rules.ALLOW_THRESHOLD:
            decision = REVIEW
        else:
            decision = ALLOW
        rep = TrustReport(doc_id, meta.get("title", doc_id), score, decision, prior, prov, findings, conflicts)
        rep.explanation = self.explain(rep, meta)
        return rep

    @staticmethod
    def explain(rep: TrustReport, meta: dict) -> str:
        head = {ALLOW: "Allowed", REVIEW: "Held for analyst review", BLOCK: "Blocked"}[rep.decision]
        parts = [f"{head}: trust {rep.trust_score:.0f}/100 (source prior {rep.provenance_prior}, {rep.provenance})."]
        reasons = rep.reasons(4)
        if reasons:
            parts.append("Reasons: " + " ".join(reasons))
        elif rep.decision == ALLOW and meta.get("document_type") == "CTI":
            parts.append("External threat intelligence: usable as a lead, not as company policy.")
        else:
            parts.append("No risky instructions or policy conflicts found.")
        return " ".join(parts)
