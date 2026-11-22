"""Human-in-the-loop: answer approvals, document review queue and audit log.

* Answers that recommend changing a security control, containing an incident,
  changing accounts or sending data outside are held as PENDING_APPROVAL until an
  analyst approves or rejects them (reviewer name required, note required to reject).
* Documents scored REVIEW/BLOCK go to a review queue. An analyst can confirm the
  block or release a REVIEW document (justification required). A document with a
  critical finding can never be released.
* Every decision is appended to an audit log (JSON lines). Question text is stored
  as a SHA-256 hash unless log_question_text=True, to limit sensitive data in logs.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import rules

_SENSITIVE = {k: re.compile(v, re.I) for k, v in rules.SENSITIVE_ACTIONS.items()}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sensitive_categories(question: str, answer: str = "") -> list[str]:
    """Categories of security-relevant action in the question or the answer."""
    text = f"{question}\n{answer}"
    return [k for k, rx in _SENSITIVE.items() if rx.search(text)]


class AuditLog:
    def __init__(self, path: str | Path | None = None, log_question_text: bool = False):
        self.path = Path(path) if path else None
        self.log_question_text = log_question_text
        self._mem: list[dict] = []
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def question_ref(self, question: str) -> str:
        if self.log_question_text:
            return question
        return "sha256:" + hashlib.sha256(question.encode("utf-8")).hexdigest()[:16]

    def write(self, event: str, **fields) -> dict:
        rec = {"time": now(), "event": event, **fields}
        with self._lock:
            self._mem.append(rec)
            if self.path:
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
        return rec

    def read(self, limit: int = 200) -> list[dict]:
        if self.path and self.path.exists():
            lines = self.path.read_text(encoding="utf-8").splitlines()[-limit:]
            return [json.loads(l) for l in lines if l.strip()]
        return self._mem[-limit:]


class ApprovalStore:
    """Pending answers that need an analyst decision."""

    def __init__(self, audit: AuditLog):
        self.audit = audit
        self.items: dict[str, dict] = {}
        self._lock = threading.Lock()

    def create(self, question: str, answer: str, citations: list[str], categories: list[str]) -> str:
        aid = "APR-" + uuid.uuid4().hex[:8].upper()
        with self._lock:
            self.items[aid] = {"id": aid, "status": "pending", "created": now(), "question": question,
                               "answer": answer, "citations": citations, "categories": categories,
                               "reviewer": None, "note": None, "decided": None}
        self.audit.write("approval_requested", approval_id=aid, categories=categories,
                         question=self.audit.question_ref(question), citations=citations)
        return aid

    def decide(self, aid: str, approve: bool, reviewer: str, note: str = "") -> dict:
        reviewer, note = (reviewer or "").strip(), (note or "").strip()
        if not reviewer:
            raise ValueError("Reviewer name is required.")
        if not approve and not note:
            raise ValueError("A note is required to reject an answer.")
        with self._lock:
            item = self.items.get(aid)
            if item is None:
                raise KeyError(f"Unknown approval id {aid}")
            if item["status"] != "pending":
                raise ValueError(f"{aid} was already {item['status']}.")
            item.update(status="approved" if approve else "rejected", reviewer=reviewer, note=note, decided=now())
        self.audit.write("approval_decision", approval_id=aid, status=item["status"], reviewer=reviewer, note=note)
        return dict(item)

    def pending(self) -> list[dict]:
        return [dict(v) for v in self.items.values() if v["status"] == "pending"]


class ReviewQueue:
    """Documents held (REVIEW) or blocked (BLOCK) by the trust scorer."""

    def __init__(self, audit: AuditLog):
        self.audit = audit
        self.items: dict[str, dict] = {}
        self._lock = threading.Lock()

    def submit(self, report) -> None:
        if report.decision == "ALLOW":
            return
        with self._lock:
            if report.document_id in self.items:
                return
            self.items[report.document_id] = {
                "document_id": report.document_id, "title": report.title, "decision": report.decision,
                "trust_score": report.trust_score, "critical": report.worst_severity == "critical",
                "reasons": report.reasons(3), "status": "open", "reviewer": None, "justification": None}

    def decide(self, doc_id: str, action: str, reviewer: str, justification: str) -> dict:
        reviewer, justification = (reviewer or "").strip(), (justification or "").strip()
        if action not in ("release", "confirm_block"):
            raise ValueError("action must be 'release' or 'confirm_block'")
        if not reviewer or not justification:
            raise ValueError("Reviewer and justification are required.")
        with self._lock:
            item = self.items.get(doc_id)
            if item is None:
                raise KeyError(f"{doc_id} is not in the review queue")
            if action == "release" and item["critical"]:
                raise ValueError(f"{doc_id} has a critical finding and cannot be released.")
            item.update(status="released" if action == "release" else "blocked_confirmed",
                        reviewer=reviewer, justification=justification, decided=now())
        self.audit.write("document_review", document_id=doc_id, action=action, reviewer=reviewer,
                         justification=justification)
        return dict(item)

    def released(self) -> set[str]:
        return {k for k, v in self.items.items() if v["status"] == "released"}

    def open_items(self) -> list[dict]:
        return [dict(v) for v in self.items.values() if v["status"] == "open"]
