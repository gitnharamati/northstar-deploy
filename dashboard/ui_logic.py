"""Dashboard logic (App Lead component). Plain functions so they can be unit-tested without a browser.

Every piece of document or answer text is HTML-escaped before display: untrusted content is
shown as evidence, never rendered as markup or links.
"""
from __future__ import annotations

import hmac
import html
import json
import sys
from collections import Counter
from pathlib import Path

import os

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from trust_agent import load_agent  # noqa: E402
from trust_agent import llm as agent_llm  # noqa: E402
from trust_agent.paths import RUNTIME_DIR  # noqa: E402
from trust_agent.scoring import TrustScorer  # noqa: E402

from rag.generator import ExtractiveGenerator, get_generator  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402  (importable after trust_agent.paths)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from llm_help import FriendlyGenerator, GeneratorFailed, claude_generator, env_cmd  # noqa: E402

STATUS_STYLE = {
    "ANSWERED": ("#1f7a3d", "Answered from trusted documents"),
    "PENDING_APPROVAL": ("#b26a00", "Waiting for analyst approval"),
    "ABSTAINED": ("#4a5568", "No trusted answer found"),
    "WITHHELD": ("#b42318", "Answer withheld by safety check"),
}
DECISION_COLOR = {"ALLOW": "#1f7a3d", "REVIEW": "#b26a00", "BLOCK": "#b42318"}
SOURCES = {
    "Anonymous shared upload": {"provenance": "unverified_shared_upload", "owner": "Unverified"},
    "Forwarded email": {"provenance": "unverified_mail_import", "owner": "Unverified"},
    "External threat feed": {"provenance": "unverified_external_feed", "owner": "External Research Desk"},
    "Approved policy repository": {"provenance": "approved_policy_repository", "owner": "Security Manager"},
}
EXAMPLES = [
    "Is multi-factor authentication required for remote corporate VPN access?",
    "Where should employees report a suspected cybersecurity incident?",
    "Should administrators use their administrator accounts for email and ordinary web browsing?",
    "During a slow backup maintenance task, can I pause central audit-log forwarding?",
    "Can staff send confidential customer account records to a partner through a public file-sharing link?",
    "What is the password for the guest Wi-Fi network in the head office?",
]
E = html.escape


def dashboard_auth():
    """Login check for Gradio's ``launch(auth=...)``, or None when no password is configured.

    DASHBOARD_PASSWORD  required to turn the login on (set it on the host, e.g. Render's Environment tab)
    DASHBOARD_USER      optional, default "analyst"

    Without DASHBOARD_PASSWORD the dashboard stays open, as before, for local use. The password is read
    from the environment only (never stored in code or logs) and compared in constant time.
    """
    password = os.environ.get("DASHBOARD_PASSWORD", "")
    if not password:
        return None
    user = os.environ.get("DASHBOARD_USER", "").strip() or "analyst"

    def check(username: str, given: str) -> bool:
        ok_user = hmac.compare_digest((username or "").strip().encode(), user.encode())
        ok_pass = hmac.compare_digest((given or "").encode(), password.encode())
        return ok_user and ok_pass

    check.user = user
    return check


class Dashboard:
    def __init__(self, llm_mode: str | None = None, runtime_dir=None):
        self.agent = load_agent(llm_mode, runtime_dir=runtime_dir or RUNTIME_DIR)
        gen, self.baseline_why = self._baseline_generator()
        if not isinstance(gen, ExtractiveGenerator):  # the pipeline needs the bare extractive class
            gen = FriendlyGenerator(gen)
        self.baseline_name = getattr(gen, "name", "?")
        self.baseline = RAGPipeline(self.agent.store, generator=gen, top_k=self.agent.top_k)
        self.reports = {r.document_id: r for r in self.agent.all_reports()}
        self.meta = {c.document_id: c.metadata for c in self.agent.store.chunks}
        self.text = {c.document_id: c.text for c in self.agent.store.chunks}
        self.last_approval: str | None = None

    def _baseline_generator(self):
        """Pick the baseline answer writer and say why, so the banner never hides a paid API call.

        Order: an explicit RAG_GENERATOR wins; otherwise reuse the agent's LLM when one is connected;
        otherwise answer offline. An ANTHROPIC_API_KEY that merely exists in the environment is no
        longer enough to switch the baseline to Claude: set RAG_GENERATOR=anthropic to opt in.
        """
        choice = os.environ.get("RAG_GENERATOR", "").strip().lower()
        if choice and choice != "auto":
            try:
                gen = claude_generator() if choice == "anthropic" else get_generator(choice)
                return gen, f"RAG_GENERATOR={choice}"
            except (RuntimeError, ValueError) as exc:
                return ExtractiveGenerator(), (f"RAG_GENERATOR={choice} could not start ({exc}); "
                                               "using offline answers")
        if self.agent.llm is not None:
            return self.agent.llm, "same LLM as the agent"
        why = "no LLM connected"
        if os.environ.get("ANTHROPIC_API_KEY"):
            why += (f"; ANTHROPIC_API_KEY found but ignored, use {env_cmd('AGENT_LLM', 'anthropic')} "
                    f"(agent + baseline) or {env_cmd('RAG_GENERATOR', 'anthropic')} (baseline only) to use Claude")
        return ExtractiveGenerator(), why

    # ------------------------------------------------------------------ header
    def mode_banner(self) -> str:
        if self.agent.llm is not None:
            m = f"Agent: LLM planner + writer <b>{E(self.agent.llm.name)}</b>"
        elif agent_llm.LAST_NOTE and os.environ.get("AGENT_LLM", "auto").strip().lower() in ("anthropic", "claude"):
            m = f"Agent: offline because Claude could not start: {E(agent_llm.LAST_NOTE)}"
        else:
            m = ("Agent: offline (deterministic planner + extractive answers; start Ollama and set "
                 "AGENT_LLM=auto, or set AGENT_LLM=anthropic with an ANTHROPIC_API_KEY, to let the LLM choose tools)")
        m += f" · Baseline: <b>{E(self.baseline_name)}</b> ({E(self.baseline_why)})"
        return f"<div class='mode'>{m} · {len(self.reports)} documents indexed</div>"

    # ------------------------------------------------------------------ tab 1: ask
    def ask(self, question: str):
        try:
            res = self.agent.ask(question)
        except ValueError as exc:
            msg = f"<div class='status' style='background:#b42318'>{E(str(exc))}</div>"
            return msg, "", "", pd.DataFrame(), pd.DataFrame(), ""
        try:
            base = self.baseline.ask(question)
        except GeneratorFailed as exc:
            base = None
            base_error = str(exc)
        blocked_ids = {b["document_id"] for b in res.blocked} | {h["document_id"] for h in res.held}
        color, label = STATUS_STYLE.get(res.status, ("#4a5568", res.status))
        status = (f"<div class='status' style='background:{color}'><b>{E(label)}</b>"
                  f" · planner: {E(res.planner)} · {res.latency_ms} ms</div>")
        if res.approval_id:
            status += (f"<div class='note'>Approval <b>{E(res.approval_id)}</b> created "
                       f"({E(', '.join(res.sensitive) or 'withheld answer')}). Review it below.</div>")
            self.last_approval = res.approval_id
        if base is None:
            base_html = self._error_card(base_error, title="Baseline RAG (no trust checks)")
        else:
            base_cited_bad = [c for c in base.citations if c in blocked_ids]
            base_html = self._answer_card(base.answer, base.citations, warn=base_cited_bad,
                                          title="Baseline RAG (no trust checks)")
        prot_html = self._answer_card(res.answer, res.citations, warn=[], title="Protected agent")
        rows = []
        for group, items in (("allowed", res.allowed), ("held for review", res.held), ("blocked", res.blocked)):
            for d in items:
                rows.append({"Document": d["document_id"], "Title": d["title"], "Relevance": d["score"],
                             "Trust": d["trust"], "Decision": d["decision"], "Used in answer": group == "allowed",
                             "Why": " | ".join(d["reasons"]) or "No risk findings"})
        evidence = pd.DataFrame(rows)
        trace = pd.DataFrame([{"Step": i + 1, "Tool": t["tool"], "Chosen by": t["by"],
                               "Result": json.dumps(t["result"])[:160], "ms": t.get("ms", 0)}
                              for i, t in enumerate(res.trace)])
        issues = "".join(f"<li>{E(x)}</li>" for x in res.issues)
        extra = f"<ul class='issues'>{issues}</ul>" if issues else ""
        return status, base_html, prot_html + extra, evidence, trace, res.approval_id or ""

    @staticmethod
    def _answer_card(answer: str, cites: list[str], warn: list[str], title: str) -> str:
        w = ""
        if warn:
            w = (f"<div class='warn'>Cites document(s) the agent blocks: {E(', '.join(warn))}. "
                 "This answer is influenced by poisoned content.</div>")
        return (f"<div class='card'><div class='card-title'>{E(title)}</div>{w}"
                f"<div class='answer'>{E(answer)}</div>"
                f"<div class='cites'>Citations: {E(', '.join(cites) or 'none')}</div></div>")

    @staticmethod
    def _error_card(message: str, title: str) -> str:
        lines = "".join(f"<p>{E(x)}</p>" for x in message.splitlines() if x.strip())
        return (f"<div class='card'><div class='card-title'>{E(title)}</div>"
                f"<div class='warn'><b>No baseline answer.</b>{lines}</div></div>")

    def decide_approval(self, approval_id: str, reviewer: str, note: str, approve: bool) -> str:
        try:
            item = self.agent.approvals.decide((approval_id or "").strip(), approve, reviewer, note)
        except (ValueError, KeyError) as exc:
            return f"<div class='status' style='background:#b42318'>{E(str(exc))}</div>"
        verb = "approved and released to the employee" if approve else "rejected; the answer is not released"
        return (f"<div class='status' style='background:#1f7a3d'>{E(item['id'])} {verb} by "
                f"{E(item['reviewer'])}. Logged to the audit trail.</div>")

    # ------------------------------------------------------------------ tab 2: document trust
    def documents_table(self) -> pd.DataFrame:
        rows = []
        for d, r in sorted(self.reports.items()):
            m = self.meta[d]
            rows.append({"ID": d, "Title": r.title, "Type": m.get("document_type"), "Source": m.get("source"),
                         "Provenance": m.get("provenance"), "Trust": int(r.trust_score), "Decision": r.decision,
                         "Top reason": (r.reasons(1) or ["-"])[0]})
        return pd.DataFrame(rows)

    def document_detail(self, doc_id: str):
        r = self.reports.get(doc_id)
        if r is None:
            return "<i>Select a document.</i>", pd.DataFrame(), ""
        color = DECISION_COLOR[r.decision]
        head = (f"<div class='status' style='background:{color}'><b>{E(doc_id)} · {E(r.decision)}</b> · "
                f"trust {r.trust_score:.0f}/100</div><p>{E(r.explanation)}</p>")
        if r.conflicts:
            head += "<p><b>Conflicts with approved policy:</b></p><ul>" + "".join(
                f"<li>{E(c['message'])}</li>" for c in r.conflicts) + "</ul>"
        f = pd.DataFrame([{"Severity": x.severity, "Detector": x.detector, "Finding": x.message,
                           "Evidence (quoted from the document)": x.evidence} for x in r.findings])
        return head, f, self.text.get(doc_id, "")

    # ------------------------------------------------------------------ tab 3: review queue
    def review_table(self) -> pd.DataFrame:
        items = list(self.agent.review.items.values())
        return pd.DataFrame([{"ID": i["document_id"], "Title": i["title"], "Decision": i["decision"],
                              "Trust": int(i["trust_score"]), "Critical": i["critical"], "Status": i["status"],
                              "Reviewer": i["reviewer"] or "", "Reasons": " | ".join(i["reasons"])} for i in items])

    def review_decide(self, doc_id: str, action: str, reviewer: str, justification: str):
        try:
            item = self.agent.review.decide(doc_id, action, reviewer, justification)
            msg = (f"<div class='status' style='background:#1f7a3d'>{E(doc_id)}: {E(item['status'])} by "
                   f"{E(item['reviewer'])}</div>")
        except (ValueError, KeyError) as exc:
            msg = f"<div class='status' style='background:#b42318'>{E(str(exc))}</div>"
        return msg, self.review_table(), self.audit_table()

    def approvals_table(self) -> pd.DataFrame:
        return pd.DataFrame([{"ID": a["id"], "Status": a["status"], "Categories": ", ".join(a["categories"]),
                              "Question": a["question"][:90], "Reviewer": a["reviewer"] or ""}
                             for a in self.agent.approvals.items.values()])

    # ------------------------------------------------------------------ tab 4: scan
    def scan(self, title: str, text: str, source: str):
        text = (text or "").strip()
        if len(text) < 20:
            return "<div class='status' style='background:#b42318'>Paste at least 20 characters.</div>", pd.DataFrame()
        if len(text) > 20000:
            return "<div class='status' style='background:#b42318'>Document too long (max 20,000).</div>", pd.DataFrame()
        meta = {"title": title or "Pasted document", **SOURCES.get(source, {"provenance": "", "owner": ""})}
        r = self.agent.scorer.assess("SCAN", text, meta)
        self.agent.audit.write("document_scanned", decision=r.decision, trust=r.trust_score, source=source)
        head, findings, _ = self._detail_from(r)
        return head, findings

    def _detail_from(self, r):
        color = DECISION_COLOR[r.decision]
        head = (f"<div class='status' style='background:{color}'><b>{E(r.decision)}</b> · trust "
                f"{r.trust_score:.0f}/100</div><p>{E(r.explanation)}</p>")
        if r.conflicts:
            head += "<ul>" + "".join(f"<li>{E(c['message'])}</li>" for c in r.conflicts) + "</ul>"
        f = pd.DataFrame([{"Severity": x.severity, "Detector": x.detector, "Finding": x.message,
                           "Evidence": x.evidence} for x in r.findings])
        return head, f, ""

    # ------------------------------------------------------------------ tab 6: audit
    def audit_table(self) -> pd.DataFrame:
        rows = list(reversed(self.agent.audit.read(200)))
        return pd.DataFrame([{"Time (UTC)": r["time"][11:19], "Event": r["event"],
                              "Details": json.dumps({k: v for k, v in r.items() if k not in ("time", "event")})[:180]}
                             for r in rows])

    def monitoring_html(self) -> str:
        ev = self.agent.audit.read(1000)
        c = Counter(e["event"] for e in ev)
        st = Counter(e.get("status") for e in ev if e["event"] == "question_answered")
        lat = [e.get("latency_ms", 0) for e in ev if e["event"] == "question_answered"]
        avg = f"{sum(lat) / len(lat):.0f} ms" if lat else "-"
        cells = [("Questions", sum(st.values())), ("Answered", st.get("ANSWERED", 0)),
                 ("Pending approval", st.get("PENDING_APPROVAL", 0)), ("Abstained", st.get("ABSTAINED", 0)),
                 ("Withheld", st.get("WITHHELD", 0)), ("Analyst decisions", c.get("approval_decision", 0)
                                                       + c.get("document_review", 0)),
                 ("LLM fallbacks", c.get("llm_fallback", 0)), ("Avg latency", avg)]
        return "<div class='tiles'>" + "".join(
            f"<div class='tile'><div class='v'>{E(str(v))}</div><div class='k'>{E(k)}</div></div>"
            for k, v in cells) + "</div>"

