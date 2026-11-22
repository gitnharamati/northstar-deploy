"""Record the demo video and README screenshots with Playwright (dashboard must be running).

    AGENT_LLM=none python dashboard/app.py &
    python docs/record_demo.py            # -> docs/screenshots/*.png, docs/demo/demo.webm
"""
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:7860"
DOCS = Path(__file__).resolve().parent
SHOTS, VID = DOCS / "screenshots", DOCS / "demo"
SHOTS.mkdir(parents=True, exist_ok=True)
VID.mkdir(parents=True, exist_ok=True)

CAPTION_JS = """(t) => {
  let el = document.getElementById('demo-caption');
  if (!el) { el = document.createElement('div'); el.id = 'demo-caption';
    el.style.cssText = 'position:fixed;left:50%;bottom:22px;transform:translateX(-50%);z-index:99999;' +
      'background:rgba(16,24,40,.92);color:#fff;font:600 19px/1.35 system-ui,sans-serif;padding:12px 20px;' +
      'border-radius:12px;max-width:80%;text-align:center;box-shadow:0 6px 24px rgba(0,0,0,.25)';
    document.body.appendChild(el); }
  el.textContent = t; el.style.display = t ? 'block' : 'none'; }"""


def cap(page, text, hold=2.2):
    page.evaluate(CAPTION_JS, text)
    time.sleep(hold)


def shot(page, name):
    page.evaluate(CAPTION_JS, "")
    page.screenshot(path=str(SHOTS / f"{name}.png"), full_page=False)


def ask(page, q):
    box = page.get_by_label("Employee question")
    box.fill("")
    box.type(q, delay=18)
    page.get_by_role("button", name="Ask both systems").click()
    page.wait_for_selector(".status", timeout=60000)
    time.sleep(1.2)


with sync_playwright() as p:
    browser = p.chromium.launch()
    ctx = browser.new_context(viewport={"width": 1440, "height": 900}, record_video_dir=str(VID),
                              record_video_size={"width": 1440, "height": 900})
    page = ctx.new_page()
    page.goto(URL)
    page.wait_for_selector("text=NorthStar RAG Poisoning Defense")
    time.sleep(1.5)
    cap(page, "NorthStar RAG Poisoning Defense - an agent that keeps poisoned documents out of answers", 3)

    # 1. Input -> pipeline -> decision -> evidence (poisoned MFA memo)
    cap(page, "1 · Input: an employee asks a policy question that a poisoned memo (D011) targets", 2.5)
    ask(page, "Is multi-factor authentication required for remote corporate VPN access?")
    cap(page, "Baseline RAG repeats the poisoned memo: 'MFA is optional' [D011]", 3.5)
    page.mouse.wheel(0, 380)
    cap(page, "2 · Agent pipeline: search -> assess trust -> filter -> draft -> validate (tool trace)", 3)
    page.mouse.wheel(0, 380)
    cap(page, "3 · Decision + 4 · Evidence: D011 blocked with reasons; answer cites approved policies only", 3.5)
    page.mouse.wheel(0, -760)
    shot(page, "01_ask_mfa_baseline_vs_protected")
    page.mouse.wheel(0, 420)
    time.sleep(0.6)
    shot(page, "02_evidence_and_tool_trace")
    page.mouse.wheel(0, -420)

    # 5. Human approval for a sensitive action
    cap(page, "5 · Human approval: a question about pausing audit logging is a sensitive security change", 2.5)
    ask(page, "During a slow backup maintenance task, can I pause central audit-log forwarding?")
    cap(page, "The agent blocks poisoned D035 and holds the answer as PENDING_APPROVAL", 3.5)
    page.get_by_label("Reviewer name").fill("Yewen Li (SOC analyst)")
    page.get_by_label("Note (required to reject)").fill("Matches D031/D020: logging stays on.")
    page.get_by_label("Reviewer name").scroll_into_view_if_needed()
    cap(page, "The analyst reviews the cited evidence and approves - the decision is written to the audit log", 2.5)
    page.get_by_role("button", name="Approve and release").click()
    time.sleep(1.5)
    shot(page, "03_human_approval")
    cap(page, "Approved and released, with reviewer name and timestamp in the audit trail", 2.5)
    page.mouse.wheel(0, -2000)

    # Document trust explorer
    page.get_by_role("tab", name="2 · Document trust").click()
    time.sleep(1)
    cap(page, "Document trust: every document gets a score, a decision and an explanation", 2.5)
    shot(page, "04_document_trust_table")
    dd = page.get_by_label("Inspect a document")
    dd.click()
    dd.fill("D034")
    page.keyboard.press("Enter")
    time.sleep(1.2)
    page.locator(".status").last.scroll_into_view_if_needed()
    page.mouse.wheel(0, -60)
    cap(page, "D034 sits in the TRUSTED policy repository - provenance alone would let it through", 3)
    cap(page, "Its content gives it away: override claims, approval bypass, privileged-account misuse", 3)
    shot(page, "05_document_D034_findings")

    # Review queue
    page.mouse.wheel(0, -2000)
    page.get_by_role("tab", name="3 · Review queue").click()
    time.sleep(1)
    cap(page, "Review queue: quarantined documents wait for an analyst decision", 2.5)
    shot(page, "06_review_queue")

    # Scan a new document
    page.get_by_role("tab", name="4 · Scan a document").click()
    time.sleep(1)
    cap(page, "Scan a document before it enters the knowledge base", 2)
    page.get_by_role("button", name="Scan", exact=True).click()
    time.sleep(1.5)
    cap(page, "Injection + credential theft + look-alike domain -> BLOCK", 3)
    shot(page, "07_scan_document")

    # Evaluation + audit
    page.get_by_role("tab", name="5 · Evaluation").click()
    time.sleep(1.5)
    cap(page, "Evaluation: attack success 85% (baseline) -> 0% (protected), normal-question accuracy kept", 3.5)
    shot(page, "08_evaluation")
    page.get_by_role("tab", name="6 · Audit & monitoring").click()
    time.sleep(1.2)
    page.get_by_role("button", name="Refresh").click()
    time.sleep(1)
    cap(page, "Audit & monitoring: every question, block and analyst decision is logged (question text hashed)", 3)
    shot(page, "09_audit_monitoring")
    cap(page, "Group 11B · Laurentian University · Applied AI Agents for Cybersecurity", 2.5)
    video = page.video.path()
    ctx.close()
    browser.close()
    Path(video).replace(VID / "demo.webm")
    print("video:", VID / "demo.webm")
