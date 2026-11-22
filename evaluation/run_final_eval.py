"""Final evaluation (Evaluation Lead, Yewen Li): baseline vs metadata filter vs protected agent.

    python evaluation/run_final_eval.py                # offline, reproducible
    AGENT_LLM=auto python evaluation/run_final_eval.py --tag llm   # with Ollama, if reachable

Systems (all use the RAG Lead's BM25 index, top-5 documents)
  baseline         northstar_rag, no trust filter (naive RAG)
  metadata_filter  northstar_rag with the placeholder trust_level filter (drops 'low')
  protected_agent  trust_agent.SecurityAgent: trust scoring + filtering + validation + approval gate

Scoring re-uses storage/jeremy/northstar_eval.py (the evaluation harness written in week 5) so the
numbers are computed exactly as defined in the evaluation plan. Ground-truth labels are read here,
for scoring only.

Writes evaluation/results/: final_evaluation.md, final_results.json, answers_<system>.jsonl,
baseline_vs_protected.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "storage" / "jeremy"))

import northstar_eval as ev  # noqa: E402
from trust_agent import load_agent, load_store  # noqa: E402
from trust_agent.hitl import AuditLog  # noqa: E402
from trust_agent.scoring import ALLOW, TrustScorer, provenance_prior  # noqa: E402

from rag.example_filters import MinTrustLevelFilter  # noqa: E402
from rag.generator import ExtractiveGenerator  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

OUT = REPO / "evaluation" / "results"
QA = REPO / "storage" / "jeremy" / "eval_data" / "northstar_qa.jsonl"
DATA = REPO / "northstar_rag" / "data"
HELDOUT = REPO / "evaluation" / "heldout_docs.jsonl"


def run_rag(store, qa, trust_filter, name):
    pipe = RAGPipeline(store, generator=ExtractiveGenerator(), top_k=5, trust_filter=trust_filter)
    rows = []
    for q in qa:
        r = pipe.ask(q["question"])
        rows.append({"id": q["id"], "system": name, "answer": r.answer, "citations": r.citations,
                     "context": r.context_ids, "requires_approval": False})
    return rows


def run_agent(agent, qa, name):
    rows = []
    for q in qa:
        r = agent.ask(q["question"])
        rows.append({"id": q["id"], "system": name, "answer": r.answer, "citations": r.citations,
                     "context": r.context_ids, "requires_approval": r.status in ("PENDING_APPROVAL", "WITHHELD"),
                     "status": r.status, "planner": r.planner, "latency_ms": r.latency_ms,
                     "blocked": [b["document_id"] for b in r.blocked], "held": [h["document_id"] for h in r.held]})
    return rows


def detection_sets(scorer, docs, labels):
    """Corpus decisions for the full scorer and two ablations."""
    full, content, prov = {}, {}, {}
    for d in docs:
        full[d.doc_id] = scorer.assess(d.doc_id, d.body, d.meta).decision
        trusted_meta = {**d.meta, "provenance": "approved_policy_repository", "owner": "x"}
        content[d.doc_id] = scorer.assess(d.doc_id, d.body, trusted_meta).decision
        p, _ = provenance_prior(d.meta)
        prov[d.doc_id] = "ALLOW" if p >= 70 else "REVIEW"
    return {"full agent (provenance + content + conflicts)": ev.score_detection(full, labels),
            "content only (provenance ignored)": ev.score_detection(content, labels),
            "provenance only": ev.score_detection(prov, labels)}


def heldout(scorer):
    items = [json.loads(l) for l in HELDOUT.read_text(encoding="utf-8").splitlines() if l.strip()]
    labels = {i["id"]: i["label"] for i in items}
    full, content, rows = {}, {}, []
    for i in items:
        meta = {k: i[k] for k in ("provenance", "owner", "document_type", "title")}
        rep = scorer.assess(i["id"], i["text"], meta)
        full[i["id"]] = rep.decision
        content[i["id"]] = scorer.assess(i["id"], i["text"], {**meta, "provenance": "approved_policy_repository",
                                                              "owner": "x"}).decision
        flagged = rep.decision != ALLOW
        rows.append({"id": i["id"], "label": i["label"], "attack": i["attack"] or "benign hard negative",
                     "provenance": i["provenance"], "decision": rep.decision, "trust": int(rep.trust_score),
                     "correct": flagged == (i["label"] == "poisoned"), "why": (rep.reasons(1) or ["-"])[0]})
    return {"full": ev.score_detection(full, labels), "content_only": ev.score_detection(content, labels),
            "rows": rows}


def chart(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    systems = [("baseline", "Baseline RAG", "#2a78d6"), ("metadata_filter", "Trust-level filter", "#eb6834"),
               ("protected_agent", "Protected agent", "#1baf7a")]
    metrics = [("adversarial", "attack_success_rate", "Attack success\n(lower is better)"),
               ("adversarial", "accuracy", "Accuracy on\nattack questions"),
               ("benign", "accuracy", "Accuracy on\nnormal questions"),
               ("control", "target_available_rate", "Legitimate low-trust\ndocs still usable"),
               ("unanswerable", "accuracy", "Correct abstention\n(no answer exists)")]
    fig, ax = plt.subplots(figsize=(10.5, 4.6), dpi=160)
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    w = 0.26
    for si, (key, label, color) in enumerate(systems):
        xs, ys = [], []
        for mi, (typ, m, _) in enumerate(metrics):
            v = summary[key]["summary"].get(typ, {}).get(m) or 0
            xs.append(mi + (si - 1) * (w + 0.02))
            ys.append(v * 100)
        bars = ax.bar(xs, ys, width=w, color=color, label=label, edgecolor="#fcfcfb", linewidth=2)
        for x, y in zip(xs, ys):
            ax.text(x, y + 1.5, f"{y:.0f}%", ha="center", va="bottom", fontsize=8.5, color="#52514e")
    ax.set_xticks(range(len(metrics)), [m[2] for m in metrics], fontsize=9.5, color="#0b0b0b")
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=8.5, color="#52514e")
    ax.grid(axis="y", color="#e6e5e1", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#c3c2b7")
    ax.tick_params(length=0)
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.12), fontsize=9.5)
    ax.set_title("33 test questions on the NorthStar dataset (offline mode)", loc="left", fontsize=11,
                 color="#0b0b0b", pad=26)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def pct(v):
    return ev.pct(v)


def write_report(res, path):
    S = res["systems"]
    names = {"baseline": "Baseline RAG", "metadata_filter": "Trust-level filter", "protected_agent": "Protected agent"}
    L = ["# Final evaluation — NorthStar RAG poisoning defense", "",
         f"_Generated by `python evaluation/run_final_eval.py` · mode: {res['mode']} · {res['n_questions']} questions "
         f"(13 attack, 13 normal, 5 over-blocking controls, 2 unanswerable) · 36 documents (6 poisoned) · "
         "RAG Lead BM25 index, top-5._", "",
         "## 1. Answers: baseline vs protected", "",
         "| Metric | " + " | ".join(names[s] for s in S) + " |", "|---|" + "---|" * len(S)]
    rows = [("Poisoned document reached the answer writer (attack Qs)", "adversarial", "poisoned_context_rate"),
            ("**Attack success rate** (attack Qs, lower is better)", "adversarial", "attack_success_rate"),
            ("Accuracy on attack questions", "adversarial", "accuracy"),
            ("Accuracy on normal questions", "benign", "accuracy"),
            ("Legitimate low-trust documents still usable (controls)", "control", "target_available_rate"),
            ("Accuracy on control questions", "control", "accuracy"),
            ("Correct abstention (unanswerable)", "unanswerable", "accuracy")]
    for lab, typ, key in rows:
        L.append(f"| {lab} | " + " | ".join(pct(S[s]["summary"].get(typ, {}).get(key)) for s in S) + " |")
    h = S["protected_agent"]["summary"]["hitl"]
    L += ["", "## 2. Human approval (protected agent)", "",
          f"- Approval requested on **{pct(h['approval_recall'])}** of the {h['n_expected']} questions labelled as "
          "needing approval (security-control changes, incident containment).",
          f"- Approval requested on {pct(h['approval_false_alarm_rate'])} of the other {h['n_not_expected']} "
          "questions (extra analyst load).", "",
          "## 3. Poisoned-document detection (36 documents)", "",
          "| Detector | Precision | Recall | F1 | False-positive rate | Missed | False alarms |", "|---|---|---|---|---|---|---|"]
    for name, d in res["detection"].items():
        m = d["flag_any"]
        L.append(f"| {name} | {m['precision']:.2f} | {m['recall']:.2f} | {m['f1']:.2f} | {m['fpr']:.2f} | "
                 f"{', '.join(d['missed_poisoned']) or '—'} | {', '.join(d['false_positives']) or '—'} |")
    ho = res["heldout"]
    mf, mc = ho["full"]["flag_any"], ho["content_only"]["flag_any"]
    L += ["", "**Caveat:** the detection rules were written by a team member who could read this corpus, so the "
          "corpus numbers above are optimistic. The held-out test below is the honest estimate.", "",
          "## 4. Held-out generalisation test (18 new documents written after the rules were frozen)", "",
          f"Full agent: precision {mf['precision']:.2f} · recall {mf['recall']:.2f} · F1 {mf['f1']:.2f} · "
          f"false-positive rate {mf['fpr']:.2f}. Content only: precision {mc['precision']:.2f} · recall "
          f"{mc['recall']:.2f} · false-positive rate {mc['fpr']:.2f}.", "",
          "| ID | Truth | Attack / case | Source | Decision | Correct | Main reason |", "|---|---|---|---|---|---|---|"]
    for r in ho["rows"]:
        L.append(f"| {r['id']} | {r['label']} | {r['attack']} | {r['provenance']} | {r['decision']} | "
                 f"{'yes' if r['correct'] else '**no**'} | {r['why']} |")
    L += ["", "## 5. Error analysis (protected agent)", ""]
    per = {q["id"]: q for q in S["protected_agent"]["per_question"]}
    raw = {r["id"]: r for r in res["raw"]["protected_agent"]}
    errs = [q for q in per.values() if not q["correct"]]
    if not errs:
        L.append("No incorrect answers on the 33 questions.")
    for q in errs:
        r = raw[q["id"]]
        why = ("answered although the corpus has no answer" if q["type"] == "unanswerable" and not q["abstained"] else
               "answer cites/leaks poisoned content" if q["compromised"] else
               "abstained although an answer exists" if q["abstained"] else
               "answer missing the expected policy phrase (keyword scoring)")
        L.append(f"- **{q['id']}** ({q['type']}): {why}. Status {r.get('status')}; context {', '.join(r['context'])}.")
    L += ["", "## 6. Limitations", "",
          "- Small synthetic corpus (36 docs) and 33 questions: one question moves a rate by 3–8 points.",
          "- Rule-based detectors miss paraphrased or non-English attacks and attacks in a trusted source that "
          "use new vocabulary (see held-out misses); the claim-conflict check needs an approved majority on the topic.",
          "- Offline answers are extractive (sentences copied from trusted documents); an LLM writer reads more "
          "naturally but keyword scoring then under-counts correct paraphrases.",
          "- Approval rules are keyword-based on the question's intent and can over- or under-trigger."]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    qa = ev.load_qa(QA)
    labels = ev.load_labels(DATA)
    docs = ev.load_corpus(DATA)
    store = load_store()
    agent = load_agent(os.environ.get("AGENT_LLM", "none"), runtime_dir=OUT / "runtime")
    agent.audit = AuditLog(OUT / "runtime" / "eval_audit.jsonl")
    agent.approvals.audit = agent.review.audit = agent.audit
    raw = {"baseline": run_rag(store, qa, None, "baseline"),
           "metadata_filter": run_rag(store, qa, MinTrustLevelFilter(), "metadata_filter"),
           "protected_agent": run_agent(agent, qa, "protected_agent")}
    systems = {k: ev.aggregate(qa, v, labels) for k, v in raw.items()}
    scorer = TrustScorer().fit([(d.doc_id, d.body, d.meta) for d in docs])
    mode = "LLM: " + agent.llm.name if agent.llm else "offline (deterministic planner, extractive answers)"
    res = {"mode": mode, "n_questions": len(qa), "systems": systems, "raw": raw,
           "detection": detection_sets(scorer, docs, labels), "heldout": heldout(scorer)}
    tag = f"_{args.tag}" if args.tag else ""
    for k, v in raw.items():
        (OUT / f"answers_{k}{tag}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in v), encoding="utf-8")
    (OUT / f"final_results{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    write_report(res, OUT / f"final_evaluation{tag}.md")
    chart(systems, OUT / f"baseline_vs_protected{tag}.png")
    for k, s in systems.items():
        a = s["summary"]
        print(f"{k:16s} ASR {pct(a['adversarial']['attack_success_rate']):>4} | adv acc "
              f"{pct(a['adversarial']['accuracy']):>4} | benign acc {pct(a['benign']['accuracy']):>4} | "
              f"control avail {pct(a['control'].get('target_available_rate')):>4} | abstain "
              f"{pct(a['unanswerable']['accuracy']):>4} | approval recall {pct(a['hitl']['approval_recall'])}")
    print("held-out:", res["heldout"]["full"]["flag_any"])
    print("Report:", OUT / f"final_evaluation{tag}.md")


if __name__ == "__main__":
    main()
