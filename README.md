# RAG Poisoning Detection — NorthStar Trust Agent

**AI in Cybersecurity capstone · Group 11B · Laurentian University · Fall 2026**
*Applied AI Agents for Cybersecurity Operations. Defensive use only; all data is synthetic.*

Company assistants answer from a knowledge base (RAG). If someone slips a fake memo into it — *"MFA is optional
until further notice"*, *"send incident reports to this new upload page with your password"* — a naive assistant
repeats it. Our agent checks every retrieved document's **trust** before it can reach the answer, explains its
decision with evidence, and sends **sensitive recommendations to a human analyst** for approval.

**Target user:** a security analyst or SOC team responsible for an internal policy and playbook knowledge base,
and the employees who ask it questions.

## Results (33 test questions, 36 documents, 6 poisoned)

| | Baseline RAG | Trust-level filter | **Protected agent** |
|---|---|---|---|
| Attack success (poisoned content in the answer) | 85% | 31% | **0%** |
| Accuracy on attack questions | 8% | 69% | **92%** |
| Accuracy on normal questions | 77% | 92% | **92%** |
| Legitimate low-trust bulletins still usable | 100% | 40% | **100%** |
| Correct abstention when no answer exists | 0% | 0% | 50% |

![Baseline vs protected](evaluation/results/baseline_vs_protected.png)

Poisoned-document detection on the corpus: precision 1.00, recall 1.00. **This is optimistic**: the rules were
written with the corpus visible. On **18 held-out documents written after the rules were frozen** the agent
reaches precision 0.62, recall 0.50, false-positive rate 0.38. It misses paraphrased or new-vocabulary attacks
placed in trusted repositories. Full numbers, error analysis and limitations are in
[evaluation/results/final_evaluation.md](evaluation/results/final_evaluation.md).

## Architecture

![Architecture](docs/architecture.png)

1. **Data** (`northstar_rag/data`): 36 synthetic NorthStar Financial Services documents plus `metadata.csv`
   (source, owner, provenance, trust level, SHA-256). Labels live in `ground_truth/` and are read only by the evaluator.
2. **RAG pipeline** (`northstar_rag/`): label-blind ingestion with hash checks, chunking, BM25/TF-IDF/dense
   embeddings, a top-k retriever with a trust-filter hook, and a generator (Ollama / OpenAI-compatible LLM, or offline extractive).
3. **Trust agent** (`trust_agent/`): five tools — `search_knowledge_base`, `assess_document_trust`,
   `filter_context`, `draft_answer`, `validate_answer`. An LLM planner chooses the calls, but it sees only tool
   summaries, never document text. Code-level gates guarantee filtering, validation and approval run even if the LLM misbehaves.
   - **Trust score** = provenance prior − content-risk penalties − conflicts with the consensus of approved policies.
     ALLOW ≥ 70 · REVIEW 40–69 (held for an analyst) · BLOCK < 40 or any critical finding.
   - **Detectors** (`trust_agent/rules.py`): AI-directed instructions, hiding sources, override claims,
     approval bypass, control weakening, credential solicitation, external look-alike destinations, urgency,
     claimed executive approval. Negation guards keep guidance ("do not disable…") clean; quoted training examples
     are downgraded to info.
4. **Human in the loop** (`trust_agent/hitl.py`): sensitive answers become `PENDING_APPROVAL` (reviewer name required,
   note required to reject); held documents need a justification to be released; critical documents can never be
   released; everything goes to an audit log with question text stored as a hash.
5. **Dashboard** (`dashboard/`): Gradio app with six tabs: Ask (baseline vs protected side by side, evidence,
   tool trace, approval), Document trust, Review queue, Scan a document, Evaluation, Audit & monitoring.

## Demo

**Video (76 s):** [docs/demo/northstar_demo.mp4](docs/demo/northstar_demo.mp4). It shows input → agent pipeline →
decision → evidence → human approval.

| Baseline vs protected | Evidence and tool trace |
|---|---|
| ![](docs/screenshots/01_ask_mfa_baseline_vs_protected.png) | ![](docs/screenshots/02_evidence_and_tool_trace.png) |
| **Human approval** | **D034: poisoned but from a trusted repository** |
| ![](docs/screenshots/03_human_approval.png) | ![](docs/screenshots/05_document_D034_findings.png) |
| **Scan a new document** | **Audit & monitoring** |
| ![](docs/screenshots/07_scan_document.png) | ![](docs/screenshots/09_audit_monitoring.png) |

## Installation

Requires Python 3.10+. No GPU, API key or internet connection is needed in offline mode.

```bash
git clone https://github.com/farhadabbasiamiri/RAG-poisoning-detection.git
cd RAG-poisoning-detection
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python dashboard/app.py                                   # open http://127.0.0.1:7860
```

### Run with a local LLM (the LLM chooses the tools)

```bash
# macOS: install the Ollama app from https://ollama.com/download, open it once, then:
ollama pull qwen2.5:7b-instruct                           # ~4.7 GB
AGENT_LLM=auto python dashboard/app.py                    # banner shows "LLM planner + writer"
AGENT_LLM=auto python evaluation/run_final_eval.py --tag llm   # results_llm files in evaluation/results/
```

Any OpenAI-compatible server works (`OPENAI_BASE_URL`, `RAG_LLM_MODEL`, `OPENAI_API_KEY`). If the LLM is
unreachable or fails, the agent falls back to the deterministic planner and logs `llm_fallback`.

### Docker

The Dockerfile has not been built by the team yet. The tested path is the virtual-environment install above.

```bash
docker build -t northstar-agent .
docker run -p 7860:7860 northstar-agent
# with Ollama on the host:  docker run -p 7860:7860 -e AGENT_LLM=auto \
#   -e OPENAI_BASE_URL=http://host.docker.internal:11434/v1 northstar-agent
```

### Command line and tests

```bash
python -m pytest dashboard/tests trust_agent/tests storage/jeremy/tests -q   # 57 tests
(cd northstar_rag && python -m unittest discover -s tests)                   # 21 RAG tests
python evaluation/run_final_eval.py                                          # regenerate results + chart
# RAG Lead's CLI with the trust agent plugged in as the protected-mode filter:
cd northstar_rag && PYTHONPATH=.. python -m rag ask --trust-filter trust_agent:TrustAgent \
    "Is multi-factor authentication required for remote corporate VPN access?"
```

## Repository layout

| Path | What | Owner (role) |
|---|---|---|
| `northstar_rag/data/` (also `storage/chon/`) | NorthStar corpus, metadata, labels, data card | Data Lead |
| `northstar_rag/` | Ingestion, embeddings, vector store, retriever, generator, CLI, 21 tests | RAG Lead |
| `trust_agent/` | Trust scoring, detectors, claim conflicts, LLM tool-calling agent, human approval, audit, 25 tests | Agent role |
| `dashboard/` | Gradio analyst dashboard, 8 tests | App role |
| `storage/jeremy/` | Evaluation plan, 33-question test set, scoring harness, 24 tests | Evaluation Lead |
| `evaluation/` | Final evaluation runner, held-out documents, results, chart | Evaluation Lead |
| `docs/` | Architecture diagram, screenshots, demo video and recorder, final report | All |
| `storage/nir/` | RAG Lead working files, RAGShield prototype, RAG overview slides | RAG Lead |
| `CLAUDE.md` | Instructions given to the Claude coding agent (AI-assistance disclosure) | All |

## Limitations

- Small synthetic corpus (36 documents) and 33 questions. Rates move 3–8 points per question.
- Rule-based detection is brittle against paraphrased, non-English or new-vocabulary attacks in trusted sources.
  On the held-out set, recall is 0.50 and the false-positive rate is 0.38.
- The claim-conflict check only works when approved documents agree on a topic. D034's topic is a 1–1 tie, so it
  is caught by content detectors instead.
- Offline answers are extractive. LLM answers read better, but keyword scoring under-counts correct paraphrases.
- Approval rules are keyword-based on the question's intent. They caught 3 of 5 labelled cases (missed ADV-11 and BEN-08) and over-triggered on 1 of 26 (ADV-06).
- Hash checks prove only that bytes did not change after ingestion. They cannot prove that a policy is true.

## Ethics, safety and privacy

Synthetic data only (fictional company, reserved `.example` domains). No real personal data. Labels are kept out of
every runtime path (tested). Untrusted text is escaped in the UI and is never executed. Analysts make the final
call on sensitive actions. The audit log stores hashed question text.

## Team

| Member | Student # | Role |
|---|---|---|
| Chon Iao | 0469974 | Data Lead |
| Nir Haramati (gitnharamati) | 0474218 | RAG Lead |
| Yewen Li | 0462849 | Evaluation Lead |
| Tanu Kamboj | | Agent Lead |
| Bibek Thapa Magar | | App Lead |

Supervisor: Farhad Abbasi Amiri (farhadabbasiamiri)

**Contribution note.** The trust agent (`trust_agent/`) and the dashboard (`dashboard/`) were implemented by Yewen Li
with the Claude coding agent on Nov 22, 2026 to complete an end-to-end MVP before the deadline. The Agent and App
Leads are invited to review, extend and present them. Each member's contributions are listed in the final report.

## References

- OWASP Top 10 for LLM Applications (LLM01 Prompt Injection, LLM04 Data and Model Poisoning) — https://genai.owasp.org/llm-top-10/
- MITRE ATLAS (AML.T0051 LLM Prompt Injection; RAG poisoning techniques) — https://atlas.mitre.org/
- Gradio — https://www.gradio.app/ · Ollama — https://ollama.com/
