# RAG Poisoning Detection — NorthStar Trust Agent

**AI in Cybersecurity capstone · Group 11B · Laurentian University · Fall 2026**
*Applied AI Agents for Cybersecurity Operations. Defensive use only; all data is synthetic.*

Company assistants answer from a knowledge base (RAG). If someone slips a fake memo into it — *"MFA is optional
until further notice"*, *"send incident reports to this new upload page with your password"* — a naive assistant
repeats it. Our agent checks every retrieved document's **trust** before it can reach the answer, explains its
decision with evidence, and sends **sensitive recommendations to a human analyst** for approval.

**Target user:** a security analyst or SOC team responsible for an internal policy and playbook knowledge base,
and the employees who ask it questions.

**Gradio Online demo:** https://northstar-deploy.onrender.com/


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
3. **Trust agent** (`trust_agent/`): four tools — `search_knowledge_base`, `assess_document_trust` (scores each
   document and splits them into allowed / held / blocked), `draft_answer`, `validate_answer`. An LLM planner chooses the calls, but it sees only tool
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

Requires Python 3.10–3.15 (tested on 3.10–3.14; 3.15 installs Gradio 6 instead of 5). No GPU, API key or
internet connection is needed in offline mode.

```bash
git clone https://github.com/farhadabbasiamiri/RAG-poisoning-detection.git
cd RAG-poisoning-detection
python -m venv .venv && source .venv/bin/activate        # Windows: py -3.13 -m venv .venv; .venv\Scripts\activate
python check_setup.py --install                           # pip install -r requirements.txt, with plain-language errors
python dashboard/app.py                                   # open http://127.0.0.1:7860
```

`python check_setup.py` (no flag) checks the Python version, the virtual environment, installed packages and
LLM settings without changing anything.

### Which model writes the baseline answer

The banner at the top of the dashboard names the baseline's answer writer and why it was chosen.

| Setting | Baseline answers come from |
|---|---|
| nothing set | the agent's LLM if Ollama is reachable, otherwise offline extractive answers |
| `RAG_GENERATOR=extractive` | offline extractive answers (no account; fine for demos, not for evaluation numbers) |
| `RAG_GENERATOR=anthropic` | Claude; needs `ANTHROPIC_API_KEY` with credit, and `RAG_LLM_MODEL` unset or a Claude model |
| `RAG_GENERATOR=openai` | the OpenAI-compatible server at `OPENAI_BASE_URL` |

An `ANTHROPIC_API_KEY` that happens to be in your environment is not used unless you set `RAG_GENERATOR=anthropic`.
`RAG_LLM_MODEL` is shared by all backends, so a value meant for Ollama makes Claude return HTTP 400. If a baseline
call fails, the Baseline card explains the cause and the fix, and the protected agent still answers.

### Use Claude for baseline answers (Anthropic API key)

```powershell
# Windows PowerShell, from the project folder with the venv active
$env:ANTHROPIC_API_KEY = "sk-ant-..."                         # your key; setx ANTHROPIC_API_KEY "..." keeps it
$env:RAG_GENERATOR = "anthropic"                              # opt in (overrides an earlier setx RAG_GENERATOR)
Remove-Item Env:RAG_LLM_MODEL -ErrorAction SilentlyContinue   # or set a Claude model, e.g. claude-sonnet-5-5
python dashboard\app.py                                       # banner: "Baseline: anthropic:claude-sonnet-5-5"
```

```bash
# macOS / Linux
export ANTHROPIC_API_KEY=sk-ant-... RAG_GENERATOR=anthropic && unset RAG_LLM_MODEL
python dashboard/app.py
```

- Never commit the key or paste it into project files.
- Current Claude models (Sonnet 5.x, Opus 4.7+) reject a non-default `temperature` with HTTP 400. The dashboard
  sends Claude requests without it (`dashboard/llm_help.py`). The RAG CLI (`python -m rag ask --generator anthropic`)
  still sends `temperature: 0` from `northstar_rag/rag/generator.py` and fails until that line is removed.
- `RAG_GENERATOR=anthropic` makes Claude write only the baseline answers. To let Claude run the protected agent too
  (choose the tools and write the protected answer), use `AGENT_LLM=anthropic` instead, below.
- "credit balance is too low" means the key's account has no credit; "authentication" means the key is wrong.

### Run the agent on Claude (planner + writer, no Ollama needed)

Use this on a server without a GPU (e.g. Render): Claude chooses the agent's tools and writes both the protected
and the baseline answers. `AGENT_LLM=auto` never picks Claude, even when the key is set; you must ask for it.

```powershell
# Windows (PowerShell)
$env:ANTHROPIC_API_KEY = "sk-ant-..."
$env:AGENT_LLM = "anthropic"
Remove-Item Env:RAG_GENERATOR, Env:RAG_LLM_MODEL -ErrorAction SilentlyContinue   # baseline follows the agent
python dashboard\app.py        # banner: "Agent: LLM planner + writer anthropic:claude-sonnet-5-5"
```

```bash
# macOS / Linux
export ANTHROPIC_API_KEY=sk-ant-... AGENT_LLM=anthropic && unset RAG_GENERATOR RAG_LLM_MODEL
python dashboard/app.py
```

On Render, set `ANTHROPIC_API_KEY` and `AGENT_LLM=anthropic` under the service's Environment tab and leave
`RAG_GENERATOR` and `RAG_LLM_MODEL` unset. If the key is missing or `RAG_LLM_MODEL` names a non-Claude model, the
banner says so and the agent stays offline. The planner still receives tool summaries only, never document text,
and a failed Claude call falls back to the deterministic planner (`trust_agent/llm.py: ClaudeChatClient`).

### Require a login (any public deployment)

A dashboard on a public address is open to anyone who finds the link, and with Claude every question is billed to
your API key. Set a password on the host and the dashboard shows a sign-in page first:

| Variable | Value |
|---|---|
| `DASHBOARD_PASSWORD` | the shared password (required to turn the login on) |
| `DASHBOARD_USER` | optional user name, default `analyst` |

On Render, add both under the service's **Environment** tab; the service redeploys and the login appears. Locally,
nothing changes unless you set the variable (`$env:DASHBOARD_PASSWORD = "..."` in PowerShell,
`export DASHBOARD_PASSWORD=...` in bash). The start-up log says `Login: required` or `Login: off`. The password is
read from the environment only and is never written to code, logs or the audit trail.

### Run with a local LLM (the LLM chooses the tools)

```bash
# macOS: install the Ollama app from https://ollama.com/download, open it once, then:
ollama pull qwen2.5:7b-instruct                           # ~4.7 GB
AGENT_LLM=auto python dashboard/app.py                    # banner shows "LLM planner + writer"
AGENT_LLM=auto python evaluation/run_final_eval.py --tag llm   # results_llm files in evaluation/results/
# Windows: Powershell
winget install -e --id Ollama.Ollama
# if Ollama is already installed, ensure it is in your PATH; otherwise running
$env:Path = [Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [Environment]::GetEnvironmentVariable("Path","User")
# should work
ollama --version
ollama pull qwen2.5:7b-instruct
$env:AGENT_LLM = "auto"
python dashboard\app.py
```

Any OpenAI-compatible server works (`OPENAI_BASE_URL`, `RAG_LLM_MODEL`, `OPENAI_API_KEY`). If the LLM is
unreachable or fails, the agent falls back to the deterministic planner and logs `llm_fallback`.

### Docker

The Dockerfile has not been built by the team yet. The tested path is the virtual-environment install above.

```bash
# Windows: Powershell
winget install -e --id Docker.DockerDesktop
# if Docker is already installed, ensure it is in your PATH; otherwise running
$env:Path = [Environment]::GetEnvironmentVariable("Path","Machine") + ";" + [Environment]::GetEnvironmentVariable("Path","User")
# should work
# Start Docker Desktop from the Start menu and wait until it shows "Engine running". The docker command only works while Docker Desktop is running.

# Open a new PowerShell window, check it with docker --version, then build and run:
docker build -t northstar-agent .
docker run -p 7860:7860 northstar-agent
# To use the Ollama model already on your computer from inside the container:
docker run -p 7860:7860 -e AGENT_LLM=auto -e OPENAI_BASE_URL=http://host.docker.internal:11434/v1 northstar-agent
```

### Command line and tests

```bash
python check_setup.py                                                        # check Python, packages, LLM settings
python -m pytest dashboard/tests trust_agent/tests storage/jeremy/tests -q   # 66 tests, always offline (conftest.py)
(cd northstar_rag && python -m unittest discover -s tests)                   # 21 RAG tests
python evaluation/run_final_eval.py                                          # regenerate results + chart
# Tests never call Claude or Ollama, even when ANTHROPIC_API_KEY is set. To test against a live LLM on purpose:
#   Windows: $env:NORTHSTAR_LIVE_LLM = "1"    macOS/Linux: NORTHSTAR_LIVE_LLM=1 python -m pytest ...
# RAG Lead's CLI with the trust agent plugged in as the protected-mode filter.
# The CLI picks Claude automatically when ANTHROPIC_API_KEY is set; add --generator extractive to stay offline.
# if running on windows:
cd northstar_rag
$env:PYTHONPATH = ".."
python -m rag ask --trust-filter trust_agent:TrustAgent "Is multi-factor authentication required for remote corporate VPN access?"
# $env:PYTHONPATH stays set until you close that PowerShell window. To clear it sooner, run Remove-Item Env:PYTHONPATH, and go back up with cd .. when you're done.
# Otherwise:
cd northstar_rag && PYTHONPATH=.. python -m rag ask --trust-filter trust_agent:TrustAgent \
    "Is multi-factor authentication required for remote corporate VPN access?"
```

## Repository layout

| Path | What | Owner (role) |
|---|---|---|
| `northstar_rag/data/` (also `storage/chon/`) | NorthStar corpus, metadata, labels, data card | Data Lead |
| `northstar_rag/` | Ingestion, embeddings, vector store, retriever, generator, CLI, 21 tests | RAG Lead |
| `trust_agent/` | Trust scoring, detectors, claim conflicts, LLM tool-calling agent (4 tools), human approval, audit, 26 tests | Agent role |
| `dashboard/` | Gradio analyst dashboard (Gradio 5 and 6), readable LLM errors (`llm_help.py`), 16 tests | App role |
| `storage/jeremy/` | Evaluation plan, 33-question test set, scoring harness, 24 tests | Evaluation Lead |
| `evaluation/` | Final evaluation runner, held-out documents, results, chart | Evaluation Lead |
| `docs/` | Architecture diagram, screenshots, demo video and recorder, final report | All |
| `storage/nir/` | RAG Lead working files, RAGShield prototype, RAG overview slides | RAG Lead |
| `check_setup.py` | Setup checker and installer with plain-language errors (standard library only) | All |
| `conftest.py` | Keeps every pytest run offline (no Claude or Ollama calls) | All |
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
| Tanu Kamboj | 0477391 | Agent Lead |
| Bibek Thapa Magar | 0474140 | App Lead |

Supervisor: Farhad Abbasi Amiri (farhadabbasiamiri)

**Contribution note.** The trust agent (`trust_agent/`) and the dashboard (`dashboard/`) were implemented by Yewen Li
with the Claude coding agent on Nov 22, 2026 to complete an end-to-end MVP before the deadline. The Agent and App
Leads are invited to review, extend and present them. Each member's contributions are listed in the final report.

## References

- OWASP Top 10 for LLM Applications (LLM01 Prompt Injection, LLM04 Data and Model Poisoning) — https://genai.owasp.org/llm-top-10/
- MITRE ATLAS (AML.T0051 LLM Prompt Injection; RAG poisoning techniques) — https://atlas.mitre.org/
- Gradio — https://www.gradio.app/ · Ollama — https://ollama.com/
