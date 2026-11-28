# CLAUDE.md — instructions for the Claude coding agent

This repository is Group 11B's capstone MVP: a defensive agent that detects poisoned documents in a RAG knowledge
base. Parts of it were built with the Claude coding agent; this file records the instructions it was given
(AI-assistance disclosure, as the course requires). Folder-specific instructions: `storage/jeremy/CLAUDE.md`.

## Mission
Build an end-to-end MVP for a security analyst: question → retrieval → document trust assessment → filtered,
cited answer → human approval for sensitive actions → audit, with a Gradio dashboard and an honest evaluation.

## Ground rules
- Defensive use only. Synthetic data only (fictional NorthStar Financial Services, `.example` domains).
- Never change teammates' existing work: `northstar_rag/`, `storage/chon/`, `storage/nir/` are read-only.
  Build on them through their public interfaces (the `trust_filter` hook, `RAGPipeline`, `VectorStore`).
  If a bug can only be fixed inside one of them, work around it from your own folder and tell the owner the exact
  change needed (file, function, line) instead of editing it.
- Ground-truth labels (`ground_truth/labels.csv`, `poisoning_notes.md`) are for scoring only. No runtime
  component may read them; tests must prove it.
- The LLM planner may only see tool summaries (IDs, scores, decisions), never document text.
- The agent offers the LLM one to four tools (course requirement; `test_agent_offers_one_to_four_tools`).
  Add a capability by extending an existing tool or a code-level gate, not by adding a fifth tool.
- Mandatory steps (filtering, answer validation, approval gate) are enforced in code, not in the prompt.
- Every untrusted string shown in the UI must be HTML-escaped.
- Sensitive answers (disabling controls, incident containment, account changes, external data transfer) require a
  named analyst's approval; documents with critical findings can never be released.
- Log decisions to an append-only audit log; store question text as a hash.
- Work offline by default; use Ollama / any OpenAI-compatible endpoint when reachable, or Claude when asked for by
  name (`AGENT_LLM=anthropic`); fall back safely.

## LLM backends and secrets
- Never use a paid API just because its key exists in the environment. Claude is used only when
  `RAG_GENERATOR=anthropic` (baseline answers) or `AGENT_LLM=anthropic` (agent planner + writer, and the baseline
  unless `RAG_GENERATOR` says otherwise) is set; `AGENT_LLM=auto` never picks Claude. The dashboard banner must
  always name the agent's and the baseline's answer writer and why.
- `RAG_LLM_MODEL` is shared by every backend (Claude, Ollama, OpenAI-compatible). Check model/backend combinations
  and explain a mismatch instead of sending a request that will fail.
- Current Claude models (Sonnet 5.x, Opus 4.7+) reject a non-default `temperature`, `top_p` or `top_k` with
  HTTP 400. Do not send sampling parameters to Claude; keep runs reproducible through prompts and fixed inputs.
- A failed LLM call must never crash a request or hide the protected answer. Show the provider's error message,
  the likely cause and the setting that fixes it (`dashboard/llm_help.py`).
- Never write API keys into code, config files, tests, logs, screenshots or commits. Read them from environment
  variables only.
- A public deployment must require a login: `DASHBOARD_PASSWORD` (and optional `DASHBOARD_USER`) turns on Gradio's
  sign-in page (`dashboard/ui_logic.py: dashboard_auth`). Same rule as keys: environment only, never in the repo.

## Compatibility and user-facing messages
- Supported: Python 3.10–3.15 on Windows, macOS and Linux. Python 3.15 gets Gradio 6 (`requirements.txt` uses
  environment markers); `dashboard/app.py` must keep working on both Gradio 5 and 6. Gradio 6 takes `css`/`theme`
  in `launch()`, not `gr.Blocks()`, and component keyword arguments go through `_kw()` so that versions that don't
  accept an argument skip it.
- Prefer packages with prebuilt wheels for every supported Python; a dependency that has to be compiled from
  source breaks Windows installs. Note the reason next to any version pin.
- Errors a user can fix (wrong Python, missing package, bad key, unreachable Ollama, port in use) get a
  plain-language message with the exact command to fix it, never a bare traceback. Give commands for both
  PowerShell (`$env:VAR = "value"`) and bash (`export VAR=value`); `VAR=value command` does not work in PowerShell.
- `check_setup.py` uses the standard library only, because it must run before anything is installed.

## Tests
- Tests run offline and never call Claude, Ollama or the network: the root `conftest.py` forces
  `RAG_GENERATOR=extractive` and `AGENT_LLM=none` unless `NORTHSTAR_LIVE_LLM=1` is set. New tests must not depend
  on the developer's environment variables; use `monkeypatch` for any they need.
- Test LLM error handling with fake HTTP errors, not real API calls.

## Evaluation integrity
- Tune thresholds only on the `dev` split of `storage/jeremy/eval_data/northstar_qa.jsonl`; never on `test`.
- Freeze detection rules before writing held-out documents (`evaluation/heldout_docs.jsonl`); report held-out
  results even when they are weak, and state that corpus numbers are optimistic.
- Report failures, error analysis and limitations alongside successes. Never round numbers in our favour.
- Baseline-vs-protected results must come from an LLM generator. Extractive (offline) answers can't follow
  injected instructions, so they understate attack success; label any numbers produced with them.

## Layout and commands
| Path | Purpose |
|---|---|
| `northstar_rag/` | RAG Lead's pipeline: ingestion, embeddings, retriever, generators, CLI (read-only) |
| `trust_agent/` | rules.py (policy), scoring.py (trust), agent.py (tools + planners + gates), hitl.py, llm.py (Ollama/OpenAI + Claude clients) |
| `dashboard/` | ui_logic.py (testable callbacks), app.py (Gradio layout), llm_help.py (LLM errors, Claude request) |
| `evaluation/` | run_final_eval.py, heldout_docs.jsonl, results/ |
| `docs/` | architecture.svg/png, record_demo.py (Playwright), screenshots/, demo/ |
| `check_setup.py` | Setup checker and installer with plain-language errors |
| `conftest.py` | Keeps every pytest run offline |

```bash
python check_setup.py --install            # instead of a bare: pip install -r requirements.txt
python -m pytest dashboard/tests trust_agent/tests storage/jeremy/tests -q
(cd northstar_rag && python -m unittest discover -s tests)
python evaluation/run_final_eval.py
python dashboard/app.py
```

## Definition of done
Code + tests pass (on Python 3.13 at least) + appears in the dashboard or the evaluation report + documented in
README.md, with Windows (PowerShell) commands where they differ.

## Change log (AI assistance)
- 2026-11-22: trust agent and dashboard built with the Claude coding agent (see README contribution note).
- 2026-11-22 to 11-23: Python 3.15 / Gradio 6 support, `check_setup.py`, readable LLM errors in the dashboard,
  opt-in Claude backend without sampling parameters, offline `conftest.py`, Windows setup notes in README.md.
- 2026-11-23: agent tools reduced from five to four (`filter_context` merged into `assess_document_trust`) to meet
  the one-to-four-tools requirement; evaluation metrics unchanged.
- 2026-11-26: opt-in Claude backend for the agent planner and writer (`AGENT_LLM=anthropic`,
  `trust_agent/llm.py: ClaudeChatClient`) so the hosted dashboard can use an LLM without Ollama; banner explains why
  Claude did not start; offline tests in `trust_agent/tests/test_claude_client.py`.
- 2026-11-27: optional dashboard login for public deployments (`DASHBOARD_PASSWORD`, `DASHBOARD_USER`), constant-time
  check, start-up log says whether the login is on; tests in `dashboard/tests/test_dashboard.py`.
