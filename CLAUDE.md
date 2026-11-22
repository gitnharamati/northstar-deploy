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
- Ground-truth labels (`ground_truth/labels.csv`, `poisoning_notes.md`) are for scoring only. No runtime
  component may read them; tests must prove it.
- The LLM planner may only see tool summaries (IDs, scores, decisions), never document text.
- Mandatory steps (filtering, answer validation, approval gate) are enforced in code, not in the prompt.
- Every untrusted string shown in the UI must be HTML-escaped.
- Sensitive answers (disabling controls, incident containment, account changes, external data transfer) require a
  named analyst's approval; documents with critical findings can never be released.
- Log decisions to an append-only audit log; store question text as a hash.
- Work offline by default; use Ollama / any OpenAI-compatible endpoint when reachable; fall back safely.

## Evaluation integrity
- Tune thresholds only on the `dev` split of `storage/jeremy/eval_data/northstar_qa.jsonl`; never on `test`.
- Freeze detection rules before writing held-out documents (`evaluation/heldout_docs.jsonl`); report held-out
  results even when they are weak, and state that corpus numbers are optimistic.
- Report failures, error analysis and limitations alongside successes. Never round numbers in our favour.

## Layout and commands
| Path | Purpose |
|---|---|
| `trust_agent/` | rules.py (policy), scoring.py (trust), agent.py (tools + planners + gates), hitl.py, llm.py |
| `dashboard/` | ui_logic.py (testable callbacks), app.py (Gradio layout) |
| `evaluation/` | run_final_eval.py, heldout_docs.jsonl, results/ |
| `docs/` | architecture.svg/png, record_demo.py (Playwright), screenshots/, demo/ |

```bash
pip install -r requirements.txt
python -m pytest dashboard/tests trust_agent/tests storage/jeremy/tests -q
(cd northstar_rag && python -m unittest discover -s tests)
python evaluation/run_final_eval.py
python dashboard/app.py
```

## Definition of done
Code + tests pass + appears in the dashboard or the evaluation report + documented in README.md.
