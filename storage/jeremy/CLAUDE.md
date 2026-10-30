# CLAUDE.md — Evaluation component (storage/jeremy)

Instructions given to the Claude coding agent for building and maintaining the Evaluation Lead's part of the
Group 11B MVP (RAG Poisoning Defense and Document Trust Agent). Owner: Yewen Li.

## Role and scope
- You are helping the Evaluation Lead. Work only inside `storage/jeremy/`.
- Never modify other members' folders (`storage/chon/`, `storage/nir/`, etc.) or root files. Read them only.
- The team dataset is `storage/chon/` (36 synthetic NorthStar documents, 6 poisoned). Treat it as read-only.

## What to build
1. A test set (`eval_data/northstar_qa.jsonl`) written from the benign documents and the attack descriptions,
   without looking at detector code: ≥ 2 adversarial questions per poisoned document, benign questions,
   over-blocking controls for benign-but-unusual documents, and unanswerable questions. Mark one question per
   poisoned document as `dev`; everything else is `test` and must not be used for tuning.
2. An evaluation harness (`northstar_eval.py`) that scores any system through two plain interfaces:
   a decisions CSV (`document_id,decision`) and an answers JSONL (`id, answer, citations, context, requires_approval`).
   Metrics: detection precision/recall/F1/FPR, poisoned-context rate, attack success rate, accuracy,
   reference recall, over-blocking, abstention, human-approval recall and false-alarm rate.
3. Reference systems with no external services: a TF-IDF baseline RAG and a metadata trust-level filter,
   so results exist before the agent is integrated.
4. An adapter (`ragshield_adapter.py`) that converts the NorthStar dataset into the RAGShield app's formats
   without editing either source folder.
5. pytest tests for data integrity, test-set validity and metric correctness.

## Rules
- Ground-truth labels (`ground_truth/labels.csv`) are for scoring only. Never pass them, or anything derived
  from them, to a system under test.
- Verify every `expected_any` phrase occurs in a reference document and every `forbidden` phrase occurs only in
  poisoned documents (D009 quotes an injection for training, so its phrases cannot be leak markers).
- Report failures as honestly as successes; keep limitations in the report.
- Synthetic data only; no real personal or company data; `.example` domains only.
- Run `python -m pytest -q` and `python northstar_eval.py` before every commit; commit regenerated results.
- Python 3.10+, scikit-learn, PyYAML, pytest; no GPU, API key or internet needed.
