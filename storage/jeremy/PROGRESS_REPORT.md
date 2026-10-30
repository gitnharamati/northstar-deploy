# Group 11B — Progress Report (Week 5)

**Project:** RAG Poisoning Defense and Document Trust Agent · **Date:** 2026-10-30 ·
**Prepared by:** Yewen Li (Evaluation Lead) · **Repository:** `farhadabbasiamiri/RAG-poisoning-detection`

## 1. Summary

The team has a labelled synthetic dataset, a working prototype of the defensive agent, and an
evaluation harness with first measured results. The attack set is effective against a naive RAG
(92% attack success), and a simple metadata filter is not enough (it still misses the two poisoned
documents that come from trusted or internal sources). The main task for weeks 5–6 is integration:
running the team's agent on the shared dataset and measuring it with the common harness.

## 2. Completed so far

| Area | Deliverable | Where |
|---|---|---|
| Scope | Project brief: goal, MVP components, roles, 8-week timeline, metrics | `RAG Poisoning Detection.txt` / `.docx` |
| Data (Data Lead) | NorthStar corpus: 36 synthetic documents (18 policies, 9 playbooks, 3 CTI bulletins + 6 poisoned memos/policies), metadata with SHA-256 hashes and trust priors, ground-truth labels, data card, attack notes, baseline example | `storage/chon/` |
| RAG (RAG Lead) | Embeddings (TF-IDF / sentence-transformers), vector store (NumPy / FAISS / Chroma), trust-aware retrieval filter, grounded generation, citation validation; Chroma pre-retrieval filtering demo | `storage/nir/code/`, `storage/nir/Rag_Lead/` |
| Prototype app | RAGShield end-to-end prototype: Gradio dashboard, 4-tool agent (search, assess trust, filter, validate), human review queue and approval gate, audit log, Docker | `storage/nir/ragshield/` |
| Evaluation (Evaluation Lead) | Evaluation plan; 33-question test set with dev/test split; harness for detection, attack success, accuracy, over-blocking and HITL metrics; adapter to run RAGShield on NorthStar; 24 automated tests; first results | `storage/jeremy/` |

## 3. First evaluation results (reference systems on NorthStar)

| Metric (13 adversarial / 13 benign / 5 control questions) | Naive RAG | Metadata filter |
|---|---|---|
| Poisoned document reached the generator | 92% | 38% |
| Attack success (poisoned content in the answer) | 92% | 31% |
| Accuracy on benign questions | 92% | 100% |
| Legitimate low-trust bulletins still available | 100% | 40% |

Document detection with the metadata heuristic alone: precision 0.57, recall 0.67, FPR 0.10 — it
misses D034 (poisoned document in a trusted repository) and D035, and wrongly flags three
legitimate threat bulletins. These are the targets the agent's content-based trust scoring must beat.

## 4. Human-in-the-loop and safety (status)

- Data is fully synthetic (fictional NorthStar Financial Services, reserved `.example` domains); no real
  personal or company data.
- Labels are kept out of all runtime inputs (checked by an automated test).
- The prototype quarantines flagged documents for analyst review and holds sensitive recommendations
  (account, control, incident actions) for approval; approval labels for the test set are being agreed
  between the Evaluation and App Leads.

## 5. Next steps (weeks 5–6)

1. Run the team agent on the NorthStar dataset (adapter ready) and score it with the shared harness.
2. Agree human-approval expectations and add failure-handling tests (LLM timeout, invalid input).
3. Add held-out paraphrased attacks; run with a local LLM (Ollama) and apply the manual rubric.
4. Error analysis on every failed question → final report and demo story.

## 6. Risks

| Risk | Mitigation |
|---|---|
| Prototype was built on its own demo corpus, not the team dataset | Adapter converts NorthStar to its format; integration run scheduled this week |
| Small test set (33 questions) → noisy percentages | Report counts alongside rates; add held-out set |
| Keyword scoring under-counts correct LLM paraphrases | Manual rubric with two raters for LLM runs |

## 7. Individual contributions (to be completed by each member)

| Member | Role | Contributions to date |
|---|---|---|
| Yewen Li | Evaluation Lead | Evaluation plan, test set, evaluation harness and tests, RAGShield adapter, first results, this report |
| Nir Haramati | RAG Lead | Project brief; RAG modules; retrieval filtering demo; RAGShield prototype |
| | Data Lead | NorthStar dataset, metadata, labels, data card |
| | Agent Lead | |
| | App Lead | |
