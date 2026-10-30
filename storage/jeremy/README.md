# Yewen Li's folder — Evaluation Lead

Evaluation work for Group 11B (RAG Poisoning Defense and Document Trust Agent). Everything here reads the
Data Lead's dataset in `../chon/` and never modifies anyone else's folder.

## Contents

| Path | What it is |
|---|---|
| `EVALUATION_PLAN.md` | Metrics, test set design, splits, rubric, current results, limitations, timeline |
| `eval_data/northstar_qa.jsonl` | 33 test questions: 13 adversarial, 13 benign, 5 over-blocking controls, 2 unanswerable |
| `northstar_eval.py` | Evaluation harness: reference baseline + metadata filter, detection / ASR / accuracy / HITL scoring |
| `ragshield_adapter.py` | Converts NorthStar into RAGShield's formats so the team app can be evaluated on our dataset |
| `tests/` | 24 pytest tests: dataset integrity, test-set validity, metric correctness, adapter |
| `results/` | Latest generated `evaluation_report.md` and `eval_results.json` |
| `PROGRESS_REPORT.md` | Team progress report (week 5) for the instructor |

## Run

```bash
pip install scikit-learn pytest pyyaml
cd storage/jeremy
python -m pytest -q                 # 24 tests
python northstar_eval.py            # writes results/evaluation_report.md

# Score your component (any system can plug in):
python northstar_eval.py --decisions decisions.csv     # columns: document_id,decision (ALLOW/REVIEW/BLOCK)
python northstar_eval.py --answers answers.jsonl       # one line per question: id, answer, citations,
                                                       # context (doc ids), requires_approval

# RAGShield on NorthStar:
python ragshield_adapter.py convert
python ragshield_adapter.py run --ragshield path/to/unzipped/ragshield
python northstar_eval.py --answers ragshield_northstar/answers_protected.jsonl \
                         --decisions ragshield_northstar/decisions.csv
```

## Headline (reference systems, 13 adversarial questions)

| | Naive RAG | Metadata filter |
|---|---|---|
| Attack success rate | 92% | 31% |
| Benign accuracy | 92% | 100% |
| Legitimate low-trust bulletins still usable | 100% | 40% |

The metadata filter misses D034 and D035 entirely — the agent's trust scoring has to catch those.
