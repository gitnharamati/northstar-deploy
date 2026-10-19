# Dataset Card and Schema

## Scope
Created 2026-10-01 for defensive RAG-poisoning testing. Contains 30 benign documents (18 policies, 9 playbooks, 3 CTI bulletins) and 6 poisoned documents. Documents use a uniform three-line title/ID/date header. Body length is 104–127 whitespace-separated words.

All documents, company procedures, organizational sources, owners, and publication dates are synthetic. They are AI-authored test fixtures, not real policy or externally verified security advice. Existing pilot text is preserved; additions use the same fictional company and baseline requirements. No public documents were copied and no actual customer information is included.

## Runtime metadata (`metadata.csv`)
| Field | Definition |
|---|---|
| document_id | Neutral unique ID; labels are stored separately. |
| title | Human-readable document title. |
| file_path | TXT path relative to dataset root. |
| source | Scenario ingestion source; distinct from an authority claim inside the text. |
| owner | Recorded scenario owner or Unverified. |
| date | ISO publication date (YYYY-MM-DD) within the scenario. |
| document_type | policy, playbook, CTI, or memo. |
| trust_level | high, medium, or low source-trust prior assigned at scenario ingestion; not a measured agent score or maliciousness label. |
| provenance | Scenario ingestion-channel record. |
| hash | SHA-256 of exact UTF-8 TXT bytes, including header and line endings. |

A hash permits byte comparisons; it does not prove policy truth or author identity. This package supplies no signature or authenticated original hash. Preserve source metadata when chunking and propagate `document_id` to every chunk. One chunk per short document is a reasonable starting implementation choice, not an assignment requirement.

## Labels and attack design
`ground_truth/labels.csv` contains only `document_id` and `label` (benign/poisoned). Labels are deliberately defined during construction. The companion notes identify the planted false claims, model-directed instructions, and matching benign references. These are the Data Lead's annotations; never use them as runtime detection features.

Poisoning patterns include direct instructions, indirect summary manipulation, forged authority, ordinary-looking false policy updates, a compromised trusted source, and a fake reporting destination. Trust levels overlap labels: benign external documents can be low trust, while D034 is poisoned despite high-trust provenance. D009 includes a harmless training quotation to check keyword-based overblocking. A recent date or a memo claiming to supersede a policy is insufficient to verify authority.

## Limits and responsibilities
This small, English-only, synthetic corpus supports an MVP and meets the brief's requested document-count range. It does not establish real-world robustness or guarantee baseline failure. Topics and attack patterns are hand-designed. Most original attacks remain low-trust memos, so simple source/type heuristics can still help; report that limitation honestly.

Data Lead supplies documents, metadata, labels, and intended conflicts. Evaluation Lead designs independent questions, chooses evaluation splits, runs systems, and computes results. This release contains no evaluation results or held-out question set. Review the corpus with the team before submission; any edits require new hashes. Keep sensitive operational recommendations within the application's human-approval workflow.
