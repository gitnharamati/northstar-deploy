# NorthStar Cybersecurity Dataset

Data Lead handoff for Group 11B: 30 benign documents and 6 intentionally poisoned documents. All documents are English, synthetic, and set in fictional NorthStar Financial Services.

## Files
- `corpus/`: 36 UTF-8 TXT files, one document per file, with neutral IDs.
- `metadata.csv`: source, owner, date, hash, trust level, document type, and file mapping.
- `ground_truth/labels.csv`: benign/poisoned labels for all 36 documents.
- `ground_truth/poisoning_notes.md`: attack patterns, conflicting benign documents, and benign controls.
-  `ground_truth/baseline_example.md`: Just the baseline example.
- `DATA_CARD.md`: dataset scope and field definitions.


## Handoff
The RAG Lead loads only `corpus/*.txt` and joins `metadata.csv` by document ID. Keep `ground_truth/`, this README, the data card, and the handoff note out of the vector database and all trust-agent inputs. Labels are supplied separately so poisoned documents are clearly identified without revealing answers to the runtime system.

The Agent Lead can inspect content and source metadata. The Evaluation Lead uses the construction labels and conflict notes to prepare test questions and compare baseline and protected RAG. This package contains no test questions, expected-answer file, evaluation code, or measured results.

No nonstandard packages are needed to read TXT/CSV/Markdown. Application dependencies are the RAG team's responsibility. Hashes are SHA-256 over the exact TXT bytes; recalculate after editing or changing line endings.

IDs D001–D013 and their TXT bytes are preserved from the earlier ZIP pilot. D014–D036 are additions. Use this complete corpus rather than combining both ZIPs, which would duplicate the pilot documents.
