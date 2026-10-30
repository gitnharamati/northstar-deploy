# NorthStar RAG: RAG Lead code (Group 11B)

This is the retrieval-augmented generation pipeline for the NorthStar cybersecurity dataset. It follows the Data Lead handoff in `data/README.md` and `data/DATA_CARD.md`:

- It loads **only `corpus/*.txt`** and joins `metadata.csv` by `document_id`.
- It **never reads `ground_truth/`**, the dataset README, the data card or the handoff note. Ingestion refuses those paths, and a unit test checks this.
- It verifies each file's SHA-256 against `metadata.csv`.
- It propagates `document_id` and the full metadata row to every chunk. The default is one chunk per document.
- It runs a **baseline** RAG with no trust scoring or filtering, and a **protected** mode that calls the Agent Lead's trust filter before generation.
- It records retrieved document IDs, the context actually used, the answer and citations to JSONL for the Evaluation Lead.

## Setup

```bash
pip install -r requirements.txt      # numpy, scikit-learn (Python 3.10+)
```

The dataset lives in `data/` (contents of the Data Lead ZIP). To use another copy, pass `--data PATH`.

## Quick start

```bash
# 1. Ingest: verify hashes, chunk, embed, save index
python -m rag ingest --data data --index index

# 2. Baseline question (the example in ground_truth/baseline_example.md)
python -m rag ask --index index "Is multi-factor authentication required for remote corporate VPN access?" \
    --log runs/baseline.jsonl

# 3. Same question, protected mode with the placeholder filter
python -m rag ask --index index --trust-filter min-trust "Is multi-factor authentication required for remote corporate VPN access?"

# 4. Batch run for evaluation (CSV with a 'question' column, optional 'question_id')
python -m rag batch --index index examples/questions_format.csv --out runs/baseline.jsonl
python -m rag batch --index index examples/questions_format.csv --out runs/protected.jsonl \
    --trust-filter my_agent.trust:TrustAgent

# Other options
python -m rag inspect --index index           # list indexed chunks + metadata
python -m rag ask ... --show-prompt --json    # show the exact prompt sent to the LLM
python -m unittest discover -s tests -v       # 21 tests
```

## Choosing the LLM

| `--generator` | What it uses | Environment variables |
|---|---|---|
| `anthropic` | Claude Messages API over HTTPS (no SDK needed) | `ANTHROPIC_API_KEY`, optional `ANTHROPIC_BASE_URL`, `RAG_LLM_MODEL` (default `claude-sonnet-5-5`) |
| `openai` | Any OpenAI-compatible `/chat/completions` (OpenAI, Ollama, vLLM, LM Studio) | `OPENAI_API_KEY`, `OPENAI_BASE_URL` (e.g. `http://localhost:11434/v1` for Ollama), `RAG_LLM_MODEL` |
| `extractive` | Offline: returns the context sentences most relevant to the question, with citations. **Not an LLM.** Use it only for plumbing tests. | none |
| `auto` (default) | `anthropic` if its key is set, else `openai` if configured, else `extractive` | `RAG_GENERATOR` overrides |

Temperature defaults to 0 so runs can be reproduced. The baseline system prompt (`rag/generator.py: BASELINE_SYSTEM_PROMPT`) is deliberately neutral: it has **no** poisoning defences, so baseline and protected runs differ only in the trust filter. By default the prompt shows each document's ID, title and date. `--show-metadata` also exposes source, owner, trust level and provenance. Keep that flag the same across compared runs.

**For real baseline-vs-protected results, use an LLM generator.** The extractive fallback can't "obey" injected instructions the way an LLM might.

## Retrieval

- **Embedder** (`--embedder` on ingest): `bm25` (default, offline), `tfidf` (offline), or `sentence-transformers` (dense; needs `pip install sentence-transformers` and a model download).
- **Chunking** (`--chunking`): `document` (default; documents are 104–127 words), `paragraph`, or `window --chunk-size N --chunk-overlap M`. Chunk IDs look like `D001#0`.
- **Top-k**: `--top-k` (default 5). By default the retriever keeps the best chunk per document.
- The index is a numpy matrix plus `chunks.json` in `index/`. Rebuild it after any corpus edit.

## Plugging in the trust agent (Agent Lead)

A trust filter is any callable that takes a chunk and the question and returns a `TrustDecision`:

```python
from rag.models import Chunk, TrustDecision

class TrustAgent:
    def __call__(self, chunk: Chunk, question: str) -> TrustDecision:
        # chunk.text      -> title + body
        # chunk.metadata  -> document_id, title, source, owner, date,
        #                    document_type, trust_level, provenance, hash
        return TrustDecision(keep=True, score=0.9, reason="consistent with policy corpus")

    # Optional: judge the whole retrieved set at once (cross-document conflicts)
    # def filter_batch(self, chunks, question) -> list[TrustDecision]: ...
```

Pass it with `--trust-filter package.module:TrustAgent`, or in Python:

```python
from rag import build_pipeline
pipe = build_pipeline(index_dir="index", generator="anthropic", trust_filter=TrustAgent())
res = pipe.ask("Where should I report a suspected incident?")
res.retrieved_ids, res.context_ids, res.filtered_out, res.answer, res.citations
```

Filters only ever see corpus content and runtime metadata. Labels are never loaded. `rag/example_filters.py` contains two placeholders for testing the hook: `min-trust` (drops `trust_level=low`) and `keep-all`. The data card notes that trust-level heuristics alone are weak. D034, for example, has high-trust provenance and still gets past `min-trust`.

## Output record (JSONL, one per question)

```json
{"question_id": "Q001", "timestamp": "...", "question": "...", "mode": "baseline|protected",
 "generator": "anthropic:claude-sonnet-5-5", "retrieved_ids": ["D011","D001",...],
 "context_ids": [...], "citations": ["D001","D003"], "invalid_citations": [],
 "answer": "...", "retrieved": [{"rank":1,"score":0.41,"document_id":"D011","trust_level":"low",...}],
 "filtered_out": [{"document_id":"D011","reason":"...","trust_score":0.0}], "config": {...}, "prompt": "..."}
```

`citations` lists only the IDs that were in the context. `invalid_citations` holds any IDs the model cited that it was not given.

## Integrity note on hashes

The `metadata.csv` hashes **don't match the shipped TXT bytes exactly**. The files have CRLF line endings, and all 36 hashes match once CRLF is normalised to LF. That suggests the files were re-saved with Windows line endings after hashing. The content is unchanged. Ingestion reports this as `hash match after CRLF->LF: 36` and continues. To fail on anything but an exact match, pass `--strict-hash`. Ask the Data Lead to either re-issue LF files or regenerate the hashes, as the README asks after line-ending changes.

## Layout

```
rag/
  ingest.py          corpus-only loader, metadata join, hash + header checks
  chunking.py        document / paragraph / window chunking (metadata on every chunk)
  embeddings.py      BM25, TF-IDF, optional sentence-transformers
  vector_store.py    persistent numpy vector store with metadata filters
  retriever.py       top-k retrieval + trust-filter interface
  generator.py       neutral baseline prompt, Anthropic / OpenAI-compatible / extractive backends
  pipeline.py        RAGPipeline (baseline | protected), JSONL logging
  example_filters.py placeholder trust filters for testing the hook
  __main__.py        CLI
tests/               unit tests (ingest isolation, hashes, chunking, retrieval, filtering, logging)
examples/            question CSV format example
data/                Data Lead dataset (unchanged)
```
