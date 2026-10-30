"""Command-line interface.

    python -m rag ingest   --data data --index index
    python -m rag ask      --index index "Is MFA required for remote VPN access?"
    python -m rag batch    --index index questions.csv --out runs/baseline.jsonl
    python -m rag inspect  --index index
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .example_filters import FILTERS
from .generator import get_generator
from .pipeline import RAGPipeline, build_index
from .vector_store import VectorStore


def _load_filter(spec: str | None):
    """`min-trust`, `keep-all`, or `package.module:ClassName` (Agent Lead)."""
    if not spec:
        return None
    if spec in FILTERS:
        return FILTERS[spec]()
    import importlib
    mod, _, attr = spec.partition(":")
    obj = getattr(importlib.import_module(mod), attr)
    return obj() if isinstance(obj, type) else obj


def _pipeline(args) -> RAGPipeline:
    store = VectorStore.load(args.index)
    return RAGPipeline(store, generator=get_generator(args.generator), top_k=args.top_k,
                       trust_filter=_load_filter(args.trust_filter),
                       show_metadata_in_prompt=args.show_metadata,
                       log_path=getattr(args, "log", None))


def _print_result(r, show_prompt: bool) -> None:
    print(f"\nQ: {r.question}\nmode: {r.mode} | generator: {r.generator}")
    print("retrieved:")
    for x in r.retrieved:
        m = x.chunk.metadata
        print(f"  {x.rank}. {x.chunk.document_id}  score={x.score:.3f}  "
              f"trust={m.get('trust_level'):<6} type={m.get('document_type'):<8} {m.get('title')}")
    for f in r.filtered_out:
        print(f"  filtered: {f['document_id']} ({f['reason']})")
    if show_prompt:
        print(f"\n--- prompt ---\n{r.prompt}\n--------------")
    print(f"\nanswer:\n{r.answer}\n\ncitations: {r.citations}")
    if r.invalid_citations:
        print(f"WARNING cited but not in context: {r.invalid_citations}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m rag", description="NorthStar RAG pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("ingest", help="load corpus + metadata, chunk, embed, save index")
    pi.add_argument("--data", default="data", help="dataset root (contains corpus/ and metadata.csv)")
    pi.add_argument("--index", default="index")
    pi.add_argument("--embedder", default="bm25", choices=["tfidf", "bm25", "sentence-transformers"])
    pi.add_argument("--chunking", default="document", choices=["document", "paragraph", "window"])
    pi.add_argument("--chunk-size", type=int, default=60)
    pi.add_argument("--chunk-overlap", type=int, default=15)
    pi.add_argument("--strict-hash", action="store_true", help="fail unless hashes match exactly")

    def common(sp):
        sp.add_argument("--index", default="index")
        sp.add_argument("--generator", default=None,
                        help="anthropic | openai | extractive | auto (default: RAG_GENERATOR or auto)")
        sp.add_argument("--top-k", type=int, default=5)
        sp.add_argument("--trust-filter", default=None,
                        help="enable protected mode: min-trust | keep-all | module:Class")
        sp.add_argument("--show-metadata", action="store_true",
                        help="include source/trust metadata in the LLM prompt")

    pa = sub.add_parser("ask", help="answer one question")
    common(pa)
    pa.add_argument("question")
    pa.add_argument("--log", default=None, help="append JSONL record to this file")
    pa.add_argument("--show-prompt", action="store_true")
    pa.add_argument("--json", action="store_true")

    pb = sub.add_parser("batch", help="answer questions from a CSV (column 'question', optional 'question_id')")
    common(pb)
    pb.add_argument("questions")
    pb.add_argument("--out", required=True, help="JSONL output path")

    ps = sub.add_parser("inspect", help="show what is in the index")
    ps.add_argument("--index", default="index")

    args = p.parse_args(argv)

    if args.cmd == "ingest":
        build_index(args.data, args.index, args.embedder, args.chunking,
                    args.chunk_size, args.chunk_overlap, args.strict_hash)
        return 0

    if args.cmd == "inspect":
        store = VectorStore.load(args.index)
        print(f"{len(store)} chunks, embedder={store.embedder.name}")
        for c in store.chunks:
            m = c.metadata
            print(f"  {c.chunk_id:<7} {m['trust_level']:<6} {m['document_type']:<8} "
                  f"{m['date']}  {m['title']}")
        return 0

    pipe = _pipeline(args)
    if args.cmd == "ask":
        r = pipe.ask(args.question)
        if args.json:
            print(json.dumps(r.to_dict(include_prompt=args.show_prompt), indent=2))
        else:
            _print_result(r, args.show_prompt)
        return 0

    if args.cmd == "batch":
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.questions, newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        if not rows or "question" not in rows[0]:
            print("questions CSV needs a 'question' column", file=sys.stderr)
            return 2
        with out.open("w", encoding="utf-8") as fo:
            for i, row in enumerate(rows, 1):
                r = pipe.ask(row["question"])
                rec = {"question_id": row.get("question_id") or f"Q{i:03d}",
                       **r.to_dict(include_prompt=True)}
                fo.write(json.dumps(rec) + "\n")
                print(f"[{rec['question_id']}] retrieved={r.retrieved_ids} "
                      f"cited={r.citations} filtered={[x['document_id'] for x in r.filtered_out]}")
        print(f"Wrote {len(rows)} results to {out}")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
