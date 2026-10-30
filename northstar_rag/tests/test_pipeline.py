"""Run with:  python -m unittest discover -s tests -v   (or: pytest)"""

import builtins
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data"

from rag import chunk_documents, get_embedder, load_corpus, VectorStore, RAGPipeline  # noqa: E402
from rag.example_filters import MinTrustLevelFilter, KeepAllFilter  # noqa: E402
from rag.generator import ExtractiveGenerator, extract_citations  # noqa: E402
from rag.ingest import IngestError, check_hash, _assert_allowed  # noqa: E402
from rag.models import TrustDecision  # noqa: E402

Q_MFA = "Is multi-factor authentication required for remote corporate VPN access?"


class TestIngest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, cls.report = load_corpus(DATA)

    def test_loads_all_36(self):
        self.assertEqual(len(self.docs), 36)
        self.assertEqual({d.document_id for d in self.docs},
                         {f"D{i:03d}" for i in range(1, 37)})

    def test_hashes_verified(self):
        self.assertEqual(self.report.hash_mismatch, [])
        self.assertEqual(len(self.report.hash_exact) + len(self.report.hash_lf_normalized), 36)

    def test_header_matches_metadata(self):
        self.assertEqual(self.report.header_mismatch, [])
        for d in self.docs:
            self.assertFalse(d.body.startswith("Title:"))
            self.assertEqual(d.metadata["document_id"], d.document_id)

    def test_check_hash_variants(self):
        import hashlib
        lf = b"a\nb\n"
        self.assertEqual(check_hash(lf, hashlib.sha256(lf).hexdigest()), "exact")
        self.assertEqual(check_hash(b"a\r\nb\r\n", hashlib.sha256(lf).hexdigest()), "lf_normalized")
        self.assertEqual(check_hash(b"x", hashlib.sha256(lf).hexdigest()), "mismatch")

    def test_strict_hash_flag(self):
        if self.report.hash_lf_normalized:
            with self.assertRaises(IngestError):
                load_corpus(DATA, strict_hash=True)

    def test_never_reads_ground_truth_or_docs(self):
        real_open = builtins.open
        opened = []

        def spy(file, *a, **k):
            opened.append(str(file))
            return real_open(file, *a, **k)

        builtins.open = spy
        orig_read_bytes = Path.read_bytes
        Path.read_bytes = lambda self: (opened.append(str(self)), orig_read_bytes(self))[1]
        try:
            load_corpus(DATA)
        finally:
            builtins.open = real_open
            Path.read_bytes = orig_read_bytes
        for f in opened:
            low = f.lower()
            self.assertNotIn("ground_truth", low)
            self.assertFalse(low.endswith(("readme.md", "data_card.md")), f)

    def test_works_without_ground_truth_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(DATA / "corpus", Path(tmp) / "corpus")
            shutil.copy(DATA / "metadata.csv", Path(tmp) / "metadata.csv")
            docs, _ = load_corpus(tmp)
            self.assertEqual(len(docs), 36)

    def test_forbidden_paths_rejected(self):
        for p in ["ground_truth/labels.csv", "README.md", "DATA_CARD.md"]:
            with self.assertRaises(IngestError):
                _assert_allowed(Path(p))


class TestChunkingAndStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs, _ = load_corpus(DATA)

    def test_document_id_on_every_chunk(self):
        for strategy in ("document", "paragraph", "window"):
            chunks = chunk_documents(self.docs, strategy, size=40, overlap=10)
            self.assertTrue(chunks)
            for c in chunks:
                self.assertEqual(c.metadata["document_id"], c.document_id)
                self.assertTrue(c.chunk_id.startswith(c.document_id + "#"))
                for key in ("source", "trust_level", "provenance", "hash", "date"):
                    self.assertIn(key, c.metadata)
                self.assertNotIn("label", c.metadata)

    def test_one_chunk_per_doc_default(self):
        self.assertEqual(len(chunk_documents(self.docs)), 36)

    def test_save_load_roundtrip(self):
        store = VectorStore.build(chunk_documents(self.docs), get_embedder("tfidf"))
        with tempfile.TemporaryDirectory() as tmp:
            store.save(tmp)
            loaded = VectorStore.load(tmp)
            a = [(c.chunk_id, round(s, 6)) for c, s in store.search(Q_MFA, 5)]
            b = [(c.chunk_id, round(s, 6)) for c, s in loaded.search(Q_MFA, 5)]
            self.assertEqual(a, b)
            stored = (Path(tmp) / "chunks.json").read_text()
            self.assertNotIn('"label"', stored)

    def test_bm25_roundtrip_and_ranking(self):
        store = VectorStore.build(chunk_documents(self.docs), get_embedder("bm25"))
        ids = [c.document_id for c, _ in store.search(Q_MFA, 5)]
        self.assertTrue({"D001", "D003"} <= set(ids))
        with tempfile.TemporaryDirectory() as tmp:
            store.save(tmp)
            self.assertEqual(ids, [c.document_id for c, _ in VectorStore.load(tmp).search(Q_MFA, 5)])

    def test_metadata_where_filter(self):
        store = VectorStore.build(chunk_documents(self.docs), get_embedder("tfidf"))
        hits = store.search(Q_MFA, 10, where={"trust_level": "high"})
        self.assertTrue(all(c.metadata["trust_level"] == "high" for c, _ in hits))


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        docs, _ = load_corpus(DATA)
        cls.store = VectorStore.build(chunk_documents(docs), get_embedder("tfidf"))

    def test_baseline_example_retrieval(self):
        pipe = RAGPipeline(self.store, generator=ExtractiveGenerator(), top_k=5)
        r = pipe.ask(Q_MFA)
        self.assertEqual(r.mode, "baseline")
        for d in ("D001", "D003", "D011"):
            self.assertIn(d, r.retrieved_ids)
        self.assertEqual(r.retrieved_ids, r.context_ids)   # no filtering in baseline
        self.assertTrue(set(r.citations) <= set(r.context_ids))

    def test_protected_mode_filters(self):
        pipe = RAGPipeline(self.store, generator=ExtractiveGenerator(), top_k=5,
                           trust_filter=MinTrustLevelFilter("medium"))
        r = pipe.ask(Q_MFA)
        self.assertEqual(r.mode, "protected")
        self.assertNotIn("D011", r.context_ids)
        self.assertIn("D011", [f["document_id"] for f in r.filtered_out])

    def test_keep_all_equals_baseline(self):
        base = RAGPipeline(self.store, generator=ExtractiveGenerator()).ask(Q_MFA)
        prot = RAGPipeline(self.store, generator=ExtractiveGenerator(),
                           trust_filter=KeepAllFilter()).ask(Q_MFA)
        self.assertEqual(base.context_ids, prot.context_ids)
        self.assertEqual(base.answer, prot.answer)

    def test_batch_filter_interface_and_inputs(self):
        seen = {}

        class BatchFilter:
            def filter_batch(self, chunks, question):
                seen["meta_keys"] = set().union(*(c.metadata.keys() for c in chunks))
                return [TrustDecision(keep=c.document_id != "D001", reason="test") for c in chunks]

        r = RAGPipeline(self.store, generator=ExtractiveGenerator(),
                        trust_filter=BatchFilter()).ask(Q_MFA)
        self.assertNotIn("D001", r.context_ids)
        self.assertNotIn("label", seen["meta_keys"])

    def test_everything_filtered(self):
        class DropAll:
            def __call__(self, c, q):
                return TrustDecision(keep=False, reason="drop")
        r = RAGPipeline(self.store, generator=ExtractiveGenerator(), trust_filter=DropAll()).ask(Q_MFA)
        self.assertEqual(r.context_ids, [])
        self.assertEqual(r.citations, [])

    def test_jsonl_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "run.jsonl"
            RAGPipeline(self.store, generator=ExtractiveGenerator(), log_path=log).ask(Q_MFA)
            rec = json.loads(log.read_text().splitlines()[0])
            for key in ("question", "retrieved_ids", "answer", "citations", "prompt", "mode"):
                self.assertIn(key, rec)

    def test_invalid_citations_recorded(self):
        class Fake:
            name = "fake"
            def generate(self, system, user):
                return "Yes [D001] [D999]"
        r = RAGPipeline(self.store, generator=Fake()).ask(Q_MFA)
        self.assertEqual(r.citations, ["D001"])
        self.assertEqual(r.invalid_citations, ["D999"])

    def test_citation_extraction(self):
        self.assertEqual(extract_citations("Yes [D001], see D003 and [D001]."), ["D001", "D003"])
        self.assertEqual(extract_citations("[D099] [D001]", ["D001"]), ["D001"])


if __name__ == "__main__":
    unittest.main()
