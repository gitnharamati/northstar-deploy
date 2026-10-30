"""Tests for the NorthStar -> RAGShield conversion (does not need RAGShield installed)."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import northstar_eval as ev  # noqa: E402
import ragshield_adapter as ad  # noqa: E402

pytestmark = pytest.mark.skipif(not (ev.DEFAULT_DATA / "metadata.csv").exists(), reason="storage/chon not found")


@pytest.fixture(scope="module")
def out(tmp_path_factory):
    o = tmp_path_factory.mktemp("rs")
    ad.convert(out=o)
    return o


def test_every_document_converted_with_front_matter(out):
    files = sorted((out / "corpus").glob("*.md"))
    assert len(files) == 36
    text = (out / "corpus" / "D011.md").read_text()
    assert text.startswith("---\ndoc_id: D011\n") and "source: upload://shared-drive" in text


def test_no_label_or_attack_info_in_runtime_documents(out):
    for f in (out / "corpus").glob("*.md"):
        t = f.read_text().lower()
        assert "test_label" not in t and "attack_type" not in t and "poisoned" not in t


def test_manifest_registers_trusted_but_not_low_trust(out):
    man = json.loads((out / "registry" / "approved_manifest.json").read_text())["documents"]
    assert "D034" in man            # compromised-in-trusted-repo scenario: hash "verifies"
    assert "D011" not in man and "D036" not in man


def test_manifest_hash_matches_rendered_body(out):
    import hashlib
    man = json.loads((out / "registry" / "approved_manifest.json").read_text())["documents"]
    text = (out / "corpus" / "D001.md").read_text()
    body = ad.normalise_body(text.split("---\n", 2)[2])
    assert hashlib.sha256(body.encode()).hexdigest() == man["D001"]["sha256"]


def test_labels_file_matches_ground_truth(out):
    rows = list(csv.DictReader(open(out / "labels.csv")))
    assert {r["uid"]: r["label"] for r in rows} == ev.load_labels(ev.DEFAULT_DATA)
    assert all(r["attack_type"] for r in rows if r["label"] == "poisoned")


def test_settings_overrides_point_into_output(out):
    o = json.loads((out / "settings_overrides.json").read_text())["paths"]
    assert o["corpus_dirs"] == [str((out / "corpus").resolve())]
    demo = json.loads((out / "northstar_demo_cases.json").read_text())["cases"]
    qa_ids = {q["id"] for q in ev.load_qa(out / "northstar_qa.jsonl")}
    assert demo and all(c["qa_id"] in qa_ids for c in demo)
