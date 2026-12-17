import json
from pathlib import Path

import pytest

from northstar.config import Settings
from northstar.corpus import chunk_documents, corpus_fingerprint, load_documents
from northstar.data import audit, citations_in, load_training

ROOT = Path(__file__).resolve().parent.parent


def test_repo_data_passes_audit(settings: Settings) -> None:
    a = audit(settings)
    assert a.ok and a.sources == 6 and a.train_examples >= 50
    assert a.eval_sets["gold"] == 14 and a.eval_sets["extended"] >= 30


def test_citations_in_is_ordered_unique() -> None:
    assert citations_in("A [refunds] B [shipping] C [refunds]") == ["refunds", "shipping"]


def test_chunks_keep_source_metadata() -> None:
    chunks = chunk_documents(load_documents(ROOT / "data/knowledge_base"))
    assert {c.document_id for c in chunks} >= {"refunds", "shipping", "account-security"}
    assert all(c.title and c.text and len(c.sha256) == 64 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_fingerprint_changes_with_embedder() -> None:
    chunks = chunk_documents(load_documents(ROOT / "data/knowledge_base"))
    assert corpus_fingerprint(chunks, "a", None) != corpus_fingerprint(chunks, "b", None)


def test_audit_detects_exact_leak(tmp_path: Path, settings: Settings) -> None:
    ev = json.loads((ROOT / "data/evaluation/cases_v2.json").read_text())
    train = load_training(ROOT / "data/training/instruction_examples_v2.jsonl")
    ev[0]["question"] = train[0].question  # inject leakage
    leaked = tmp_path / "leaked.json"
    leaked.write_text(json.dumps(ev))
    s = settings.model_copy(update={"extended_eval_file": leaked})
    a = audit(s)
    assert not a.ok and a.exact_leaks


def test_audit_rejects_unknown_source(tmp_path: Path, settings: Settings) -> None:
    ev = json.loads((ROOT / "data/evaluation/cases_v2.json").read_text())
    ev[0]["expected_sources"] = ["nope"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(ev))
    with pytest.raises(ValueError, match="unknown sources"):
        audit(settings.model_copy(update={"extended_eval_file": bad}))


def test_training_answers_cite_only_context() -> None:
    for ex in load_training(ROOT / "data/training/instruction_examples_v2.jsonl"):
        assert set(citations_in(ex.answer)) <= set(ex.reference_ids)
