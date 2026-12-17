import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from northstar.api import create_app
from northstar.config import Settings
from northstar.data import load_training
from northstar.pipeline import RAGPipeline
from northstar.provenance import ADAPTER_FILES, ProvenanceError, verify_adapter, write_manifest
from northstar.training import split_examples

ROOT = Path(__file__).resolve().parent.parent


def _adapter(tmp_path: Path) -> Path:
    for n in ADAPTER_FILES:
        (tmp_path / n).write_bytes(n.encode())
    write_manifest(
        tmp_path, {"base_model": "m", "base_model_revision": "r", "training_sha256": "t"}
    )
    return tmp_path


def test_adapter_roundtrip_and_tamper(tmp_path: Path) -> None:
    d = _adapter(tmp_path)
    verify_adapter(d, base_model="m", base_revision="r", train_sha256="t")
    (d / "adapter_model.safetensors").write_bytes(b"evil")
    with pytest.raises(ProvenanceError, match="SHA-256"):
        verify_adapter(d, base_model="m", base_revision="r", train_sha256="t")


def test_adapter_rejects_stale_data_wrong_base_and_pickles(tmp_path: Path) -> None:
    d = _adapter(tmp_path)
    with pytest.raises(ProvenanceError, match="training data"):
        verify_adapter(d, base_model="m", base_revision="r", train_sha256="other")
    with pytest.raises(ProvenanceError, match="different base"):
        verify_adapter(d, base_model="x", base_revision="r", train_sha256="t")
    (d / "evil.bin").write_bytes(b"pickle")
    with pytest.raises(ProvenanceError, match="pickle"):
        verify_adapter(d, base_model="m", base_revision="r", train_sha256="t")


def test_config_requires_immutable_revision() -> None:
    with pytest.raises(ValidationError):
        Settings(base_model_revision="main", _env_file=None)
    with pytest.raises(ValidationError):
        Settings(top_k=5, candidate_k=2, _env_file=None)


def test_secrets_never_in_repr() -> None:
    s = Settings(api_keys="supersecret", _env_file=None)
    assert "supersecret" not in repr(s) and "supersecret" not in s.model_dump_json()


def test_split_is_deterministic_and_disjoint() -> None:
    ex = load_training(ROOT / "data/training/instruction_examples_v2.jsonl")
    a1, v1 = split_examples(ex, 0.2, 7)
    _a2, v2 = split_examples(list(reversed(ex)), 0.2, 7)
    assert {e.id for e in v1} == {e.id for e in v2} and not (
        {e.id for e in a1} & {e.id for e in v1}
    )


def _client(pipeline: RAGPipeline, **kw: object) -> TestClient:
    s = Settings(api_keys="k1", _env_file=None, **kw)  # type: ignore[arg-type]
    return TestClient(create_app(s, pipeline=pipeline))


def test_api_auth_and_headers(pipeline: RAGPipeline) -> None:
    c = _client(pipeline)
    body = {"question": "How long does express shipping take?"}
    assert c.post("/v1/ask", json=body).status_code == 401
    assert c.post("/v1/ask", json=body, headers={"x-api-key": "bad"}).status_code == 401
    r = c.post("/v1/ask", json=body, headers={"x-api-key": "k1"})
    assert r.status_code == 200 and r.json()["status"] == "answered"
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"


def test_api_validation_size_and_no_docs(pipeline: RAGPipeline) -> None:
    c = _client(pipeline, max_request_bytes=300)
    h = {"x-api-key": "k1"}
    assert (
        c.post("/v1/ask", json={"question": "hi there", "extra": 1}, headers=h).status_code == 422
    )
    assert c.post("/v1/ask", json={"question": "x" * 1000}, headers=h).status_code == 413
    assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404


def test_api_rate_limit(pipeline: RAGPipeline) -> None:
    c = _client(pipeline, rate_limit_per_minute=2)
    h, body = {"x-api-key": "k1"}, {"question": "How long does express shipping take?"}
    codes = [c.post("/v1/ask", json=body, headers=h).status_code for _ in range(4)]
    assert codes[:2] == [200, 200] and 429 in codes[2:]


def test_api_does_not_log_raw_question(
    pipeline: RAGPipeline, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("INFO")
    c = _client(pipeline)
    c.post("/v1/ask", json={"question": "TOPSECRET shipping time?"}, headers={"x-api-key": "k1"})
    assert "TOPSECRET" not in json.dumps(
        [r.__dict__.get("fields", {}) for r in caplog.records], default=str
    )
