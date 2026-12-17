"""Real-model integration (uses cached SmolLM2-135M; deselect with -m 'not slow')."""

import pytest

from northstar.config import Settings
from northstar.provenance import verify_adapter
from northstar.runner import build_components
from northstar.training import train_adapter


@pytest.mark.slow
def test_tiny_training_run_saves_verified_adapter(tmp_path) -> None:  # type: ignore[no-untyped-def]
    s = Settings(
        train_epochs=1,
        batch_size=8,
        adapter_path=tmp_path / "ad",
        lora_target_modules="q_proj,v_proj",
        _env_file=None,
    )
    summary = train_adapter(s)
    assert summary["params"]["trainable"] < summary["params"]["total"] * 0.05
    verify_adapter(
        tmp_path / "ad",
        base_model=s.base_model,
        base_revision=s.base_model_revision,
        train_sha256=summary["training_sha256"],
    )
    comp = build_components(s, adapter=tmp_path / "ad")
    g = comp.generator
    assert g is not None and g.generate("hi", "[refunds] x", use_adapter=True).new_tokens > 0
