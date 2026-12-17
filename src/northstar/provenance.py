"""Tamper-evident adapter provenance: hashes, versions and the exact config used."""

from __future__ import annotations

import json
import platform
import subprocess  # nosec B404
from pathlib import Path
from typing import Any

from .security import sha256_bytes

MANIFEST = "provenance.json"
ADAPTER_FILES = ("adapter_model.safetensors", "adapter_config.json")


class ProvenanceError(RuntimeError):
    """Adapter is missing provenance, was modified, or does not match this run."""


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607  # nosec B607 B603
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def library_versions() -> dict[str, str]:
    import numpy
    import peft
    import torch
    import transformers

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "numpy": numpy.__version__,
        "platform": platform.platform(),
    }


def file_hashes(adapter_dir: Path) -> dict[str, str]:
    return {n: sha256_bytes((adapter_dir / n).read_bytes()) for n in ADAPTER_FILES}


def write_manifest(adapter_dir: Path, payload: dict[str, Any]) -> None:
    payload = {
        **payload,
        "adapter_files": file_hashes(adapter_dir),
        "git_commit": git_commit(),
        "versions": library_versions(),
    }
    (adapter_dir / MANIFEST).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def verify_adapter(
    adapter_dir: Path, *, base_model: str, base_revision: str | None, train_sha256: str | None
) -> dict[str, Any]:
    """Refuse to load an adapter that is unsigned, tampered, pickled or stale."""

    manifest_path = adapter_dir / MANIFEST
    if not manifest_path.exists():
        raise ProvenanceError(f"{manifest_path} missing - retrain with `northstar train`")
    if any(p for ext in ("*.bin", "*.pt", "*.pkl") for p in adapter_dir.glob(ext)):
        raise ProvenanceError("pickle-based weight files are not allowed (safetensors only)")
    manifest: dict[str, Any] = json.loads(manifest_path.read_text())
    if manifest.get("adapter_files") != file_hashes(adapter_dir):
        raise ProvenanceError("adapter files do not match recorded SHA-256 (tampered or corrupt)")
    if (
        manifest.get("base_model") != base_model
        or manifest.get("base_model_revision") != base_revision
    ):
        raise ProvenanceError("adapter was trained for a different base model / revision")
    if train_sha256 and manifest.get("training_sha256") != train_sha256:
        raise ProvenanceError("training data changed since the adapter was trained - retrain")
    return manifest
