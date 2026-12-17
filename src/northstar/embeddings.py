"""Embedders: a real Sentence Transformers model and a deterministic test stub."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Matrix = NDArray[np.float32]


class Embedder(Protocol):
    @property
    def dimension(self) -> int: ...
    def encode(self, texts: list[str]) -> Matrix: ...


class SentenceTransformerEmbedder:
    """Dense semantic vectors; weights are fetched at a pinned revision."""

    def __init__(self, model_name: str, revision: str | None = None) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model_name, revision=revision, trust_remote_code=False)
        self._dim = int(self.encode(["dimension probe"]).shape[1])

    @property
    def dimension(self) -> int:
        return self._dim

    def encode(self, texts: list[str]) -> Matrix:
        out = self._model.encode(
            texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return np.asarray(out, dtype=np.float32)


class HashEmbedder:
    """Lexical hashing encoder. TEST/SMOKE ONLY - never used for reported results."""

    def __init__(self, dimension: int = 2048) -> None:
        self._dim = dimension

    @property
    def dimension(self) -> int:
        return self._dim

    def encode(self, texts: list[str]) -> Matrix:
        m = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                col = int.from_bytes(hashlib.sha256(tok.encode()).digest()[:4], "big") % self._dim
                m[row, col] += 1.0
            norm = float(np.linalg.norm(m[row]))
            if norm:
                m[row] /= norm
        return m
