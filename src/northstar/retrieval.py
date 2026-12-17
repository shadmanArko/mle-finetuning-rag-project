"""Hybrid retriever: dense (Qdrant, cosine) + BM25 fused with Reciprocal Rank
Fusion, optional cross-encoder rerank, and a calibrated abstention gate.

The gate uses the best DENSE cosine score among candidates because RRF scores
are rank-based and cannot express "nothing relevant exists".
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from .config import Settings
from .corpus import chunk_documents, corpus_fingerprint, load_documents
from .embeddings import Embedder
from .lexical import BM25
from .schemas import Chunk, SearchHit

COLLECTION = "northstar_policies"


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"northstar/{chunk_id}"))


class Retriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        *,
        mode: str = "hybrid",
        top_k: int = 3,
        candidate_k: int = 8,
        min_score: float = 0.30,
        rrf_k: int = 60,
        margin: float = 1.0,
        storage_path: Path | None = None,
        fingerprint: str = "",
        reranker: Any = None,
    ) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.mode, self.top_k, self.candidate_k = mode, top_k, candidate_k
        self.min_score, self.rrf_k, self.margin = min_score, rrf_k, margin
        self._by_id = {c.chunk_id: c for c in chunks}
        self._bm25 = BM25([f"{c.title}. {c.text}" for c in chunks])
        self._reranker = reranker
        self._client = (
            QdrantClient(path=str(storage_path)) if storage_path else QdrantClient(":memory:")
        )
        self._index(storage_path, fingerprint)

    # ---- indexing ---------------------------------------------------------
    def _index(self, storage: Path | None, fingerprint: str) -> None:
        stamp = storage / "index.json" if storage else None
        if (
            stamp
            and stamp.exists()
            and self._client.collection_exists(COLLECTION)
            and json.loads(stamp.read_text()).get("fingerprint") == fingerprint
        ):
            return  # reuse: corpus + embedder unchanged
        if self._client.collection_exists(COLLECTION):
            self._client.delete_collection(COLLECTION)
        self._client.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(
                size=self.embedder.dimension, distance=models.Distance.COSINE
            ),
        )
        vectors = self.embedder.encode([f"{c.title}. {c.text}" for c in self.chunks])
        self._client.upsert(
            COLLECTION,
            points=[
                models.PointStruct(
                    id=_point_id(c.chunk_id), vector=v.tolist(), payload=c.model_dump()
                )
                for c, v in zip(self.chunks, vectors, strict=True)
            ],
        )
        if stamp:
            stamp.parent.mkdir(parents=True, exist_ok=True)
            stamp.write_text(json.dumps({"fingerprint": fingerprint}))

    # ---- search -----------------------------------------------------------
    def _dense(self, question: str, k: int) -> list[tuple[str, float]]:
        vec = self.embedder.encode([question])[0].tolist()
        res = self._client.query_points(COLLECTION, query=vec, limit=k, with_payload=True)
        return [(str(p.payload["chunk_id"]), float(p.score)) for p in res.points if p.payload]

    def _lexical(self, question: str, k: int) -> list[tuple[str, float]]:
        scored = sorted(
            zip((c.chunk_id for c in self.chunks), self._bm25.scores(question), strict=True),
            key=lambda x: -x[1],
        )
        return [(cid, s) for cid, s in scored[:k] if s > 0]

    def search(self, question: str) -> list[SearchHit]:
        dense = self._dense(question, self.candidate_k)
        dense_score = dict(dense)
        if self.mode == "dense":
            order = [(cid, 1.0 / (self.rrf_k + r)) for r, (cid, _) in enumerate(dense, 1)]
        elif self.mode == "bm25":
            order = [(cid, s) for cid, s in self._lexical(question, self.candidate_k)]
        else:
            fused: dict[str, float] = {}
            for ranking in (dense, self._lexical(question, self.candidate_k)):
                for r, (cid, _) in enumerate(ranking, 1):
                    fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.rrf_k + r)
            order = sorted(fused.items(), key=lambda x: -x[1])
        # Dense score for every candidate (BM25-only hits need one for the gate).
        missing = [cid for cid, _ in order if cid not in dense_score]
        if missing:
            vec = self.embedder.encode([question])[0]
            vecs = self.embedder.encode(
                [f"{self._by_id[c].title}. {self._by_id[c].text}" for c in missing]
            )
            for cid, v in zip(missing, vecs, strict=True):
                dense_score[cid] = float(vec @ v)
        hits = [
            SearchHit(
                **self._by_id[cid].model_dump(), score=dense_score[cid], fused_score=fs, rank=0
            )
            for cid, fs in order
        ]
        if self._reranker is not None and hits:
            hits = self._rerank(question, hits)
        return [h.model_copy(update={"rank": i}) for i, h in enumerate(hits[: self.top_k], 1)]

    def _rerank(self, question: str, hits: list[SearchHit]) -> list[SearchHit]:
        if self._reranker is None:
            return hits
        scores = self._reranker.predict([(question, h.text) for h in hits])
        ranked = sorted(zip(hits, scores, strict=True), key=lambda x: -float(x[1]))
        return [h.model_copy(update={"fused_score": float(s)}) for h, s in ranked]

    def gate(self, hits: list[SearchHit]) -> tuple[list[SearchHit], float | None]:
        """Return (evidence, best_dense_score). Empty evidence => abstain."""

        if not hits:
            return [], None
        best = max(h.score for h in hits)
        if best < self.min_score:
            return [], best
        # Drop distractors far below the best match: small models are easily misled by them.
        return [h for h in hits if h.score >= best - self.margin], best

    def close(self) -> None:
        self._client.close()


def build_retriever(settings: Settings, embedder: Embedder, **overrides: object) -> Retriever:
    docs = load_documents(settings.resolve(settings.knowledge_base_dir))
    chunks = chunk_documents(docs)
    reranker = None
    if settings.reranker_model:
        from sentence_transformers import CrossEncoder

        reranker = CrossEncoder(settings.reranker_model, revision=settings.reranker_revision)
    params: dict[str, object] = {
        "mode": settings.retrieval_mode,
        "top_k": settings.top_k,
        "candidate_k": settings.candidate_k,
        "min_score": settings.min_score,
        "rrf_k": settings.rrf_k,
        "margin": settings.evidence_margin,
        "storage_path": settings.resolve(settings.vector_storage_path)
        if settings.vector_storage_path
        else None,
        "fingerprint": corpus_fingerprint(
            chunks, settings.embedding_model, settings.embedding_revision
        ),
        "reranker": reranker,
    }
    params.update(overrides)
    return Retriever(chunks, embedder, **params)  # type: ignore[arg-type]
