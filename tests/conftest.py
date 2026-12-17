from __future__ import annotations

from pathlib import Path

import pytest

from northstar.config import Settings
from northstar.corpus import chunk_documents, load_documents
from northstar.embeddings import HashEmbedder
from northstar.pipeline import RAGPipeline
from northstar.retrieval import Retriever
from northstar.testing import ExtractiveGenerator

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings(project_root=ROOT, _env_file=None)


@pytest.fixture
def retriever(settings: Settings) -> Retriever:
    chunks = chunk_documents(load_documents(ROOT / "data/knowledge_base"))
    r = Retriever(chunks, HashEmbedder(), min_score=0.10, top_k=3)
    yield r
    r.close()


@pytest.fixture
def pipeline(retriever: Retriever) -> RAGPipeline:
    return RAGPipeline(retriever, ExtractiveGenerator())
