"""Load approved Markdown policies and cut them into citable, hash-stamped chunks."""

from __future__ import annotations

from pathlib import Path

from .schemas import Chunk, SourceDocument
from .security import sha256_bytes


def load_documents(source_dir: Path) -> list[SourceDocument]:
    """Load ``*.md`` policies. The filename stem is the stable citation ID."""

    documents: list[SourceDocument] = []
    for path in sorted(source_dir.glob("*.md")):
        raw = path.read_bytes()
        lines = raw.decode("utf-8").strip().splitlines()
        if not lines or not lines[0].startswith("# "):
            raise ValueError(f"{path} must start with a level-one Markdown title")
        documents.append(
            SourceDocument(
                document_id=path.stem,
                title=lines[0].removeprefix("# ").strip(),
                text="\n".join(lines[1:]).strip(),
                sha256=sha256_bytes(raw),
            )
        )
    if not documents:
        raise ValueError(f"No Markdown policy documents found in {source_dir}")
    return documents


def _windows(text: str, max_words: int, overlap: int) -> list[str]:
    words = text.split()
    if len(words) <= max_words:
        return [text]
    step = max_words - overlap
    if step <= 0:
        raise ValueError("overlap must be smaller than max_words")
    return [
        " ".join(words[i : i + max_words])
        for i in range(0, len(words), step)
        if words[i : i + max_words]
    ]


def chunk_documents(
    documents: list[SourceDocument], *, max_words: int = 90, overlap_words: int = 15
) -> list[Chunk]:
    """Paragraph-aware chunking; over-long paragraphs get overlapping windows."""

    chunks: list[Chunk] = []
    for doc in documents:
        position = 0
        for para in (p.replace("\n", " ").strip() for p in doc.text.split("\n\n")):
            if not para:
                continue
            for passage in _windows(para, max_words, overlap_words):
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.document_id}-{position}",
                        document_id=doc.document_id,
                        title=doc.title,
                        text=passage,
                        position=position,
                        sha256=sha256_bytes(passage.encode()),
                    )
                )
                position += 1
    return chunks


def corpus_fingerprint(chunks: list[Chunk], embedding_model: str, revision: str | None) -> str:
    """Stable id of (chunks, embedder): changes force an index rebuild."""

    payload = (
        "|".join(sorted(c.chunk_id + c.sha256 for c in chunks)) + embedding_model + str(revision)
    )
    return sha256_bytes(payload.encode())
