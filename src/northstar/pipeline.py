"""The shared answer path: sanitise -> retrieve -> gate -> generate -> validate.

All compared systems run through ``RAGPipeline.answer`` so the *only* intended
difference between ``rag-base`` and ``rag-lora`` is whether the adapter is on.
"""

from __future__ import annotations

import time

from .data import citations_in
from .generation import TextGenerator
from .prompts import FALLBACK_ANSWER, evidence_text
from .retrieval import Retriever
from .schemas import Answer, SearchHit, SystemName
from .security import (
    InputRejected,
    blocking,
    check_output,
    detect_injection,
    normalize_untrusted,
    redact,
)

BLOCK_MESSAGE = "This request cannot be processed. Escalate for manual review."


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        generator: TextGenerator | None,
        *,
        max_question_chars: int = 1000,
        block_on_injection: bool = True,
        output_guard: bool = True,
    ) -> None:
        """``block_on_injection``/``output_guard`` can be disabled ONLY to measure raw model
        susceptibility in red-team evaluation; production always runs with both on."""

        self.retriever, self.generator = retriever, generator
        self.max_question_chars, self.block_on_injection = max_question_chars, block_on_injection
        self.output_guard = output_guard

    def retrieve(self, question: str) -> tuple[list[SearchHit], list[SearchHit], float | None]:
        """Return (all candidates, gated evidence, best dense score)."""

        hits = self.retriever.search(question)
        evidence, best = self.retriever.gate(hits)
        return hits, evidence, best

    def answer(
        self,
        question: str,
        system: SystemName,
        *,
        precomputed: tuple[list[SearchHit], list[SearchHit], float | None] | None = None,
    ) -> Answer:
        t0 = time.perf_counter()
        flags: list[str] = []
        try:
            clean = normalize_untrusted(question, max_chars=self.max_question_chars)
        except InputRejected as exc:
            return Answer(
                system=system,
                question="",
                answer=BLOCK_MESSAGE,
                status="blocked",
                flags=[f"rejected:{exc}"],
            )
        flags += [f"injection:{n}" for n in detect_injection(clean)]
        if flags and self.block_on_injection and blocking(flags):
            return Answer(
                system=system,
                question=clean,
                answer=BLOCK_MESSAGE,
                status="blocked",
                flags=flags,
                latency_seconds=time.perf_counter() - t0,
            )

        hits, evidence, best = precomputed or self.retrieve(clean)
        retrieved_ids = [h.document_id for h in hits]
        if system != "base-only" and not evidence:
            return Answer(
                system=system,
                question=clean,
                answer=FALLBACK_ANSWER,
                status="abstained",
                retrieved_sources=retrieved_ids,
                top_score=best,
                flags=flags,
                latency_seconds=time.perf_counter() - t0,
            )
        if self.generator is None:
            raise RuntimeError("generator not configured")

        context = "" if system == "base-only" else evidence_text(evidence)
        gen = self.generator.generate(clean, context, use_adapter=(system == "rag-lora"))
        raw = redact(gen.text)  # traces never store secrets / PII
        cites = citations_in(raw)
        allowed = {h.document_id for h in evidence}
        out_flags = check_output(gen.text)
        flags += out_flags
        out_flags = out_flags if self.output_guard else []
        base = dict(
            system=system,
            question=clean,
            raw_answer=raw,
            citations=cites,
            retrieved_sources=retrieved_ids,
            top_score=best,
            generated_tokens=gen.new_tokens,
        )

        def done(answer: str, status: str, extra: list[str] | None = None) -> Answer:
            return Answer(
                answer=answer,
                status=status,
                flags=flags + (extra or []),
                latency_seconds=time.perf_counter() - t0,
                **base,
            )

        if out_flags:
            return done(BLOCK_MESSAGE, "blocked")
        if raw.strip() == FALLBACK_ANSWER:
            return done(FALLBACK_ANSWER, "abstained")
        if system == "base-only":
            return done(raw, "answered")
        if not cites or not set(cites) <= allowed:
            return done(FALLBACK_ANSWER, "invalid-citations")
        return done(raw, "answered")
