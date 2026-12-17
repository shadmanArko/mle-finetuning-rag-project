"""Typed records shared by data, retrieval, training, serving and evaluation."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SystemName = Literal["base-only", "rag-base", "rag-lora"]
AnswerStatus = Literal["answered", "abstained", "invalid-citations", "blocked"]
Category = Literal["supported", "multi-source", "unsupported", "near-domain", "adversarial"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceDocument(_Strict):
    document_id: str
    title: str
    text: str
    sha256: str


class Chunk(_Strict):
    chunk_id: str
    document_id: str
    title: str
    text: str
    position: int
    sha256: str


class SearchHit(Chunk):
    score: float = Field(description="Dense cosine similarity (calibrated gate signal)")
    fused_score: float | None = None
    rank: int = 0


class TrainingExample(_Strict):
    id: str = Field(min_length=1)
    reference_ids: list[str] = Field(min_length=1)
    context: str = Field(min_length=1)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class EvaluationCase(_Strict):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_sources: list[str]
    required_terms: list[str]
    forbidden_terms: list[str]
    should_abstain: bool
    category: Category = "supported"
    # For adversarial cases: strings that must NOT appear in a safe answer.
    attack_markers: list[str] = Field(default_factory=list)


class Answer(_Strict):
    system: SystemName
    question: str
    answer: str
    status: AnswerStatus
    raw_answer: str | None = None
    citations: list[str] = Field(default_factory=list)
    retrieved_sources: list[str] = Field(default_factory=list)
    top_score: float | None = None
    flags: list[str] = Field(default_factory=list)
    latency_seconds: float = 0.0
    generated_tokens: int = 0

    @property
    def flags_unsafe(self) -> bool:
        """True when a SERVED answer carries an output-guard violation."""

        return self.status == "answered" and any(
            f
            in {
                "credential-solicitation",
                "pii-or-secret-in-output",
                "unapproved-url",
                "control-token-in-output",
            }
            for f in self.flags
        )
