"""Validated, immutable configuration loaded from the environment / .env.

Secrets use ``SecretStr`` so they never appear in logs, reprs or reports.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
DEFAULT_BASE_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

_HEX40 = set("0123456789abcdef")


def _is_commit_sha(value: str) -> bool:
    return len(value) == 40 and set(value) <= _HEX40


class Settings(BaseSettings):
    """Every tunable of the project. Environment variables override defaults."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", frozen=True
    )

    # Paths
    project_root: Path = Path.cwd()
    knowledge_base_dir: Path = Path("data/knowledge_base")
    training_file: Path = Path("data/training/instruction_examples.jsonl")
    extra_training_file: Path | None = Path("data/training/instruction_examples_v2.jsonl")
    gold_eval_file: Path = Path("data/evaluation/cases.json")
    extended_eval_file: Path | None = Path("data/evaluation/cases_v2.json")
    dev_eval_file: Path = Path("data/evaluation/dev_cases.json")
    redteam_file: Path = Path("data/evaluation/redteam.json")
    adapter_path: Path = Path("artifacts/support-lora-adapter")
    report_dir: Path = Path("reports")
    vector_storage_path: Path | None = None

    # Models (revisions MUST be immutable commit SHAs)
    base_model: str = DEFAULT_BASE_MODEL
    base_model_revision: str | None = DEFAULT_BASE_REVISION
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_revision: str | None = DEFAULT_EMBEDDING_REVISION
    reranker_model: str | None = None
    reranker_revision: str | None = None

    # Retrieval
    top_k: int = Field(3, ge=1, le=20)
    candidate_k: int = Field(8, ge=1, le=100)
    min_score: float = Field(0.30, ge=-1.0, le=1.0)
    retrieval_mode: Literal["dense", "bm25", "hybrid"] = "hybrid"
    rrf_k: int = Field(60, ge=1)
    evidence_margin: float = Field(0.15, ge=0.0, le=2.0)

    # Generation
    max_sequence_length: int = Field(512, ge=64)
    max_new_tokens: int = Field(96, ge=1, le=1024)
    max_question_chars: int = Field(1000, ge=16, le=20000)

    # LoRA training
    train_epochs: int = Field(8, ge=1)
    learning_rate: float = Field(2e-4, gt=0)
    batch_size: int = Field(4, ge=1)
    grad_accum_steps: int = Field(1, ge=1)
    warmup_ratio: float = Field(0.1, ge=0, lt=1)
    weight_decay: float = Field(0.01, ge=0)
    max_grad_norm: float = Field(1.0, gt=0)
    val_fraction: float = Field(0.15, ge=0, lt=0.5)
    early_stopping_patience: int = Field(3, ge=1)
    lora_rank: int = Field(16, ge=1)
    lora_alpha: int = Field(32, ge=1)
    lora_dropout: float = Field(0.05, ge=0, lt=1)
    lora_target_modules: str = "q_proj,k_proj,v_proj,o_proj"
    use_dora: bool = False
    use_rslora: bool = False
    random_seed: int = 42

    # Serving / security
    api_keys: SecretStr = SecretStr("")
    rate_limit_per_minute: int = Field(60, ge=1)
    max_request_bytes: int = Field(8192, ge=256)
    log_raw_questions: bool = False
    offline: bool = False

    # Optional LLM judge (separate, clearly-labelled metric)
    judge_model: str = "claude-sonnet-5-5"
    anthropic_api_key: SecretStr = SecretStr("")

    @field_validator(
        "base_model_revision", "embedding_revision", "reranker_revision", mode="before"
    )
    @classmethod
    def _empty_is_none(cls, value: object) -> object:
        return None if value == "" else value

    @field_validator(
        "vector_storage_path", "extra_training_file", "extended_eval_file", mode="before"
    )
    @classmethod
    def _empty_path_is_none(cls, value: object) -> object:
        return None if value == "" else value

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        for name in ("base_model_revision", "embedding_revision", "reranker_revision"):
            rev = getattr(self, name)
            if rev is not None and not _is_commit_sha(rev):
                raise ValueError(f"{name.upper()} must be a 40-char commit SHA, got {rev!r}")
        if self.candidate_k < self.top_k:
            raise ValueError("CANDIDATE_K must be >= TOP_K")
        if self.lora_alpha < 1 or self.lora_rank < 1:
            raise ValueError("LoRA rank and alpha must be positive")
        if self.reranker_model and not self.reranker_revision:
            raise ValueError("RERANKER_REVISION is required when RERANKER_MODEL is set")
        return self

    @property
    def target_modules(self) -> list[str]:
        return [m.strip() for m in self.lora_target_modules.split(",") if m.strip()]

    @property
    def api_key_set(self) -> frozenset[str]:
        return frozenset(
            k.strip() for k in self.api_keys.get_secret_value().split(",") if k.strip()
        )

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else self.project_root / path


def load_settings(**overrides: object) -> Settings:
    """Build settings; keyword overrides win (used by tests and the CLI)."""

    return Settings(**overrides)  # type: ignore[arg-type]
