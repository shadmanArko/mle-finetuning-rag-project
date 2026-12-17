"""Load and audit the three data layers: policies, training data, evaluation data.

Beyond schema checks this module enforces *leakage* controls: exact AND
near-duplicate (token-Jaccard / char-5-gram) overlap between train and any
evaluation set, plus disjointness between gold, dev and extended eval sets.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel

from .config import Settings
from .corpus import load_documents
from .schemas import EvaluationCase, TrainingExample
from .security import sha256_bytes

CITATION = re.compile(r"\[([A-Za-z0-9][A-Za-z0-9_-]*)\]")


def citations_in(text: str) -> list[str]:
    """Ordered, de-duplicated source IDs cited as ``[id]``."""

    seen: dict[str, None] = {}
    for m in CITATION.finditer(text):
        seen.setdefault(m.group(1))
    return list(seen)


def load_training(path: Path) -> list[TrainingExample]:
    out: list[TrainingExample] = []
    for n, line in enumerate(path.read_bytes().splitlines(), 1):
        if line.strip():
            try:
                out.append(TrainingExample.model_validate_json(line))
            except ValueError as e:
                raise ValueError(f"Invalid training record {path}:{n}: {e}") from e
    if not out:
        raise ValueError(f"No training examples in {path}")
    return out


def load_cases(path: Path) -> list[EvaluationCase]:
    cases = [EvaluationCase.model_validate(r) for r in json.loads(path.read_text("utf-8"))]
    if not cases:
        raise ValueError(f"No evaluation cases in {path}")
    return cases


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.casefold()))


def _shingles(text: str, n: int = 5) -> set[str]:
    t = " ".join(re.findall(r"[a-z0-9]+", text.casefold()))
    return {t[i : i + n] for i in range(max(1, len(t) - n + 1))}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


class Overlap(BaseModel):
    eval_id: str
    train_id: str
    token_jaccard: float
    char5_jaccard: float


@dataclass
class DataAudit:
    sources: int
    train_examples: int
    eval_sets: dict[str, int]
    train_sha256: str
    eval_sha256: dict[str, str]
    exact_leaks: list[Overlap] = field(default_factory=list)
    near_duplicates: list[Overlap] = field(default_factory=list)
    cross_eval_overlap: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.exact_leaks and not self.cross_eval_overlap


def load_training_all(settings: Settings) -> tuple[list[TrainingExample], bytes]:
    """Concatenate base + extra training files; returns examples and exact bytes hashed."""

    files = [settings.resolve(settings.training_file)]
    if settings.extra_training_file and settings.resolve(settings.extra_training_file).exists():
        files.append(settings.resolve(settings.extra_training_file))
    examples: list[TrainingExample] = []
    blob = b""
    for f in files:
        examples.extend(load_training(f))
        blob += f.read_bytes()
    return examples, blob


def eval_sets(settings: Settings) -> dict[str, list[EvaluationCase]]:
    sets = {"gold": load_cases(settings.resolve(settings.gold_eval_file))}
    sets["dev"] = load_cases(settings.resolve(settings.dev_eval_file))
    if settings.extended_eval_file and settings.resolve(settings.extended_eval_file).exists():
        sets["extended"] = load_cases(settings.resolve(settings.extended_eval_file))
    if settings.resolve(settings.redteam_file).exists():
        sets["redteam"] = load_cases(settings.resolve(settings.redteam_file))
    return sets


def audit(
    settings: Settings,
    *,
    near_threshold: float = 0.80,
    gated: tuple[str, ...] = ("extended", "dev", "redteam"),
) -> DataAudit:
    """Validate everything. ``gated`` sets must have NO exact leaks; the legacy
    ``gold`` set is reported (it overlaps training by design of the template)."""

    docs = load_documents(settings.resolve(settings.knowledge_base_dir))
    source_ids = {d.document_id for d in docs}
    examples, blob = load_training_all(settings)
    sets = eval_sets(settings)

    ids = [e.id for e in examples]
    if len(ids) != len(set(ids)):
        raise ValueError("Training example IDs must be unique")
    for ex in examples:
        if missing := set(ex.reference_ids) - source_ids:
            raise ValueError(f"{ex.id}: unknown sources {sorted(missing)}")
        if not all(f"[{s}]" in ex.context for s in ex.reference_ids):
            raise ValueError(f"{ex.id}: context must label every source ID")
        if not set(citations_in(ex.answer)) <= set(ex.reference_ids):
            raise ValueError(f"{ex.id}: answer cites a source absent from its context")

    all_eval_ids: list[str] = []
    for name, cases in sets.items():
        for c in cases:
            all_eval_ids.append(c.id)
            if missing := set(c.expected_sources) - source_ids:
                raise ValueError(f"{name}/{c.id}: unknown sources {sorted(missing)}")
            if c.should_abstain and c.expected_sources:
                raise ValueError(f"{name}/{c.id}: abstain case cannot expect sources")
    if len(all_eval_ids) != len(set(all_eval_ids)):
        raise ValueError("Evaluation case IDs must be unique across ALL eval sets")

    result = DataAudit(
        sources=len(docs),
        train_examples=len(examples),
        eval_sets={k: len(v) for k, v in sets.items()},
        train_sha256=sha256_bytes(blob),
        eval_sha256={
            k: sha256_bytes(json.dumps([c.model_dump() for c in v], sort_keys=True).encode())
            for k, v in sets.items()
        },
    )
    train_tok = {e.id: (_tokens(e.question), _shingles(e.question)) for e in examples}
    for name, cases in sets.items():
        for c in cases:
            ct, cs = _tokens(c.question), _shingles(c.question)
            for tid, (tt, ts) in train_tok.items():
                tj, sj = jaccard(ct, tt), jaccard(cs, ts)
                if tj == 1.0 or sj >= 0.98:
                    if name in gated:
                        result.exact_leaks.append(
                            Overlap(eval_id=c.id, train_id=tid, token_jaccard=tj, char5_jaccard=sj)
                        )
                    else:
                        result.warnings.append(
                            f"{name}/{c.id} is a near-exact copy of training {tid}"
                        )
                elif max(tj, sj) >= near_threshold:
                    result.near_duplicates.append(
                        Overlap(eval_id=c.id, train_id=tid, token_jaccard=tj, char5_jaccard=sj)
                    )
    names = list(sets)
    for i, a in enumerate(names):
        qa = {c.question.casefold() for c in sets[a]}
        for b in names[i + 1 :]:
            for c in sets[b]:
                if c.question.casefold() in qa:
                    result.cross_eval_overlap.append(f"{a}<->{b}: {c.id}")
    return result
