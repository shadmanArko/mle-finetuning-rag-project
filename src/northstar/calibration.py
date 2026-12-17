"""Evidence-threshold calibration on the DEV set only (never the test sets)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .pipeline import RAGPipeline
from .schemas import EvaluationCase
from .stats import auc

MIN_RECALL = 0.80


@dataclass
class ThresholdPoint:
    threshold: float
    answerable_recall: float  # supported questions that pass the gate
    unsupported_reject: float  # unsupported questions correctly gated out
    balanced_accuracy: float


def calibrate(pipeline: RAGPipeline, dev: list[EvaluationCase]) -> dict[str, object]:
    scores: dict[str, float] = {}
    for c in dev:
        hits = pipeline.retriever.search(c.question)
        scores[c.id] = max((h.score for h in hits), default=-1.0)
    pos = [scores[c.id] for c in dev if not c.should_abstain]
    neg = [scores[c.id] for c in dev if c.should_abstain]
    grid = sorted(
        {round(x, 3) for x in [*scores.values(), 0.0]} | {i / 100 for i in range(10, 71, 5)}
    )
    points: list[ThresholdPoint] = []
    for t in grid:
        rec = sum(s >= t for s in pos) / len(pos)
        rej = sum(s < t for s in neg) / len(neg)
        points.append(ThresholdPoint(t, rec, rej, (rec + rej) / 2))
    # Cost-asymmetric rule: an invented policy answer is worse than an escalation to a human,
    # so maximise balanced accuracy while keeping answerable recall >= MIN_RECALL.
    feasible = [p for p in points if p.answerable_recall >= MIN_RECALL]
    best_ba = max(p.balanced_accuracy for p in feasible)
    plateau = [p for p in feasible if p.balanced_accuracy == best_ba]
    chosen = plateau[len(plateau) // 2].threshold
    return {
        "chosen_threshold": chosen,
        "rule": f"max balanced accuracy subject to answerable recall >= {MIN_RECALL}; midpoint of plateau",
        "dev_auc": auc(pos, neg),
        "n_answerable": len(pos),
        "n_unsupported": len(neg),
        "supported_scores": {
            "min": min(pos),
            "median": sorted(pos)[len(pos) // 2],
            "max": max(pos),
        },
        "unsupported_scores": {
            "min": min(neg),
            "median": sorted(neg)[len(neg) // 2],
            "max": max(neg),
        },
        "points": [asdict(p) for p in points],
    }


def save(result: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
