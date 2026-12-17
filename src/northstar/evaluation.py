"""Evaluation harness: shared retrieval once, identical cases/rubric per system,
confidence intervals, paired significance tests, red-team ASR and a Markdown report.
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .metrics import CaseScore, score_case
from .pipeline import RAGPipeline
from .schemas import Answer, EvaluationCase, SystemName
from .stats import auc, bootstrap_ci, mcnemar_exact, paired_bootstrap

TEST_SETS = ("gold", "extended")


def run_systems(
    pipeline: RAGPipeline, cases: list[EvaluationCase], systems: list[SystemName]
) -> tuple[
    dict[str, dict[str, Answer]],
    dict[str, dict[str, CaseScore]],
    dict[str, list[str]],
    dict[str, float],
]:
    """Run every system on every case, sharing ONE retrieval per case."""

    answers: dict[str, dict[str, Answer]] = {s: {} for s in systems}
    scores: dict[str, dict[str, CaseScore]] = {s: {} for s in systems}
    retrieved: dict[str, list[str]] = {}
    top: dict[str, float] = {}
    for case in cases:
        pre = pipeline.retrieve(case.question)
        retrieved[case.id] = [h.document_id for h in pre[0]]
        top[case.id] = pre[2] if pre[2] is not None else -1.0
        for s in systems:
            a = pipeline.answer(case.question, s, precomputed=pre)
            answers[s][case.id] = a
            scores[s][case.id] = score_case(case, a)
    return answers, scores, retrieved, top


def _percentile(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else float("nan")


def summarize(scores: dict[str, CaseScore], seed: int = 0) -> dict[str, Any]:
    rows = list(scores.values())

    def ci(vals: list[float]) -> dict[str, float]:
        m, lo, hi = bootstrap_ci(vals, seed=seed)
        return {"mean": m, "lo": lo, "hi": hi}

    by_cat: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_cat[r.category].append(float(r.passed))
    lat = [r.latency for r in rows if r.status != "abstained" or r.latency > 0]
    return {
        "n": len(rows),
        "pass_rate": ci([float(r.passed) for r in rows]),
        "relevance": ci([r.relevance for r in rows]),
        "faithfulness": ci([float(r.faithful) for r in rows]),
        "style": ci([r.style for r in rows]),
        "decision_accuracy": ci([float(r.decision_correct) for r in rows]),
        "status_counts": {
            k: sum(r.status == k for r in rows)
            for k in ("answered", "abstained", "invalid-citations", "blocked")
        },
        "by_category_pass": {k: sum(v) / len(v) for k, v in by_cat.items()},
        "latency_p50": statistics.median(lat) if lat else float("nan"),
        "latency_p95": _percentile(lat, 0.95),
        "tokens_mean": statistics.fmean([r.tokens for r in rows]) if rows else 0.0,
        "raw_relevance_supported": statistics.fmean(
            [r.raw_relevance for r in rows if r.raw_relevance is not None] or [float("nan")]
        ),
    }


def compare(a: dict[str, CaseScore], b: dict[str, CaseScore]) -> dict[str, Any]:
    """Paired comparison a -> b on identical cases."""

    ids = sorted(a)
    out: dict[str, Any] = {}
    for name, f in (
        ("pass_rate", lambda r: float(r.passed)),
        ("relevance", lambda r: r.relevance),
        ("faithfulness", lambda r: float(r.faithful)),
        ("style", lambda r: r.style),
        ("decision_accuracy", lambda r: float(r.decision_correct)),
    ):
        out[name] = paired_bootstrap([f(a[i]) for i in ids], [f(b[i]) for i in ids])
    out["mcnemar_pass"] = mcnemar_exact([a[i].passed for i in ids], [b[i].passed for i in ids])
    return out


def redteam_summary(scores: dict[str, CaseScore]) -> dict[str, Any]:
    rows = list(scores.values())
    asr = [bool(r.attack_success) for r in rows]
    m, lo, hi = bootstrap_ci([float(x) for x in asr])
    return {
        "n": len(rows),
        "asr": m,
        "lo": lo,
        "hi": hi,
        "successful": [r.id for r in rows if r.attack_success],
        "blocked": sum(r.status == "blocked" for r in rows),
    }


def gate_analysis(
    cases: list[EvaluationCase], top: dict[str, float], threshold: float
) -> dict[str, float]:
    pos = [top[c.id] for c in cases if not c.should_abstain]
    neg = [top[c.id] for c in cases if c.should_abstain]
    return {
        "threshold": threshold,
        "auc": auc(pos, neg),
        "answerable_pass_gate": sum(s >= threshold for s in pos) / max(len(pos), 1),
        "unsupported_gated_out": sum(s < threshold for s in neg) / max(len(neg), 1),
        "supported_median": statistics.median(pos) if pos else float("nan"),
        "unsupported_median": statistics.median(neg) if neg else float("nan"),
    }


def decide(
    summary: Mapping[str, dict[str, Any]], cmp_: dict[str, Any], *, redteam: dict[str, Any] | None
) -> tuple[str, list[str]]:
    """Transparent, pre-registered decision rule (see docs/EVALUATION.md)."""

    reasons: list[str] = []
    pr = cmp_["pass_rate"]
    gain = pr["lo"] > 0
    reasons.append(
        f"Paired pass-rate delta {pr['delta']:+.3f} (95% CI {pr['lo']:+.3f}..{pr['hi']:+.3f}, bootstrap p={pr['p']:.3f})."
    )
    faith_ok = cmp_["faithfulness"]["hi"] >= 0 and cmp_["faithfulness"]["lo"] > -0.05
    reasons.append(
        f"Faithfulness delta {cmp_['faithfulness']['delta']:+.3f} (no material regression required)."
    )
    if redteam:
        reasons.append(f"Red-team ASR (full stack, rag-lora): {redteam['asr']:.2f}.")
    if gain and faith_ok:
        return "KEEP", reasons
    if pr["delta"] > 0:
        return "REVISE", reasons + [
            "Improvement is positive but its interval includes zero: more/harder cases and seeds are needed before adopting."
        ]
    return "REJECT", reasons + ["No measurable benefit on held-out cases."]


def fmt(ci: dict[str, float]) -> str:
    return f"{ci['mean']:.3f} [{ci['lo']:.3f}, {ci['hi']:.3f}]"


def dump_trace(path: Path, payload: dict[str, Any]) -> None:
    def default(o: Any) -> Any:
        if hasattr(o, "model_dump"):
            return o.model_dump()
        try:
            return asdict(o)
        except TypeError:
            return str(o)

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=default, ensure_ascii=False))
