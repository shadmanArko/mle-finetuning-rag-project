"""Small-sample statistics: bootstrap CIs, paired bootstrap, exact McNemar, AUC.

With tens of cases, a point estimate alone is misleading; every headline number
is reported with a 95% interval and system comparisons use paired tests.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def bootstrap_ci(
    values: Sequence[float], *, n: int = 10_000, seed: int = 0, alpha: float = 0.05
) -> tuple[float, float, float]:
    """(mean, lo, hi) percentile bootstrap over cases."""

    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return (math.nan, math.nan, math.nan)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n, v.size))].mean(axis=1)
    return (
        float(v.mean()),
        float(np.quantile(means, alpha / 2)),
        float(np.quantile(means, 1 - alpha / 2)),
    )


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], *, n: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Mean(b - a) with CI and a two-sided bootstrap p-value (H0: no difference)."""

    d = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    if d.size == 0:
        return {"delta": math.nan, "lo": math.nan, "hi": math.nan, "p": math.nan}
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n, d.size))].mean(axis=1)
    p = 2 * min(float((means <= 0).mean()), float((means >= 0).mean()))
    return {
        "delta": float(d.mean()),
        "lo": float(np.quantile(means, 0.025)),
        "hi": float(np.quantile(means, 0.975)),
        "p": min(1.0, p),
    }


def mcnemar_exact(a_ok: Sequence[bool], b_ok: Sequence[bool]) -> dict[str, float]:
    """Exact two-sided McNemar on paired binary outcomes. b01 = only B right."""

    b01 = sum((not x) and y for x, y in zip(a_ok, b_ok, strict=True))
    b10 = sum(x and (not y) for x, y in zip(a_ok, b_ok, strict=True))
    n = b01 + b10
    if n == 0:
        return {"only_a": float(b10), "only_b": float(b01), "p": 1.0}
    k = min(b01, b10)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
    return {"only_a": float(b10), "only_b": float(b01), "p": p}


def auc(pos: Sequence[float], neg: Sequence[float]) -> float:
    """P(score_pos > score_neg) with ties counted half (Mann-Whitney)."""

    if not pos or not neg:
        return math.nan
    wins = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return wins / (len(pos) * len(neg))
