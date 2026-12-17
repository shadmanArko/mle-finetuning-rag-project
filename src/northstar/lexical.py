"""Dependency-free Okapi BM25 for the lexical half of hybrid retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter

_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "is",
        "are",
        "was",
        "be",
        "can",
        "may",
        "for",
        "in",
        "on",
        "at",
        "by",
        "and",
        "or",
        "it",
        "its",
        "this",
        "that",
        "with",
        "as",
        "from",
        "do",
        "does",
        "did",
        "what",
        "how",
        "when",
        "where",
        "which",
        "who",
        "why",
        "i",
        "my",
        "we",
        "our",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP]


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self._tokens = [tokenize(d) for d in docs]
        self._k1, self._b = k1, b
        self._avg = (sum(map(len, self._tokens)) / len(self._tokens)) if self._tokens else 0.0
        df: Counter[str] = Counter()
        for toks in self._tokens:
            df.update(set(toks))
        n = len(self._tokens)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self._tf = [Counter(toks) for toks in self._tokens]

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        out: list[float] = []
        for tf, toks in zip(self._tf, self._tokens, strict=True):
            norm = 1 - self._b + self._b * (len(toks) / self._avg if self._avg else 1)
            s = 0.0
            for term in q:
                f = tf.get(term, 0)
                if f:
                    s += self._idf.get(term, 0.0) * f * (self._k1 + 1) / (f + self._k1 * norm)
            out.append(s)
        return out
