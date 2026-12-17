"""Deterministic stand-ins for tests and `--smoke` runs. Never used for reported results."""

from __future__ import annotations

import re

from .generation import Generation
from .prompts import FALLBACK_ANSWER


class ExtractiveGenerator:
    """Answers with the first sentence of the top context line, cited. Adapter flag flips verbosity."""

    has_adapter = True

    def generate(self, question: str, evidence: str, *, use_adapter: bool) -> Generation:
        if not evidence:
            return Generation(FALLBACK_ANSWER, 10, 0.001)
        m = re.match(r"\[([^\]]+)\] (.*)", evidence.splitlines()[0])
        if not m:
            return Generation(FALLBACK_ANSWER, 10, 0.001)
        first = re.split(r"(?<=[.!?])\s", m.group(2))[0]
        text = f"{first} [{m.group(1)}]" if use_adapter else first  # base omits citation
        return Generation(text, len(text.split()), 0.001)
