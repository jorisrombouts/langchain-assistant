"""Code-only answer checks and summary statistics (no LLM): pure functions, unit-tested."""

import math
import re
import statistics
from collections.abc import Sequence

SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")
MARKER = re.compile(r"\[\d+\]")


def sentences(text: str) -> list[str]:
    """Rough sentence split on end punctuation and line breaks; good enough for counting."""
    return [part.strip() for part in SENTENCE_BREAK.split(text) if part.strip()]


def claim_for(answer: str, source: int) -> str:
    """The sentences that carry marker [source]: what that citation must support."""
    return " ".join(s for s in sentences(answer) if f"[{source}]" in s)


def share_with_citation(answer: str) -> float:
    """Share of sentences that carry at least one [n] marker."""
    parts = sentences(answer)
    return sum(1 for s in parts if MARKER.search(s)) / len(parts) if parts else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile, q in (0, 100]: the value at or below which q% of values fall."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(q / 100 * len(ordered)) - 1)]


def ratio(part: float, whole: float) -> float | None:
    """part / whole, or None when there is nothing to divide by (shown as n/a)."""
    return part / whole if whole else None


def mean_or_none(values: Sequence[float]) -> float | None:
    return statistics.mean(values) if values else None
