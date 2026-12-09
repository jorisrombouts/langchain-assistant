"""Retrieval metrics as pure functions over a ranked list of chunk IDs and the labels.

Relevance is binary: a chunk is relevant to a question if any of its nuggets lists it.
"""

import math
from collections.abc import Sequence


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the relevant chunks found in the top k. Ceiling: k / len(relevant)."""
    return len(set(ranked[:k]) & relevant) / len(relevant)


def coverage_at_k(ranked: Sequence[str], nuggets: Sequence[set[str]], k: int) -> float:
    """Share of nuggets with at least one supporting chunk in the top k."""
    top = set(ranked[:k])
    return sum(1 for relevant in nuggets if top & relevant) / len(nuggets)


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant chunk; 0 if none was retrieved."""
    for rank, chunk_id in enumerate(ranked, start=1):
        if chunk_id in relevant:
            return 1 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Binary nDCG: rewards relevant chunks near the top, normalised by the best possible order."""
    dcg = sum(1 / math.log2(rank + 1) for rank, cid in enumerate(ranked[:k], 1) if cid in relevant)
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))
    return dcg / ideal
