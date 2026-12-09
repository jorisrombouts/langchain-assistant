"""Retrieval metrics on small hand-checked examples."""

import math

import pytest

from evals.metrics import coverage_at_k, ndcg_at_k, recall_at_k, reciprocal_rank

RANKED = ["a", "x", "b", "y", "c"]
RELEVANT = {"a", "b", "c", "d"}


def test_recall_counts_relevant_chunks_in_the_top_k() -> None:
    assert recall_at_k(RANKED, RELEVANT, k=3) == 2 / 4
    assert recall_at_k(RANKED, RELEVANT, k=5) == 3 / 4


def test_coverage_counts_nuggets_with_any_support_in_the_top_k() -> None:
    nuggets = [{"a"}, {"c", "d"}, {"z"}]

    assert coverage_at_k(RANKED, nuggets, k=2) == pytest.approx(1 / 3)
    assert coverage_at_k(RANKED, nuggets, k=5) == pytest.approx(2 / 3)


def test_reciprocal_rank_uses_the_first_relevant_hit() -> None:
    assert reciprocal_rank(["x", "y", "b"], RELEVANT) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y"], RELEVANT) == 0.0


def test_ndcg_is_one_for_a_perfect_ranking_and_lower_otherwise() -> None:
    assert ndcg_at_k(["a", "b"], {"a", "b"}, k=10) == pytest.approx(1.0)

    expected = (1 / math.log2(3)) / (1 + 1 / math.log2(3))  # one hit at rank 2 of 2 relevant
    assert ndcg_at_k(["x", "a"], {"a", "b"}, k=10) == pytest.approx(expected)
