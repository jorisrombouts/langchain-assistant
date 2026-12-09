"""Reciprocal rank fusion on hand-computed examples."""

import pytest

from langchain_assistant.retrieval import rrf_fuse


def test_a_chunk_both_lists_rank_well_beats_one_ranked_first_by_a_single_list() -> None:
    bm25 = ["a", "x", "b"]
    dense = ["c", "b"]

    fused = dict(rrf_fuse([bm25, dense], rrf_k=60))

    assert fused["b"] == pytest.approx(1 / 63 + 1 / 62)
    assert fused["a"] == pytest.approx(1 / 61)
    best_chunk_id, _ = rrf_fuse([bm25, dense])[0]
    assert best_chunk_id == "b"


def test_ties_break_on_chunk_id() -> None:
    assert [chunk_id for chunk_id, _ in rrf_fuse([["z"], ["a"]])] == ["a", "z"]
