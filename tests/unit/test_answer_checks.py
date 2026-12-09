"""Code-only answer checks on small hand-made answers."""

import pytest

from evals.answer_checks import claim_for, percentile, ratio, sentences, share_with_citation

ANSWER = "Use JSONLoader [1]. Set jq_schema to '.[]' [2].\nIt returns one Document per item."


def test_sentences_split_on_end_punctuation_and_line_breaks() -> None:
    assert sentences(ANSWER) == [
        "Use JSONLoader [1].",
        "Set jq_schema to '.[]' [2].",
        "It returns one Document per item.",
    ]


def test_claim_for_returns_the_sentences_carrying_the_marker() -> None:
    assert claim_for(ANSWER, 2) == "Set jq_schema to '.[]' [2]."
    assert claim_for(ANSWER, 3) == ""


def test_share_with_citation_counts_sentences_with_any_marker() -> None:
    assert share_with_citation(ANSWER) == pytest.approx(2 / 3)


def test_percentile_uses_nearest_rank() -> None:
    values = [float(n) for n in range(1, 21)]  # 1..20

    assert percentile(values, 50) == 10.0
    assert percentile(values, 95) == 19.0


def test_ratio_is_none_when_there_is_nothing_to_divide_by() -> None:
    assert ratio(1, 4) == 0.25
    assert ratio(0, 0) is None
