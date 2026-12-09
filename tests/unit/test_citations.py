"""verify_citations: the code check between the model's answer and what the user sees."""

from langchain_assistant.citations import (
    DECLINE_MESSAGE,
    Answer,
    Citation,
    verify_citations,
)
from langchain_assistant.interfaces import RetrievedChunk

CHUNKS = [
    RetrievedChunk(chunk_id="a", text="Use JSONLoader with a\n  jq_schema.", url="u1", score=2.0),
    RetrievedChunk(chunk_id="b", text="Set modelName, not model.", url="u2", score=1.0),
]


def test_a_good_answer_passes_unchanged() -> None:
    raw = Answer(
        status="answered",
        answer="Use JSONLoader [1]. In JS, set modelName [2].",
        citations=[
            Citation(source=1, quote="Use JSONLoader with a jq_schema"),  # wrapped in the chunk
            Citation(source=2, quote="Set modelName"),
        ],
    )

    result = verify_citations(raw, CHUNKS)

    assert result.answer == raw
    assert (result.dropped_citations, result.downgraded) == (0, False)


def test_a_fabricated_quote_is_dropped_with_its_marker() -> None:
    raw = Answer(
        status="answered",
        answer="Use JSONLoader [1]. Pass strict=True [2].",
        citations=[
            Citation(source=1, quote="Use JSONLoader"),
            Citation(source=2, quote="pass strict=True to the loader"),  # not in chunk b
        ],
    )

    result = verify_citations(raw, CHUNKS)

    assert result.answer.answer == "Use JSONLoader [1]. Pass strict=True."
    assert result.answer.citations == [Citation(source=1, quote="Use JSONLoader")]
    assert result.dropped_citations == 1


def test_an_unknown_source_number_is_dropped() -> None:
    raw = Answer(
        status="answered",
        answer="Use JSONLoader [1] [7].",
        citations=[Citation(source=1, quote="JSONLoader"), Citation(source=7, quote="x")],
    )

    assert verify_citations(raw, CHUNKS).answer.answer == "Use JSONLoader [1]."


def test_an_answer_with_no_valid_citation_is_downgraded() -> None:
    raw = Answer(
        status="answered",
        answer="Use the magic loader [1].",
        citations=[Citation(source=1, quote="magic loader")],
    )

    result = verify_citations(raw, CHUNKS)

    assert result.answer == Answer(
        status="insufficient_context", answer=DECLINE_MESSAGE, citations=[]
    )
    assert (result.dropped_citations, result.downgraded) == (1, True)


def test_a_declined_question_stays_declined_without_citations() -> None:
    raw = Answer(
        status="insufficient_context",
        answer="The sources do not cover LangSmith pricing.",
        citations=[Citation(source=1, quote="JSONLoader")],
    )

    result = verify_citations(raw, CHUNKS)

    assert result.answer.status == "insufficient_context"
    assert result.answer.answer == "The sources do not cover LangSmith pricing."
    assert result.answer.citations == []
    assert result.downgraded is False
