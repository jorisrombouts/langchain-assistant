"""Answer models and verify_citations: checks every citation against its chunk, in code."""

import re
from typing import Literal

from pydantic import BaseModel, Field

from langchain_assistant.interfaces import RetrievedChunk

DECLINE_MESSAGE = "The retrieved sources do not contain enough information to answer this question."
MARKER = re.compile(r"\s?\[(\d+)\]")


class Citation(BaseModel):
    source: int = Field(description="Number n of the <source> the quote comes from.")
    quote: str = Field(description="Short passage copied exactly from that source.")


class Answer(BaseModel):
    """What the answer model must return. It cannot choose `out_of_scope`; check_scope does."""

    status: Literal["answered", "insufficient_context"]
    answer: str = Field(description="The answer, with [n] markers after the claims they support.")
    citations: list[Citation]


class AssistantAnswer(BaseModel):
    """What the user sees, plus what the citation check changed."""

    status: Literal["answered", "insufficient_context", "out_of_scope"]
    answer: str
    citations: list[Citation]
    dropped_citations: int = 0
    downgraded: bool = False


def normalise(text: str) -> str:
    """Collapse all whitespace runs to one space, so line wrapping cannot fail a quote."""
    return " ".join(text.split())


def is_supported(citation: Citation, chunks: list[RetrievedChunk]) -> bool:
    """The source number exists and the quote occurs in that chunk."""
    if not 1 <= citation.source <= len(chunks):
        return False
    quote = normalise(citation.quote)
    return bool(quote) and quote in normalise(chunks[citation.source - 1].text)


def verify_citations(raw: Answer, chunks: list[RetrievedChunk]) -> AssistantAnswer:
    """Keep only checkable citations; an answer left without any becomes a decline.

    `chunks[n - 1]` is <source n> in the prompt.
    """
    if raw.status == "insufficient_context":
        return AssistantAnswer(status="insufficient_context", answer=raw.answer, citations=[])

    valid = [citation for citation in raw.citations if is_supported(citation, chunks)]
    dropped = len(raw.citations) - len(valid)
    if not valid:
        return AssistantAnswer(
            status="insufficient_context",
            answer=DECLINE_MESSAGE,
            citations=[],
            dropped_citations=dropped,
            downgraded=True,
        )

    valid_sources = {citation.source for citation in valid}
    # A marker survives only if its source number still has a valid citation.
    text = MARKER.sub(
        lambda match: match.group(0) if int(match.group(1)) in valid_sources else "",
        raw.answer,
    )
    return AssistantAnswer(
        status="answered", answer=text, citations=valid, dropped_citations=dropped
    )
