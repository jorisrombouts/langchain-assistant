"""The Answer model and verify_citations: checks every citation against its chunk, in code."""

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
    status: Literal["answered", "insufficient_context"]
    answer: str = Field(description="The answer, with [n] markers after the claims they support.")
    citations: list[Citation]


class VerifiedAnswer(BaseModel):
    """The answer after the citation check, plus what the check changed."""

    answer: Answer
    dropped_citations: int
    downgraded: bool


def normalise(text: str) -> str:
    """Collapse all whitespace runs to one space, so line wrapping cannot fail a quote."""
    return " ".join(text.split())


def is_supported(citation: Citation, chunks: list[RetrievedChunk]) -> bool:
    """The source number exists and the quote occurs in that chunk."""
    if not 1 <= citation.source <= len(chunks):
        return False
    quote = normalise(citation.quote)
    return bool(quote) and quote in normalise(chunks[citation.source - 1].text)


def verify_citations(raw: Answer, chunks: list[RetrievedChunk]) -> VerifiedAnswer:
    """Keep only checkable citations; an answer left without any becomes a decline.

    `chunks[n - 1]` is <source n> in the prompt.
    """
    if raw.status == "insufficient_context":
        declined = raw.model_copy(update={"citations": []})
        return VerifiedAnswer(answer=declined, dropped_citations=0, downgraded=False)

    valid = [citation for citation in raw.citations if is_supported(citation, chunks)]
    dropped = len(raw.citations) - len(valid)
    if not valid:
        downgraded = Answer(status="insufficient_context", answer=DECLINE_MESSAGE, citations=[])
        return VerifiedAnswer(answer=downgraded, dropped_citations=dropped, downgraded=True)

    valid_sources = {citation.source for citation in valid}
    # A marker survives only if its source number still has a valid citation.
    text = MARKER.sub(
        lambda match: match.group(0) if int(match.group(1)) in valid_sources else "",
        raw.answer,
    )
    answer = Answer(status="answered", answer=text, citations=valid)
    return VerifiedAnswer(answer=answer, dropped_citations=dropped, downgraded=False)
