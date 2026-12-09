"""Protocols for the swappable parts: Retriever and Embedder, plus RetrievedChunk."""

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel


class RetrievedChunk(BaseModel):
    """One search hit. `score` is only comparable within one retriever."""

    chunk_id: str
    text: str
    url: str
    score: float


class Retriever(Protocol):
    """Search over the corpus. Implementations: BM25Retriever (dense and hybrid follow in M3)."""

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        """At most k hits, best first, no duplicate IDs."""
        ...


class Embedder(Protocol):
    """Turns texts into vectors. Implementations: OpenAIEmbedder, and FakeEmbedder in tests."""

    model: str
    dimension: int

    def count_tokens(self, text: str) -> int: ...

    def embed(self, texts: list[str]) -> list[Sequence[float]]:
        """One vector per text, in input order. Texts over the model's limit are truncated."""
        ...
