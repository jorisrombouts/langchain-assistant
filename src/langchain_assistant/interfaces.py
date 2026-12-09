"""Protocols for the swappable parts. `Retriever` and `RetrievedChunk` arrive in M3."""

from collections.abc import Sequence
from typing import Protocol


class Embedder(Protocol):
    """Turns texts into vectors. Implementations: OpenAIEmbedder, and FakeEmbedder in tests."""

    model: str
    dimension: int

    def count_tokens(self, text: str) -> int: ...

    def embed(self, texts: list[str]) -> list[Sequence[float]]:
        """One vector per text, in input order. Texts over the model's limit are truncated."""
        ...
