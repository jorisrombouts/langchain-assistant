"""Test doubles that keep tests off the network."""

import hashlib
from collections.abc import Sequence


class FakeEmbedder:
    """Deterministic vectors from a hash of the text; records every call."""

    def __init__(self, dimension: int = 8) -> None:
        self.model = "fake-embedding"
        self.dimension = dimension
        self.calls: list[list[str]] = []

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def embed(self, texts: list[str]) -> list[Sequence[float]]:
        self.calls.append(texts)
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode()).digest()
        return [byte / 255 for byte in digest[: self.dimension]]
