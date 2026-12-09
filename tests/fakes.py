"""Test doubles that keep tests off the network."""

import hashlib
import math
import re
from collections.abc import Sequence


class FakeEmbedder:
    """Hashed bag of words: texts that share words get similar vectors. Records every call."""

    def __init__(self, dimension: int = 64) -> None:
        self.model = "fake-embedding"
        self.dimension = dimension
        self.calls: list[list[str]] = []

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def embed(self, texts: list[str]) -> list[Sequence[float]]:
        self.calls.append(texts)
        return [self._vector(text) for text in texts]

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in re.findall(r"[a-z0-9_]+", text.lower()):
            bucket = int(hashlib.sha256(word.encode()).hexdigest(), 16) % self.dimension
            vector[bucket] += 1.0
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]
