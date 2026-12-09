"""Test doubles that keep tests off the network."""

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel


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


class FakeStructuredModel:
    """Stands in for a chat model after `.with_structured_output(...)`.

    Returns a fixed reply (or raises it, if it is an exception) and keeps the messages it was
    sent, so tests can read the prompt and check whether it was called at all.
    """

    def __init__(self, reply: BaseModel | Exception) -> None:
        self.reply = reply
        self.received: list[list[BaseMessage]] = []
        self.runnable = RunnableLambda(self._reply)

    def _reply(self, messages: list[BaseMessage]) -> dict[str, Any]:
        self.received.append(messages)
        if isinstance(self.reply, Exception):
            raise self.reply
        usage = UsageMetadata(input_tokens=100, output_tokens=20, total_tokens=120)
        # The shape `.with_structured_output(..., include_raw=True)` returns.
        raw = AIMessage(content="", usage_metadata=usage)
        return {"raw": raw, "parsed": self.reply, "parsing_error": None}
