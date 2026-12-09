"""OpenAIEmbedder: the OpenAI embeddings API behind the Embedder Protocol."""

import logging
from collections.abc import Sequence

import tiktoken
from openai import OpenAI

logger = logging.getLogger(__name__)

MAX_INPUT_TOKENS = 8191  # per-input limit of the text-embedding-3 models


class OpenAIEmbedder:
    """Calls the OpenAI SDK directly; the SDK's own backoff handles retries."""

    def __init__(
        self, model: str, dimension: int, api_key: str, timeout_s: float, max_retries: int
    ) -> None:
        self.model = model
        self.dimension = dimension
        self._client = OpenAI(api_key=api_key, timeout=timeout_s, max_retries=max_retries)
        self._encoding = tiktoken.encoding_for_model(model)

    def count_tokens(self, text: str) -> int:
        return len(self._encoding.encode_ordinary(text))

    def embed(self, texts: list[str]) -> list[Sequence[float]]:
        # Token IDs are sent instead of text so truncation happens exactly at the limit.
        tokens = [self._encoding.encode_ordinary(text) for text in texts]
        truncated = sum(1 for ids in tokens if len(ids) > MAX_INPUT_TOKENS)
        if truncated:
            logger.warning("Truncated %d of %d texts to the token limit", truncated, len(texts))
        response = self._client.embeddings.create(
            model=self.model,
            input=[ids[:MAX_INPUT_TOKENS] for ids in tokens],
            dimensions=self.dimension,
        )
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]
