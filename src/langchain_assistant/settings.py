"""Typed settings read from environment variables and `.env`; the one place configuration lives."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration, validated at startup. Env var names are the field names, upper-cased."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Secrets are optional here so commands that need no API (BM25, tests) still start;
    # the code that calls an API checks for its key.
    anthropic_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None

    answer_model: str = "claude-haiku-5-5"
    judge_model: str = "gpt-6.2-sol"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536
    # Tokens per embeddings request; well under the API's per-request cap, small enough that
    # an interrupted run loses little work.
    embedding_batch_tokens: int = Field(default=100_000, gt=0)
    # Name of the Chroma collection. Bump it when the embedding model or the corpus changes.
    index_version: str = "freshstack-langchain-v1"

    # Resilience: every model and embedding client gets these, so no call can hang forever.
    request_timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    max_output_tokens: int = Field(default=2048, gt=0)

    # Pinned Hugging Face snapshots: the labels are tied to these exact chunk IDs, and the
    # vectors can always be rebuilt from the same source.
    corpus_dataset: str = "freshstack/corpus-oct-2024"
    corpus_revision: str = "069f66dc323e163b48b10d08408d282733d4393b"
    queries_dataset: str = "freshstack/queries-oct-2024"
    queries_revision: str = "023ac3a14caf9d6ebb13d01adcfb8fa05e5a9630"
    dataset_config: str = "langchain"

    retriever: Literal["bm25", "dense", "hybrid"] = "bm25"
    # Chunks the answer model sees per question (~1,000 tokens each).
    retrieval_k: int = Field(default=8, gt=0)

    data_dir: Path = Path("data")

    @property
    def bm25_dir(self) -> Path:
        return self.data_dir / "bm25"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"
