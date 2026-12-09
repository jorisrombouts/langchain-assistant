"""Typed settings read from environment variables and `.env`; the one place configuration lives."""

from pathlib import Path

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

    # Resilience: every model and embedding client gets these, so no call can hang forever.
    request_timeout_s: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=3, ge=0)
    max_output_tokens: int = Field(default=2048, gt=0)

    data_dir: Path = Path("data")
