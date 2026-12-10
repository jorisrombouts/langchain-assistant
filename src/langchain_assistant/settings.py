"""Typed settings read from environment variables and `.env`, and the versioned prompt loader."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, SecretStr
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

    # Chosen on dev in M6 (REPORT.md); bm25 still works without an OpenAI key.
    retriever: Literal["bm25", "dense", "hybrid"] = "hybrid"
    # Chunks the answer model sees per question (~1,000 tokens each).
    retrieval_k: int = Field(default=8, gt=0)

    prompt_version: str = "v2"
    scope_prompt_version: str = "v1"
    nugget_judge_prompt_version: str = "v1"  # evals only
    citation_judge_prompt_version: str = "v2"  # evals only

    # Langfuse tracing is attached only when both keys are set.
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    data_dir: Path = Path("data")

    @property
    def bm25_dir(self) -> Path:
        return self.data_dir / "bm25"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def run_log_path(self) -> Path:
        return self.data_dir / "run_log.jsonl"


# USD per 1M tokens (input, output), standard tier, read 2026-12-09 from
# platform.claude.com/docs/en/about-claude/pricing (Haiku, prompts up to 100k tokens) and
# developers.openai.com/api/docs/pricing (OpenAI, short context).
PRICES_PER_MILLION: dict[str, tuple[float, float]] = {
    "claude-haiku-5-5": (0.10, 0.50),
    "gpt-6.2-sol": (2.00, 10.00),
    "gpt-6.2-astra": (8.00, 40.00),
    "text-embedding-3-small": (0.02, 0.0),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    input_price, output_price = PRICES_PER_MILLION[model]
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


# shortcut: prompts are read from the repo checkout; a packaged release would ship them as
# package data and read them with importlib.resources.
PROMPTS_DIR = Path(__file__).parents[2] / "prompts"


class Prompt(BaseModel):
    name: str
    version: str
    system: str
    user: str


def load_prompt(name: str, version: str) -> Prompt:
    """One version of `prompts/<name>.yaml`; fails loudly if the version does not exist."""
    versions = yaml.safe_load((PROMPTS_DIR / f"{name}.yaml").read_text())
    if version not in versions:
        raise ValueError(f"Prompt {name!r} has no version {version!r}; found {sorted(versions)}")
    return Prompt(name=name, version=version, **versions[version])
