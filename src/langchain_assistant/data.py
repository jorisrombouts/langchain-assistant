"""The Chunk model and loading the corpus from the pinned Hugging Face snapshot."""

import logging
from collections.abc import Iterable
from pathlib import PurePosixPath
from typing import Any

from datasets import load_dataset
from pydantic import BaseModel

from langchain_assistant.settings import Settings

logger = logging.getLogger(__name__)


class Chunk(BaseModel):
    """One corpus chunk with the metadata stored next to it in every index."""

    chunk_id: str
    text: str
    repo: str
    path: str
    file_type: str
    url: str
    start_byte: int
    end_byte: int


def to_chunk(row: dict[str, Any]) -> Chunk:
    """Map one dataset row to a Chunk. Chunk ID = `repo/path_startbyte_endbyte`."""
    chunk_id: str = row["_id"]
    repo_and_path = chunk_id.rsplit("_", 2)[0]
    repo, path = repo_and_path.split("/", 1)
    return Chunk(
        chunk_id=chunk_id,
        text=row["text"],
        repo=repo,
        path=path,
        file_type=PurePosixPath(path).suffix.lower() or "(none)",
        url=row["metadata"]["url"],
        start_byte=row["metadata"]["start_byte"],
        end_byte=row["metadata"]["end_byte"],
    )


def dedupe_keep_first(chunks: Iterable[Chunk]) -> list[Chunk]:
    """One chunk per ID; the first row wins. The pinned snapshot repeats 2 IDs (docs/dataset.md)."""
    seen: set[str] = set()
    unique: list[Chunk] = []
    for chunk in chunks:
        if chunk.chunk_id not in seen:
            seen.add(chunk.chunk_id)
            unique.append(chunk)
    return unique


def load_corpus(settings: Settings) -> list[Chunk]:
    """All chunks of the pinned snapshot, duplicates removed, in dataset order."""
    rows = load_dataset(
        settings.corpus_dataset,
        settings.dataset_config,
        split="train",
        revision=settings.corpus_revision,
    )
    chunks = [to_chunk(dict(row)) for row in rows]
    unique = dedupe_keep_first(chunks)
    dropped = len(chunks) - len(unique)
    logger.info("Corpus: %d rows, %d duplicate rows dropped", len(chunks), dropped)
    return unique
