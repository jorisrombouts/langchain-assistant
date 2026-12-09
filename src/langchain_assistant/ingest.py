"""Build the two indexes: BM25 on disk, and embeddings in Chroma. Both are safe to rerun."""

import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import bm25s
from chromadb.api import ClientAPI
from chromadb.api.models.Collection import Collection
from chromadb.errors import NotFoundError

from langchain_assistant.data import Chunk
from langchain_assistant.embedding import MAX_INPUT_TOKENS
from langchain_assistant.interfaces import Embedder

logger = logging.getLogger(__name__)

TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")
MAX_INPUTS_PER_REQUEST = 2048  # OpenAI embeddings API limit on inputs per request


def tokenize(text: str) -> list[str]:
    """BM25 tokens: lowercase runs of letters, digits and `_`, so `chat_models` stays one token."""
    return TOKEN_PATTERN.findall(text.lower())


def build_bm25_index(chunks: list[Chunk], index_dir: Path, corpus_revision: str) -> bool:
    """Build and save the BM25 index. Returns False, doing nothing, if the saved one matches."""
    manifest = {
        "format": 2,  # 2: chunk records saved next to the index
        "corpus_revision": corpus_revision,
        "tokenizer": TOKEN_PATTERN.pattern,
        "n_chunks": len(chunks),
    }
    manifest_path = index_dir / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) == manifest:
        logger.info("BM25 index up to date in %s, nothing to do", index_dir)
        return False

    manifest_path.unlink(missing_ok=True)
    index = bm25s.BM25()
    index.index([tokenize(chunk.text) for chunk in chunks], show_progress=False)
    # The records travel with the index, so search can return text and URL without the
    # Hugging Face snapshot; bm25s row numbers are positions in this list.
    records = [{"chunk_id": c.chunk_id, "text": c.text, "url": c.url} for c in chunks]
    index.save(str(index_dir), corpus=records, show_progress=False)
    # Written last: a build that crashed halfway has no manifest and is rebuilt.
    manifest_path.write_text(json.dumps(manifest, indent=2))
    logger.info("BM25 index built over %d chunks in %s", len(chunks), index_dir)
    return True


def index_stamp(embedder: Embedder, corpus_revision: str) -> dict[str, Any]:
    """What the vectors in a collection were made from; stored on the collection."""
    return {
        "embedding_model": embedder.model,
        "embedding_dimension": embedder.dimension,
        "corpus_revision": corpus_revision,
    }


def open_collection(
    client: ClientAPI, name: str, stamp: dict[str, Any], create: bool
) -> Collection:
    """Open (or create) the collection; refuse it if its stamp differs from `stamp`."""
    try:
        collection = client.get_collection(name, embedding_function=None)
    except NotFoundError:
        if not create:
            raise
        return client.create_collection(
            name,
            metadata=stamp,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
        )
    found = {key: (collection.metadata or {}).get(key) for key in stamp}
    if found != stamp:
        raise ValueError(
            f"Collection {name!r} was built with {found}, but settings say {stamp}. "
            "Use a new index_version or rebuild the collection."
        )
    return collection


def batch_by_tokens(
    chunks: list[Chunk], embedder: Embedder, max_tokens: int
) -> Iterator[list[Chunk]]:
    """Consecutive batches under `max_tokens` tokens and the API's input count limit."""
    batch: list[Chunk] = []
    batch_tokens = 0
    for chunk in chunks:
        tokens = min(embedder.count_tokens(chunk.text), MAX_INPUT_TOKENS)
        if batch and (batch_tokens + tokens > max_tokens or len(batch) == MAX_INPUTS_PER_REQUEST):
            yield batch
            batch, batch_tokens = [], 0
        batch.append(chunk)
        batch_tokens += tokens
    if batch:
        yield batch


def embed_into_collection(
    chunks: list[Chunk], embedder: Embedder, collection: Collection, batch_tokens: int
) -> int:
    """Embed and upsert the chunks not yet in the collection. Returns how many were embedded."""
    existing = set(collection.get(include=[])["ids"])
    todo = [chunk for chunk in chunks if chunk.chunk_id not in existing]
    logger.info("%d chunks already embedded, %d to do", len(existing), len(todo))

    done = 0
    for batch in batch_by_tokens(todo, embedder, batch_tokens):
        vectors = embedder.embed([chunk.text for chunk in batch])
        # Each batch is written before the next is embedded, so a rerun resumes from here.
        collection.upsert(
            ids=[chunk.chunk_id for chunk in batch],
            embeddings=vectors,
            documents=[chunk.text for chunk in batch],
            metadatas=[chunk.model_dump(exclude={"chunk_id", "text"}) for chunk in batch],
        )
        done += len(batch)
        logger.info("Embedded %d / %d", done, len(todo))
    return done
