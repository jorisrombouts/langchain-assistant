"""End to end: ingest the 5-chunk fixture into BM25 on disk and an in-memory Chroma collection."""

import json
import uuid
from pathlib import Path

import chromadb
import pytest

from langchain_assistant.data import Chunk, to_chunk
from langchain_assistant.ingest import (
    build_bm25_index,
    embed_into_collection,
    index_stamp,
    open_collection,
)
from tests.fakes import FakeEmbedder

FIXTURE = Path(__file__).parent.parent / "fixtures" / "corpus.jsonl"


def load_fixture() -> list[Chunk]:
    return [to_chunk(json.loads(line)) for line in FIXTURE.read_text().splitlines()]


def test_bm25_build_then_rerun_is_a_no_op(tmp_path: Path) -> None:
    chunks = load_fixture()

    assert build_bm25_index(chunks, tmp_path, corpus_revision="rev1") is True
    assert build_bm25_index(chunks, tmp_path, corpus_revision="rev1") is False
    records = [json.loads(line) for line in (tmp_path / "corpus.jsonl").read_text().splitlines()]
    assert [record["chunk_id"] for record in records] == [c.chunk_id for c in chunks]


def test_bm25_rebuilds_when_the_corpus_revision_changes(tmp_path: Path) -> None:
    chunks = load_fixture()
    build_bm25_index(chunks, tmp_path, corpus_revision="rev1")

    assert build_bm25_index(chunks, tmp_path, corpus_revision="rev2") is True


def test_embedding_rerun_embeds_nothing_and_collection_is_stamped() -> None:
    chunks = load_fixture()
    embedder = FakeEmbedder()
    client = chromadb.EphemeralClient()
    # In-memory clients share state within a process, so each test uses its own name.
    name = f"test-{uuid.uuid4()}"
    stamp = index_stamp(embedder, corpus_revision="rev1")

    collection = open_collection(client, name, stamp, create=True)
    first_run = embed_into_collection(chunks, embedder, collection, batch_tokens=20)
    second_run = embed_into_collection(chunks, embedder, collection, batch_tokens=20)

    assert (first_run, second_run) == (5, 0)
    assert collection.count() == 5
    assert open_collection(client, name, stamp, create=False).metadata == stamp
    stored = collection.get(ids=[chunks[0].chunk_id], include=["metadatas"])
    assert stored["metadatas"] == [chunks[0].model_dump(exclude={"chunk_id", "text"})]


def test_opening_a_collection_built_with_another_model_fails() -> None:
    client = chromadb.EphemeralClient()
    name = f"test-{uuid.uuid4()}"
    open_collection(client, name, index_stamp(FakeEmbedder(dimension=8), "rev1"), create=True)

    with pytest.raises(ValueError, match="was built with"):
        open_collection(client, name, index_stamp(FakeEmbedder(dimension=16), "rev1"), create=False)
