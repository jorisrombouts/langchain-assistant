"""The contract every Retriever must meet, run against each implementation on the fixture."""

import json
import uuid
from collections.abc import Callable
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
from langchain_assistant.interfaces import Retriever
from langchain_assistant.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from tests.fakes import FakeEmbedder

FIXTURE = Path(__file__).parent.parent / "fixtures" / "corpus.jsonl"
CHUNKS: list[Chunk] = [to_chunk(json.loads(line)) for line in FIXTURE.read_text().splitlines()]


def make_bm25(tmp_path: Path) -> Retriever:
    build_bm25_index(CHUNKS, tmp_path, corpus_revision="test")
    return BM25Retriever(tmp_path)


def make_dense(tmp_path: Path) -> Retriever:
    embedder = FakeEmbedder()
    client = chromadb.EphemeralClient()
    stamp = index_stamp(embedder, corpus_revision="test")
    collection = open_collection(client, f"test-{uuid.uuid4()}", stamp, create=True)
    embed_into_collection(CHUNKS, embedder, collection, batch_tokens=1000)
    return DenseRetriever(collection, embedder)


def make_hybrid(tmp_path: Path) -> Retriever:
    return HybridRetriever([make_bm25(tmp_path), make_dense(tmp_path)])


FACTORIES: dict[str, Callable[[Path], Retriever]] = {
    "bm25": make_bm25,
    "dense": make_dense,
    "hybrid": make_hybrid,
}


@pytest.fixture(params=sorted(FACTORIES))
def retriever(request: pytest.FixtureRequest, tmp_path: Path) -> Retriever:
    return FACTORIES[request.param](tmp_path)


def test_returns_at_most_k_unique_hits(retriever: Retriever) -> None:
    hits = retriever.search("load a JSON file with a loader", k=3)

    assert 0 < len(hits) <= 3
    assert len({hit.chunk_id for hit in hits}) == len(hits)


def test_hits_are_sorted_best_first(retriever: Retriever) -> None:
    scores = [hit.score for hit in retriever.search("device cuda cpu docker", k=5)]

    assert scores == sorted(scores, reverse=True)


def test_the_obviously_matching_chunk_ranks_first(retriever: Retriever) -> None:
    hits = retriever.search("JSONLoader jq_schema", k=5)

    assert hits[0].chunk_id == "langchain/docs/how_to/document_loader_json.mdx_0_120"


def test_hits_carry_the_chunk_text_and_url(retriever: Retriever) -> None:
    hit = retriever.search("modelName temperature", k=1)[0]
    chunk = next(c for c in CHUNKS if c.chunk_id == hit.chunk_id)

    assert (hit.text, hit.url) == (chunk.text, chunk.url)


def test_k_larger_than_the_corpus_is_allowed(retriever: Retriever) -> None:
    assert len(retriever.search("the", k=100)) <= len(CHUNKS)
