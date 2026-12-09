"""Retrievers behind the Retriever Protocol: BM25, dense (Chroma) and hybrid (RRF of both)."""

import json
from pathlib import Path

import bm25s
from chromadb.api.models.Collection import Collection

from langchain_assistant.ingest import tokenize
from langchain_assistant.interfaces import Embedder, RetrievedChunk, Retriever

RRF_K = 60  # the constant from the original RRF paper; damps the weight of top ranks
HYBRID_DEPTH = 50  # candidates taken from each retriever before fusing


class BM25Retriever:
    """Keyword search over the index built by `langchain-assistant ingest --only bm25`."""

    def __init__(self, index_dir: Path) -> None:
        if not (index_dir / "manifest.json").exists():
            raise FileNotFoundError(
                f"No BM25 index in {index_dir}. Run: uv run langchain-assistant ingest --only bm25"
            )
        self._index = bm25s.BM25.load(str(index_dir), load_corpus=False, show_progress=False)
        with (index_dir / "corpus.jsonl").open() as lines:
            self._records = [json.loads(line) for line in lines]

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        k = min(k, len(self._records))
        rows, scores = self._index.retrieve([tokenize(query)], k=k, show_progress=False)
        return [
            RetrievedChunk(
                chunk_id=self._records[row]["chunk_id"],
                text=self._records[row]["text"],
                url=self._records[row]["url"],
                score=float(score),
            )
            for row, score in zip(rows[0], scores[0], strict=True)
            # bm25s pads with zero-score rows when fewer chunks match; those are not hits.
            if score > 0
        ]


class DenseRetriever:
    """Nearest neighbours of the embedded query in the Chroma collection (cosine distance)."""

    def __init__(self, collection: Collection, embedder: Embedder) -> None:
        # The caller opens the collection with open_collection, which checks its stamp.
        self._collection = collection
        self._embedder = embedder

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        k = min(k, self._collection.count())
        result = self._collection.query(
            query_embeddings=self._embedder.embed([query]),
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )
        ids = result["ids"][0]
        documents = (result["documents"] or [[]])[0]
        metadatas = (result["metadatas"] or [[]])[0]
        distances = (result["distances"] or [[]])[0]
        return [
            # Chroma's cosine distance is 1 - similarity; the score is the similarity.
            RetrievedChunk(chunk_id=cid, text=doc, url=str(meta["url"]), score=1 - dist)
            for cid, doc, meta, dist in zip(ids, documents, metadatas, distances, strict=True)
        ]


def rrf_fuse(rankings: list[list[str]], rrf_k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion: each list adds 1 / (rrf_k + rank); best total first.

    Ranks, not scores, are fused because BM25 and cosine scores are on different scales.
    """
    totals: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            totals[chunk_id] = totals.get(chunk_id, 0.0) + 1 / (rrf_k + rank)
    # Ties break on chunk ID so the order is deterministic.
    return sorted(totals.items(), key=lambda item: (-item[1], item[0]))


class HybridRetriever:
    """Runs several retrievers and fuses their rankings with RRF."""

    def __init__(self, retrievers: list[Retriever], depth: int = HYBRID_DEPTH) -> None:
        self._retrievers = retrievers
        self._depth = depth

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        hit_lists = [retriever.search(query, max(k, self._depth)) for retriever in self._retrievers]
        by_id = {hit.chunk_id: hit for hits in hit_lists for hit in hits}
        fused = rrf_fuse([[hit.chunk_id for hit in hits] for hits in hit_lists])
        top = fused[:k]
        return [by_id[chunk_id].model_copy(update={"score": score}) for chunk_id, score in top]
