"""Retrievers behind the Retriever Protocol. BM25 now; dense and hybrid when embeddings exist."""

import json
from pathlib import Path

import bm25s

from langchain_assistant.ingest import tokenize
from langchain_assistant.interfaces import RetrievedChunk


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
