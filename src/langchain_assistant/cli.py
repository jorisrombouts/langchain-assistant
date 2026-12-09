"""Entry point `langchain-assistant`. `ingest` builds the indexes; `chat` arrives in M5."""

import argparse
import logging

import chromadb

from langchain_assistant.data import load_corpus
from langchain_assistant.embedding import OpenAIEmbedder
from langchain_assistant.ingest import (
    build_bm25_index,
    embed_into_collection,
    index_stamp,
    open_collection,
)
from langchain_assistant.settings import Settings


def ingest(settings: Settings, only: str | None) -> None:
    chunks = load_corpus(settings)
    if only in (None, "bm25"):
        build_bm25_index(chunks, settings.bm25_dir, settings.corpus_revision)
    if only in (None, "embed"):
        if settings.openai_api_key is None:
            raise SystemExit("OPENAI_API_KEY is not set; the embedding step needs it.")
        embedder = OpenAIEmbedder(
            model=settings.embedding_model,
            dimension=settings.embedding_dimension,
            api_key=settings.openai_api_key.get_secret_value(),
            timeout_s=settings.request_timeout_s,
            max_retries=settings.max_retries,
        )
        client = chromadb.PersistentClient(path=settings.chroma_dir)
        stamp = index_stamp(embedder, settings.corpus_revision)
        collection = open_collection(client, settings.index_version, stamp, create=True)
        embed_into_collection(chunks, embedder, collection, settings.embedding_batch_tokens)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="langchain-assistant",
        description="Answer LangChain questions from a fixed corpus, with citations.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    ingest_parser = commands.add_parser("ingest", help="Build the BM25 index and the embeddings.")
    ingest_parser.add_argument(
        "--only",
        choices=["bm25", "embed"],
        help="Run one step. `--only embed` is the long job, meant for a second terminal.",
    )
    args = parser.parse_args()

    log_format = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    # INFO for our own modules only; library request logs stay at WARNING.
    logging.basicConfig(level=logging.WARNING, format=log_format)
    logging.getLogger("langchain_assistant").setLevel(logging.INFO)
    settings = Settings()
    if args.command == "ingest":
        ingest(settings, args.only)
