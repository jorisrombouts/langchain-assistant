"""Entry point `langchain-assistant`. `ingest` builds the indexes; `chat` arrives in M5."""

import argparse
import logging

from langchain_assistant.data import load_corpus
from langchain_assistant.ingest import build_bm25_index, embed_into_collection
from langchain_assistant.settings import Settings
from langchain_assistant.wiring import build_embedder, open_vector_collection


def ingest(settings: Settings, only: str | None) -> None:
    chunks = load_corpus(settings)
    if only in (None, "bm25"):
        build_bm25_index(chunks, settings.bm25_dir, settings.corpus_revision)
    if only in (None, "embed"):
        embedder = build_embedder(settings)
        collection = open_vector_collection(settings, embedder, create=True)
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
