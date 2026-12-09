"""Entry point `langchain-assistant`: `ingest` builds the indexes, `chat` answers questions."""

import argparse
import logging

from langchain_assistant.data import load_corpus
from langchain_assistant.graph import AssistantState
from langchain_assistant.ingest import build_bm25_index, embed_into_collection
from langchain_assistant.observability import (
    RunRecord,
    append_run_log,
    langfuse_callbacks,
    run_question,
)
from langchain_assistant.settings import Settings
from langchain_assistant.wiring import build_assistant, build_embedder, open_vector_collection


def ingest(settings: Settings, only: str | None) -> None:
    chunks = load_corpus(settings)
    if only in (None, "bm25"):
        build_bm25_index(chunks, settings.bm25_dir, settings.corpus_revision)
    if only in (None, "embed"):
        embedder = build_embedder(settings)
        collection = open_vector_collection(settings, embedder, create=True)
        embed_into_collection(chunks, embedder, collection, settings.embedding_batch_tokens)


def render(state: AssistantState, record: RunRecord) -> str:
    """The answer, its status, the cited sources (number, chunk ID, URL) and a cost line."""
    result = state.get("result")
    if result is None:
        lines = [
            f"[error] The request failed: {record.error}",
            "Try again, or check the API keys.",
        ]
    else:
        lines = [f"[{result.status}]", result.answer]
        chunks = state.get("chunks", [])
        sources = sorted({citation.source for citation in result.citations})
        if sources:
            lines.append("\nSources:")
        for n in sources:
            lines.append(f"  [{n}] {chunks[n - 1].chunk_id}\n      {chunks[n - 1].url}")
    tokens_in = sum(counts["input_tokens"] for counts in record.tokens.values())
    tokens_out = sum(counts["output_tokens"] for counts in record.tokens.values())
    lines.append(
        f"\n{record.total_latency_ms / 1000:.1f}s | {tokens_in:,} in / {tokens_out:,} out tokens"
        f" | ${record.cost_usd:.4f} | request {record.request_id}"
    )
    return "\n".join(lines)


def chat(settings: Settings) -> None:
    graph = build_assistant(settings)
    callbacks = langfuse_callbacks(settings)
    print(f"Retriever: {settings.retriever}. Type a question, or 'exit' to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except EOFError:
            break
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        state, record = run_question(graph, question, settings, callbacks)
        append_run_log(settings.run_log_path, record)
        print(render(state, record))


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
    chat_parser = commands.add_parser("chat", help="Ask questions in the terminal.")
    chat_parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"])
    args = parser.parse_args()

    log_format = "%(asctime)s %(levelname)s %(name)s: %(message)s"
    # INFO for our own modules only; library request logs stay at WARNING.
    logging.basicConfig(level=logging.WARNING, format=log_format)
    logging.getLogger("langchain_assistant").setLevel(logging.INFO)
    settings = Settings()
    if args.command == "ingest":
        ingest(settings, args.only)
    elif args.command == "chat":
        if args.retriever:
            settings = settings.model_copy(update={"retriever": args.retriever})
        chat(settings)
