"""Builds the configured parts from Settings. The one place implementations are chosen."""

from langchain_assistant.interfaces import Retriever
from langchain_assistant.retrieval import BM25Retriever
from langchain_assistant.settings import Settings


def build_retriever(settings: Settings) -> Retriever:
    if settings.retriever == "bm25":
        return BM25Retriever(settings.bm25_dir)
    raise NotImplementedError(f"Retriever {settings.retriever!r} arrives later in M3")
