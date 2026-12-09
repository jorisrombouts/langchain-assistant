"""Builds the configured parts from Settings. The one place implementations are chosen."""

import chromadb
from chromadb.api.models.Collection import Collection

from langchain_assistant.embedding import OpenAIEmbedder
from langchain_assistant.ingest import index_stamp, open_collection
from langchain_assistant.interfaces import Embedder, Retriever
from langchain_assistant.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from langchain_assistant.settings import Settings


def build_embedder(settings: Settings) -> Embedder:
    if settings.openai_api_key is None:
        raise SystemExit("OPENAI_API_KEY is not set; embeddings need it.")
    return OpenAIEmbedder(
        model=settings.embedding_model,
        dimension=settings.embedding_dimension,
        api_key=settings.openai_api_key.get_secret_value(),
        timeout_s=settings.request_timeout_s,
        max_retries=settings.max_retries,
    )


def open_vector_collection(settings: Settings, embedder: Embedder, create: bool) -> Collection:
    """The Chroma collection for this index version; refuses one built with other settings."""
    client = chromadb.PersistentClient(path=settings.chroma_dir)
    stamp = index_stamp(embedder, settings.corpus_revision)
    return open_collection(client, settings.index_version, stamp, create=create)


def build_retriever(settings: Settings) -> Retriever:
    if settings.retriever == "bm25":
        return BM25Retriever(settings.bm25_dir)
    embedder = build_embedder(settings)
    dense = DenseRetriever(open_vector_collection(settings, embedder, create=False), embedder)
    if settings.retriever == "dense":
        return dense
    return HybridRetriever([BM25Retriever(settings.bm25_dir), dense])
