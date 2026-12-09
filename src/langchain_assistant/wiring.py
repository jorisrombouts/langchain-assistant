"""Builds the configured parts from Settings. The one place implementations are chosen."""

from typing import Any

import chromadb
from chromadb.api.models.Collection import Collection
from langchain_anthropic import ChatAnthropic
from langchain_core.runnables import Runnable
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from langchain_assistant.citations import Answer
from langchain_assistant.embedding import OpenAIEmbedder
from langchain_assistant.graph import ScopeCheck, build_graph
from langchain_assistant.ingest import index_stamp, open_collection
from langchain_assistant.interfaces import Embedder, Retriever
from langchain_assistant.retrieval import BM25Retriever, DenseRetriever, HybridRetriever
from langchain_assistant.settings import Settings, load_prompt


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


def build_chat_model(settings: Settings) -> ChatAnthropic:
    """Haiku for answers and the scope check. No temperature: Haiku 5.5 rejects one (M0)."""
    if settings.anthropic_api_key is None:
        raise SystemExit("ANTHROPIC_API_KEY is not set; answering needs it.")
    return ChatAnthropic(
        model_name=settings.answer_model,
        api_key=settings.anthropic_api_key,
        max_tokens_to_sample=settings.max_output_tokens,
        default_request_timeout=settings.request_timeout_s,
        max_retries=settings.max_retries,
    )


def structured(model: ChatAnthropic, schema: type[BaseModel]) -> Runnable[Any, Any]:
    """include_raw keeps the AIMessage next to the parsed object, for its token usage."""
    return model.with_structured_output(schema, method="json_schema", include_raw=True)


def build_assistant(settings: Settings) -> CompiledStateGraph:
    model = build_chat_model(settings)
    return build_graph(
        answer_model=structured(model, Answer),
        scope_model=structured(model, ScopeCheck),
        retriever=build_retriever(settings),
        answer_prompt=load_prompt("answer", settings.prompt_version),
        scope_prompt=load_prompt("scope", settings.scope_prompt_version),
        k=settings.retrieval_k,
    )
