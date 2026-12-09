"""Runs one question through the graph and records it: JSONL run log, optional Langfuse."""

import subprocess
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import anthropic
import openai
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel

from langchain_assistant.citations import AssistantAnswer
from langchain_assistant.graph import AssistantState
from langchain_assistant.settings import Settings, cost_usd

# Failures the user should see as a message, not a traceback. Anything else is a bug.
EXPECTED_ERRORS = (anthropic.APIError, openai.APIError, OutputParserException)


class RunRecord(BaseModel):
    """One line of the run log. The question text is not stored (see PLAN, PII handling)."""

    request_id: str
    timestamp: str
    git_sha: str
    retriever: str
    index_version: str
    answer_prompt_version: str
    scope_prompt_version: str
    status: str  # answered / insufficient_context / out_of_scope / error
    error: str | None
    node_latency_ms: dict[str, float]
    total_latency_ms: float
    tokens: dict[str, dict[str, int]]
    cost_usd: float
    retrieved_ids: list[str]
    cited_ids: list[str]
    dropped_citations: int
    downgraded: bool


def git_sha() -> str:
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def run_question(
    graph: CompiledStateGraph, question: str, settings: Settings, callbacks: list[Any]
) -> tuple[AssistantState, RunRecord]:
    """Stream the graph node by node, timing each one. Expected API and parse errors are
    caught and recorded; the state then has no "result"."""
    state: AssistantState = {"question": question}
    latencies: dict[str, float] = {}
    error = None
    start = last = time.perf_counter()
    try:
        config = RunnableConfig(callbacks=callbacks)
        for update in graph.stream(state, config=config, stream_mode="updates"):
            now = time.perf_counter()
            for node, values in update.items():
                latencies[node] = round((now - last) * 1000, 1)
                state.update(values)
            last = now
    except EXPECTED_ERRORS as caught:
        error = f"{type(caught).__name__}: {caught}"
    total_ms = round((time.perf_counter() - start) * 1000, 1)
    record = make_record(state, state.get("result"), error, latencies, total_ms, settings)
    return state, record


def make_record(
    state: AssistantState,
    result: AssistantAnswer | None,
    error: str | None,
    latencies: dict[str, float],
    total_ms: float,
    settings: Settings,
) -> RunRecord:
    chunks = state.get("chunks", [])
    usages = {node: state.get(f"{node}_usage") for node in ("scope", "generate")}
    tokens = {node: usage.model_dump() for node, usage in usages.items() if usage is not None}
    # shortcut: the dense retriever's query-embedding call is not counted (~$0.00001 each).
    cost = sum(cost_usd(settings.answer_model, **counts) for counts in tokens.values())
    cited = sorted({c.source for c in result.citations}) if result else []
    return RunRecord(
        request_id=uuid.uuid4().hex[:12],
        timestamp=datetime.now(UTC).isoformat(timespec="seconds"),
        git_sha=git_sha(),
        retriever=settings.retriever,
        index_version=settings.index_version,
        answer_prompt_version=settings.prompt_version,
        scope_prompt_version=settings.scope_prompt_version,
        status=result.status if result else "error",
        error=error,
        node_latency_ms=latencies,
        total_latency_ms=total_ms,
        tokens=tokens,
        cost_usd=round(cost, 6),
        retrieved_ids=[chunk.chunk_id for chunk in chunks],
        cited_ids=[chunks[n - 1].chunk_id for n in cited],
        dropped_citations=result.dropped_citations if result else 0,
        downgraded=result.downgraded if result else False,
    )


def append_run_log(path: Path, record: RunRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as log:
        log.write(record.model_dump_json() + "\n")


def langfuse_callbacks(settings: Settings) -> list[Any]:
    """A Langfuse handler when both keys are set; otherwise no callbacks at all."""
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        return []
    from langfuse import Langfuse  # imported only when used, so a reviewer needs no account
    from langfuse.langchain import CallbackHandler

    Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key.get_secret_value(),
        host=settings.langfuse_host,
    )
    return [CallbackHandler(public_key=settings.langfuse_public_key)]
