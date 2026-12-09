"""End to end on the fixture: scope check -> BM25 -> fake answer model -> citation check."""

import json
from pathlib import Path
from typing import Any

from langchain_assistant.citations import DECLINE_MESSAGE, Answer, Citation
from langchain_assistant.data import to_chunk
from langchain_assistant.graph import OUT_OF_SCOPE_MESSAGE, ScopeCheck, build_graph
from langchain_assistant.ingest import build_bm25_index
from langchain_assistant.retrieval import BM25Retriever
from langchain_assistant.settings import load_prompt
from tests.fakes import FakeStructuredModel

FIXTURE = Path(__file__).parent.parent / "fixtures" / "corpus.jsonl"
QUESTION = "How do I load a JSON file with JSONLoader and jq_schema?"
IN_SCOPE = ScopeCheck(in_scope=True, reason="A LangChain loader question.")


def ask(
    tmp_path: Path,
    answer_model: FakeStructuredModel,
    scope_model: FakeStructuredModel | None = None,
) -> dict[str, Any]:
    chunks = [to_chunk(json.loads(line)) for line in FIXTURE.read_text().splitlines()]
    build_bm25_index(chunks, tmp_path, corpus_revision="test")
    graph = build_graph(
        answer_model=answer_model.runnable,
        scope_model=(scope_model or FakeStructuredModel(IN_SCOPE)).runnable,
        retriever=BM25Retriever(tmp_path),
        answer_prompt=load_prompt("answer", "v1"),
        scope_prompt=load_prompt("scope", "v1"),
        k=3,
    )
    return graph.invoke({"question": QUESTION})


def test_a_good_answer_comes_out_with_its_citation(tmp_path: Path) -> None:
    raw = Answer(
        status="answered",
        answer="Use JSONLoader with a jq_schema [1].",
        citations=[Citation(source=1, quote="Use JSONLoader with a jq_schema")],
    )
    answer_model = FakeStructuredModel(raw)

    state = ask(tmp_path, answer_model)

    assert state["chunks"][0].chunk_id == "langchain/docs/how_to/document_loader_json.mdx_0_120"
    assert state["result"].status == "answered"
    assert state["result"].citations == raw.citations
    assert QUESTION in str(answer_model.received[0][1].content)


def test_a_fabricated_quote_leaves_no_citation_so_the_answer_is_downgraded(
    tmp_path: Path,
) -> None:
    raw = Answer(
        status="answered",
        answer="Call JSONLoader.parse_all() [1].",
        citations=[Citation(source=1, quote="JSONLoader.parse_all() loads every file")],
    )

    result = ask(tmp_path, FakeStructuredModel(raw))["result"]

    assert (result.status, result.answer) == ("insufficient_context", DECLINE_MESSAGE)
    assert (result.dropped_citations, result.downgraded) == (1, True)


def test_a_declined_question_stays_declined(tmp_path: Path) -> None:
    raw = Answer(
        status="insufficient_context",
        answer="The sources do not say how LangSmith is priced.",
        citations=[],
    )

    result = ask(tmp_path, FakeStructuredModel(raw))["result"]

    assert result.status == "insufficient_context"
    assert result.downgraded is False


def test_an_off_topic_question_never_reaches_retrieval_or_the_answer_model(
    tmp_path: Path,
) -> None:
    answer_model = FakeStructuredModel(Answer(status="answered", answer="x", citations=[]))
    scope_model = FakeStructuredModel(ScopeCheck(in_scope=False, reason="Financial advice."))

    state = ask(tmp_path, answer_model, scope_model)

    result = state["result"]
    assert (result.status, result.answer) == ("out_of_scope", OUT_OF_SCOPE_MESSAGE)
    assert "chunks" not in state
    assert answer_model.received == []


def test_a_failed_scope_check_lets_the_question_through(tmp_path: Path) -> None:
    raw = Answer(
        status="answered",
        answer="Use JSONLoader [1].",
        citations=[Citation(source=1, quote="Use JSONLoader")],
    )
    scope_model = FakeStructuredModel(TimeoutError("scope model timed out"))

    state = ask(tmp_path, FakeStructuredModel(raw), scope_model)

    assert state["scope"].in_scope is True
    assert state["result"].status == "answered"
