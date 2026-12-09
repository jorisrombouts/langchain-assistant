"""One question through run_question: the run log record, the terminal output, and errors."""

import json
from pathlib import Path

from langchain_core.exceptions import OutputParserException

from langchain_assistant.citations import Answer, Citation
from langchain_assistant.cli import render
from langchain_assistant.data import to_chunk
from langchain_assistant.graph import ScopeCheck, build_graph
from langchain_assistant.ingest import build_bm25_index
from langchain_assistant.observability import append_run_log, langfuse_callbacks, run_question
from langchain_assistant.retrieval import BM25Retriever
from langchain_assistant.settings import Settings, load_prompt
from tests.fakes import FakeStructuredModel

FIXTURE = Path(__file__).parent.parent / "fixtures" / "corpus.jsonl"
SETTINGS = Settings(_env_file=None)
GOOD = Answer(
    status="answered",
    answer="Use JSONLoader with a jq_schema [1].",
    citations=[Citation(source=1, quote="Use JSONLoader with a jq_schema")],
)


def make_graph(tmp_path: Path, answer: Answer | Exception, in_scope: bool = True):
    chunks = [to_chunk(json.loads(line)) for line in FIXTURE.read_text().splitlines()]
    build_bm25_index(chunks, tmp_path, corpus_revision="test")
    return build_graph(
        answer_model=FakeStructuredModel(answer).runnable,
        scope_model=FakeStructuredModel(ScopeCheck(in_scope=in_scope, reason="r")).runnable,
        retriever=BM25Retriever(tmp_path),
        answer_prompt=load_prompt("answer", "v1"),
        scope_prompt=load_prompt("scope", "v1"),
        k=3,
    )


def test_an_answered_question_is_logged_with_ids_tokens_cost_and_latency(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, GOOD)

    _, record = run_question(graph, "How do I use JSONLoader?", SETTINGS, callbacks=[])

    assert record.status == "answered"
    assert record.cited_ids == ["langchain/docs/how_to/document_loader_json.mdx_0_120"]
    assert record.retrieved_ids[0] == record.cited_ids[0]
    assert list(record.node_latency_ms) == [
        "check_scope",
        "retrieve",
        "generate",
        "verify_citations",
    ]
    # The fake model reports 100 in / 20 out per call; scope and generate are two calls.
    assert record.tokens == {
        "scope": {"input_tokens": 100, "output_tokens": 20},
        "generate": {"input_tokens": 100, "output_tokens": 20},
    }
    assert record.cost_usd > 0


def test_the_terminal_shows_status_answer_numbered_sources_and_a_cost_line(tmp_path: Path) -> None:
    state, record = run_question(make_graph(tmp_path, GOOD), "JSONLoader?", SETTINGS, [])

    text = render(state, record)

    assert text.startswith("[answered]\nUse JSONLoader with a jq_schema [1].")
    assert "[1] langchain/docs/how_to/document_loader_json.mdx_0_120" in text
    assert "https://github.com/langchain-ai/langchain/blob/master/docs/how_to/" in text
    assert f"request {record.request_id}" in text


def test_an_out_of_scope_question_is_logged_without_retrieval(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, GOOD, in_scope=False)

    state, record = run_question(graph, "Should I buy bitcoin?", SETTINGS, [])

    assert record.status == "out_of_scope"
    assert record.retrieved_ids == []
    assert set(record.node_latency_ms) == {"check_scope"}
    assert render(state, record).startswith("[out_of_scope]")


def test_an_unparseable_reply_becomes_an_error_record_not_a_traceback(tmp_path: Path) -> None:
    graph = make_graph(tmp_path, OutputParserException("bad JSON"))

    state, record = run_question(graph, "JSONLoader?", SETTINGS, [])

    assert "result" not in state
    assert record.status == "error"
    assert record.error is not None and "OutputParserException" in record.error
    assert render(state, record).startswith("[error] The request failed")


def test_each_question_appends_one_json_line(tmp_path: Path) -> None:
    graph = make_graph(tmp_path / "bm25", GOOD)
    log = tmp_path / "run_log.jsonl"

    for question in ("How do I use JSONLoader?", "What is a jq_schema?"):
        append_run_log(log, run_question(graph, question, SETTINGS, [])[1])

    lines = [json.loads(line) for line in log.read_text().splitlines()]
    assert [line["status"] for line in lines] == ["answered", "answered"]
    assert lines[0]["request_id"] != lines[1]["request_id"]


def test_langfuse_is_off_without_keys() -> None:
    assert langfuse_callbacks(SETTINGS) == []
