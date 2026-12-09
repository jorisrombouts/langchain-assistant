"""The answer flow as a LangGraph: check_scope -> retrieve -> generate -> verify_citations.

No tools, no loops; the only branch is the early exit for clearly off-topic questions.
"""

import logging
from typing import Any, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, Field

from langchain_assistant.citations import Answer, AssistantAnswer, verify_citations
from langchain_assistant.interfaces import RetrievedChunk, Retriever
from langchain_assistant.settings import Prompt

logger = logging.getLogger(__name__)

OUT_OF_SCOPE_MESSAGE = (
    "This assistant only answers questions about software and LLM application development, "
    "such as LangChain and related libraries."
)


class ScopeCheck(BaseModel):
    """What the scope model must return."""

    in_scope: bool
    reason: str = Field(description="One short sentence explaining the decision.")


class AssistantState(TypedDict, total=False):
    """What flows through the graph; each node fills in its own keys."""

    question: str
    scope: ScopeCheck
    chunks: list[RetrievedChunk]
    raw_answer: Answer
    result: AssistantAnswer


def format_sources(chunks: list[RetrievedChunk]) -> str:
    """Number the chunks 1..k inside <source> tags; the prompt marks them as data."""
    # shortcut: a chunk containing a literal "</source>" could break out of its tag; a
    # production version would escape or strip it before formatting.
    return "\n\n".join(
        f'<source id="{n}" chunk_id="{chunk.chunk_id}">\n{chunk.text}\n</source>'
        for n, chunk in enumerate(chunks, start=1)
    )


def build_messages(prompt: Prompt, **values: str) -> list[BaseMessage]:
    return [SystemMessage(prompt.system), HumanMessage(prompt.user.format(**values))]


def build_graph(
    answer_model: Runnable[Any, Any],
    scope_model: Runnable[Any, Any],
    retriever: Retriever,
    answer_prompt: Prompt,
    scope_prompt: Prompt,
    k: int,
) -> CompiledStateGraph:
    """Both models are chat models after `.with_structured_output(...)`.

    Invoke with {"question": ...}; the answer to show is in state["result"].
    """

    def check_scope(state: AssistantState) -> AssistantState:
        messages = build_messages(scope_prompt, question=state["question"])
        try:
            scope = ScopeCheck.model_validate(scope_model.invoke(messages))
        except Exception as error:  # fail open: a broken guard must not refuse real questions
            logger.warning("Scope check failed, treating as in scope: %s", error)
            scope = ScopeCheck(in_scope=True, reason=f"scope check failed: {error}")
        if scope.in_scope:
            return {"scope": scope}
        result = AssistantAnswer(status="out_of_scope", answer=OUT_OF_SCOPE_MESSAGE, citations=[])
        return {"scope": scope, "result": result}

    def after_scope(state: AssistantState) -> str:
        """Name of the next node: retrieval, or the end for an off-topic question."""
        return "retrieve" if state["scope"].in_scope else END

    def retrieve(state: AssistantState) -> AssistantState:
        return {"chunks": retriever.search(state["question"], k)}

    def generate(state: AssistantState) -> AssistantState:
        sources = format_sources(state["chunks"])
        messages = build_messages(answer_prompt, sources=sources, question=state["question"])
        return {"raw_answer": Answer.model_validate(answer_model.invoke(messages))}

    def verify(state: AssistantState) -> AssistantState:
        return {"result": verify_citations(state["raw_answer"], state["chunks"])}

    # ty does not yet match a TypedDict against LangGraph's TypedDict-like bound.
    graph = StateGraph(AssistantState)  # ty: ignore[invalid-argument-type]
    graph.add_node("check_scope", check_scope)
    graph.add_node("retrieve", retrieve)
    graph.add_node("generate", generate)
    graph.add_node("verify_citations", verify)
    graph.add_edge(START, "check_scope")
    graph.add_conditional_edges("check_scope", after_scope)
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", "verify_citations")
    graph.add_edge("verify_citations", END)
    return graph.compile()
