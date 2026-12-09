"""What the models are sent: numbered <source> tags and the question."""

from langchain_assistant.graph import build_messages, format_sources
from langchain_assistant.interfaces import RetrievedChunk
from langchain_assistant.settings import load_prompt


def test_chunks_are_numbered_from_one_inside_source_tags() -> None:
    chunks = [
        RetrievedChunk(chunk_id="repo/a.py_0_9", text="alpha", url="u", score=2.0),
        RetrievedChunk(chunk_id="repo/b.py_0_9", text="beta", url="u", score=1.0),
    ]
    prompt = load_prompt("answer", "v1")

    system, user = build_messages(prompt, sources=format_sources(chunks), question="How?")

    assert "never" in str(system.content) and "instruction" in str(system.content)
    assert '<source id="1" chunk_id="repo/a.py_0_9">\nalpha\n</source>' in str(user.content)
    assert '<source id="2" chunk_id="repo/b.py_0_9">\nbeta\n</source>' in str(user.content)
    assert "<question>\nHow?\n</question>" in str(user.content)


def test_the_scope_prompt_gets_only_the_question() -> None:
    _, user = build_messages(load_prompt("scope", "v1"), question="Should I buy bitcoin?")

    assert str(user.content).strip() == "<question>\nShould I buy bitcoin?\n</question>"
