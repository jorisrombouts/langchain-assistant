"""Turning dataset rows into Chunks, and removing duplicate IDs."""

from langchain_assistant.data import dedupe_keep_first, to_chunk

ROW = {
    "_id": "langchain/libs/core/chat_models/base_model.py_100_2048",
    "text": "class BaseChatModel: ...",
    "metadata": {"url": "https://github.com/x/y", "start_byte": 100, "end_byte": 2048},
}


def test_to_chunk_splits_repo_and_path_and_keeps_underscores_in_path() -> None:
    chunk = to_chunk(ROW)

    assert chunk.repo == "langchain"
    assert chunk.path == "libs/core/chat_models/base_model.py"
    assert chunk.file_type == ".py"
    assert (chunk.start_byte, chunk.end_byte) == (100, 2048)


def test_dedupe_keeps_the_first_row_per_id() -> None:
    first = to_chunk(ROW)
    second = to_chunk({**ROW, "text": "a different text"})
    other = to_chunk({**ROW, "_id": "langchain/README.md_0_10"})

    assert dedupe_keep_first([first, second, other]) == [first, other]
