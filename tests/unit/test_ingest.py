"""The BM25 tokeniser and batching by token count."""

from langchain_assistant.data import Chunk
from langchain_assistant.ingest import batch_by_tokens, tokenize
from tests.fakes import FakeEmbedder


def make_chunk(chunk_id: str, n_words: int) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=" ".join(["word"] * n_words),
        repo="r",
        path="p.py",
        file_type=".py",
        url="u",
        start_byte=0,
        end_byte=1,
    )


def test_tokenize_lowercases_and_keeps_identifiers_whole() -> None:
    assert tokenize("from langchain.chat_models import ChatOpenAI(v2)") == [
        "from",
        "langchain",
        "chat_models",
        "import",
        "chatopenai",
        "v2",
    ]


def test_batches_stay_under_the_token_budget_and_keep_order() -> None:
    chunks = [make_chunk(str(n), n_words=40) for n in range(5)]  # 40 fake tokens each

    batches = list(batch_by_tokens(chunks, FakeEmbedder(), max_tokens=100))

    assert [[c.chunk_id for c in batch] for batch in batches] == [["0", "1"], ["2", "3"], ["4"]]


def test_a_chunk_larger_than_the_budget_gets_its_own_batch() -> None:
    chunks = [make_chunk("big", n_words=500), make_chunk("small", n_words=1)]

    batches = list(batch_by_tokens(chunks, FakeEmbedder(), max_tokens=100))

    assert [len(batch) for batch in batches] == [1, 1]
