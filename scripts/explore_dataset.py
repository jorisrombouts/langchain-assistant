"""Print the facts about the corpus, queries and labels that docs/dataset.md is written from.

Run: uv run python -m scripts.explore_dataset
"""

import statistics
from collections import Counter
from pathlib import PurePosixPath

import tiktoken
from datasets import load_dataset

from evals.queries import Query, load_queries, load_split_ids
from langchain_assistant.settings import Settings

EMBEDDING_TOKEN_LIMIT = 8191  # text-embedding-3-small input limit
TEXT_PREVIEW = 600


def repo_and_file_type(chunk_id: str) -> tuple[str, str]:
    """Chunk ID = `repo/path_startbyte_endbyte`."""
    path = chunk_id.rsplit("_", 2)[0]
    return path.split("/", 1)[0], PurePosixPath(path).suffix or "(none)"


def describe(name: str, values: list[int]) -> None:
    deciles = statistics.quantiles(values, n=10)
    print(
        f"{name}: n={len(values):,} min={min(values):,} median={statistics.median(values):,.0f}"
        f" mean={statistics.mean(values):,.0f} p90={deciles[-1]:,.0f} max={max(values):,}"
    )


def print_counter(title: str, counter: Counter[str]) -> None:
    print(f"\n{title}")
    for key, count in counter.most_common():
        print(f"  {key:<32} {count:>7,}")


def corpus_section(ids: list[str], texts: dict[str, str]) -> None:
    print("=== Corpus ===")
    duplicated = {chunk_id for chunk_id, count in Counter(ids).items() if count > 1}
    print(f"Rows: {len(ids):,}  unique chunk IDs: {len(texts):,}", end="  ")
    print(f"duplicated IDs: {len(duplicated)}")
    for chunk_id in sorted(duplicated):
        print(f"  {ids.count(chunk_id)}x {chunk_id}")
    pairs = [repo_and_file_type(chunk_id) for chunk_id in texts]
    print_counter("Chunks per repo", Counter(repo for repo, _ in pairs))
    file_types = Counter(file_type for _, file_type in pairs)
    print_counter("Chunks per file type (top 12)", Counter(dict(file_types.most_common(12))))
    print(f"  ... {len(file_types) - 12} more types")

    print("\nChunk length")
    describe("  characters", [len(text) for text in texts.values()])
    encoding = tiktoken.encoding_for_model("text-embedding-3-small")
    tokens = [len(t) for t in encoding.encode_ordinary_batch(list(texts.values()))]
    describe("  tokens    ", tokens)
    over = sum(1 for count in tokens if count > EMBEDDING_TOKEN_LIMIT)
    print(f"  over the {EMBEDDING_TOKEN_LIMIT:,}-token embedding limit: {over:,}")


def queries_section(queries: list[Query], corpus_ids: set[str]) -> None:
    print("\n=== Queries and labels ===")
    describe("Body characters per question", [len(q.body) for q in queries])
    describe("Nuggets per question", [len(q.nuggets) for q in queries])
    describe("Relevant chunks per question", [len(q.relevant_ids) for q in queries])

    nuggets = [nugget for query in queries for nugget in query.nuggets]
    labelled = {chunk_id for n in nuggets for chunk_id in n.relevant_ids + n.non_relevant_ids}
    print(f"Labelled chunk IDs missing from the corpus: {len(labelled - corpus_ids):,}")
    no_relevant = sum(1 for q in queries if not q.relevant_ids)
    print(f"Questions without any relevant chunk: {no_relevant}")
    relevant_repos = Counter(repo_and_file_type(c)[0] for q in queries for c in q.relevant_ids)
    print_counter("Relevant labels per repo", relevant_repos)


def examples_section(queries: list[Query], texts: dict[str, str]) -> None:
    print("\n=== Three dev examples ===")
    by_id = {q.query_id: q for q in queries}
    for query_id in load_split_ids("dev")[:3]:
        query = by_id[query_id]
        print(f"\n--- {query.query_id}: {query.title}")
        print(query.body[:TEXT_PREVIEW])
        for nugget in query.nuggets:
            n_relevant = len(nugget.relevant_ids)
            print(f"  nugget {nugget.nugget_id} ({n_relevant} relevant): {nugget.text}")
        chunk_id = query.nuggets[0].relevant_ids[0]
        print(f"  relevant chunk {chunk_id}:")
        print("  " + texts[chunk_id][:TEXT_PREVIEW].replace("\n", "\n  "))


def main() -> None:
    settings = Settings()
    # shortcut: the corpus is read directly here; M2 adds the package's own corpus loader.
    corpus = load_dataset(
        settings.corpus_dataset,
        settings.dataset_config,
        split="train",
        revision=settings.corpus_revision,
    )
    ids: list[str] = corpus["_id"]
    # A duplicated ID keeps its last text here; how ingest handles duplicates is decided in M2.
    texts = dict(zip(ids, corpus["text"], strict=True))
    queries = load_queries(settings)

    corpus_section(ids, texts)
    queries_section(queries, set(texts))
    examples_section(queries, texts)


if __name__ == "__main__":
    main()
