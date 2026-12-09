"""Query and Nugget models, loading from the pinned snapshot, and the dev/test split.

Evaluation data only: this is the one module that reads the queries.
"""

import random
from pathlib import Path
from typing import Any, Literal

from datasets import load_dataset
from pydantic import BaseModel

from langchain_assistant.settings import Settings

SPLIT_DIR = Path(__file__).parent / "datasets"
Split = Literal["dev", "test"]


class Nugget(BaseModel):
    """One fact a good answer should contain, with the chunks judged to support it or not."""

    nugget_id: str
    text: str
    relevant_ids: list[str]
    non_relevant_ids: list[str]


class Query(BaseModel):
    """One Stack Overflow question with its reference answer and nuggets."""

    query_id: str
    title: str
    body: str
    reference_answer: str
    nuggets: list[Nugget]

    @property
    def relevant_ids(self) -> set[str]:
        """Chunks labelled relevant for any nugget."""
        return {chunk_id for nugget in self.nuggets for chunk_id in nugget.relevant_ids}


def to_query(row: dict[str, Any]) -> Query:
    """Map one dataset row to a Query; the dataset's field names stay in this function."""
    nuggets = [
        Nugget(
            nugget_id=nugget["_id"],
            text=nugget["text"],
            relevant_ids=nugget["relevant_corpus_ids"],
            non_relevant_ids=nugget["non_relevant_corpus_ids"],
        )
        for nugget in row["nuggets"]
    ]
    return Query(
        query_id=row["query_id"],
        title=row["query_title"],
        body=row["query_text"],
        reference_answer=row["answer_text"],
        nuggets=nuggets,
    )


def load_queries(settings: Settings) -> list[Query]:
    """All 203 queries from the pinned snapshot, in dataset order."""
    rows = load_dataset(
        settings.queries_dataset,
        settings.dataset_config,
        split="test",  # the dataset's only split; our own dev/test split is below
        revision=settings.queries_revision,
    )
    return [to_query(dict(row)) for row in rows]


def split_ids(query_ids: list[str], n_dev: int, seed: int) -> tuple[list[str], list[str]]:
    """Seeded shuffle into (dev, test). Sorting first makes it independent of input order."""
    shuffled = sorted(query_ids)
    random.Random(seed).shuffle(shuffled)
    return sorted(shuffled[:n_dev]), sorted(shuffled[n_dev:])


def load_split_ids(split: Split) -> list[str]:
    """Query IDs of a split, from the committed ID file."""
    text = (SPLIT_DIR / f"{split}_ids.txt").read_text()
    return [line for line in text.splitlines() if line]


def load_split(settings: Settings, split: Split) -> list[Query]:
    """The queries of one split, in the order of its ID file."""
    by_id = {query.query_id: query for query in load_queries(settings)}
    return [by_id[query_id] for query_id in load_split_ids(split)]
