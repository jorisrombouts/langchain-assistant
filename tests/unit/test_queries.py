"""Query parsing and the dev/test split."""

from evals.queries import split_ids, to_query

ROW = {
    "query_id": "1",
    "query_title": "How do I load JSON?",
    "query_text": "I have a JSON file ...",
    "answer_id": "2",
    "answer_text": "Use the JSON loader.",
    "metadata": {"date": "2023-06-18", "tags": ["langchain"]},
    "nuggets": [
        {
            "_id": "1_0",
            "text": "Use JSONLoader.",
            "relevant_corpus_ids": ["repo/a.py_0_10", "repo/b.py_0_10"],
            "non_relevant_corpus_ids": ["repo/c.py_0_10"],
        },
        {
            "_id": "1_1",
            "text": "Set jq_schema.",
            "relevant_corpus_ids": ["repo/a.py_0_10"],
            "non_relevant_corpus_ids": [],
        },
    ],
}


def test_to_query_maps_dataset_fields() -> None:
    query = to_query(ROW)

    assert query.title == "How do I load JSON?"
    assert query.nuggets[0].relevant_ids == ["repo/a.py_0_10", "repo/b.py_0_10"]
    assert query.relevant_ids == {"repo/a.py_0_10", "repo/b.py_0_10"}


def test_split_is_disjoint_complete_and_sized() -> None:
    ids = [str(n) for n in range(203)]
    dev, test = split_ids(ids, n_dev=50, seed=42)

    assert len(dev) == 50
    assert len(test) == 153
    assert set(dev).isdisjoint(test)
    assert set(dev) | set(test) == set(ids)


def test_split_does_not_depend_on_input_order() -> None:
    ids = [str(n) for n in range(203)]

    assert split_ids(ids, 50, seed=42) == split_ids(list(reversed(ids)), 50, seed=42)
