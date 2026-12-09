"""Write the seeded dev/test split of query IDs to evals/datasets/. Deterministic: a rerun
writes the same files.

Run: uv run python -m scripts.make_split
"""

from evals.queries import SPLIT_DIR, load_queries, split_ids
from langchain_assistant.settings import Settings

N_DEV = 50
SEED = 42


def main() -> None:
    query_ids = [query.query_id for query in load_queries(Settings())]
    dev, test = split_ids(query_ids, n_dev=N_DEV, seed=SEED)

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    (SPLIT_DIR / "dev_ids.txt").write_text("\n".join(dev) + "\n")
    (SPLIT_DIR / "test_ids.txt").write_text("\n".join(test) + "\n")
    print(f"dev: {len(dev)}  test: {len(test)}  seed: {SEED}  -> {SPLIT_DIR}")


if __name__ == "__main__":
    main()
