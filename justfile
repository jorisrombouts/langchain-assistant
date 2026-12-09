# Thin wrappers around `uv run`; each recipe shows the exact command it runs.

default: check

# Lint, format check, type check and tests: the same steps CI runs.
check: lint types test

lint:
    uv run ruff check .
    uv run ruff format --check .

types:
    uv run ty check

test:
    uv run pytest

# Apply ruff fixes and formatting locally.
fix:
    uv run ruff check --fix .
    uv run ruff format .

# Retrieval gate (no API keys): build the BM25 index if needed, score BM25 on dev, and exit 1
# if Recall@8 or Coverage@8 fell below evals/baselines/bm25_dev.json.
eval-retrieval:
    uv run langchain-assistant ingest --only bm25
    uv run python -m evals.run_retrieval_eval --split dev --retriever bm25 --check-baseline evals/baselines/bm25_dev.json

# Answer eval of the gated setup on dev (real API calls, ~$1); local only, not in CI.
eval:
    uv run python -m evals.run_answer_eval --gate
