# Thin wrappers around `uv run`; each recipe shows the exact command it runs.
# Eval recipes are added with their scripts in M3 and M6.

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
