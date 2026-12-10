# langchain-assistant

Answers LangChain questions from a fixed corpus of code and docs (FreshStack), with citations
that are checked in code.

- Results: [REPORT.md](REPORT.md)
- Decisions, limitations, next steps: [DECISIONS.md](DECISIONS.md)
- Code walkthrough and diagrams: [docs/architecture.md](docs/architecture.md)
- Dataset facts behind the design: [docs/dataset.md](docs/dataset.md)
- Scope and milestones: [PLAN.md](PLAN.md)

## Quickstart

**Prerequisites:** Python 3.12, [uv](https://docs.astral.sh/uv/), optionally
[just](https://github.com/casey/just).

```bash
git clone https://github.com/jorisrombouts/langchain-assistant && cd langchain-assistant
uv sync --locked
cp .env.example .env   # fill in the keys
```

| Key | Needed for |
|---|---|
| `ANTHROPIC_API_KEY` | `chat` and the answer evals |
| `OPENAI_API_KEY` | Embeddings (dense and hybrid search) and the eval judge. Not needed for `chat --retriever bm25` |

**Build the indexes:**

| Command | Needs | Measured time | Cost |
|---|---|---|---|
| `uv run langchain-assistant ingest --only bm25` | No key | About 1 min (dataset download first time) | Free |
| `uv run langchain-assistant ingest --only embed` | OpenAI key | About 60 min (rate limit: 1M tokens/min) | About $1.05 (52.5M tokens) |

The embedding job is resumable: rerun it after an interruption and it skips what is stored.

**Ask questions:**

```bash
uv run langchain-assistant chat --retriever bm25
```

The default retriever is hybrid (chosen in [REPORT.md](REPORT.md#answers-and-citations)); it
and `--retriever dense` need the embedding index and the OpenAI key. Type `exit` to quit.
Every question is appended to `data/run_log.jsonl` (latency, tokens, cost, cited chunk IDs).

## Approach

A four-step LangGraph flow: check scope, retrieve, generate, verify citations. Diagrams and
the module reading order: [docs/architecture.md](docs/architecture.md).

## Checks

| Command | What it does | Needs |
|---|---|---|
| `just check` (or `uv run ruff check . && uv run ty check && uv run pytest`) | Lint, types, tests (no network) | Nothing |
| `just eval-retrieval` | BM25 retrieval on dev against the stored baseline (the CI gate) | Nothing |
| `just eval` | Answer eval of the chosen setup on dev, against `evals/thresholds.yaml` | Both keys, embedding index, about $0.70 |

## Reproduce the results

Each results section of [REPORT.md](REPORT.md) lists the command that produced it. All write to
`results/`. Keys needed: see the table under Quickstart.
