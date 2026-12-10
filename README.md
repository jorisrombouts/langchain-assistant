# langchain-assistant

Answers LangChain questions from a fixed corpus (FreshStack, LangChain config: 49,505 chunks
of code and docs), with citations that are checked in code.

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

```mermaid
flowchart LR
    Q[Question] --> S{check_scope}
    S -->|off-topic| O[out_of_scope]
    S -->|in scope| R[retrieve top 8<br/>BM25, dense or hybrid]
    R --> G[generate<br/>Haiku, structured output]
    G --> V[verify_citations<br/>quote must be in chunk n]
    V --> A[answered / insufficient_context]
```

A scope check rejects clearly off-topic questions before retrieval. The answer model gets the
top 8 chunks and must cite each claim with `[n]` and an exact quote. Code drops any citation
whose quote is not in chunk n, and an answer left with no valid citation becomes a decline.

## Checks

| Command | What it does | Needs |
|---|---|---|
| `just check` (or `uv run ruff check . && uv run ty check && uv run pytest`) | Lint, types, tests (no network) | Nothing |
| `just eval-retrieval` | BM25 retrieval on dev against the stored baseline (the CI gate) | Nothing |
| `just eval` | Answer eval of the chosen setup on dev, against `evals/thresholds.yaml` | Both keys, embedding index, about $0.70 |

## Reproduce the results

The commands behind the tables in [REPORT.md](REPORT.md). All write to `results/`; latency
and cost come from the same answer-eval files.

| Results | Command | Needs |
|---|---|---|
| Retrieval | `uv run python -m evals.run_retrieval_eval --split dev --retriever bm25` (`dense`, `hybrid`; `--split test`) | OpenAI key for dense and hybrid |
| Answers | `uv run python -m evals.run_answer_eval --split dev --retriever hybrid --prompt-version v2` (`--split test --workers 12` for the headline) | Both keys |
| Declining | `uv run python -m evals.run_answer_eval --set unanswerable --retriever hybrid --prompt-version v2` (and `--set off_topic`) | Both keys (the judge client is built but not called) |
| Judge agreement | `uv run python -m evals.validate_judges rejudge results/judge_validation_source_dev_bm25_v1.json` | OpenAI key |
