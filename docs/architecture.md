# Architecture

Status: M7. Updated in each milestone that changes the structure. Results are in
[REPORT.md](../REPORT.md), decisions in [DECISIONS.md](../DECISIONS.md).

## System overview

Two paths share the stored indexes: **ingest** builds them once, **question** reads them.

```mermaid
flowchart LR
    subgraph Ingest["Ingest path: langchain-assistant ingest [--only bm25|embed]"]
        HF[(Hugging Face snapshot<br/>pinned revision)] --> Load[Load chunks<br/>drop duplicate IDs, keep first]
        Load --> BM25Build[Build BM25 index]
        Load --> Skip[Skip IDs already<br/>in the collection]
        Skip --> Embed[Embed with OpenAI<br/>batched by tokens]
        BM25Build --> BM25Idx[(BM25 index + chunk records<br/>+ manifest, data/bm25/)]
        Embed --> Chroma[(Chroma collection<br/>stamped: model, dimension, revision<br/>data/chroma/)]
    end

    subgraph Question["Question path: langchain-assistant chat [--retriever bm25|dense|hybrid]"]
        CLI[CLI] --> Graph[LangGraph flow]
        Graph --> Scope[check_scope<br/>Claude Haiku]
        Scope -->|in scope| Retrieve[retrieve]
        Scope -->|clearly off-topic| Out
        Retrieve --> Generate[generate<br/>Claude Haiku]
        Generate --> Verify[verify_citations]
        Verify --> Out[Answer + sources, or<br/>insufficient_context / out_of_scope]
        Graph --> RunLog[(JSONL run log<br/>data/run_log.jsonl)]
        Graph -.->|only when keys are set| Langfuse[(Langfuse)]
    end

    BM25Idx --> Retrieve
    Chroma --> Retrieve
```

## Retrieval variants

One `Retriever` Protocol, three implementations; `Settings.retriever` picks one in `wiring.py`.

```mermaid
flowchart LR
    Q[Question] --> BM25[BM25Retriever<br/>keyword match]
    Q --> Dense[DenseRetriever<br/>embed query, nearest vectors]
    BM25 -->|top 50| RRF[rrf_fuse<br/>sum of 1 / 60 + rank]
    Dense -->|top 50| RRF
    RRF --> Hybrid[HybridRetriever<br/>top k]
```

## Answer flow

`build_graph` in `graph.py`: four nodes, no tools, no loops. The only branch is the early exit
for clearly off-topic questions. The answer model sees only the retrieved chunks, numbered
inside `<source>` tags.

```mermaid
flowchart TD
    Q[question] --> S{check_scope<br/>Haiku: in_scope, reason}
    S -->|clearly off-topic| O[out_of_scope<br/>fixed message, no retrieval]
    S -->|in scope, or the check failed| R[retrieve<br/>top k chunks]
    R --> G[generate<br/>Haiku, structured output<br/>status, answer with n markers, citations]
    G --> V{verify_citations}
    V -->|model said insufficient_context| D1[insufficient_context<br/>model's reason, no citations]
    V -->|drop citations with unknown n<br/>or a quote not in chunk n| C{any valid<br/>citation left?}
    C -->|no| D2[insufficient_context, downgraded<br/>fixed message]
    C -->|yes| A[answered<br/>markers of dropped citations removed]
```

## Evaluation flow

All evaluation code and data live in `evals/`; `src/` never reads the queries.

```mermaid
flowchart LR
    Split[(dev / test split IDs<br/>+ pinned queries)] --> RE[run_retrieval_eval<br/>Recall, Coverage, MRR, nDCG]
    RE --> RB{bm25 baseline gate<br/>CI}
    Split --> AE[run_answer_eval<br/>assistant on every question]
    Extra[(unanswerable.jsonl<br/>off_topic.jsonl)] --> AE
    AE --> Code[code checks<br/>status, dropped citations,<br/>cited chunks relevant, latency, cost]
    AE --> J[judges, other vendor<br/>nugget: fact in answer?<br/>citation: chunk supports sentence?]
    J --> V[validate_judges<br/>30 human labels vs judge]
    Code --> R[(results/answers_*.json)]
    J --> R
    R --> Gate{just eval<br/>thresholds.yaml<br/>local only}
```

## Module map and reading order

Read top to bottom.

| # | Module | Job |
|---|---|---|
| 1 | `src/langchain_assistant/settings.py` | Typed `Settings`, read from env and `.env`; `load_prompt` for `prompts/*.yaml` |
| 2 | `src/langchain_assistant/cli.py` | `langchain-assistant ingest` and `chat`; `render` prints answer, status, sources, cost line |
| 3 | `src/langchain_assistant/interfaces.py` | `Retriever` and `Embedder` Protocols, `RetrievedChunk` |
| 4 | `src/langchain_assistant/data.py` | `Chunk` model, corpus loading from the pinned snapshot, duplicate IDs dropped (first wins) |
| 5 | `src/langchain_assistant/embedding.py` | `OpenAIEmbedder`: token-exact truncation, SDK timeout and retries |
| 6 | `src/langchain_assistant/ingest.py` | BM25 build (no-op when the manifest matches), collection stamp check, resumable embedding job |
| 7 | `src/langchain_assistant/retrieval.py` | `BM25Retriever`, `DenseRetriever`, `HybridRetriever` and `rrf_fuse` |
| 8 | `src/langchain_assistant/citations.py` | `Answer` (model output), `AssistantAnswer` (what the user sees), `verify_citations` |
| 9 | `src/langchain_assistant/graph.py` | Four-node LangGraph flow with the scope check, prompt messages with `<source>` tags |
| 10 | `src/langchain_assistant/wiring.py` | `build_embedder`, `open_vector_collection` (stamp check), `build_retriever`, `build_chat_model`, `build_assistant` |
| 11 | `src/langchain_assistant/observability.py` | `run_question` (per-node timing, expected errors caught), `RunRecord`, run log, optional Langfuse |
| 12 | `evals/queries.py` | `Query`/`Nugget` models, query loading, dev/test split; the only code that reads queries |
| 13 | `evals/metrics.py` | Recall@k, Coverage@k, MRR, nDCG@10 as pure functions |
| 14 | `evals/run_retrieval_eval.py` | Scores one retriever on a split, writes `results/`, optional baseline gate |
| 15 | `evals/judges.py` | Nugget and citation judges (binary, reason first) on the judge model |
| 16 | `evals/answer_checks.py` | Code-only checks: sentence split, claim for `[n]`, percentiles |
| 17 | `evals/run_answer_eval.py` | Assistant + judges on a split or extra set, summary to `results/`, `--gate` |
| 18 | `evals/validate_judges.py` | Blind human labels on 30 sampled verdicts, agreement report, `rejudge` after a judge prompt change |

`evals/` and `scripts/` sit outside the installed package; run scripts from the repo root as
modules (`uv run python -m scripts.<name>`). `scripts/` holds one-off tools: `check_models`
(M0 manual model check), `make_split` and `explore_dataset` (M1).
