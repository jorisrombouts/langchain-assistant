# Architecture

Status: M3. Boxes marked *(planned)* do not exist yet; this file is updated in each
milestone that changes the structure.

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

    subgraph Question["Question path: langchain-assistant chat (planned, M4-M5)"]
        CLI[CLI] --> Graph[LangGraph flow]
        Graph --> Retrieve[retrieve]
        Retrieve --> Generate[generate<br/>Claude Haiku]
        Generate --> Verify[verify_citations]
        Verify --> Out[Answer + sources<br/>or insufficient_context]
        Graph --> RunLog[(JSONL run log)]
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

## Module map and reading order

Read top to bottom. Only rows without *(planned)* exist today.

| # | Module | Job |
|---|---|---|
| 1 | `src/langchain_assistant/settings.py` | Typed `Settings`, read from env and `.env` |
| 2 | `src/langchain_assistant/cli.py` | `langchain-assistant` entry point |
| 3 | `src/langchain_assistant/interfaces.py` | `Retriever` and `Embedder` Protocols, `RetrievedChunk` |
| 4 | `src/langchain_assistant/data.py` | `Chunk` model, corpus loading from the pinned snapshot, duplicate IDs dropped (first wins) |
| 5 | `src/langchain_assistant/embedding.py` | `OpenAIEmbedder`: token-exact truncation, SDK timeout and retries |
| 6 | `src/langchain_assistant/ingest.py` | BM25 build (no-op when the manifest matches), collection stamp check, resumable embedding job |
| 7 | `src/langchain_assistant/retrieval.py` | `BM25Retriever`, `DenseRetriever`, `HybridRetriever` and `rrf_fuse` |
| 8 | `citations.py`, `graph.py` *(planned, M4)* | Citation check, three-node LangGraph flow |
| 9 | `src/langchain_assistant/wiring.py` | `build_embedder`, `open_vector_collection` (stamp check), `build_retriever`; `build_assistant` *planned*, M4 |
| 10 | `observability.py` *(planned, M5)* | Run log, optional Langfuse |
| 11 | `evals/queries.py` | `Query`/`Nugget` models, query loading, dev/test split; the only code that reads queries |
| 12 | `evals/metrics.py` | Recall@k, Coverage@k, MRR, nDCG@10 as pure functions |
| 13 | `evals/run_retrieval_eval.py` | Scores one retriever on a split, writes `results/`, optional baseline gate |
| 14 | `evals/` answer evals and judges *(planned, M6)* | Nugget and citation judges, judge validation |

`evals/` and `scripts/` sit outside the installed package; run scripts from the repo root as
modules (`uv run python -m scripts.<name>`). `scripts/` holds one-off tools: `check_models`
(M0 manual model check), `make_split` and `explore_dataset` (M1).
