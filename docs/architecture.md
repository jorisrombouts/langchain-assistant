# Architecture

Status: M2. Boxes marked *(planned)* do not exist yet; this file is updated in each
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
        BM25Build --> BM25Idx[(BM25 index + manifest<br/>data/bm25/)]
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

## Module map and reading order

Read top to bottom. Only rows without *(planned)* exist today.

| # | Module | Job |
|---|---|---|
| 1 | `src/langchain_assistant/settings.py` | Typed `Settings`, read from env and `.env` |
| 2 | `src/langchain_assistant/cli.py` | `langchain-assistant` entry point |
| 3 | `src/langchain_assistant/interfaces.py` | `Embedder` Protocol; `Retriever` and `RetrievedChunk` follow in M3 |
| 4 | `src/langchain_assistant/data.py` | `Chunk` model, corpus loading from the pinned snapshot, duplicate IDs dropped (first wins) |
| 5 | `src/langchain_assistant/embedding.py` | `OpenAIEmbedder`: token-exact truncation, SDK timeout and retries |
| 6 | `src/langchain_assistant/ingest.py` | BM25 build (no-op when the manifest matches), collection stamp check, resumable embedding job |
| 7 | `retrieval.py` *(planned, M3)* | BM25, dense and hybrid retrievers |
| 8 | `citations.py`, `graph.py` *(planned, M4)* | Citation check, three-node LangGraph flow |
| 9 | `wiring.py` *(planned, M4)* | Builds retriever and assistant from `Settings` |
| 10 | `observability.py` *(planned, M5)* | Run log, optional Langfuse |
| 11 | `evals/queries.py` | `Query`/`Nugget` models, query loading, dev/test split; the only code that reads queries |
| 12 | `evals/` metrics and eval scripts *(planned, M3, M6)* | Retrieval metrics, answer evals, judges |

`evals/` and `scripts/` sit outside the installed package; run scripts from the repo root as
modules (`uv run python -m scripts.<name>`). `scripts/` holds one-off tools: `check_models`
(M0 manual model check), `make_split` and `explore_dataset` (M1).
