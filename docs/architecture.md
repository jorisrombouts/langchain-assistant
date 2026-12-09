# Architecture

Status: M1. Boxes marked *(planned)* do not exist yet; this file is updated in each
milestone that changes the structure.

## System overview

Two paths share the stored indexes: **ingest** builds them once, **question** reads them.

```mermaid
flowchart LR
    subgraph Ingest["Ingest path: langchain-assistant ingest (planned, M2)"]
        HF[(Hugging Face snapshot<br/>pinned revision)] --> Load[Load chunks]
        Load --> BM25Build[Build BM25 index]
        Load --> Embed[Embed with OpenAI]
        BM25Build --> BM25Idx[(BM25 index<br/>data/)]
        Embed --> Chroma[(Chroma collection<br/>data/)]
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
| 3 | `interfaces.py` *(planned, M2-M3)* | `Retriever` and `Embedder` Protocols, `RetrievedChunk` |
| 4 | `data.py` *(planned, M2)* | Chunk model, corpus loading from the pinned snapshot |
| 5 | `ingest.py`, `embedding.py` *(planned, M2)* | BM25 index build, embedding job into Chroma |
| 6 | `retrieval.py` *(planned, M3)* | BM25, dense and hybrid retrievers |
| 7 | `citations.py`, `graph.py` *(planned, M4)* | Citation check, three-node LangGraph flow |
| 8 | `wiring.py` *(planned, M4)* | Builds retriever and assistant from `Settings` |
| 9 | `observability.py` *(planned, M5)* | Run log, optional Langfuse |
| 10 | `evals/queries.py` | `Query`/`Nugget` models, query loading, dev/test split; the only code that reads queries |
| 11 | `evals/` metrics and eval scripts *(planned, M3, M6)* | Retrieval metrics, answer evals, judges |

`evals/` and `scripts/` sit outside the installed package; run scripts from the repo root as
modules (`uv run python -m scripts.<name>`). `scripts/` holds one-off tools: `check_models`
(M0 manual model check), `make_split` and `explore_dataset` (M1).
