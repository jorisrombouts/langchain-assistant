# Context

A RAG assistant that answers LangChain questions from a fixed corpus, with citations.
`PLAN.md` is the source of truth for scope. If I ask for something outside it, point
that out.

Stack: Python, uv, LangGraph, Anthropic API for answers, OpenAI for embeddings and the
eval judge, Chroma, bm25s, Pydantic, pytest.

# How to work with me

- Build one milestone from `PLAN.md` at a time. Do not run ahead into the next one.
- Before writing code, say in a few lines what you will change.
- After each milestone, give me the exact command to verify it and a short walkthrough:
  a few lines per new file. Then wait until I say go on.
- Design decisions are mine. If one is open, ask; do not choose.
- If my instruction looks wrong, say what would go wrong in one line, then wait.
- Report output and results as they are. Do not dress up eval numbers.
- When the structure changes, update `docs/architecture.md` in the same milestone.

# Code rules

The repo must be code I can stand behind and walk a reviewer through.

- **Explainable:** no code I cannot explain. Plain, explicit code over clever code. Type
  hints everywhere.
- **One job per module:** each file opens with a docstring saying what it does. The
  reading order is in `docs/architecture.md`.
- **Plain building blocks:** functions and small classes only.
  - No inheritance (Protocols are the one exception)
  - No custom decorators, no metaclasses, no async, no global mutable state
- **No abstraction without two implementations:**
  - `Retriever` has three (BM25, dense, hybrid) and `Embedder` has two (OpenAI, and the
    fake that keeps tests off the network)
  - No Protocol for a reranker, an LLM or a document store, because we would have one
- **Frameworks stay thin and visible:**
  - LangGraph for the three-node flow; LangChain only for the chat model classes
  - No chains, no LangChain retrievers or vector-store wrappers
  - Chroma, `bm25s` and the OpenAI embeddings client are called directly
- **Soft size limits:** a function fits on one screen (~40 lines), a module stays near
  150 lines, `src/` stays near 800 lines. Going over means stop and simplify, or ask me.
- **Closed dependency list:** adding a package is my decision.
  - Runtime: langgraph, langchain-anthropic, openai, chromadb, bm25s, tiktoken, datasets,
    pydantic, pydantic-settings, pyyaml, langfuse (optional)
  - Evals only: langchain-openai
- **Comments say why, not what.** A deliberate shortcut gets a `# shortcut:` comment
  naming what a production version would do instead.
- **Tests read as examples** of how each part is used.
- **Evaluation data stays in `evals/`:** code under `src/` never loads the queries.
