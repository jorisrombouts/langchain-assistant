# Decisions

Measured rows link to the table in [REPORT.md](REPORT.md) that backs them.

## Decisions

| Topic | Choice | Why | Alternative considered |
|---|---|---|---|
| Flow | LangGraph, four nodes: check scope, retrieve, generate, verify citations | Explicit steps, one trace per step, each node tested on its own | One prompt-and-call function |
| Answer model | Anthropic `claude-haiku-5-5`, structured output | Fast and cheap: $0.003 per question ([cost](REPORT.md#latency-and-cost)) | Sonnet or Opus: slower, pricier |
| Retrieval | BM25, dense and hybrid behind one `Retriever` Protocol; hybrid fuses with reciprocal rank fusion (k=60) | BM25 needs no API; hybrid adds what each finds alone ([retrieval](REPORT.md#retrieval)) | Reranker: not built, see next steps |
| Default retriever | Chosen on dev answer metrics, tie margin 0.05, ties go to the simpler setup | Measured, not assumed ([answers](REPORT.md#answers-and-citations)) | Pick on retrieval metrics alone |
| Embeddings | OpenAI `text-embedding-3-small`, Chroma, collection stamped with model, dimension and corpus revision | Dense search refuses an index built with another model | Rebuild silently |
| Prompts | Versioned YAML; v2 answers what the sources support and declines only when nothing helps | v1 declined 54% of answerable questions ([prompt delta](REPORT.md#answers-and-citations)) | Keep v1 |
| Citations | `[n]` markers with an exact quote, checked in code; invalid ones dropped, none left means decline | Checkable without an LLM | Trust the model's citations |
| Scope check | First node rejects only clearly off-topic questions; fails open | Keeps topic separate from evidence; 0 wrongly rejected on dev ([declining](REPORT.md#declining-and-judge-agreement)) | Put it in the answer prompt |
| Judge | OpenAI `gpt-6.2-sol`, binary verdicts, other vendor than the answer model | No model grades its own family | Flagship `gpt-6.2-astra`: 0.77 vs 0.67 agreement at 4x the cost |
| Judge check | 30 human labels, balanced on the judge verdict, threshold fixed before labelling | An unchecked judge gives false confidence | No check |
| Eval gate | CI: BM25 Recall@8 and Coverage@8 against a stored baseline; local `just eval` gates answer metrics | CI has no keys or vector index | Full gate in CI |
| Observability | JSONL run log per question (no question text); Langfuse only when its keys are set | Reviewers need no extra account | Langfuse required |
| Tooling | uv (locked), ruff, ty, pre-commit, GitHub Actions | Same checks locally and in CI | mypy |

## Limitations and next steps

The single list of limitations; [REPORT.md](REPORT.md#limitations) links here. The first three
change how to read the reported numbers.

| Topic | What the repo does now | What it means for the results | What I would do next |
|---|---|---|---|
| Judge | The LLM that grades answers agrees with a human on 20 of 30 checks (0.67, bar 0.80); it was stricter every time it disagreed | Nugget recall and citation support are lower bounds | More labels; tune the judge on a separate label set |
| Single runs | Answers are not deterministic and each setup ran once, on 203 offline questions; pooled relevance labels | About ±0.04 noise on nugget recall at 50 questions; retrieval scores are lower bounds | Repeat runs; online evals on sampled traces; feedback into the eval set |
| Output length | Replies are capped at 2,048 tokens; a longer reply is cut off and cannot be parsed | 11 of 153 test answers (7%) fail and score 0 | Raise the limit or shorten citation quotes |
| Scope check | One extra Haiku call per question | Adds 1-3 s latency | Merge with query rewriting, or a small local classifier |
| Query rewriting | Long questions with pasted code are searched as-is | | Rewrite into a short query; keep only if dev retrieval improves |
| Retrieval | Top 8 straight to the model; no reranker; no metadata filters | | Cross-encoder over the top 30-50; filter by repo or language |
| Chunking | Fixed by the dataset (about 1,000 tokens); labels tie to chunk IDs | | Contextual chunk enrichment, only if the eval shows a gain |
| Observability | JSONL run log and optional Langfuse; failures seen only when someone looks | | Structured logging, OpenTelemetry spans, alerts on errors and decline rate |
| PII | Public corpus; nothing detected or redacted; Langfuse traces hold the question | | Redact at ingest; keep questions out of traces by default |
| Deployment | Runs locally through uv; no container | | Multi-stage Dockerfile, non-root |
| Conversation | Single turn | | Clarifying questions; conversation memory |
