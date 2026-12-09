# Plan: Technical Knowledge Assistant (take-home)

Source of truth for scope. Anything not listed here is out of scope.

## 1. What the assignment asks and how we meet it

| Requirement (from the PDF) | How we meet it | Where |
|---|---|---|
| Load the corpus and make it searchable | `langchain-assistant ingest`: download the pinned Hugging Face snapshot, build the BM25 index and the Chroma vector index. Rerunnable, a second run is a no-op | M2 |
| Answer using retrieved information | Fixed LangGraph flow: check scope -> retrieve -> generate -> verify citations. The model sees only the retrieved chunks; the pipeline has no tools and no web access | M4 |
| Cite supporting chunks by document ID | Structured answer with `[n]` markers and a `{source, quote}` list. Code maps `n` to the chunk ID and checks the quote is really in that chunk | M4 |
| Say clearly when the corpus is not enough | Answer status `answered / insufficient_context`. An answer left with no valid citation is downgraded to `insufficient_context` | M4, tested in M6 |
| Interactive CLI for new questions | `langchain-assistant chat`: type a question, get the answer, the numbered sources (chunk ID + GitHub URL), the status, and a latency/cost line. `--retriever bm25/dense/hybrid` switches the search. `exit` quits | M5 |
| Evaluate retrieval quality | Recall@k, nugget Coverage@k, MRR, nDCG@10 from the dataset's labels, no LLM | M3 |
| Evaluate answer quality | Nugget recall: a judge checks each nugget against the answer (pass/fail) | M6 |
| Evaluate whether citations support the answers | Per-citation judge (pass/fail) plus code-only checks: citations dropped by the quote check, share of sentences with a citation, share of cited chunks labelled relevant | M6 |
| Queries are evaluation data only, never input | Queries are loaded only by code under `evals/`; the `src/` package never reads them | M1 |
| Split questions into development and final evaluation | Seeded split, 50 dev / 153 test, IDs committed. Test is run end to end once | M1, M7 |
| Explain choices | README: short approach section. `DECISIONS.md`: one line of reasoning per decision, backed by the BM25 vs dense vs hybrid comparison | M7 |
| Measured results with good and poor examples | `REPORT.md`: results tables plus two good and two poor answers with a diagnosis | M7 |
| Limitations and trade-offs (speed, cost, quality) | `REPORT.md`: measured p50/p95 latency and cost per question from the run log; limitations and lessons learned | M5, M6, M7 |
| Setup, run and reproduce instructions | README: quickstart and a "Reproduce the results" section; the `justfile` holds the exact commands | M0, M7 |

## 2. Decisions

| Topic | Decision | Why |
|---|---|---|
| Stack | Python 3.11+, uv, LangGraph, langchain-anthropic, Pydantic, pytest | Typed and testable; LangGraph makes the flow explicit and gives a trace per step; uv gives locked, reproducible installs |
| Tooling | ruff, ty (pinned), pre-commit, GitHub Actions with `uv sync --locked` | The same checks run locally and in CI; locked installs keep CI reproducible. If ty turns out unusable in M0, fall back to mypy strict |
| Config | One typed `Settings` class (pydantic-settings) read from env and `.env` | Typed, validated at startup, no secrets in code |
| Answer model | Anthropic `claude-haiku-5-5` | Fast; 8 chunks is ~10k input tokens |
| Judge model | OpenAI `gpt-6.2-sol` via langchain-openai | Different vendor than the answer model, so no model grades its own family. The judge only makes narrow pass/fail checks, so OpenAI's mid-tier model is enough. Its agreement with my 30 hand labels is measured; if that is poor, the flagship is one setting away. No new vendor: the OpenAI key is already needed for embeddings |
| Embeddings | OpenAI `text-embedding-3-small` | 8k-token input limit covers almost every chunk |
| Retrieval | Three variants behind one `Retriever` Protocol: BM25 (`bm25s`), dense (Chroma), hybrid (reciprocal rank fusion in our own ~10 lines). BM25 is built first | BM25 needs no API, so the pipeline runs end to end while embeddings are still being computed |
| Three-way comparison | Retrieval metrics for all three on dev, and on test after the default is fixed. Answer and citation evals for all three on dev. Only the setup chosen on dev runs end to end on test | Shows whether retrieval gains reach the answers; test is touched only after the default is fixed |
| Choosing the default | Dev numbers: nugget recall and citation support first, Recall@8 and Coverage@8 second. Differences under a margin fixed before the run count as a tie, and a tie goes to the simpler setup | Measured, not assumed |
| Interfaces | Our own Protocols for `Retriever` and `Embedder`; chat models are LangChain's `BaseChatModel`. Everything is wired in one place (`wiring.py`) | Swap an implementation by changing one setting. LangChain's model class serves as the LLM interface, because the graph is LangGraph |
| Index versioning | Collection named after `index_version`; embedding model, dimension and dataset revision stored on the collection. Dense search refuses to start if they differ from the settings | Mixing vectors from different models fails silently otherwise |
| Scope check | First node: Haiku decides whether the question is plausibly about software or LLM application development. Only clearly off-topic questions (financial, medical or legal advice, general knowledge, chit-chat) end as `out_of_scope`, before retrieval. When in doubt: in scope. If the check fails (API error, unparseable reply), the question is treated as in scope | Topic is a separate concern from evidence and is tested on its own. Costs one short model call per question; the risk is wrongly rejecting a real question, measured in M6 |
| Declining to answer | After retrieval, as the structured status `insufficient_context` | Decided on evidence |
| Citations | `[n]` markers + `{source, quote}`, verified in code | Checkable without an LLM |
| Retrieved text | Wrapped in `<source>` tags; system prompt says it is data, not instructions | Cheap first layer against injected instructions in chunks |
| Resilience | Explicit timeout and retry count on every model and embedding client (the SDKs' built-in backoff); max output tokens on the model clients; the CLI prints a clear message on an API error or an unparseable model reply | No silent hangs, no extra retry library |
| Judges | Binary pass/fail. I hand-label 30 judge decisions (15 nugget, 15 citation); the report shows judge-vs-human agreement | An unchecked judge gives false confidence |
| Eval gate | CI: BM25 Recall@8 and Coverage@8 on dev against a stored baseline (no secrets). Local: `just eval` for the full gate with thresholds | CI enforces what it can run without keys or the vector index |
| Observability | JSONL run log always on, with `request_id`, `index_version`, prompt version; Langfuse only when its keys are set | Reviewers need no extra account |
| Prompts | Versioned YAML, version in settings, recorded in every log line and result file | A prompt change is a reviewable diff, and every result can be traced to the prompt that produced it |
| Architecture docs | `docs/architecture.md` with Mermaid diagrams | Mermaid is text, renders on GitHub and is reviewed like code |
| Build mode | One milestone at a time; stop with the verify command and a short explanation | I must be able to present every part |

## 3. Production practices in this repo

| Area | Practice | In this repo |
|---|---|---|
| Project | src layout, one `pyproject.toml`, script entry point | Yes |
| Project | Locked installs | `uv.lock` committed, `uv sync --locked` in CI, dev tools in `[dependency-groups]` |
| Project | Lint and format | ruff check + format, in pre-commit and in CI |
| Project | Type checking | ty, strict on `src/`, version pinned |
| Project | Tests | Three tiers: unit, contract (one suite every `Retriever` must pass), smoke (ingest a 5-chunk fixture end to end). Fakes for model and embedder, no network |
| Project | CI | lint -> types -> tests -> retrieval eval gate |
| Project | Config | Typed `Settings` (pydantic-settings), `.env.example`, no secrets in the repo |
| Project | Logs | JSONL run log with request ID and index version |
| Project | Docs | README, `REPORT.md`, `DECISIONS.md`, architecture diagrams |
| Indexing | Ingestion is a separate, rerunnable command | `langchain-assistant ingest` |
| Indexing | Idempotent | Chunk IDs are deterministic; chunk IDs already in the collection are skipped |
| Indexing | Source kept apart from vectors | Hugging Face snapshot pinned by revision, so vectors can always be rebuilt |
| Indexing | Metadata on every chunk | repo, path, file type, URL, byte range |
| Indexing | Index version is explicit | Embedding model, dimension and dataset revision stored on the collection; a mismatch is a startup error |
| Answering | Swappable retrieval | BM25, dense and hybrid behind one Protocol, wired in one place |
| Answering | Grounded answers | Citations verified in code; an explicit path for declining to answer; clearly off-topic questions rejected before retrieval |
| Answering | Retrieved text treated as untrusted | Delimited and marked as data; the pipeline has no tools |
| Answering | Resilience | Timeout and bounded retries on every external call; an output token cap on model calls |
| Evaluation | Versioned evaluation set | Pinned dataset revision, committed split IDs, unanswerable questions written for this repo |
| Evaluation | Retrieval metrics in plain code | Recall@k, Coverage@k, MRR, nDCG@10 |
| Evaluation | Answer metrics with a checked judge | Binary judges for nugget recall and citation support, compared with 30 human labels |
| Evaluation | Regression gate | CI gate on BM25 retrieval against a stored baseline; full gate as a local command |

Deliberately not in this repo:

| Practice | Why not |
|---|---|
| Chunking strategy | The corpus is pre-chunked and the relevance labels are tied to those chunk IDs |
| Access control in the retriever | One public corpus, no users or tenants. In production the permission filter would be a mandatory argument of the search call |
| Incremental sync and deletions | The corpus is a frozen snapshot |

## 4. Dataset facts that drive the design

- Source: Hugging Face `freshstack/corpus-oct-2024` and `freshstack/queries-oct-2024`,
  config `langchain`. The assignment's link text for the queries has a typo (`freshstacko`).
- Corpus: 49,514 chunks; mean ~4,100 chars, max ~21,800. Not "small": ~1,000 tokens each.
- Corpus spans several repos (langchain, langchainjs, llama_index, openai-cookbook, chroma,
  transformers, Azure samples) and file types (.py, .ipynb, .ts, .mdx, .md).
- Chunk ID = `repo/path_startbyte_endbyte`; `metadata.url` points to GitHub.
- Queries: 203, each with title, body (median ~1,300 chars, often code), reference answer
  and 1-8 nuggets. Each nugget lists relevant and non-relevant chunk IDs.
- Median 10 relevant chunks per question. Unjudged chunks are unknown, not wrong.
- Every question has relevant chunks, so unanswerable cases are written for this
  repo, not taken from the dataset.

## 5. Layout

```
pyproject.toml  uv.lock  justfile  README.md  REPORT.md  DECISIONS.md  CLAUDE.md
.env.example  .gitignore
.pre-commit-config.yaml  .github/workflows/ci.yml
src/langchain_assistant/
  settings.py       Settings (pydantic-settings), prompt loader, price table
  interfaces.py     Protocols: Retriever, Embedder; RetrievedChunk
  data.py           Chunk model + corpus loading from the pinned snapshot
  ingest.py         build BM25 index; embed and upsert into Chroma (idempotent)
  retrieval.py      BM25Retriever, DenseRetriever, HybridRetriever, rrf_fuse
  embedding.py      OpenAIEmbedder
  citations.py      verify_citations (pure function)
  graph.py          state, four nodes, build_graph(...)
  wiring.py         build_retriever(settings), build_assistant(settings)
  observability.py  run log writer, optional Langfuse handler
  cli.py            `langchain-assistant ingest`, `langchain-assistant chat`
evals/
  queries.py        Query and Nugget models + loading (evaluation data only)
  metrics.py        Recall@k, Coverage@k, MRR, nDCG@10 (pure functions)
  run_retrieval_eval.py   run_answer_eval.py   validate_judges.py
  datasets/         dev_ids.txt, test_ids.txt, unanswerable.jsonl, off_topic.jsonl
  judges/           human_labels.jsonl
  baselines/        bm25_dev.json (CI compares against this)
  thresholds.yaml
prompts/            answer.yaml, scope.yaml, nugget_judge.yaml, citation_judge.yaml
scripts/            explore_dataset.py, make_split.py
tests/              unit/, contract/, smoke/ (fake model, fake embedder, 5-chunk fixture)
docs/
  dataset.md        findings from M1
  architecture.md   Mermaid diagrams: system overview, answer flow, eval flow,
                    module map with reading order
results/            eval result files (committed); every eval script writes here
data/               git-ignored: BM25 index, Chroma store, run log
```

## 6. Milestones

Each milestone ends with a command I run and something I can explain.

### M0 Scaffold

- **Goal:** an empty but fully checked project.
- **Build:**
  - uv project, src layout, `langchain-assistant` script entry point, dev tools in `[dependency-groups]`
  - ruff and ty config in `pyproject.toml`; pre-commit running the same commands
  - CI: `uv sync --locked` -> ruff -> ty -> pytest
  - `Settings` class and `.env.example`
  - `justfile`: `check`, a thin wrapper around the `uv run` commands; CI installs `just`
    and runs `just check`. The eval recipes are added with their scripts in M3 and M6
  - CLAUDE.md (working rules and code rules; already written)
  - `docs/architecture.md`, first version:
    - system overview: ingest path (snapshot -> BM25 index, Chroma) and question path
      (CLI -> graph -> retriever -> model -> citation check -> answer, run log)
    - module map with reading order
  - One manual call (not a pytest test, not in CI) confirming `claude-haiku-5-5` and
    `gpt-6.2-sol` return structured output; note whether Haiku accepts a temperature
- **Verify:** `just check`
- **Done when:** lint, types and one placeholder test pass locally and in CI.

### M1 Understand the data

- **Goal:** I can explain the corpus, the queries and the labels from my own output.
- **Build:**
  - Dataset revision pinned in `Settings`
  - `evals/queries.py`: the only place queries are loaded
  - `scripts/make_split.py`: seeded shuffle, 50 dev / 153 test, IDs committed
  - `scripts/explore_dataset.py` prints:
    - chunks per repo and per file type
    - chunk length distribution, and how many exceed the 8k-token embedding limit
    - nuggets and relevant chunks per question
    - three full examples from the dev split: question -> nuggets -> relevant chunk
  - `docs/dataset.md` with the findings
- **Verify:** `uv run python scripts/explore_dataset.py`
- **Done when:** `docs/dataset.md` and both ID files are committed.

### M2 Ingest

- **Goal:** the corpus is searchable by keyword now, and by vector when the job finishes.
- **Build:**
  - `langchain-assistant ingest`, step 1: BM25 index (tokeniser: lowercase `[a-z0-9_]+`), saved to disk
  - `langchain-assistant ingest`, step 2: embedding job. It takes a while, so it runs in
    a second terminal; a rerun resumes where it stopped
    - batch by token count
    - upsert by chunk ID; skip chunk IDs already in the collection
    - log how many chunks were truncated for embedding
    - stamp embedding model, dimension and dataset revision on the collection
  - `Embedder` Protocol, `OpenAIEmbedder`, fake embedder for tests
  - Smoke test: ingest the 5-chunk fixture into an in-memory collection
- **Verify:** `uv run langchain-assistant ingest`, then run it again
- **Done when:** the second run embeds nothing and the smoke test passes.

### M3 Retrieval and retrieval eval

- **Goal:** measured retrieval quality, and a CI gate on it. No LLM calls.
- **Build:**
  - `Retriever` Protocol, `RetrievedChunk`, `BM25Retriever`
  - Contract tests: one suite that every `Retriever` must pass
  - `evals/metrics.py`, unit-tested: Recall@k, Coverage@k, MRR, nDCG@10
  - `run_retrieval_eval.py --split --retriever`, reporting:
    - @8 (what the generator sees)
    - Coverage@20 and Recall@50 (comparable to the FreshStack paper)
- **Run, in this order:**
  1. BM25 on dev, query = title + body. Store as `baselines/bm25_dev.json`; add the
     `eval-retrieval` recipe and the CI gate.
  2. Query variant on dev: title only vs title + body.
  3. When the embeddings are ready: add `DenseRetriever` (with the version check) and
     `HybridRetriever`; same contract tests, same eval script, dev only.
- **Verify:** `just eval-retrieval`
- **Done when:** the three-way retrieval table exists for dev, and CI fails when BM25
  Recall@8 or Coverage@8 drops below the baseline. Test is not run here.

### M4 Graph

- **Goal:** a question goes in, a verified, cited answer comes out, or the
  assistant declines to answer. Clearly off-topic questions are rejected before retrieval.
- **Build:**
  - `Answer` Pydantic model: `status`, `answer`, `citations: list[{source, quote}]`
  - Nodes: `check_scope` -> `retrieve` -> `generate` -> `verify_citations`
  - `check_scope`: Haiku with structured output `{in_scope, reason}`, prompt `scope.yaml` v1;
    rejects only clearly off-topic questions; out of scope -> status `out_of_scope` with a
    fixed message, no retrieval, no answer call; a failed check counts as in scope
  - `generate`: `with_structured_output(method="json_schema")`; chunks inside
    `<source>` tags; prompt `answer.yaml` v1
  - `verify_citations` (pure function):
    - drop citations with an unknown source number
    - drop citations whose quote (whitespace-normalised) is not in the chunk
    - remove `[n]` markers whose citation was dropped
    - zero valid citations left -> downgrade to `insufficient_context` and replace the
      answer text with a fixed message
  - `wiring.py`: `build_retriever`, `build_assistant`
  - Unit tests with a fake model; smoke test end to end on the fixture
  - Architecture doc: answer-flow diagram with the decline and downgrade paths
- **Verify:** `uv run pytest`
- **Done when:** tests cover a good answer, a fabricated quote, a declined question, an
  off-topic question that never reaches retrieval, and a failed scope check.

### M5 CLI and observability

- **Goal:** a reviewer can ask questions, and every question leaves a trace.
- **Build:**
  - `langchain-assistant chat`: loop, answer, numbered sources (chunk ID + URL), status, latency/cost line
  - `--retriever bm25/dense/hybrid`
  - Clear message on an API error or an unparseable model reply instead of a traceback
  - Run log, one JSONL line per question:
    - `request_id`, retriever, prompt version, index version, git SHA
    - per-node latency, input/output tokens, cost from the price table
    - retrieved IDs, cited IDs, status
  - Langfuse callback, attached only when its keys are set
- **Verify:** `uv run langchain-assistant chat`
- **Done when:** one answered, one declined and one out-of-scope question appear correctly
  in the terminal and in the run log.

### M6 Answer evals and judge validation

- **Goal:** measured answer quality, citation support and declining to answer, with a
  judge I checked.
- **Build:**
  - `run_answer_eval.py --split --retriever`, writing a result file with the settings snapshot
  - Nugget judge (binary, per nugget) -> nugget recall
    - mean per question over all questions in the split
    - a declined, out-of-scope or failed answer (API error or unparseable reply) scores 0
  - Citation judge (binary, per citation) -> citation support
    - supported citations / citations that survive `verify_citations`
    - the judge sees the sentence carrying `[n]` and chunk n
  - Code-only checks:
    - citations dropped and answers downgraded by `verify_citations`, counted on the raw
      model output
    - sentences with a citation, cited chunks labelled relevant
  - Declining to answer:
    - ~15 out-of-corpus questions written for this repo, on LangChain-adjacent topics
      the corpus does not cover (should decline)
    - wrongly declined rate on labelled questions (should answer), broken down by
      whether the top 8 held a labelled-relevant chunk
  - Scope check:
    - ~5 clearly off-topic questions written for this repo (financial advice, general
      knowledge, ...): should end as `out_of_scope`
    - wrongly rejected rate on the labelled questions: should be 0
  - Latency p50/p95 and cost per question, read from the run log
  - `validate_judges.py`: I label 30 cases before seeing the verdict
    - cases are sampled from dev outputs, balanced on the judge's verdict
    - it reports the counts: agree, judge pass / human fail, judge fail / human pass
    - what counts as poor agreement is fixed before labelling
  - `thresholds.yaml` and the `eval` recipe (local only): `just eval` exits 1 when dev
    nugget recall or citation support of the chosen setup falls below its value from
    step 3 minus a stated margin
  - Architecture doc: eval-flow diagram (split -> retrieval metrics -> judges -> gate)
- **Run, on dev only:**
  1. Baseline with prompt v1, on BM25.
  2. Prompt v2 from the error analysis, on BM25; keep both and record the delta.
  3. Three-way: BM25, dense, hybrid, with the same query form and prompt version for all
     three. Choose the default and write down the reason.
- **Verify:** `just eval`
- **Done when:** the dev tables, the judge agreement numbers and the chosen default are recorded.

### M7 Final run and deliverables

- **Goal:** the five deliverables the assignment asks for, each short and plain enough
  to read in a few minutes. The report is hard data, not prose.
- **Final run:** after the default is fixed, saved in `results/` with the settings snapshot:
  - one end-to-end run on the 153 test questions with the chosen setup
  - the retrieval table for all three retrievers on test
  - the unanswerable set, rerun with the chosen setup and reported as a set also used in M6
- **Deliverables:**

| Deliverable (from the assignment) | Where | What it contains |
|---|---|---|
| Working code, including the interactive CLI | The repo; `langchain-assistant chat` | Checked in a fresh clone |
| Clear setup and run instructions | `README.md`, "Quickstart" | Prerequisites, API keys, install, ingest, chat. What each command needs: which key, and the measured cost and time of ingest; `--retriever bm25` works without an OpenAI key. Plain `uv run` commands next to the `just` shortcuts |
| Short explanation of the approach and key decisions | `README.md`, "Approach"; `DECISIONS.md`, linked from the README | README: the overview diagram and a few sentences on the flow. `DECISIONS.md`: see below |
| Evaluation code and instructions to reproduce the results | `evals/`; the rerun command under each table in `REPORT.md`; `README.md`, "Reproduce the results" | One command per results table, and which ones need API keys |
| Concise results report | `REPORT.md` | See below |

- **`REPORT.md`: about one page of tables and numbers, no paragraphs. In this order:**
  1. Headline numbers: one table (retrieval, answer quality, citation support,
     declined questions, latency, cost) and one sentence under it
  2. Setup: one small table (split, models, chosen retriever, prompt version, dataset
     revision)
  3. Results: each item is a table, one sentence on what it shows, and the command to
     rerun it
     - retrieval: BM25 vs dense vs hybrid, on dev and test
     - answers and citations: all three on dev, the chosen setup on test
     - declining to answer and judge-vs-human agreement
     - latency p50/p95 and cost per question
  4. Example answers: one table with two good and two poor answers (question, outcome,
     cited chunk IDs, one-line diagnosis); the full answers are linked in `results/`
  5. Limitations and trade-offs: the three that matter most for these results, one
     line each; the full list is in `DECISIONS.md`
  6. Lessons learned: three to five bullets, one line each
- **`DECISIONS.md`: about one page, two tables, no paragraphs:**
  1. Decisions: one row per decision (topic, choice, why, alternative considered), one
     line per cell. Rows that were measured link to the table in `REPORT.md`
  2. Limitations and next steps: one row per topic (topic, what the repo does now, what
     I would do next), taken from section 8 of this plan
- **Writing rules for `README.md`, `REPORT.md` and `DECISIONS.md`:**
  - Plain language and short sentences; no marketing words
  - In `REPORT.md` and `DECISIONS.md`, no block of text longer than two sentences
  - Each fact lives in one file; the other files link to it
  - Numbers go in tables, and every number comes from a file in `results/`
  - Each metric is explained in one line where it first appears; the Recall@8 line states
    its ceiling (8 / number of relevant chunks; the median question has 10)
  - No claim without a number or an example behind it
  - Poor results are reported as they are
- **Also:** check every diagram against the final code; check `src/` against the size
  limits in CLAUDE.md; remove section 9 from this plan
- **Verify:** follow the README quickstart in a fresh clone
- **Done when:** a fresh clone reproduces the retrieval numbers, runs
  `langchain-assistant chat`, and each of the five deliverables can be pointed to.

## 7. Cut order if time runs short

1. Query-variant comparison in M3.
2. Langfuse (keep the run log).
3. Prompt v2 comparison.

Not cut: the three-way comparison, judge validation, the CI gate.

## 8. Limitations and next steps

One list. Each topic says what the repo does now (the limitation) and what I would do
next.

### Scope check

- **Now:** one extra Haiku call per question, only to reject clearly off-topic questions
- **Next step:** merge it with the query-rewriting call, or use a small local classifier,
  so the check adds no model call

### Query rewriting

- **Now:** long questions (often over 1,000 characters with pasted code) are searched as-is
- **Next step:**
  - One LLM step before retrieval that rewrites the question into a short search query
  - Measure it on the dev split against the current setup; keep it only if retrieval improves

### Retrieval

- **Now:**
  - The top 8 results go straight to the model; there is no reranker
  - Search runs over the whole corpus; no metadata filters
- **Next step:**
  - Cross-encoder reranker over a wider candidate set (for example top 30-50 down to 8),
    kept only if the evaluation set shows a gain that justifies the added latency
  - Metadata filters in the retriever, for example by repo or by language (Python vs
    JavaScript), using the metadata already stored on each chunk

### Chunking

- **Now:**
  - Chunks are fixed by the dataset, about 1,000 tokens each
  - The relevance labels are tied to those chunk IDs, so chunking could not be tuned
- **Next step:**
  - Contextual chunk enrichment: an LLM writes a short context line for each chunk
    before it is indexed
  - Late chunking as the alternative
  - Adopt either one only if the evaluation set confirms a gain on this corpus

### Evaluation

- **Now:**
  - Offline only, on a fixed split of 203 questions
  - Relevance labels are pooled, so retrieval scores are a lower bound
  - Judges are checked against only 30 human labels
  - The answer and judge models may have seen these Stack Overflow questions in training,
    so nugget recall can overstate what retrieval contributed
  - Generation is not deterministic (Haiku 5.5 rejects a custom temperature); single run
  - CI gates BM25 retrieval only; the answer gate needs API keys and runs locally
- **Next step:**
  - Online evals: sample live traces, score them with the same checked judges, alert on drift
  - Feedback loop: thumbs up/down linked to the trace ID; failed traces are reviewed
    weekly and promoted into the evaluation set
  - A/B or shadow testing of retrieval, prompt and model changes on live traffic before
    a full switch

### Observability, monitoring and alerts

- **Now:**
  - A hand-written JSONL run log per question, and optional Langfuse traces
  - A failure is only seen when someone looks; ingestion reports to the terminal
- **Next step:**
  - Structured logging library, so every log line (not only the run log) is JSON with
    the request ID
  - OpenTelemetry spans for retrieve, generate and verify, with model, token and latency
    attributes, so traces can go to any backend
  - Alerts on ingestion failures: failed batches, truncated chunks, index version mismatch
  - Alerts on retrieval failures and quality signals: empty results, decline rate,
    error rate, p95 latency

### PII handling

- **Now:**
  - The corpus is public code and documentation; nothing is detected or redacted
  - Langfuse traces, when enabled, contain the question and the prompt
- **Next step:**
  - Detect and redact or tag personal data at ingestion, before embedding
  - Keep raw questions and prompts out of logs and traces by default
  - Treat embeddings as sensitive data: encrypted at rest, same access rules as the source

### Deployment

- **Now:** runs locally through uv; there is no container image
- **Next step:** a Dockerfile (multi-stage build, locked install, non-root user) so the
  assistant runs the same on a server as on a laptop

### Conversation

- **Now:** single turn; every question is answered on its own
- **Next step:**
  - Clarifying questions: when a question is too vague to search well, ask the user
    before answering
  - Conversation memory: keep earlier turns so follow-up questions work

## 9. Open items for me

- Put `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` in `.env`; check the OpenAI rate-limit tier.
- Write the out-of-corpus questions (Claude can draft, I choose).
- Fix the tie margin and the judge-agreement threshold before the M6 runs.
- Label the 30 judge cases in M6.
- Confirm the repo name before the first push.
