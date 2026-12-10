# Results

Every number comes from a file in [`results/`](results/). Decisions and limitations:
[DECISIONS.md](DECISIONS.md).

## Headline

Chosen setup on the 153 test questions (hybrid retrieval, prompt v2).

| Retrieval Coverage@8 | Nugget recall | Citation support | Answered / declined / error | Latency p50 / p95 | Cost per question |
|---:|---:|---:|---:|---:|---:|
| 0.456 | 0.321 | 0.820 | 128 / 14 / 11 | 8.0 s / 11.4 s | $0.0025 |

- Test matches dev (nugget recall 0.321 vs 0.322), so the choices made on dev did not overfit.
- The 11 errors (7%) are all replies cut off at the output limit; each scores 0.

## Setup

| Item | Value |
|---|---|
| Data | FreshStack `langchain`: 49,505 chunks, 203 questions, split 50 dev / 153 test (seed 42) |
| Dataset revisions | corpus `069f66d`, queries `023ac3a` |
| Answer model | `claude-haiku-5-5`, top 8 chunks, max 2,048 output tokens |
| Retriever | Hybrid: BM25 + `text-embedding-3-small`, reciprocal rank fusion (k=60) |
| Prompt | Answer v2, scope v1 |
| Judge | `gpt-6.2-sol`, nugget judge v1, citation judge v2 |

## Retrieval

- **Coverage@k:** share of a question's key facts (nuggets) with a supporting chunk in the top k.
- **Recall@8:** share of labelled-relevant chunks in the top 8. Ceiling: 8 / relevant chunks
  (median question has 10), so 0.78 on dev.
- **MRR@50:** 1 / rank of the first relevant chunk.

| Split | Retriever | Recall@8 | Coverage@8 | Coverage@20 | Recall@50 | MRR@50 | nDCG@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| dev | BM25 | 0.121 | 0.371 | 0.478 | 0.257 | 0.365 | 0.171 |
| dev | dense | 0.107 | 0.375 | 0.487 | 0.281 | 0.326 | 0.163 |
| dev | hybrid | **0.141** | **0.456** | **0.622** | **0.349** | **0.379** | **0.205** |
| test | BM25 | 0.151 | 0.394 | 0.502 | 0.295 | 0.389 | 0.202 |
| test | dense | 0.114 | 0.347 | 0.527 | 0.267 | 0.350 | 0.160 |
| test | hybrid | **0.165** | **0.456** | **0.587** | **0.350** | **0.417** | **0.217** |

- Hybrid is best on every metric, on both splits.
- Dense alone is no better than BM25.
- Rerun: `uv run python -m evals.run_retrieval_eval --split dev --retriever hybrid`

## Answers and citations

- **Nugget recall:** share of the reference answer's key facts in our answer (judge), mean
  over all questions. A declined or failed answer scores 0.
- **Citation support:** share of cited sources that support the sentence citing them (judge).

| Split | Retriever | Prompt | Nugget recall | Citation support | Answered / declined / error | Cited chunks labelled relevant |
|---|---|---|---:|---:|---:|---:|
| dev | BM25 | v1 | 0.188 | 0.550 | 20 / 27 / 3 | 0.375 |
| dev | BM25 | v2 | 0.266 | 0.810 | 40 / 9 / 1 | 0.321 |
| dev | dense | v2 | 0.257 | 0.824 | 42 / 4 / 4 | 0.284 |
| dev | hybrid | v2 | **0.322** | 0.767 | 44 / 4 / 2 | 0.330 |
| test | hybrid | v2 | 0.321 | 0.820 | 128 / 14 / 11 | 0.356 |

- v2 (answer what the sources support, decline only when nothing helps) beats v1 on both
  judged metrics.
- Hybrid beats BM25 on nugget recall by 0.056, just over the 0.05 tie margin.
- Citation support is a tie, so hybrid is the default.
- The same v1 setup scored 0.226 and 0.188 on two runs: differences under about 0.04 are noise.
- Rerun: `uv run python -m evals.run_answer_eval --split dev --retriever hybrid --prompt-version v2`

## Declining and judge agreement

| Check | Result | Target |
|---|---|---|
| Declined although the top 8 held a relevant chunk (dev, hybrid v2) | 0.03 | Low |
| Declined when the top 8 held no relevant chunk (dev, hybrid v2) | 0.18 | Higher |
| 15 questions the corpus does not cover (hybrid v2) | 11 declined, 1 out of scope, 3 answered | 15 declined |
| 5 clearly off-topic questions | 5 / 5 `out_of_scope` | 5 |
| Real questions wrongly rejected as off-topic (dev + test) | 0 / 203 | 0 |
| Judge vs 30 human labels, `gpt-6.2-sol` | 0.67 (nugget 0.73, citation 0.60) | 0.80 |
| Same, flagship `gpt-6.2-astra` | 0.77 (nugget 0.80, citation 0.73) | 0.80 |

- The judge misses the 0.80 bar.
- All 10 disagreements are the judge failing what the human passed, so judged scores are
  lower bounds.
- Rerun: `uv run python -m evals.validate_judges rejudge results/judge_validation_source_dev_bm25_v1.json`

## Latency and cost

| Setup | p50 | p95 | Answer cost per question | Judge cost per 50 questions |
|---|---:|---:|---:|---:|
| dev, hybrid v2 | 8.3 s | 11.7 s | $0.0026 | $0.55 |
| test, hybrid v2 | 8.0 s | 11.4 s | $0.0025 | |

- Generation takes about 7 s; the scope check adds 1-3 s.
- Indexing the corpus once costs about $1.05 in embeddings.

## Example answers

Dev, hybrid v2. Full answers in [`results/answers_dev_hybrid_v2.json`](results/answers_dev_hybrid_v2.json).

| Question | Outcome | Cited chunks | Diagnosis |
|---|---|---|---|
| Can I not add metadata to documents loaded using Chroma.from_documents() | Nugget 1/1, citations 3/3 | `test_chroma.py`, `community/.../chroma.py`, `langchain_chroma/vectorstores.py` | Good: the code shows metadata passed through |
| cannot import name 'LangchainEmbedding' from 'llama_index' | Nuggets 2/2, citations 2/2 | `embeddings/Langchain.ipynb`, `service_context_migration.md` | Good: the migration docs hold the new import |
| ModuleNotFoundError: No module named 'langchain_openai' | Nuggets 0/2, citation 0/1 | `how_to/functions.ipynb` | Poor by the score: the answer (install the package) differs from the 2024 reference (import from `langchain_community`) |
| Integrating llama index vectorstoreindex with Langchain agents | Nuggets 0/4, citations 2/2 | `customization.md`, `embeddings.md` | Poor: retrieval found no integration example, so the answer is mostly what is missing |

## Limitations

| Limitation | What it means | Effect on these results |
|---|---|---|
| Judge agreement 0.67, below the 0.80 bar | The LLM that grades answers agreed with a human on 20 of 30 checks; it was stricter every time it disagreed | Nugget recall and citation support are lower bounds |
| One run per setup, non-deterministic answers | Asking the same question twice can give a different answer, and each setup was run once | About ±0.04 noise on nugget recall at 50 questions |
| Fixed 2,048 output-token limit | The model's reply is capped in length; a longer reply is cut off and cannot be parsed | 11 of 153 test answers (7%) are cut off and score 0 |

## Lessons learned

- Prompt wording moved answer quality more than the retriever: v1 to v2 gave +0.08 nugget recall and +0.26 citation support on the same retrieval.
- Fewer declines has a cost: v2 also answers when retrieval found nothing relevant, and 3 of the 15 questions the corpus does not cover got a partial answer instead of a decline.
- Checking the judge paid off: it surfaced two bugs in how citations were judged, before any number was reported.
- Hybrid retrieval helps answers only a little (+0.056 nugget recall) even though it lifts Coverage@8 by 0.085.
