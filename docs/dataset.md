# Dataset findings (M1)

Every number here comes from `uv run python -m scripts.explore_dataset`.

## Source

| | Hugging Face dataset | Config / split | Pinned revision |
|---|---|---|---|
| Corpus | `freshstack/corpus-oct-2024` | `langchain` / `train` | `069f66dc323e163b48b10d08408d282733d4393b` |
| Queries | `freshstack/queries-oct-2024` | `langchain` / `test` | `023ac3a14caf9d6ebb13d01adcfb8fa05e5a9630` |

The revisions live in `Settings`. The assignment's link to the queries has a typo (`freshstacko`).

## Corpus

- 49,514 rows but 49,505 unique chunk IDs. Two IDs are repeated, both in `openai-python/src/openai/resources/chat/completions.py`:
  - `..._0_9898`: 6 copies, with different texts
  - `..._9900_11415`: 5 copies, all identical
  - Both appear only as non-relevant labels, so they cannot change any relevance-based metric.
  - Ingest keeps the first row per ID and logs the 9 dropped rows, so the indexes hold 49,505 chunks.
- Chunk ID = `repo/path_startbyte_endbyte`. Each row also has `metadata.url` (GitHub), `start_byte` and `end_byte`.

| Repo | Chunks |
|---|---:|
| llama_index | 13,899 |
| transformers | 13,335 |
| langchain | 12,017 |
| langchainjs | 4,804 |
| chroma | 1,431 |
| openai-cookbook | 1,383 |
| azure-openai | 1,340 |
| openai-python | 643 |
| azure-search-openai-demo | 557 |
| langchain-nextjs-template | 96 |

The top file types are `.py` (21,962), `.ipynb` (7,810), `.md` (5,046), `.ts` (3,040), no extension (2,473), `.lock` (1,121), `.pdf` (1,012), `.json` (878) and `.mdx` (774). There are 78 types in all. Lock files, PDFs, SVGs and `.map` files are noise that BM25 will still index.

| Chunk length | min | median | mean | p90 | max |
|---|---:|---:|---:|---:|---:|
| Characters | 1 | 3,860 | 4,103 | 8,317 | 21,824 |
| Tokens (`text-embedding-3-small` tokenizer) | 1 | 1,106 | 1,060 | 1,994 | 2,039 |

**No chunk exceeds the 8,191-token embedding limit,** so nothing gets truncated at embedding time. The corpus is about 52M tokens, so a full embedding run sends roughly that many tokens to the API.

## Queries and labels

| Per question (n = 203) | min | median | mean | p90 | max |
|---|---:|---:|---:|---:|---:|
| Body characters | 232 | 1,233 | 1,895 | 4,326 | 13,518 |
| Nuggets | 1 | 3 | 3 | 5 | 8 |
| Relevant chunks (union over nuggets) | 1 | 10 | 11 | 22 | 35 |

- Every labelled chunk ID exists in the corpus, and every question has at least one relevant chunk.
- Recall@8 has a ceiling of 8 / (number of relevant chunks). For the median question that is 0.8.
- Relevant labels are concentrated in langchain (1,128) and langchainjs (531), then llama_index (247) and openai-cookbook (121). transformers has 27% of the corpus but only 49 relevant labels.
- Labels are pooled, so an unjudged chunk is unknown, not wrong.

## Split

- Seeded shuffle (seed 42) of the sorted query IDs: 50 dev and 153 test.
- The IDs are committed in `evals/datasets/dev_ids.txt` and `evals/datasets/test_ids.txt`.
- Rerun with `uv run python -m scripts.make_split`; it writes identical files.

## What the examples show (first three dev questions)

- `75952371` (langchainjs `model` vs `modelName`): a short question with a code paste. Its nuggets are partly meta, for example "The documentation may not explicitly mention `modelName`". Such a nugget is hard to support from any single chunk.
- `75979420` (llama_index on a Mac M1): the answer is a PyTorch device fact, and the first relevant chunk is a transformers bitsandbytes README. Relevance here is loose, topical support.
- `76111075` (Chroma `fromDocuments` TypeError): a setup problem. The relevant chunks are integration docs such as the langchainjs Chroma notebook.
- Bodies are often long code pastes or tracebacks. That supports PLAN's query-variant check (title only vs title + body) in M3.
