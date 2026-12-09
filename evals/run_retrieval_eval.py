"""Retrieval eval: run one retriever over a split and score it against the labels. No LLM calls.

Run:  uv run python -m evals.run_retrieval_eval --split dev --retriever bm25
Gate: add `--check-baseline evals/baselines/bm25_dev.json` (exit 1 on a drop).
"""

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Literal

from evals.metrics import coverage_at_k, ndcg_at_k, recall_at_k, reciprocal_rank
from evals.queries import Query, load_split
from langchain_assistant.settings import Settings
from langchain_assistant.wiring import build_retriever

RESULTS_DIR = Path("results")
DEPTH = 50  # deepest cutoff reported (Recall@50)
GATED_METRICS = ("recall@8", "coverage@8")
QueryForm = Literal["title_body", "title"]
SECRET_FIELDS = {"anthropic_api_key", "openai_api_key"}


def query_text(query: Query, form: QueryForm) -> str:
    return query.title if form == "title" else f"{query.title}\n\n{query.body}"


def score_query(ranked: list[str], query: Query) -> dict[str, float]:
    relevant = query.relevant_ids
    nuggets = [set(nugget.relevant_ids) for nugget in query.nuggets]
    return {
        "recall@8": recall_at_k(ranked, relevant, 8),
        "coverage@8": coverage_at_k(ranked, nuggets, 8),
        "coverage@20": coverage_at_k(ranked, nuggets, 20),
        "recall@50": recall_at_k(ranked, relevant, 50),
        "mrr@50": reciprocal_rank(ranked[:50], relevant),
        "ndcg@10": ndcg_at_k(ranked, relevant, 10),
    }


def git_sha() -> str:
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or "unknown"


def check_baseline(means: dict[str, float], baseline_path: Path) -> bool:
    """True if no gated metric fell below the stored baseline. Prints each comparison."""
    baseline = json.loads(baseline_path.read_text())["mean"]
    passed = True
    for metric in GATED_METRICS:
        # BM25 is deterministic, so any drop is a real change; the epsilon only absorbs
        # float rounding in the JSON round trip.
        ok = means[metric] >= baseline[metric] - 1e-9
        passed = passed and ok
        status = "ok" if ok else "DROPPED"
        print(f"gate {metric}: {means[metric]:.4f} vs baseline {baseline[metric]:.4f} {status}")
    return passed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"], required=True)
    parser.add_argument("--query-form", choices=["title_body", "title"], default="title_body")
    parser.add_argument("--check-baseline", type=Path)
    args = parser.parse_args()

    settings = Settings(retriever=args.retriever)
    retriever = build_retriever(settings)
    queries = load_split(settings, args.split)

    scores: dict[str, dict[str, float]] = {}
    for query in queries:
        hits = retriever.search(query_text(query, args.query_form), k=DEPTH)
        scores[query.query_id] = score_query([hit.chunk_id for hit in hits], query)

    metric_names = list(next(iter(scores.values())))
    means = {name: statistics.mean(row[name] for row in scores.values()) for name in metric_names}
    result = {
        "split": args.split,
        "retriever": args.retriever,
        "query_form": args.query_form,
        "n_queries": len(queries),
        "git_sha": git_sha(),
        "settings": settings.model_dump(mode="json", exclude=SECRET_FIELDS),
        "mean": means,
        "per_query": scores,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"retrieval_{args.split}_{args.retriever}_{args.query_form}.json"
    out.write_text(json.dumps(result, indent=2) + "\n")

    print(f"{args.retriever} on {args.split} ({len(queries)} queries, {args.query_form}):")
    for name, value in means.items():
        print(f"  {name:<12} {value:.4f}")
    print(f"wrote {out}")
    if args.check_baseline and not check_baseline(means, args.check_baseline):
        sys.exit(1)


if __name__ == "__main__":
    main()
