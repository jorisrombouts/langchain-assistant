"""Answer eval: run the assistant on a split, judge every answer, and count what code can count.

Run:  uv run python -m evals.run_answer_eval --split dev --retriever bm25
      uv run python -m evals.run_answer_eval --set unanswerable --retriever bm25
Needs ANTHROPIC_API_KEY (answers) and OPENAI_API_KEY (judges; dense/hybrid search).
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import yaml

from evals.answer_checks import claim_for, mean_or_none, percentile, ratio, share_with_citation
from evals.judges import Judges, build_judges
from evals.queries import Query, load_split
from evals.run_retrieval_eval import SECRET_FIELDS, query_text
from langchain_assistant.graph import AssistantState
from langchain_assistant.observability import git_sha, run_question
from langchain_assistant.settings import Settings, cost_usd
from langchain_assistant.wiring import build_assistant

RESULTS_DIR = Path("results")
DATASETS = Path(__file__).parent / "datasets"
THRESHOLDS = Path(__file__).parent / "thresholds.yaml"
GATED = ("nugget_recall", "citation_support")


def judge_answer(query: Query, state: AssistantState, judges: Judges) -> dict[str, Any]:
    """Nugget and citation verdicts for one answered question."""
    result, chunks = state["result"], state.get("chunks", [])
    nuggets = [
        {"nugget_id": n.nugget_id, "nugget": n.text}
        | judges.nugget(query.title, n.text, result.answer).model_dump()
        for n in query.nuggets
    ]
    citations = []
    # One verdict per cited source: the claim is every sentence carrying [n], so a source
    # cited twice would get the same input judged (and counted) twice.
    for source in sorted({citation.source for citation in result.citations}):
        claim = claim_for(result.answer, source)
        entry = {"source": source, "chunk_id": chunks[source - 1].chunk_id}
        if claim:
            verdict = judges.citation(claim, chunks[source - 1].text, source)
            entry |= {"claim": claim} | verdict.model_dump()
        else:  # a citation no sentence points to supports nothing; counted as failed
            entry |= {"claim": "", "passed": False, "reason": "no [n] marker in the answer"}
        citations.append(entry)
    return {"nuggets": nuggets, "citations": citations}


def evaluate(query: Query, graph: Any, judges: Judges, settings: Settings) -> dict[str, Any]:
    state, record = run_question(graph, query_text(query, "title_body"), settings, callbacks=[])
    seconds = record.total_latency_ms / 1000
    print(f"  {query.query_id}: {record.status} in {seconds:.1f}s", flush=True)
    result = state.get("result")
    raw = state.get("raw_answer")
    row: dict[str, Any] = {
        "query_id": query.query_id,
        "status": record.status,
        "answer": result.answer if result else None,
        "raw_citations": len(raw.citations) if raw else 0,
        "top8_has_relevant": bool(set(record.retrieved_ids[:8]) & query.relevant_ids)
        if query.nuggets
        else None,
        "cited_relevant": sum(1 for cid in record.cited_ids if cid in query.relevant_ids),
        "record": record.model_dump(),
    }
    if not query.nuggets:  # unlabelled extra sets: only the status counts
        return row
    if result and result.status == "answered":
        row |= judge_answer(query, state, judges)
        row["share_with_citation"] = share_with_citation(result.answer)
        row["nugget_recall"] = mean_or_none([n["passed"] for n in row["nuggets"]])
    else:  # declined, out of scope or failed: no answer, so no nugget is covered
        row["nugget_recall"] = 0.0
    return row


def share(rows: list[dict[str, Any]], statuses: set[str]) -> float | None:
    return ratio(sum(r["status"] in statuses for r in rows), len(rows))


def summarise(rows: list[dict[str, Any]], settings: Settings) -> dict[str, Any]:
    answered = [r for r in rows if r["status"] == "answered"]
    citations = [c for r in answered for c in r.get("citations", [])]
    records = [r["record"] for r in rows]
    verdicts = [v for r in answered for v in r.get("nuggets", []) + r.get("citations", [])]
    judge_cost = sum(cost_usd(settings.judge_model, **v["usage"]) for v in verdicts if "usage" in v)
    declined = {"insufficient_context", "out_of_scope"}
    latencies = [r["total_latency_ms"] / 1000 for r in records]
    cited = sum(len(r["cited_ids"]) for r in records)
    cited_relevant = sum(r.get("cited_relevant", 0) for r in rows)
    return {
        "n": len(rows),
        "status_counts": {s: sum(r["status"] == s for r in rows) for s in sorted(STATUSES)},
        "nugget_recall": mean_or_none([r["nugget_recall"] for r in rows if "nugget_recall" in r]),
        "citation_support": ratio(sum(c["passed"] for c in citations), len(citations)),
        "raw_citations": sum(r["raw_citations"] for r in rows),
        "dropped_citations": sum(r["dropped_citations"] for r in records),
        "downgraded_answers": sum(r["downgraded"] for r in records),
        "share_sentences_with_citation": mean_or_none(
            [r["share_with_citation"] for r in answered if "share_with_citation" in r]
        ),
        "cited_chunks_labelled_relevant": ratio(cited_relevant, cited),
        "declined": share(rows, declined),
        "declined_top8_relevant": share([r for r in rows if r.get("top8_has_relevant")], declined),
        "declined_top8_not_relevant": share(
            [r for r in rows if r.get("top8_has_relevant") is False], declined
        ),
        "out_of_scope": share(rows, {"out_of_scope"}),
        "latency_p50_s": percentile(latencies, 50),
        "latency_p95_s": percentile(latencies, 95),
        "answer_cost_per_question_usd": sum(r["cost_usd"] for r in records) / len(records),
        "judge_cost_total_usd": judge_cost,
    }


STATUSES = {"answered", "insufficient_context", "out_of_scope", "error"}


def load_extra_set(name: str) -> list[Query]:
    """Unlabelled questions written for this repo: no nuggets, only the expected status."""
    path = DATASETS / f"{name}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [
        Query(query_id=r["query_id"], title=r["question"], body="", reference_answer="", nuggets=[])
        for r in rows
    ]


def check_gate(summary: dict[str, Any], thresholds: dict[str, Any]) -> bool:
    """True when every gated metric is at least its recorded value minus the margin."""
    ok = True
    for metric in GATED:
        floor = thresholds["gate"][metric] - thresholds["gate_margin"]
        value = summary[metric] or 0.0
        verdict = "ok" if value >= floor else "FAIL"
        ok = ok and value >= floor
        print(f"gate {metric:17} {value:.4f} >= {floor:.4f}  {verdict}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--split", choices=["dev", "test"])
    which.add_argument("--set", choices=["unanswerable", "off_topic"])
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid"])
    parser.add_argument("--prompt-version", default="v1")
    gate_help = "dev run of the setup in thresholds.yaml; exit 1 on a drop"
    parser.add_argument("--gate", action="store_true", help=gate_help)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    thresholds = yaml.safe_load(THRESHOLDS.read_text())
    if args.gate:
        if thresholds["gate"] is None:
            raise SystemExit("No gate recorded in thresholds.yaml yet (M6 run step 3).")
        args.split, args.retriever = "dev", thresholds["gate"]["retriever"]
        args.prompt_version = thresholds["gate"]["prompt_version"]
    if args.retriever is None:
        parser.error("--retriever is required without --gate")

    settings = Settings().model_copy(
        update={"retriever": args.retriever, "prompt_version": args.prompt_version}
    )
    queries = load_split(settings, args.split) if args.split else load_extra_set(args.set)
    graph, judges = build_assistant(settings), build_judges(settings)
    # Threads, not async: each question is independent and waits on network calls.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(lambda q: evaluate(q, graph, judges, settings), queries))

    summary = summarise(rows, settings)
    name = args.split or args.set
    out = RESULTS_DIR / f"answers_{name}_{args.retriever}_{args.prompt_version}.json"
    out.parent.mkdir(exist_ok=True)
    snapshot = settings.model_dump(mode="json", exclude=SECRET_FIELDS)
    payload = {"git_sha": git_sha(), "settings": snapshot, "summary": summary, "rows": rows}
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"{name} / {args.retriever} / prompt {args.prompt_version}:")
    for key, value in summary.items():
        print(f"  {key:34} {value:.4f}" if isinstance(value, float) else f"  {key:34} {value}")
    print(f"wrote {out}")
    if args.gate and not check_gate(summary, thresholds):
        sys.exit(1)


if __name__ == "__main__":
    main()
