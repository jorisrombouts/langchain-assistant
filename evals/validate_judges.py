"""Judge validation: you label 30 judged cases blind, then see how often the judge agrees.

Label:    uv run python -m evals.validate_judges label <answer-eval result>
Report:   uv run python -m evals.validate_judges report
Rejudge:  uv run python -m evals.validate_judges rejudge <answer-eval result>
          (same labelled cases, current judge prompts; for a judge prompt change)
The 30 labels were made on results/judge_validation_source_dev_bm25_v1.json.

Cases: 15 nugget verdicts and 15 citation verdicts sampled from one answer-eval result,
balanced on the judge's verdict. The verdict is never shown while you label. Labels are
appended to evals/judge_labels.jsonl, so labelling can stop and resume.
"""

import argparse
import json
import random
from pathlib import Path
from typing import Any

import yaml

from evals.judges import build_judges
from evals.queries import load_queries
from langchain_assistant.settings import Settings

LABELS = Path(__file__).parent / "judge_labels.jsonl"
THRESHOLDS = Path(__file__).parent / "thresholds.yaml"
PER_KIND = 15
SEED = 7


def candidates(
    result: dict[str, Any], questions: dict[str, str]
) -> dict[str, list[dict[str, Any]]]:
    """Every judged verdict in a result file, as a self-contained case per kind. Nugget cases
    carry the question title, as the judge saw it."""
    cases: dict[str, list[dict[str, Any]]] = {"nugget": [], "citation": []}
    for row in result["rows"]:
        for n in row.get("nuggets", []):
            case_id = f"{row['query_id']}/{n['nugget_id']}"
            question = questions[row["query_id"]]
            shown = {"question": question, "nugget": n["nugget"], "answer": row["answer"]}
            cases["nugget"].append({"case_id": case_id, "shown": shown, "judge": n["passed"]})
        for c in row.get("citations", []):
            if "usage" not in c:  # not judged (no sentence carried the marker)
                continue
            case_id = f"{row['query_id']}/[{c['source']}]"
            if any(case["case_id"] == case_id for case in cases["citation"]):
                continue  # older results judged a source once per citation; same input
            shown = {"claim": c["claim"], "chunk_id": c["chunk_id"]}
            cases["citation"].append({"case_id": case_id, "shown": shown, "judge": c["passed"]})
    return cases


def balanced_sample(
    cases: list[dict[str, Any]], n: int, rng: random.Random
) -> list[dict[str, Any]]:
    """About half judged pass and half judged fail; tops up from the other side if one is short."""
    passed = [c for c in cases if c["judge"]]
    failed = [c for c in cases if not c["judge"]]
    rng.shuffle(passed)
    rng.shuffle(failed)
    take_fail = min(len(failed), n // 2)
    take_pass = min(len(passed), n - take_fail)
    picked = failed[:take_fail] + passed[:take_pass]
    picked += failed[take_fail : take_fail + n - len(picked)]
    rng.shuffle(picked)
    return picked


def chunk_text(chunk_id: str) -> str:
    # shortcut: reads the BM25 index's record file; fine for 15 lookups.
    with (Path("data") / "bm25" / "corpus.jsonl").open() as records:
        for line in records:
            record = json.loads(line)
            if record["chunk_id"] == chunk_id:
                return record["text"]
    return "(chunk not found)"


def label(result_path: Path) -> None:
    result = json.loads(result_path.read_text())
    questions = {q.query_id: q.title for q in load_queries(Settings())}
    lines = LABELS.read_text().splitlines() if LABELS.exists() else []
    done = {json.loads(line)["case_id"] for line in lines}
    rng = random.Random(SEED)
    for kind, cases in candidates(result, questions).items():
        for case in balanced_sample(cases, PER_KIND, rng):
            if case["case_id"] in done:
                continue
            print("\n" + "=" * 80 + f"\n{kind.upper()} {case['case_id']}")
            if kind == "nugget":
                shown = case["shown"]
                print(f"\nQUESTION: {shown['question']}\n\nNUGGET: {shown['nugget']}")
                print(f"\nANSWER:\n{shown['answer']}")
                prompt = "Does the answer contain this fact? [p]ass / [f]ail: "
            else:
                source = chunk_text(case["shown"]["chunk_id"])
                print(f"\nCLAIM: {case['shown']['claim']}\n\nSOURCE:\n{source}")
                prompt = "Does the source support the claim? [p]ass / [f]ail: "
            answer = ""
            while answer not in {"p", "f"}:
                answer = input(prompt).strip().lower()
            entry = {"kind": kind, "case_id": case["case_id"], "human": answer == "p"}
            entry["judge"] = case["judge"]
            with LABELS.open("a") as labels:
                labels.write(json.dumps(entry) + "\n")


def rejudge(result_path: Path) -> None:
    """Judge the labelled cases again with the current judge prompts and compare."""
    settings = Settings()
    result = json.loads(result_path.read_text())
    questions = {q.query_id: q.title for q in load_queries(settings)}
    by_id = {c["case_id"]: c for cases in candidates(result, questions).values() for c in cases}
    judges = build_judges(settings)
    rows = []
    for labelled in (json.loads(line) for line in LABELS.read_text().splitlines()):
        shown = by_id[labelled["case_id"]]["shown"]
        if labelled["kind"] == "nugget":
            verdict = judges.nugget(shown["question"], shown["nugget"], shown["answer"])
        else:
            marker = int(labelled["case_id"].rsplit("[", 1)[1].rstrip("]"))
            verdict = judges.citation(shown["claim"], chunk_text(shown["chunk_id"]), marker)
        rows.append(labelled | {"judge": verdict.passed, "reason": verdict.reason})
    prompts = f"nugget_{judges.nugget_prompt.version}_citation_{judges.citation_prompt.version}"
    versions = f"{settings.judge_model}_{prompts}"
    out = Path("results") / f"judge_validation_{versions}.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"judge prompts: {versions}")
    print_agreement(rows)
    print(f"wrote {out}")


def report() -> None:
    print_agreement([json.loads(line) for line in LABELS.read_text().splitlines()])


def print_agreement(rows: list[dict[str, Any]]) -> None:
    bar = yaml.safe_load(THRESHOLDS.read_text())["min_judge_agreement"]
    for kind in ("nugget", "citation", "all"):
        subset = [r for r in rows if kind in ("all", r["kind"])]
        agree = sum(r["human"] == r["judge"] for r in subset)
        judge_pass_human_fail = sum(r["judge"] and not r["human"] for r in subset)
        judge_fail_human_pass = sum(r["human"] and not r["judge"] for r in subset)
        print(
            f"{kind:9} n={len(subset):2}  agree={agree:2}"
            f"  judge pass/human fail={judge_pass_human_fail}"
            f"  judge fail/human pass={judge_fail_human_pass}"
            f"  agreement={agree / len(subset):.2f}"
        )
    overall = sum(r["human"] == r["judge"] for r in rows) / len(rows)
    verdict = "OK" if overall >= bar else "POOR: switch to the flagship judge"
    print(f"bar {bar:.2f}: judge is {verdict}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("label").add_argument("result", type=Path)
    commands.add_parser("report")
    commands.add_parser("rejudge").add_argument("result", type=Path)
    args = parser.parse_args()
    if args.command == "label":
        label(args.result)
    elif args.command == "rejudge":
        rejudge(args.result)
    else:
        report()


if __name__ == "__main__":
    main()
