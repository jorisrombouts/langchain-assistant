"""Judge validation: you label 30 judged cases blind, then see how often the judge agrees.

Label:   uv run python -m evals.validate_judges label results/answers_dev_bm25_v1.json
Report:  uv run python -m evals.validate_judges report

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

LABELS = Path(__file__).parent / "judge_labels.jsonl"
THRESHOLDS = Path(__file__).parent / "thresholds.yaml"
PER_KIND = 15
SEED = 7


def candidates(result: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Every judged verdict in a result file, as a self-contained case per kind."""
    cases: dict[str, list[dict[str, Any]]] = {"nugget": [], "citation": []}
    for row in result["rows"]:
        for n in row.get("nuggets", []):
            case_id = f"{row['query_id']}/{n['nugget_id']}"
            shown = {"nugget": n["nugget"], "answer": row["answer"]}
            cases["nugget"].append({"case_id": case_id, "shown": shown, "judge": n["passed"]})
        for c in row.get("citations", []):
            if "usage" not in c:  # not judged (no sentence carried the marker)
                continue
            case_id = f"{row['query_id']}/[{c['source']}]"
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
    lines = LABELS.read_text().splitlines() if LABELS.exists() else []
    done = {json.loads(line)["case_id"] for line in lines}
    rng = random.Random(SEED)
    for kind, cases in candidates(result).items():
        for case in balanced_sample(cases, PER_KIND, rng):
            if case["case_id"] in done:
                continue
            print("\n" + "=" * 80 + f"\n{kind.upper()} {case['case_id']}")
            if kind == "nugget":
                shown = case["shown"]
                print(f"\nNUGGET: {shown['nugget']}\n\nANSWER:\n{shown['answer']}")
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


def report() -> None:
    rows = [json.loads(line) for line in LABELS.read_text().splitlines()]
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
    args = parser.parse_args()
    if args.command == "label":
        label(args.result)
    else:
        report()


if __name__ == "__main__":
    main()
