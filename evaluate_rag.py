"""Run the gold questions and write a reviewable JSON evaluation."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from time import perf_counter

from classifier import classify
from rag import ROOT, ask_docs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation.json")
    args = parser.parse_args()
    with (ROOT / "gold.csv").open(encoding="utf-8", newline="") as stream:
        gold = list(csv.DictReader(stream))

    results = []
    for case in gold:
        routing = classify(case["question"])
        started = perf_counter()
        actual = ask_docs(case["question"], routing["topic"])
        elapsed = round(perf_counter() - started, 3)
        status_match = actual["status"] == case["expected_status"]
        source_match = (any(source["url"] in case["expected_url"].split()
                            for source in actual["sources"])
                        if case["expected_url"] else None)
        results.append({
            **case, "routing": routing, "seconds": elapsed,
            "actual": actual, "status_match": status_match,
            "source_match": source_match, "answer_correct": None, "review_reason": None,
        })
        print(f"{len(results)}/{len(gold)} {actual['status']} {elapsed:.1f}s", flush=True)

    summary = {
        "cases": len(results),
        "statuses": dict(Counter(row["actual"]["status"] for row in results)),
        "status_matches": sum(row["status_match"] for row in results),
        "source_hits": sum(row["source_match"] is True for row in results),
        "source_cases": sum(row["source_match"] is not None for row in results),
        "answer_correctness": "manual review",
    }
    args.output.write_text(json.dumps({"summary": summary, "results": results},
                                      ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(summary))
    return int(summary["status_matches"] != len(results) or
               summary["source_hits"] != summary["source_cases"])


if __name__ == "__main__":
    raise SystemExit(main())
