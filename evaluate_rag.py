"""Run the gold questions and write a reviewable JSON evaluation."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
from time import perf_counter

from classifier import classify
from rag import ROOT, ask_docs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "evaluation.json")
    parser.add_argument("--cases", type=Path, default=ROOT / "gold.csv")
    parser.add_argument("--trace", action="store_true", help="Store exact model context locally.")
    parser.add_argument("--jobs", type=int, choices=(1, 2), default=1)
    parser.add_argument("--dialogue", action="store_true",
                        help="Use the same first-turn dialogue handler as the hiking page.")
    args = parser.parse_args()
    with args.cases.open(encoding="utf-8-sig", newline="") as stream:
        gold = json.load(stream) if args.cases.suffix == ".json" else list(csv.DictReader(stream))

    def evaluate(case):
        started = perf_counter()
        context = [] if args.trace else None
        if args.dialogue:
            from dialogue import respond

            actual = respond(case["question"], None)
            routing = {"topic": actual.get("topic"), "confidence": actual.get("confidence", 0)}
        else:
            routing = classify(case["question"])
            actual = ask_docs(case["question"], routing["topic"], trace=context)
        elapsed = round(perf_counter() - started, 3)
        status_match = actual["status"] == case["expected_status"]
        expected_urls = case.get("expected_url", "").split()
        source_match = (any(source["url"] in expected_urls
                            for source in actual["sources"])
                        if expected_urls else None)
        row = {
            **case, "routing": routing, "seconds": elapsed,
            "actual": actual, "status_match": status_match,
            "source_match": source_match, "answer_correct": None, "review_reason": None,
        }
        if context is not None and not args.dialogue:
            row["context"] = context
        return row

    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for row in pool.map(evaluate, gold):
            results.append(row)
            print(f"{len(results)}/{len(gold)} {row['actual']['status']} {row['seconds']:.1f}s", flush=True)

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
