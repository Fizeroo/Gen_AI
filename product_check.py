"""Replay product dialogues through the real dialogue handler and LM Studio.

    python product_check.py --output product_run.json [--scenarios PRODUCT_CHECKS.json]

Each scenario is a list of user turns sent to ``dialogue.respond`` with the state carried
between turns, exactly as the Streamlit page does. The script records the visible answer,
status, slots, plan card presence, sources, the per-phase timings and wall time per turn.
No answers are graded here: grading is a separate, independent step.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
DEFAULT = [
    {"id": "A", "turns": ["Я хочу пойти в горы в ала арчу, но я новичок и ничего не знаю",
                          "На три часа, в субботу"]},
    {"id": "A2", "turns": ["Я хочу пойти в горы в ала арчу, но я новичок и ничего не знаю",
                           "часа три", "в субботу"]},
    {"id": "B", "turns": ["Как оплачивается вход?"]},
    {"id": "C", "turns": ["Хочу впервые в Ала-Арчу на три часа в субботу",
                          "Не в субботу, а в январе", "Со мной родители", "А если на Иссык-Куль?"]},
    {"id": "D", "turns": ["Какая погода в Ала-Арче сегодня?", "Тропа к Разбитому сердцу открыта сегодня?"]},
]


def run(scenarios):
    from dialogue import respond

    results = []
    for scenario in scenarios:
        state, turns = None, []
        for text in scenario["turns"]:
            started = perf_counter()
            reply = respond(text, state)
            elapsed = perf_counter() - started
            state = reply["state"]
            turns.append({
                "user": text, "seconds": round(elapsed, 3), "status": reply.get("status"),
                "answer": reply.get("answer"), "plan": reply.get("plan") or "",
                "card": reply.get("card"), "slots": state.get("slots"),
                "topic": reply.get("topic"), "confidence": reply.get("confidence"),
                "timings": reply.get("timings"),
                "sources": [{"title": s["title"], "url": s["url"]} for s in reply.get("sources", [])],
            })
            print(f"[{scenario['id']}] {elapsed:6.2f}s {reply.get('status'):<10} {text[:50]}", flush=True)
        results.append({"id": scenario["id"], "turns": turns})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenarios", type=Path)
    args = parser.parse_args()
    scenarios = (json.loads(args.scenarios.read_text(encoding="utf-8"))
                 if args.scenarios else DEFAULT)
    results = run(scenarios)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
