"""Evidence recall@4: baseline ranking in rag.py vs retrieval.rank. Needs LM Studio embeddings.

A case is a hit when every evidence group has at least one marker inside the top-4 chunks.
Run: python retrieval_recall.py   (same LM_STUDIO_* variables as evaluate_rag.py)
"""
import csv
import os

from classifier import classify
import rag
from retrieval import rank

# Literal substrings of the gold evidence; each inner tuple lists acceptable alternatives.
EVIDENCE = {
    "3": [("не более чем на 1 год",), ("3 (три) рабочих дня",)],
    "4": [("Выдача разрешения осуществляется руководителем",
           "обращаются в уполномоченный государственный орган в сфере регистрации населения")],
    "6": [("sleeping altitude of ≥2,450 m",)],
    "7": [("descent of 300 m",), ("descent is mandatory",)],
    "8": [("ataxia, confusion, and drowsiness",), ("dyspnea at rest",)],
    "9": [("2–3 nights at around 2,450",), ("500 m (1,650 ft) per night", "500 m (1,600 ft) per day")],
    "10": [("за 10 рабочих дней",)],
    "11": [("номеру 112",)],
    "13": [("contour lines and GPS", "Возьмите фонарик")],
    "16": [("Взрослые: 250 сомов",)],
}


def baseline(question, topic, chunks, scores, lexical):
    eligible = (i for i in range(len(chunks)) if scores[i] >= rag.MIN_SCORE)
    return sorted(eligible, key=lambda i: scores[i] + 0.25 * lexical[i]
                  + 0.025 * (chunks[i][0] == topic), reverse=True)[:rag.TOP_K]


def hit(case_id, chunks, ranked):
    text = " ".join(chunks[i][3] for i in ranked)
    return all(any(marker in text for marker in group) for group in EVIDENCE[case_id])


def main():
    model = os.getenv("LM_STUDIO_EMBED_MODEL", "multilingual-e5-small")
    base = os.getenv("LM_STUDIO_BASE_URL", "http://127.0.0.1:1234/v1").rstrip("/")
    doc_prefix, query_prefix = rag.EMBED_PREFIXES[os.getenv("LM_STUDIO_EMBED_FAMILY", "e5")]
    chunks = tuple(rag._chunks())
    matrix, vectorizer, lexical_index = rag._index(base, model, doc_prefix, chunks)
    with (rag.ROOT / "gold.csv").open(encoding="utf-8", newline="") as stream:
        gold = [row for row in csv.DictReader(stream) if row["id"] in EVIDENCE]
    totals = {"baseline": 0, "rank": 0}
    for row in gold:
        question, topic = row["question"], classify(row["question"])["topic"]
        scores = matrix @ rag._embed(base, [question], query_prefix, model)[0]
        lexical = (lexical_index @ vectorizer.transform([question]).T).toarray().ravel()
        results = {"baseline": baseline(question, topic, chunks, scores, lexical),
                   "rank": rank(question, topic, chunks, scores)}
        marks = []
        for name, ranked in results.items():
            ok = hit(row["id"], chunks, ranked)
            totals[name] += ok
            marks.append(f"{name}={'hit' if ok else 'miss'}")
        print(row["id"], topic, *marks)
    print({name: f"{count}/{len(gold)}" for name, count in totals.items()})


if __name__ == "__main__":
    main()
