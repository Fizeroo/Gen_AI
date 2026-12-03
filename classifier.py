"""Reproducible topic routing with abstention for uncertain inputs."""

import csv
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TOPIC_MAP = {
    "health": "health",
    "permits_border": "permits",
    "weather_safety": "weather",
    "gear_route": "gear",
    "out_of_scope": "out_of_scope",
}
TOPIC_LABELS = {
    "health": "Высота и здоровье",
    "permits": "Разрешения и граница",
    "weather": "Погода и безопасность",
    "gear": "Снаряжение и маршрут",
}


def read_examples(split):
    with (ROOT / "data" / f"topics_{split}.csv").open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    return [row["text"] for row in rows], [TOPIC_MAP[row["topic"]] for row in rows]


@lru_cache(maxsize=1)
def train():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    texts, labels = read_examples("train")
    model = make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)),
        LogisticRegression(C=8, max_iter=1000, random_state=42),
    )
    return model.fit(texts, labels)


def classify(text):
    if not text.strip():
        return {"topic": None, "confidence": 0.0}
    model = train()
    probabilities = model.predict_proba([text.strip()])[0]
    first, second, *_ = probabilities.argsort()[::-1]
    confidence = float(probabilities[first])
    topic = str(model.classes_[first])
    certain = confidence >= 0.40 and confidence - probabilities[second] >= 0.10
    return {"topic": topic if certain and topic in TOPIC_LABELS else None,
            "confidence": confidence}


if __name__ == "__main__":
    from sklearn.metrics import classification_report

    questions, expected = read_examples("test")
    predictions = [classify(question)["topic"] or "unknown" for question in questions]
    print(classification_report(expected, predictions, zero_division=0))
    print(f"Correct: {sum(a == b for a, b in zip(expected, predictions))}/{len(expected)}")
