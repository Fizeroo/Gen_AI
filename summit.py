"""Historical summit-success estimates from the team's Himalayan forest."""

from functools import lru_cache
from numbers import Integral, Real
from pathlib import Path

import numpy as np

__all__ = ["ROLES", "predict_success", "explain_prediction"]

H_MIN, H_MAX = 5407, 8850
SEASONS = ("Spring", "Summer", "Autumn", "Winter")
ROLES = ("Climber", "Leader", "Deputy Leader", "Member", "Unknown")


@lru_cache(maxsize=1)
def _forest():
    with np.load(Path(__file__).with_name("models") / "summit_forest.npz",
                 allow_pickle=False) as archive:
        return dict(archive)


def predict_success(peak_height, season, age, sex, oxygen, role="Climber") -> float:
    """Return the forest's estimated summit probability for one profile."""
    if (not isinstance(peak_height, Real) or isinstance(peak_height, bool)
            or not H_MIN <= peak_height <= H_MAX):
        raise ValueError(f"Высота должна быть от {H_MIN} до {H_MAX} м.")
    if not isinstance(age, Real) or isinstance(age, bool) or not 15 <= age <= 80:
        raise ValueError("Возраст должен быть от 15 до 80 лет.")
    if not isinstance(season, str) or season not in SEASONS:
        raise ValueError("Сезон должен быть Spring, Summer, Autumn или Winter.")
    if not isinstance(sex, str) or sex not in ("M", "F"):
        raise ValueError("Пол должен быть M или F.")
    if not isinstance(oxygen, (bool, np.bool_, Integral)) or oxygen not in (0, 1):
        raise ValueError("Кислород должен быть True, False, 1 или 0.")
    if not isinstance(role, str) or role not in ROLES:
        raise ValueError(f"Допустимые роли: {', '.join(ROLES)}.")

    forest = _forest()
    scaled = (np.array([peak_height, age, int(oxygen)]) - forest["mean"]) / forest["scale"]
    features = np.concatenate([
        scaled, forest["season"] == season, forest["sex"] == sex,
        forest["expedition_role"] == role,
    ]).astype(np.float32)
    roots = forest["roots"]
    nodes = roots.copy()
    while np.any(active := forest["left"][nodes] >= 0):
        current = nodes[active]
        go_left = features[forest["feature"][current]] <= forest["threshold"][current]
        nodes[active] = roots[active] + np.where(
            go_left, forest["left"][current], forest["right"][current]
        )
    return float(forest["prob"][nodes].mean())


def explain_prediction(peak_height, season, age, sex, oxygen, role="Climber") -> list[str]:
    """Describe the estimate and comparisons that vary one input at a time."""
    base = predict_success(peak_height, season, age, sex, oxygen, role)
    with_oxygen = predict_success(peak_height, season, age, sex, True, role)
    without_oxygen = predict_success(peak_height, season, age, sex, False, role)
    lines = [
        f"По данным экспедиций в Гималаях модель оценивает шанс достичь вершины в {base:.0%}.",
        f"При прочих равных модель даёт {with_oxygen:.0%} с кислородом "
        f"и {without_oxygen:.0%} без него. Это сравнение оценок модели.",
    ]
    lower = max(H_MIN, peak_height - 500)
    if lower < peak_height:
        lower_score = predict_success(lower, season, age, sex, oxygen, role)
        lines.append(f"Модель даёт {lower_score:.0%} на {lower:.0f} м "
                     f"и {base:.0%} на {peak_height:.0f} м.")
    if age >= 65:
        lines.append("В исторических данных мало участников в возрасте от 65 лет.")
    lines.append("Оценка отражает исторические данные Гималаев. "
                 "Применимость к Тянь-Шаню и индивидуальному риску не проверена.")
    return lines
