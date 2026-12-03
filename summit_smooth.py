"""Calibrated summit estimate from the smoothed logistic model (see ml_smooth.py, ML_AUDIT.md).

The model is stored as additive logit tables in models/summit_smooth.json, so the app needs
neither scikit-learn nor the raw expedition CSVs. Inputs follow summit.predict_success.
"""
from functools import lru_cache
import json
import math
from pathlib import Path

from summit import predict_success as forest_success

__all__ = ["smooth_success", "smooth_report"]

PATH = Path(__file__).with_name("models") / "summit_smooth.json"


@lru_cache(maxsize=1)
def smooth_report():
    return json.loads(PATH.read_text(encoding="utf-8"))


def _interp(x, xs, ys):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if xs[mid] <= x else (lo, mid)
    share = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + share * (ys[hi] - ys[lo])


def smooth_success(peak_height, season, age, sex, oxygen, role="Climber") -> float:
    """Return the smoothed model's historical summit share for one profile."""
    forest_success(peak_height, season, age, sex, oxygen, role)  # same input validation
    p = smooth_report()["params"]
    age_index = min(max(int(round(age)) - 15, 0), len(p["age"]) - 1)
    oxygen_height = max(peak_height, p["oxygen_height_floor"])
    oxygen_effect = int(oxygen) * (p["oxygen"][0] + p["oxygen"][1] * (oxygen_height - 8000) / 1000
                                   + p["oxygen"][2] * (age - 40) / 10)
    role_group = role if role in p["role_group"] else "Other"
    logit = (p["base"] + p["age"][age_index] + _interp(peak_height, p["height_grid"], p["height"])
             + oxygen_effect + p["season"][season] + p["sex"][sex] + p["role_group"][role_group])
    return 1 / (1 + math.exp(-logit))
