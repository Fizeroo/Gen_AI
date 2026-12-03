"""Smoothed, interpretable summit model compared with the shipped forest on the same splits.

Run from this directory (needs data/members.csv and data/peaks.csv, see README):

    python ml_smooth.py [--splits 5] [--bootstrap 100]

The model is a regularised logistic regression with cubic splines for age and peak height,
oxygen with oxygen x height and oxygen x age interactions, season, sex, a missing-age flag and
roles grouped into the five values the app accepts. No monotonicity is imposed.

Outputs ``models/summit_smooth.json``: additive lookup tables (logit contributions) that
``summit_smooth.py`` evaluates without scikit-learn, held-out metrics on the same
GroupShuffleSplit as ``ml_audit.py`` (seed 42) plus extra seeds, the training-data support
per age, and expedition-cluster bootstrap bands for the audited 8000 m profile.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, SplineTransformer

from ml_audit import (CATS, NUMS, SEED, forest_predict, load, load_forest, pipeline, score,
                      candidates)
from summit import H_MAX, H_MIN, ROLES, SEASONS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "models" / "summit_smooth.json"
AGES = np.arange(15, 81)
HEIGHTS = np.append(np.arange(H_MIN, H_MAX, 10), H_MAX).astype(float)
REF = {"height_metres": 8000.0, "age": 40.0, "oxygen_used": 0, "season": "Spring", "sex": "M",
       "role_group": "Climber", "age_missing": 0}
H_SCALE, A_SCALE = 1000.0, 10.0
OXYGEN_HEIGHT_FLOOR = 7000.0


def group_role(role):
    return role if role in ROLES else "Other"


def oxygen_terms(x):
    x = np.asarray(x, dtype=float)
    o, h, a = x[:, 0], x[:, 1], x[:, 2]
    # Oxygen was almost never used below 7000 m, so the oxygen x height term is held
    # constant there instead of being extrapolated linearly (see ML_AUDIT.md).
    h = np.maximum(h, OXYGEN_HEIGHT_FLOOR)
    return np.column_stack([o, o * (h - 8000) / H_SCALE, o * (a - 40) / A_SCALE])


def smooth_model(c=1.0):
    features = ColumnTransformer([
        ("age", SplineTransformer(n_knots=6, degree=3, knots="quantile", extrapolation="constant"),
         ["age"]),
        ("height", SplineTransformer(n_knots=6, degree=3, knots="quantile", extrapolation="constant"),
         ["height_metres"]),
        ("oxygen", FunctionTransformer(oxygen_terms), ["oxygen_used", "height_metres", "age"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["season", "sex", "role_group"]),
        ("missing", "passthrough", ["age_missing"]),
    ])
    return make_pipeline(features, LogisticRegression(C=c, max_iter=3000))


SMOOTH_COLUMNS = ["age", "height_metres", "oxygen_used", "season", "sex", "role_group", "age_missing"]


def prepare(df, median):
    frame = df.assign(age_missing=(~df.age_known).astype(int), age=df.age.fillna(median),
                      role_group=df.expedition_role.map(group_role))
    return frame


def rows(**overrides):
    return pd.DataFrame([{**REF, **overrides}])[SMOOTH_COLUMNS]


def export(model):
    """Additive logit tables; checked against the sklearn pipeline below."""
    def logit(frame):
        return model.decision_function(frame[SMOOTH_COLUMNS])

    base = logit(rows())[0]
    grid = lambda column, values: pd.DataFrame([{**REF, column: v} for v in values])
    age = logit(grid("age", AGES)) - base
    height = logit(grid("height_metres", HEIGHTS)) - base
    # oxygen effect is linear in (h - 8000)/1000 and (age - 40)/10 by construction
    o0 = logit(rows(oxygen_used=1))[0] - base
    oh = logit(rows(oxygen_used=1, height_metres=9000.0))[0] - logit(rows(height_metres=9000.0))[0] - o0
    oa = logit(rows(oxygen_used=1, age=50.0))[0] - logit(rows(age=50.0))[0] - o0
    cats = {}
    for column, values in (("season", SEASONS), ("sex", ("M", "F")), ("role_group", (*ROLES, "Other"))):
        cats[column] = {v: float(logit(rows(**{column: v}))[0] - base) for v in values}
    return {"base": float(base), "age": age.tolist(), 
            "height_grid": HEIGHTS.tolist(), "height": height.tolist(), "oxygen": [float(o0), float(oh), float(oa)],
            "oxygen_height_floor": OXYGEN_HEIGHT_FLOOR, **cats}


def table_logit(params, height, season, age, sex, oxygen, role):
    h = np.interp(height, params["height_grid"], params["height"])
    return (params["base"] + params["age"][int(round(age)) - 15] + h
            + oxygen * (params["oxygen"][0] + params["oxygen"][1]
                        * (max(height, params["oxygen_height_floor"]) - 8000) / H_SCALE
                        + params["oxygen"][2] * (age - 40) / A_SCALE)
            + params["season"][season] + params["sex"][sex] + params["role_group"][group_role(role)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=100)
    args = parser.parse_args()
    df, _ = load()
    forest = load_forest()
    out = {"model": ("Logistic regression (C=1): cubic splines for age and peak height (6 quantile knots, "
                     "constant extrapolation), oxygen with oxygen x height and oxygen x age terms, "
                     "season, sex, role grouped to Climber/Leader/Deputy Leader/Member/Unknown/Other, "
                     "missing-age flag with train-fold median fill. No monotonic constraint.")}

    def split(seed):
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                           .split(df, groups=df.expedition_id))
        median = float(df.iloc[train].age.median())
        frame = prepare(df, median)
        y = frame.success.to_numpy()
        smooth = smooth_model().fit(frame.iloc[train][SMOOTH_COLUMNS], y[train])
        result = {"seed": seed, "smooth_logistic": score(y[test], smooth.predict_proba(
            frame.iloc[test][SMOOTH_COLUMNS])[:, 1])}
        forest_frame = df.assign(age=df.age.fillna(median))
        if seed == SEED:
            result["shipped_forest"] = score(y[test], forest_predict(forest, forest_frame.iloc[test]))
        else:
            refit = pipeline(candidates()["refit_forest"]).fit(forest_frame.iloc[train][NUMS + CATS], y[train])
            result["refit_forest"] = score(y[test], refit.predict_proba(forest_frame.iloc[test][NUMS + CATS])[:, 1])
        # the audited profile region: >=8000 m, Spring, M, Climber, known age 56-74
        region = test[(df.iloc[test].height_metres >= 8000).to_numpy()]
        result["region_8000m_rows"] = int(len(region))
        if len(region) and seed == SEED:
            yr = y[region]
            for name, p in (("smooth_logistic", smooth.predict_proba(frame.iloc[region][SMOOTH_COLUMNS])[:, 1]),
                            ("shipped_forest", forest_predict(forest, forest_frame.iloc[region]))):
                result[f"{name}_8000m"] = {"auc": roc_auc_score(yr, p), "brier": float(np.mean((p - yr) ** 2)),
                                           "mean_predicted": float(p.mean()), "observed": float(yr.mean())}
        return result, smooth, frame

    primary, smooth, frame = split(SEED)
    for name in ("smooth_logistic", "shipped_forest"):
        m = primary[name]
        print(f"seed 42 {name:16s} AUC {m['roc_auc']:.3f} Brier {m['brier']:.4f} ECE {m['ece']:.3f}")
    for name in ("smooth_logistic_8000m", "shipped_forest_8000m"):
        print(name, {k: round(v, 3) for k, v in primary[name].items()})
    out["primary_split"] = primary
    stability = []
    for seed in range(args.splits):
        r, _, _ = split(seed)
        stability.append({"seed": seed, **{f"{n}_{k}": r[n][k] for n in ("smooth_logistic", "refit_forest")
                                           for k in ("roc_auc", "brier", "ece")}})
        print("seed", seed, {k: round(v, 4) for k, v in stability[-1].items() if k != "seed"})
    out["stability"] = stability

    # final model on all eligible rows; the held-out numbers above justify the choice
    median = float(df.age.median())
    full = prepare(df, median)
    y = full.success.to_numpy()
    final = smooth_model().fit(full[SMOOTH_COLUMNS], y)
    params = export(final)
    check = full.loc[full.height_metres.between(H_MIN, H_MAX) & full.age.between(15, 80)
                     & full.expedition_role.isin(ROLES) & full.age_known].sample(500, random_state=SEED)
    table = [table_logit(params, r.height_metres, r.season, r.age, r.sex, r.oxygen_used, r.expedition_role)
             for r in check.itertuples()]
    gap = np.abs(np.array(table) - final.decision_function(check[SMOOTH_COLUMNS]))
    print("table max gap", gap.max(), check.iloc[gap.argmax()].to_dict())
    assert gap.max() < 0.02, "table mismatch"
    out["params"] = params
    out["training"] = {"rows": int(len(full)), "expeditions": int(full.expedition_id.nunique()),
                       "median_age_fill": median}

    # data support: how many known-age rows exist near each age (+-2 y), all peaks and >=8000 m
    known = df.loc[df.age_known]
    bands = [5407, 6000, 6500, 7000, 7500, 8000, 8851]
    out["oxygen_support"] = [
        {"from": lo, "to": hi - 1, **{f"rows_oxygen_{o}": int(((df.height_metres >= lo) & (df.height_metres < hi)
                                                        & df.oxygen_used.eq(o)).sum()) for o in (0, 1)},
         **{f"observed_oxygen_{o}": float(df.loc[(df.height_metres >= lo) & (df.height_metres < hi)
                                                 & df.oxygen_used.eq(o)].success.mean()) for o in (0, 1)}}
        for lo, hi in zip(bands, bands[1:])]
    out["support"] = {
        "age": AGES.tolist(),
        "all_peaks": [int(known.age.sub(a).abs().le(2).sum()) for a in AGES],
        "8000m_spring_m": [int(known.loc[(known.height_metres >= 8000) & known.season.eq("Spring")
                                         & known.sex.eq("M")].age.sub(a).abs().le(2).sum()) for a in AGES],
    }

    # expedition-cluster bootstrap for the audited profile curve (sampling uncertainty only)
    rng = np.random.default_rng(SEED)
    groups = full.groupby("expedition_id").indices
    keys = np.array(list(groups))
    profile = lambda oxygen: pd.DataFrame([{**REF, "age": float(a), "oxygen_used": oxygen} for a in AGES])
    curves = {o: [] for o in (1, 0)}
    for b in range(args.bootstrap):
        take = np.concatenate([groups[k] for k in rng.choice(keys, size=len(keys), replace=True)])
        sample = full.iloc[take]
        model = smooth_model().fit(sample[SMOOTH_COLUMNS], sample.success.to_numpy())
        for o in curves:
            curves[o].append(model.predict_proba(profile(o)[SMOOTH_COLUMNS])[:, 1])
        if (b + 1) % 20 == 0:
            print(f"bootstrap {b + 1}/{args.bootstrap}", flush=True)
    point = {o: final.predict_proba(profile(o)[SMOOTH_COLUMNS])[:, 1] for o in (1, 0)}
    out["profile_8000m_spring_m_climber"] = {
        "ages": AGES.tolist(), "bootstrap_reps": args.bootstrap,
        **{name: {"estimate": point[o].tolist(),
                  "low": np.percentile(curves[o], 2.5, axis=0).tolist(),
                  "high": np.percentile(curves[o], 97.5, axis=0).tolist()}
           for name, o in (("with_oxygen", 1), ("without_oxygen", 0))}}
    for age in (60, 70):
        i = age - 15
        print(f"age {age}: with O2 {point[1][i]:.1%} "
              f"[{out['profile_8000m_spring_m_climber']['with_oxygen']['low'][i]:.1%}-"
              f"{out['profile_8000m_spring_m_climber']['with_oxygen']['high'][i]:.1%}], "
              f"without {point[0][i]:.1%} "
              f"[{out['profile_8000m_spring_m_climber']['without_oxygen']['low'][i]:.1%}-"
              f"{out['profile_8000m_spring_m_climber']['without_oxygen']['high'][i]:.1%}]")
    OUT.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
