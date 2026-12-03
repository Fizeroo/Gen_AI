"""Reproducible audit of the shipped summit forest against the raw expedition CSVs.

Run from this directory:  python ml_audit.py [--splits N]

Inputs (relative to this file only): data/members.csv, data/peaks.csv,
models/summit_forest.npz.  Output: printed report plus ml_audit_results.json,
which expedition_view.py reads so the app never needs the raw CSVs.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from summit import ROLES, predict_success

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "ml_audit_results.json"
SEED = 42
NUMS = ["height_metres", "age", "oxygen_used"]
CATS = ["season", "sex", "expedition_role"]
PROFILE = {"peak_height": 8000, "season": "Spring", "sex": "M", "role": "Climber"}
TARGET_AGES = (60, 70)
AGE_WINDOW = 4          # comparable cohort: |age - target| <= 4, known (not imputed) age
MIN_COMPARABLE_HEIGHT = 8000
BINS = np.linspace(0, 1, 11)


# ---------------------------------------------------------------- data prep
def load():
    members_path, peaks_path = DATA / "members.csv", DATA / "peaks.csv"
    for path in (members_path, peaks_path):
        if not path.is_file():
            raise SystemExit(f"Missing {path.relative_to(ROOT)}. Place members.csv and peaks.csv in data/.")
    m = pd.read_csv(members_path, low_memory=False,
                    usecols=["peak_id", "expedition_id", "hired", "success", *CATS, "age", "oxygen_used"])
    p = pd.read_csv(peaks_path, usecols=["peak_id", "height_metres"])
    steps = {"raw_member_rows": len(m), "peaks": len(p)}
    df = m.loc[~m.hired.astype(bool)]
    steps["after_drop_hired"] = len(df)
    df = df.merge(p, on="peak_id", how="left", validate="many_to_one")
    steps["missing_height"] = int(df.height_metres.isna().sum())
    df = df.dropna(subset=["height_metres"])
    steps["missing_sex"] = int(df.sex.isna().sum())
    df = df.dropna(subset=["sex"])
    steps["unknown_season"] = int(df.season.eq("Unknown").sum())
    df = df.loc[df.season.ne("Unknown")].copy()
    steps["role_missing_filled_unknown"] = int(df.expedition_role.isna().sum())
    df["expedition_role"] = df.expedition_role.fillna("Unknown")
    df["oxygen_used"] = df.oxygen_used.astype(int)
    df["success"] = df.success.astype(bool).astype(int)
    df["age_known"] = df.age.notna()
    steps["eligible_rows"] = len(df)
    steps["eligible_expeditions"] = int(df.expedition_id.nunique())
    return df.reset_index(drop=True), steps


# ---------------------------------------------------- shipped forest, vectorised
def load_forest():
    with np.load(ROOT / "models" / "summit_forest.npz", allow_pickle=False) as archive:
        return dict(archive)


def forest_predict(forest, frame, chunk=4000):
    """Vectorised replica of summit.predict_success (checked against it below)."""
    out = np.empty(len(frame))
    roots = forest["roots"]
    for start in range(0, len(frame), chunk):
        part = frame.iloc[start:start + chunk]
        scaled = (part[NUMS].to_numpy(float) - forest["mean"]) / forest["scale"]
        onehots = [part[c].to_numpy()[:, None] == forest[c][None, :] for c in CATS]
        x = np.hstack([scaled, *onehots]).astype(np.float32)
        nodes = np.tile(roots, (len(x), 1))
        rows = np.arange(len(x))[:, None].repeat(len(roots), 1)
        while True:
            left = forest["left"][nodes]
            active = left >= 0
            if not active.any():
                break
            feat = np.where(active, forest["feature"][nodes], 0)
            go_left = x[rows, feat] <= forest["threshold"][nodes]
            step = np.where(go_left, left, forest["right"][nodes])
            nodes = np.where(active, roots[None, :] + step, nodes)
        out[start:start + chunk] = forest["prob"][nodes].mean(axis=1)
    return out


# ----------------------------------------------------------------- metrics
def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def calibration(y, prob):
    idx = np.clip(np.digitize(prob, BINS) - 1, 0, len(BINS) - 2)
    rows, ece = [], 0.0
    for b in range(len(BINS) - 1):
        mask = idx == b
        n = int(mask.sum())
        if n == 0:
            continue
        pred, obs = float(prob[mask].mean()), float(y[mask].mean())
        ece += n / len(y) * abs(obs - pred)
        rows.append({"bin": f"{BINS[b]:.1f}-{BINS[b + 1]:.1f}", "n": n,
                     "mean_predicted": pred, "observed": obs})
    return rows, ece


def score(y, prob):
    prob = np.clip(prob, 1e-6, 1 - 1e-6)
    base = brier_score_loss(y, np.full_like(prob, y.mean()))
    bins, ece = calibration(y, prob)
    brier = brier_score_loss(y, prob)
    return {"roc_auc": roc_auc_score(y, prob), "brier": brier,
            "brier_skill_vs_base_rate": 1 - brier / base, "log_loss": log_loss(y, prob),
            "ece": ece, "mean_predicted": float(prob.mean()), "observed_rate": float(y.mean()),
            "calibration_bins": bins}


def pipeline(model):
    return make_pipeline(ColumnTransformer([
        ("num", StandardScaler(), NUMS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATS),
    ]), model)


def candidates():
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "refit_forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=5,
                                               random_state=SEED, n_jobs=-1),
    }


def profile_frame(age, oxygen):
    return pd.DataFrame([{"height_metres": PROFILE["peak_height"], "age": age, "oxygen_used": int(oxygen),
                          "season": PROFILE["season"], "sex": PROFILE["sex"],
                          "expedition_role": PROFILE["role"]}])


def lr_export(fitted):
    """Plain-number logistic regression so the app can draw its curve without sklearn."""
    transform, model = fitted.steps[0][1], fitted.steps[1][1]
    scaler = transform.named_transformers_["num"]
    encoder = transform.named_transformers_["cat"]
    coef = model.coef_[0]
    cats = {c: [str(v) for v in values] for c, values in zip(CATS, encoder.categories_)}
    out = {"intercept": float(model.intercept_[0]),
           "num_mean": scaler.mean_.tolist(), "num_scale": scaler.scale_.tolist(),
           "num_coef": coef[:3].tolist(), "categories": cats, "cat_coef": {}}
    offset = 3
    for c in CATS:
        n = len(cats[c])
        out["cat_coef"][c] = coef[offset:offset + n].tolist()
        offset += n
    return out


# ------------------------------------------------------------------- audit
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", type=int, default=5,
                        help="extra GroupShuffleSplit seeds for stability (primary seed 42 always runs)")
    args = parser.parse_args()
    report = {}
    df, steps = load()
    report["preparation"] = steps
    print("== Preparation (notebook 06 rules) ==")
    for key, value in steps.items():
        print(f"  {key:32s} {value:>8,}")

    # ---- reproduce 60/70 with the shipped forest
    forest = load_forest()
    report["forest_categories"] = {c: [str(v) for v in forest[c]] for c in CATS}
    print("\n== Shipped forest: 8000 m, Spring, M, Climber ==")
    reproduced = []
    for age in TARGET_AGES:
        for oxygen in (True, False):
            p = predict_success(PROFILE["peak_height"], PROFILE["season"], age, PROFILE["sex"],
                                oxygen, PROFILE["role"])
            reproduced.append({"age": age, "oxygen": oxygen, "forest": p})
            print(f"  age {age}, oxygen {'yes' if oxygen else 'no ':3s}: {p:.1%}  (rounded {round(p * 100):d}%)")
    curve = [{"age": a, "with_oxygen": predict_success(8000, "Spring", a, "M", True),
              "without_oxygen": predict_success(8000, "Spring", a, "M", False)} for a in range(15, 81)]
    report["forest_age_curve"] = curve
    span = [c["with_oxygen"] for c in curve], [c["without_oxygen"] for c in curve]
    print(f"  curve 15-80 with O2 range {min(span[0]):.0%}-{max(span[0]):.0%}, "
          f"without O2 {min(span[1]):.0%}-{max(span[1]):.0%}")

    # vectorised replica must equal the shipped scalar function
    check = df.loc[df.expedition_role.isin(ROLES)].sample(300, random_state=SEED).copy()
    check["age"] = check.age.fillna(40)
    scalar = [predict_success(float(r.height_metres), r.season, float(r.age), r.sex, int(r.oxygen_used),
                              r.expedition_role) for r in check.itertuples()
              if 5407 <= r.height_metres <= 8850 and 15 <= r.age <= 80]
    kept = check.loc[check.height_metres.between(5407, 8850) & check.age.between(15, 80)]
    assert np.allclose(forest_predict(forest, kept), scalar, atol=1e-12), "vectorised forest mismatch"
    print(f"  vectorised replica matches predict_success on {len(scalar)} sampled rows")

    # ---- ages and imputation
    known = df.loc[df.age_known, "age"]
    ages = {
        "missing_age_rows": int((~df.age_known).sum()),
        "missing_age_share": float((~df.age_known).mean()),
        "known_age_quantiles": {q: float(known.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "known_age_ge_60": int((known >= 60).sum()), "known_age_ge_65": int((known >= 65).sum()),
        "known_age_ge_70": int((known >= 70).sum()), "known_age_ge_75": int((known >= 75).sum()),
        "known_age_lt_15": int((known < 15).sum()), "known_age_gt_80": int((known > 80).sum()),
        "success_rate_known_age": float(df.loc[df.age_known, "success"].mean()),
        "success_rate_missing_age": float(df.loc[~df.age_known, "success"].mean()),
    }
    hi = df.height_metres >= MIN_COMPARABLE_HEIGHT
    ages["missing_age_share_8000m"] = float((~df.loc[hi, "age_known"]).mean())
    report["ages"] = ages
    print("\n== Ages ==")
    print(f"  missing ages: {ages['missing_age_rows']:,} ({ages['missing_age_share']:.1%}); "
          f"on >=8000 m peaks {ages['missing_age_share_8000m']:.1%}")
    print("  known-age quantiles: " + ", ".join(f"p{int(q * 100)}={v:.0f}"
                                               for q, v in ages['known_age_quantiles'].items()))
    print(f"  known age >=60: {ages['known_age_ge_60']:,}  >=65: {ages['known_age_ge_65']:,}  "
          f">=70: {ages['known_age_ge_70']:,}  >=75: {ages['known_age_ge_75']:,}")
    print(f"  known age <15: {ages['known_age_lt_15']:,}  >80: {ages['known_age_gt_80']:,} (outside app range)")
    print(f"  success rate known age {ages['success_rate_known_age']:.1%} vs missing age "
          f"{ages['success_rate_missing_age']:.1%} -> missingness is informative; median fill hides it")

    # ---- truly comparable cohorts
    print(f"\n== Comparable cohorts (declared) ==\n  rule: eligible row, peak >= {MIN_COMPARABLE_HEIGHT} m, "
          f"Spring, sex M, role Climber, oxygen as stated, KNOWN age within +/-{AGE_WINDOW} y")
    base = df.loc[hi & df.season.eq("Spring") & df.sex.eq("M")]
    report["cohort_rule"] = (f"Eligible (non-hired, known height/sex, known season) members on peaks "
                             f">= {MIN_COMPARABLE_HEIGHT} m, Spring, sex M, expedition_role == 'Climber', "
                             f"matching oxygen_used, known age with |age - target| <= {AGE_WINDOW}.")
    cohorts = []
    for age in TARGET_AGES:
        for oxygen in (1, 0):
            o2 = base.oxygen_used.eq(oxygen)
            window = base.age.sub(age).abs().le(AGE_WINDOW)
            strict = base.loc[o2 & window & base.expedition_role.eq("Climber")]
            any_role = base.loc[o2 & window]
            k, n = int(strict.success.sum()), len(strict)
            lo, up = wilson(k, n)
            forest_p = next(r["forest"] for r in reproduced if r["age"] == age and r["oxygen"] == bool(oxygen))
            row = {"age": age, "oxygen": bool(oxygen), "rows": n, "expeditions": int(strict.expedition_id.nunique()),
                   "successes": k, "observed": k / n if n else None, "wilson_low": lo, "wilson_high": up,
                   "rows_any_role": len(any_role), "observed_any_role": float(any_role.success.mean()) if len(any_role) else None,
                   "missing_age_rows_excluded": int((o2 & base.age.isna() & base.expedition_role.eq("Climber")).sum()),
                   "forest": forest_p}
            cohorts.append(row)
            obs = f"{row['observed']:.0%} (95% CI {lo:.0%}-{up:.0%})" if n else "n/a"
            print(f"  age {age} O2 {'yes' if oxygen else 'no '}: {n:4d} rows / {row['expeditions']:3d} expeditions, "
                  f"observed {obs}; any role {row['rows_any_role']} rows; forest {forest_p:.0%}")
    report["comparable_cohorts"] = cohorts
    print(f"  (missing-age Climbers on >=8000 m Spring M are excluded, not imputed: "
          f"{cohorts[0]['missing_age_rows_excluded']:,} with O2, "
          f"{cohorts[1]['missing_age_rows_excluded']:,} without)")

    # ---- held-out expedition split
    def run_split(seed, keep=False):
        train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                           .split(df, groups=df.expedition_id))
        assert set(df.iloc[train].expedition_id).isdisjoint(df.iloc[test].expedition_id)
        median = float(df.iloc[train].age.median())
        frame = df.assign(age=df.age.fillna(median))
        x, y = frame[NUMS + CATS], frame.success.to_numpy()
        result = {"seed": seed, "train_rows": len(train), "test_rows": len(test),
                  "train_expeditions": int(df.iloc[train].expedition_id.nunique()),
                  "test_expeditions": int(df.iloc[test].expedition_id.nunique()),
                  "imputed_median_age": median,
                  "test_missing_age": int((~df.iloc[test].age_known).sum()), "models": {}}
        fitted = {}
        for name, model in candidates().items():
            fitted[name] = pipeline(model).fit(x.iloc[train], y[train])
            result["models"][name] = score(y[test], fitted[name].predict_proba(x.iloc[test])[:, 1])
        result["models"]["shipped_forest"] = score(y[test], forest_predict(forest, frame.iloc[test]))
        known_test = test[df.iloc[test].age_known.to_numpy()]
        result["known_age_test_auc"] = {
            name: roc_auc_score(y[known_test], fitted[name].predict_proba(x.iloc[known_test])[:, 1])
            for name in fitted}
        if keep:
            result["_fitted"] = fitted
        return result

    print("\n== Held-out expedition split (GroupShuffleSplit, test 20%, seed 42) ==")
    primary = run_split(SEED, keep=True)
    fitted = primary.pop("_fitted")
    print(f"  train {primary['train_rows']:,} rows / {primary['train_expeditions']:,} expeditions; "
          f"test {primary['test_rows']:,} rows / {primary['test_expeditions']:,} expeditions")
    print(f"  train-fold median age used for imputation: {primary['imputed_median_age']:.0f}; "
          f"test rows imputed: {primary['test_missing_age']:,}")
    header = f"  {'model':22s} {'AUC':>6s} {'Brier':>7s} {'BSS':>6s} {'LogLoss':>8s} {'ECE':>6s} {'mean p':>7s} {'obs':>6s}"
    print(header)
    for name, m in primary["models"].items():
        print(f"  {name:22s} {m['roc_auc']:6.3f} {m['brier']:7.4f} {m['brier_skill_vs_base_rate']:6.3f} "
              f"{m['log_loss']:8.4f} {m['ece']:6.3f} {m['mean_predicted']:7.3f} {m['observed_rate']:6.3f}")
    print("  note: shipped forest's training rows are undocumented; if they include this test fold its "
          "scores are optimistic.")
    for name, m in primary["models"].items():
        print(f"\n  calibration bins - {name}")
        print(f"    {'bin':9s} {'n':>6s} {'pred':>6s} {'obs':>6s}")
        for b in m["calibration_bins"]:
            print(f"    {b['bin']:9s} {b['n']:6d} {b['mean_predicted']:6.3f} {b['observed']:6.3f}")
    print("\n  AUC on test rows with KNOWN age: " + ", ".join(
        f"{k} {v:.3f}" for k, v in primary["known_age_test_auc"].items()))

    print("\n  same profiles from the held-out-trained models:")
    profile_rows = []
    for age in TARGET_AGES:
        for oxygen in (True, False):
            row = {"age": age, "oxygen": oxygen,
                   "forest": next(r["forest"] for r in reproduced if r["age"] == age and r["oxygen"] == oxygen)}
            for name, model in fitted.items():
                row[name] = float(model.predict_proba(profile_frame(age, oxygen))[:, 1][0])
            profile_rows.append(row)
            print(f"    age {age} O2 {'yes' if oxygen else 'no '}: shipped {row['forest']:.0%}, "
                  f"refit forest {row['refit_forest']:.0%}, logistic {row['logistic_regression']:.0%}")
    report["profile_comparison"] = profile_rows
    report["primary_split"] = primary
    report["logistic_regression_params"] = lr_export(fitted["logistic_regression"])

    # ---- stability over extra seeds
    seeds = list(range(args.splits))
    stability = []
    if seeds:
        print(f"\n== Stability over {len(seeds)} extra group splits (seeds {seeds}) ==")
        for seed in seeds:
            r = run_split(seed)
            stability.append({"seed": seed, **{f"{n}_{k}": r["models"][n][k] for n in r["models"]
                                               for k in ("roc_auc", "brier", "ece")}})
        table = pd.DataFrame(stability).drop(columns="seed")
        summary = table.agg(["mean", "std"]).T
        print(summary.round(4).to_string())
    report["stability"] = stability
    OUT.write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")
    print(f"\nWrote {OUT.name}")


if __name__ == "__main__":
    main()
