"""Follow-up to Demo 2's sex gap: does the deployed Arm 2 model (XGBoost + isotonic) work equally well
for women and men?

Demo 2 reported AUROC 0.71 (F) vs 0.74 (M) for the logistic regression on MIMIC-IV 2013+, with no CI.
This module re-checks the model we now serve, on both test sets, with:
  * AUROC by sex and its patient-level bootstrap CI, and the F - M difference with its CI
  * the gain over the guideline rule within each sex
  * calibration by sex (mean predicted vs observed, calibration slope)
  * sensitivity / specificity at the 50% risk threshold
  * a case-mix check: the same comparison within outpatient and within inpatient draws

Run: python -m thyroid_cds.subgroups
Writes results/subgroups_sex.json and figures/subgroups_sex.png (aggregate numbers only; every count >= 11).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from .train import SEED, SMALL_CELL, arm2_dataset, matrix  # noqa: E402
from .validate import MIMIC3_LAST_YEAR, calibration_stats, earliest_real_year  # noqa: E402

THRESHOLD = 0.5


def predict(df: pl.DataFrame, model_dir: Path) -> np.ndarray:
    from xgboost import XGBClassifier

    meta = json.loads((model_dir / "arm2_meta.json").read_text())
    xgb = XGBClassifier()
    xgb.load_model(model_dir / "arm2_xgb.json")
    return np.interp(xgb.predict_proba(matrix(df, meta["features"]))[:, 1], meta["isotonic_x"], meta["isotonic_y"])


def _auc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None


def boot_by_sex(y, p, rule, female, groups, n=1000, seed=SEED) -> dict:
    """Patient-level bootstrap; each patient has one sex, so resampling patients keeps sexes intact."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    draws = {"F": [], "M": [], "diff": [], "gain_F": [], "gain_M": []}
    for _ in range(n):
        idx = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        f, m = idx[female[idx]], idx[~female[idx]]
        af, am = _auc(y[f], p[f]), _auc(y[m], p[m])
        rf, rm = _auc(y[f], rule[f]), _auc(y[m], rule[m])
        if None in (af, am, rf, rm):
            continue
        draws["F"].append(af); draws["M"].append(am); draws["diff"].append(af - am)
        draws["gain_F"].append(af - rf); draws["gain_M"].append(am - rm)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


def sex_rows(df: pl.DataFrame, p: np.ndarray) -> list[dict]:
    rows = []
    for sex in ["F", "M"]:
        mask = (df["sex"] == sex).to_numpy()
        y, ps = df["y"].to_numpy().astype(int)[mask], p[mask]
        rule = df["rule_flag"].to_numpy().astype(float)[mask]
        if mask.sum() < SMALL_CELL or not SMALL_CELL <= y.sum() <= mask.sum() - SMALL_CELL:
            rows.append({"sex": sex, "suppressed": True})
            continue
        pred = ps >= THRESHOLD
        cal = calibration_stats(y, ps)
        rows.append({
            "sex": sex, "events": int(mask.sum()), "patients": int(df.filter(pl.col("sex") == sex)["subject_id"].n_unique()),
            "outcome_rate": float(y.mean()), "auroc": _auc(y, ps), "rule_auroc": _auc(y, rule),
            "mean_predicted": cal["mean_predicted"], "observed_rate": cal["observed_rate"],
            "calibration_slope": cal["calibration_slope"], "calibration_intercept": cal["calibration_intercept"],
            "sensitivity": float(pred[y == 1].mean()), "specificity": float((~pred[y == 0]).mean()),
        })
    return rows


def analyze(df: pl.DataFrame, p: np.ndarray, label: str, log) -> dict:
    y, g = df["y"].to_numpy().astype(int), df["subject_id"].to_numpy()
    female = (df["sex"] == "F").to_numpy()
    rule = df["rule_flag"].to_numpy().astype(float)
    rows = sex_rows(df, p)
    ci = boot_by_sex(y, p, rule, female, g)
    for r in rows:
        if not r.get("suppressed"):
            r["auroc_ci"] = ci[r["sex"]]
            r["gain_over_rule_ci"] = ci[f"gain_{r['sex']}"]
    by_r = {r["sex"]: r for r in rows}
    diff = by_r["F"]["auroc"] - by_r["M"]["auroc"]
    log(f"  {label}: F AUROC {by_r['F']['auroc']:.3f} {ci['F']}, M {by_r['M']['auroc']:.3f} {ci['M']}; "
        f"F-M {diff:+.3f} [{ci['diff'][0]:+.3f}, {ci['diff'][1]:+.3f}]")

    # Case mix: is the gap explained by where the TSH was drawn?
    strata = []
    for setting in ["Outpatient", "Inpatient"]:
        s = df.filter(pl.col("setting") == setting)
        ps = p[(df["setting"] == setting).to_numpy()]
        sr = sex_rows(s, ps)
        if all(not r.get("suppressed") for r in sr):
            strata.append({"setting": setting, "F": sr[0]["auroc"], "M": sr[1]["auroc"],
                           "n_F": sr[0]["events"], "n_M": sr[1]["events"],
                           "diff": sr[0]["auroc"] - sr[1]["auroc"]})
            log(f"    {setting:<10} F {sr[0]['auroc']:.3f} (n={sr[0]['events']})  M {sr[1]['auroc']:.3f} (n={sr[1]['events']})")
    return {"cohort": label, "by_sex": rows, "f_minus_m_auroc": diff, "f_minus_m_auroc_ci": ci["diff"],
            "by_setting": strata}


def plot(results: list[dict], path: Path) -> None:
    colors = {"F": "#2a78d6", "M": "#d0721f"}
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    labels, ypos = [], []
    for i, res in enumerate(results):
        for j, r in enumerate(res["by_sex"]):
            yv = -(i * 3 + j)
            ax.errorbar(r["auroc"], yv, xerr=[[r["auroc"] - r["auroc_ci"][0]], [r["auroc_ci"][1] - r["auroc"]]],
                        fmt="o", color=colors[r["sex"]], ms=7, capsize=3, lw=1.6, zorder=3)
            ax.plot(r["rule_auroc"], yv, "s", color="#8a8994", ms=6, zorder=2)
            labels.append(f"{res['cohort']} · {'Women' if r['sex'] == 'F' else 'Men'}")
            ypos.append(yv)
    ax.set_yticks(ypos, labels, fontsize=9)
    ax.set_xlabel("AUROC (95% CI)  ·  grey square = guideline rule", fontsize=9)
    ax.set_xlim(0.6, 0.8)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e5e4e0", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", type=Path, default=Path("data/processed"))
    ap.add_argument("--ext", type=Path, default=Path("data/processed/mimic4"))
    args = ap.parse_args(argv)
    out = args.dev / "results"
    model_dir = out / "model"
    log = print

    m3 = arm2_dataset(pl.read_parquet(args.dev / "arm2_events.parquet")).filter(pl.col("split") == "calibration")
    patients = pl.read_parquet(args.ext / "extracts" / "patients.parquet")
    m4 = earliest_real_year(pl.read_parquet(args.ext / "arm2_events.parquet"), patients)
    m4 = arm2_dataset(m4.filter(pl.col("earliest_year") > MIMIC3_LAST_YEAR))

    results = [analyze(m3, predict(m3, model_dir), "MIMIC-III test", log),
               analyze(m4, predict(m4, model_dir), "MIMIC-IV 2013+", log)]
    payload = {"model": "XGBoost + isotonic (deployed)", "threshold": THRESHOLD, "results": results}
    (out / "subgroups_sex.json").write_text(json.dumps(payload, indent=2))
    plot(results, out / "figures" / "subgroups_sex.png")
    log(f"Wrote {out / 'subgroups_sex.json'} and figures/subgroups_sex.png")


if __name__ == "__main__":
    main()
