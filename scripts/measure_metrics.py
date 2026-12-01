"""Re-measure Arm 2 metrics from the saved model (no retraining).

Rebuilds the MIMIC-III held-out test split and the MIMIC-IV 2013+ external set exactly as
train.py / validate.py do, scores them with the saved XGBoost + isotonic map, and reports:

  * 10-bin expected calibration error (ECE) before / after isotonic calibration
  * 1000-resample bootstrap 95% CIs on AUROC for the model, the guideline rule, and their
    difference (paired: the same resample is used for both)
  * top SHAP features (mean |SHAP| on the held-out test set)
  * whether the train/test split is grouped by patient (patients appearing in both splits)

Usage:  python scripts/measure_metrics.py [--processed data/processed] [--n-boot 1000]
Writes: data/processed/results/extra_metrics.json
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import brier_score_loss, roc_auc_score

from thyroid_cds.train import LABELS, SEED, arm2_dataset, matrix
from thyroid_cds.validate import MIMIC3_LAST_YEAR, earliest_real_year


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-width bins on [0, 1]."""
    bins = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    total = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def bootstrap_auroc(y, p_model, p_rule, groups, n_boot, seed=SEED, by_patient=True) -> dict:
    """Paired bootstrap of AUROC(model), AUROC(rule) and their difference."""
    rng = np.random.default_rng(seed)
    if by_patient:
        uniq = np.unique(groups)
        idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    a_m, a_r, diff, skipped = [], [], [], 0
    for _ in range(n_boot):
        if by_patient:
            idx = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        else:
            idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            skipped += 1
            continue
        m, r = roc_auc_score(y[idx], p_model[idx]), roc_auc_score(y[idx], p_rule[idx])
        a_m.append(m); a_r.append(r); diff.append(m - r)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    diff = np.array(diff)
    return {
        "resamples": n_boot, "resamples_used": n_boot - skipped,
        "unit": "patient (all of a patient's events kept together)" if by_patient else "event",
        "model_auroc": float(roc_auc_score(y, p_model)), "model_auroc_ci95": ci(a_m),
        "rule_auroc": float(roc_auc_score(y, p_rule)), "rule_auroc_ci95": ci(a_r),
        "difference": float(roc_auc_score(y, p_model) - roc_auc_score(y, p_rule)), "difference_ci95": ci(diff),
        "share_of_resamples_model_better": float((diff > 0).mean()),
    }


def score(df: pl.DataFrame, xgb, meta: dict) -> dict:
    p_raw = xgb.predict_proba(matrix(df, meta["features"]))[:, 1]
    return {
        "y": df["y"].to_numpy().astype(int), "g": df["subject_id"].to_numpy(),
        "raw": p_raw, "iso": np.interp(p_raw, meta["isotonic_x"], meta["isotonic_y"]),
        "rule": df["rule_flag"].to_numpy().astype(float),
    }


def evaluate(s: dict, n_boot: int) -> dict:
    y = s["y"]
    return {
        "events": int(len(y)), "patients": int(len(np.unique(s["g"]))), "outcome_rate": float(y.mean()),
        "calibration": {
            "ece_10bin_uncalibrated": ece(y, s["raw"]), "ece_10bin_isotonic": ece(y, s["iso"]),
            "brier_uncalibrated": float(brier_score_loss(y, s["raw"])),
            "brier_isotonic": float(brier_score_loss(y, s["iso"])),
            "brier_guideline_rule": float(brier_score_loss(y, s["rule"])),
            "auroc_uncalibrated": float(roc_auc_score(y, s["raw"])),
            "auroc_isotonic": float(roc_auc_score(y, s["iso"])),
        },
        "bootstrap_isotonic_vs_rule_patient": bootstrap_auroc(y, s["iso"], s["rule"], s["g"], n_boot),
        "bootstrap_isotonic_vs_rule_event": bootstrap_auroc(y, s["iso"], s["rule"], s["g"], n_boot, by_patient=False),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    ap.add_argument("--ext", type=Path, default=None, help="MIMIC-IV processed dir (default <processed>/mimic4)")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args(argv)
    from xgboost import XGBClassifier

    res_dir = args.processed / "results"
    model_dir = res_dir / "model"
    meta = json.loads((model_dir / "arm2_meta.json").read_text())
    xgb = XGBClassifier()
    xgb.load_model(model_dir / "arm2_xgb.json")
    saved = json.loads((res_dir / "results.json").read_text())["arm2"]

    raw = pl.read_parquet(args.processed / "arm2_events.parquet")
    df = arm2_dataset(raw)
    dev, test = df.filter(pl.col("split") == "train"), df.filter(pl.col("split") == "calibration")
    out: dict = {"model": "XGBoost + isotonic (data/processed/results/model/arm2_xgb.json + arm2_meta.json)",
                 "seed": SEED, "n_boot": args.n_boot, "python": platform.python_version()}

    # ---- split integrity (patient grouping)
    dev_p, test_p = set(dev["subject_id"].to_list()), set(test["subject_id"].to_list())
    all_p = set(raw["subject_id"].to_list())
    split_per_patient = raw.group_by("subject_id").agg(pl.col("split").n_unique().alias("k"))
    out["split_integrity"] = {
        "method": "cohort.assign_split: SHA-256 hash of subject_id -> train/calibration (patient-level); "
                  "hyper-parameter CV and isotonic OOF fit use GroupKFold(groups=subject_id)",
        "dev_patients": len(dev_p), "test_patients": len(test_p),
        "patients_in_both_dev_and_test": len(dev_p & test_p),
        "patients_with_events_in_both_splits_full_arm2_table": int((split_per_patient["k"] > 1).sum()),
        "arm2_table_patients": len(all_p),
    }

    # ---- held-out MIMIC-III test
    s = score(test, xgb, meta)
    out["mimic3_heldout_test"] = evaluate(s, args.n_boot)
    saved_iso = next(m for m in saved["models"] if "isotonic" in m["name"])["auroc"]
    out["mimic3_heldout_test"]["reproduces_results_json_auroc"] = bool(
        abs(out["mimic3_heldout_test"]["calibration"]["auroc_isotonic"] - saved_iso) < 1e-9)

    # ---- SHAP (exact TreeSHAP) on held-out test
    # shap 0.49's TreeExplainer cannot parse xgboost>=3 models (base_score format), so use
    # xgboost's built-in exact TreeSHAP (same algorithm; last column is the bias term).
    from xgboost import DMatrix, __version__ as xgb_version
    sv = xgb.get_booster().predict(DMatrix(matrix(test, meta["features"])), pred_contribs=True)[:, :-1]
    imp = np.abs(sv).mean(axis=0)
    order = np.argsort(imp)[::-1]
    out["shap_top5"] = {
        "method": f"xgboost {xgb_version} pred_contribs (exact TreeSHAP), mean |SHAP| in log-odds, "
                  "MIMIC-III held-out test",
        "features": [{"feature": meta["features"][i], "label": LABELS.get(meta["features"][i]),
                      "mean_abs_shap": float(imp[i]), "share_of_total": float(imp[i] / imp.sum())}
                     for i in order[:5]],
    }

    # ---- MIMIC-IV 2013+ external
    ext_dir = args.ext or args.processed / "mimic4"
    if (ext_dir / "arm2_events.parquet").exists():
        patients = pl.read_parquet(ext_dir / "extracts" / "patients.parquet")
        a2 = earliest_real_year(pl.read_parquet(ext_dir / "arm2_events.parquet"), patients)
        ext = arm2_dataset(a2.filter(pl.col("earliest_year") > MIMIC3_LAST_YEAR))
        out["mimic4_external_2013plus"] = evaluate(score(ext, xgb, meta), args.n_boot)
        out["mimic4_external_2013plus"]["note"] = (
            "MIMIC-III and MIMIC-IV share no patient identifier, so cross-database patient overlap "
            "cannot be measured; the 2013+ filter removes the years covered by MIMIC-III.")

    path = res_dir / "extra_metrics.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
