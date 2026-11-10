from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from . import arms, config  # noqa: E402
from .train import (  # noqa: E402
    LOGREG_FEATURES, arm2_dataset, bootstrap_ci, make_logreg, matrix, metrics, oof_predict,
)

MIMIC3_LAST_YEAR = 2012


def earliest_real_year(df: pl.DataFrame, patients: pl.DataFrame) -> pl.DataFrame:
    """Lower bound on the real calendar year of index_time, from anchor_year_group."""
    p = patients.select(
        "subject_id", "anchor_year",
        group_start=pl.col("anchor_year_group").str.slice(0, 4).cast(pl.Int64, strict=False),
    )
    return df.join(p, on="subject_id", how="left").with_columns(
        earliest_year=pl.col("group_start") + pl.col("index_time").dt.year() - pl.col("anchor_year"),
    ).drop("anchor_year", "group_start")


def calibration_stats(y: np.ndarray, p: np.ndarray) -> dict:
    """Calibration-in-the-large (intercept with slope fixed at 1) and calibration slope."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    slope = LogisticRegression(C=1e6).fit(lp, y)
    # Intercept with the linear predictor as a fixed offset, solved by Newton steps.
    a = 0.0
    for _ in range(50):
        q = 1 / (1 + np.exp(-(a + lp[:, 0])))
        a += (y - q).sum() / max((q * (1 - q)).sum(), 1e-9)
    return {"calibration_intercept": float(a), "calibration_slope": float(slope.coef_[0][0]),
            "mean_predicted": float(p.mean()), "observed_rate": float(y.mean())}


def validate_arm2(ext: pl.DataFrame, model_dir: Path, log) -> tuple[dict, dict]:
    from xgboost import XGBClassifier

    lr = json.loads((model_dir / "arm2_logreg.json").read_text())
    meta = json.loads((model_dir / "arm2_meta.json").read_text())
    df = arm2_dataset(ext)
    y, g = df["y"].to_numpy().astype(int), df["subject_id"].to_numpy()
    log(f"  Arm 2 external set: {df.height} events / {df['subject_id'].n_unique()} patients; "
        f"outcome rate {y.mean():.1%}")

    p_lr = np.array([arms.arm2_risk(lr, r["tsh"], r["prev_tsh"], r["current_dose_mcg"], r["age"], r["outpatient"])["risk"]
                     for r in df.select("tsh", "prev_tsh", "current_dose_mcg", "age", "outpatient").iter_rows(named=True)])
    xgb = XGBClassifier()
    xgb.load_model(model_dir / "arm2_xgb.json")
    p_xgb = np.interp(xgb.predict_proba(matrix(df, meta["features"]))[:, 1], meta["isotonic_x"], meta["isotonic_y"])
    p_rule = df["rule_flag"].to_numpy().astype(float)

    # Reference: the same logistic regression retrained on MIMIC-IV (patient-grouped 5-fold CV).
    feats = [f for f in LOGREG_FEATURES if f in df.columns]
    p_local = oof_predict(make_logreg, matrix(df, feats), y, g)

    preds = {"Guideline rule": p_rule, "Logistic regression (MIMIC-III, deployed)": p_lr,
             "XGBoost + isotonic (MIMIC-III)": p_xgb, "Logistic regression retrained on MIMIC-IV (CV)": p_local}
    rows = []
    for name, p in preds.items():
        m = {k: float(v) for k, v in metrics(y, p).items()}
        m.update(name=name, ci=bootstrap_ci(y, p, g))
        if name != "Guideline rule":
            m.update(calibration_stats(y, p))
        rows.append(m)
        cal = f"  slope {m['calibration_slope']:.2f}  intercept {m['calibration_intercept']:+.2f}" if "calibration_slope" in m else ""
        log(f"  {name:<48} AUROC {m['auroc']:.3f} [{m['ci']['auroc'][0]:.3f}-{m['ci']['auroc'][1]:.3f}]"
            f"  Brier {m['brier']:.3f}{cal}")

    # Subgroups by setting and by era (later eras are further from training data).
    sub = []
    d = df.with_columns(p=pl.Series(p_lr), era=pl.when(pl.col("earliest_year") >= 2017).then(pl.lit("2017+"))
                        .otherwise(pl.lit("2013-2016")))
    for col in ["setting", "era", "sex"]:
        for val in sorted(d[col].drop_nulls().unique().to_list()):
            s = d.filter(pl.col(col) == val)
            pos = int(s["y"].sum())
            if s.height >= 11 and 11 <= pos <= s.height - 11:
                sub.append({"group": col, "value": val, "n": s.height,
                            "auroc": float(roc_auc_score(s["y"].to_numpy(), s["p"].to_numpy())),
                            "rule_auroc": float(roc_auc_score(s["y"].to_numpy(), s["rule_flag"].cast(float).to_numpy()))})
    for r in sub:
        log(f"    {r['group']:<8} {r['value']:<12} n={r['n']:>5}  LR AUROC {r['auroc']:.3f}  rule {r['rule_auroc']:.3f}")

    result = {"events": df.height, "patients": int(df["subject_id"].n_unique()), "outcome_rate": float(y.mean()),
              "models": rows, "subgroups": sub}
    return result, {"y": y, "preds": preds}


def validate_arm1(ext: pl.DataFrame, model_dir: Path, log) -> dict:
    from lifelines import KaplanMeierFitter
    from lifelines.utils import concordance_index

    cox = json.loads((model_dir / "arm1_cox.json").read_text())
    df = ext.filter(~pl.col("pregnant") & (pl.col("tsh") <= config.TSH_TREAT_HIGH)
                    & pl.col("outpatient") & (pl.col("tte_days") > 30)).with_columns(
        years=(pl.col("tte_days") - 30) / 365.25)
    if df.height < 50:
        log(f"  Arm 1: only {df.height} eligible patients, skipped")
        return {"n": df.height}
    risk = np.array([arms.arm1_risk_model(cox, r["tsh"], r["age"], r["sex"] == "F", r["tpo_positive"])
                     for r in df.select("tsh", "age", "sex", "tpo_positive").iter_rows(named=True)])
    c = float(concordance_index(df["years"].to_numpy(), -risk, df["event"].to_numpy()))
    obs = float(1 - KaplanMeierFitter().fit(df["years"].to_numpy(), df["event"].to_numpy()).predict(2.0))
    log(f"  Arm 1 external: {df.height} patients, {int(df['event'].sum())} events; C-index {c:.3f}; "
        f"2y predicted {risk.mean():.1%} vs observed {obs:.1%}")
    return {"n": df.height, "events": int(df["event"].sum()), "c_index": c,
            "mean_predicted_2y": float(risk.mean()), "observed_km_2y": obs,
            "dev_c_index": cox["test_c_index"]}


def plot_calibration(y, preds, path):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    colors = ["#2a78d6", "#6250d6", "#1f8a5b"]
    for (name, p), c in zip([(k, v) for k, v in preds.items() if k != "Guideline rule"], colors):
        fy, fx = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(fx, fy, marker="o", lw=2, color=c, label=name.replace(" (", "\n("))
    ax.plot([0, 1], [0, 1], ls=":", color="#bbb")
    ax.set_xlabel("Predicted risk"); ax.set_ylabel("Observed rate")
    ax.set_title("Arm 2 calibration on MIMIC-IV (2013+)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def plot_auroc_compare(dev_models: list[dict], ext_models: list[dict], path):
    names = ["Guideline rule", "Logistic regression", "XGBoost"]
    dev = [dev_models[0], dev_models[1], dev_models[3]]
    ext = ext_models[:3]
    fig, ax = plt.subplots(figsize=(6, 3.4))
    x = np.arange(len(names))
    for off, ms, label, c in ((-0.18, dev, "MIMIC-III held-out (2001-2012)", "#8a8994"),
                              (0.18, ext, "MIMIC-IV external (2013+)", "#2a78d6")):
        vals = [m["auroc"] for m in ms]
        err = np.array([[m["auroc"] - m["ci"]["auroc"][0], m["ci"]["auroc"][1] - m["auroc"]] for m in ms]).T
        ax.bar(x + off, vals, 0.34, color=c, label=label, yerr=err, capsize=3)
    ax.set_xticks(x, names); ax.set_ylim(0.5, 0.85); ax.set_ylabel("AUROC (95% CI)")
    ax.set_title("Arm 2: development vs. temporal external validation", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=8.5)
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", type=Path, default=Path("data/processed"), help="MIMIC-III processed dir (has results/)")
    ap.add_argument("--ext", type=Path, default=Path("data/processed/mimic4"), help="MIMIC-IV processed dir")
    ap.add_argument("--after", type=int, default=MIMIC3_LAST_YEAR, help="keep events whose earliest real year > this")
    args = ap.parse_args(argv)
    model_dir, out = args.dev / "results" / "model", args.dev / "results"

    patients = pl.read_parquet(args.ext / "extracts" / "patients.parquet")
    a2 = earliest_real_year(pl.read_parquet(args.ext / "arm2_events.parquet"), patients)
    a1 = earliest_real_year(pl.read_parquet(args.ext / "arm1_cohort.parquet"), patients)
    log = print
    log(f"MIMIC-IV Arm 2 events: {a2.height}; after {args.after}: {a2.filter(pl.col('earliest_year') > args.after).height}")
    a2, a1 = a2.filter(pl.col("earliest_year") > args.after), a1.filter(pl.col("earliest_year") > args.after)

    arm2, raw = validate_arm2(a2, model_dir, log)
    arm1 = validate_arm1(a1, model_dir, log)

    dev = json.loads((out / "results.json").read_text())
    (out / "figures").mkdir(parents=True, exist_ok=True)
    plot_calibration(raw["y"], raw["preds"], out / "figures" / "ext_arm2_calibration.png")
    plot_auroc_compare(dev["arm2"]["models"], arm2["models"], out / "figures" / "ext_arm2_auroc.png")
    payload = {"source": "MIMIC-IV v3.1", "after_year": args.after, "arm2": arm2, "arm1": arm1}
    (out / "external_validation.json").write_text(json.dumps(payload, indent=2))
    log(f"\nWrote {out / 'external_validation.json'} and figures ext_arm2_*.png")


if __name__ == "__main__":
    main()
