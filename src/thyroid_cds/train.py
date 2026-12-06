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
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from . import arms, config  # noqa: E402

TARGET = arms.TSH_TARGET
HORIZON_DAYS = (28, 365)
SMALL_CELL = 11
SEED = config.RANDOM_SEED

ARM2_FEATURES = [
    "log_tsh", "tsh_above_target", "tsh_below_target", "log_prev_tsh", "prev_tsh_off_target", "tsh_log_change", "days_since_prev_tsh", "n_prior_tsh", "free_t4",
    "current_dose_mcg", "weeks_since_dose_change", "age", "female", "outpatient", "in_icu",
    "prior_thyroid_dx", "tpo_positive", "hypo_symptoms", "hyper_symptoms", *config.INTERFERING_DRUGS,
]
LOGREG_FEATURES = ["tsh_above_target", "tsh_below_target", "prev_tsh_off_target", "current_dose_mcg", "age",
                   "outpatient"]

LABELS = {
    "log_tsh": "Current TSH (log)", "tsh_above_target": "TSH above target (log distance)",
    "tsh_below_target": "TSH below target (log distance)", "prev_tsh_off_target": "Previous TSH off target (log distance)", "log_prev_tsh": "Previous TSH (log)", "tsh_log_change": "TSH change vs previous",
    "days_since_prev_tsh": "Days since previous TSH", "n_prior_tsh": "# prior TSH tests", "free_t4": "Free T4",
    "current_dose_mcg": "Levothyroxine dose", "weeks_since_dose_change": "Weeks since dose change",
    "age": "Age", "female": "Female", "outpatient": "Outpatient draw", "in_icu": "Drawn in ICU",
    "prior_thyroid_dx": "Thyroid diagnosis on record", "tpo_positive": "TPO antibody +",
    "hypo_symptoms": "Hypothyroid symptom codes", "hyper_symptoms": "Hyperthyroid symptom codes",
    "rx_amiodarone": "Amiodarone", "rx_glucocorticoid": "Glucocorticoid", "rx_dopamine": "Dopamine",
    "rx_lithium": "Lithium", "rx_binder": "Iron/calcium/binder", "rx_ppi": "Proton-pump inhibitor",
}


# --------------------------------------------------------------------------- data
def race_group(col: str = "race") -> pl.Expr:
    r = pl.col(col).fill_null("UNKNOWN").str.to_uppercase()
    return (pl.when(r.str.contains("WHITE")).then(pl.lit("White"))
            .when(r.str.contains("BLACK")).then(pl.lit("Black"))
            .when(r.str.contains("HISPANIC|LATIN")).then(pl.lit("Hispanic"))
            .when(r.str.contains("ASIAN")).then(pl.lit("Asian"))
            .when(r.str.contains("UNKNOWN|UNABLE|DECLINED|NOT SPECIFIED")).then(pl.lit("Unknown"))
            .otherwise(pl.lit("Other")))


def arm2_dataset(a2: pl.DataFrame) -> pl.DataFrame:
    lo, hi = TARGET
    df = a2.filter(
        pl.col("next_tsh").is_not_null()
        & pl.col("retest_days").is_between(*HORIZON_DAYS)
        & ~pl.col("pregnant")
    )
    return add_features(df).with_columns(y=~pl.col("next_tsh").is_between(lo, hi))


def add_features(df: pl.DataFrame) -> pl.DataFrame:
    """Model features derived from an Arm 2 event row (shared by train, monitor and effect)."""
    lo, hi = TARGET
    for c in ["in_icu", *config.INTERFERING_DRUGS]:
        if c not in df.columns:
            df = df.with_columns(pl.lit(None, pl.Boolean).alias(c))
    return df.with_columns(
        log_tsh=pl.col("tsh").log10(),
        log_prev_tsh=pl.col("prev_tsh").log10(),
        # Risk is U-shaped in TSH, so give linear models the distance outside the target band.
        tsh_above_target=(pl.col("tsh").log10() - np.log10(hi)).clip(lower_bound=0),
        tsh_below_target=(np.log10(lo) - pl.col("tsh").log10()).clip(lower_bound=0),
        prev_tsh_off_target=pl.max_horizontal(pl.col("prev_tsh").log10() - np.log10(hi),
                                              np.log10(lo) - pl.col("prev_tsh").log10()).clip(lower_bound=0),
        tsh_log_change=pl.col("tsh").log10() - pl.col("prev_tsh").log10(),
        female=pl.col("sex") == "F",
        race_group=race_group(),
        age_group=pl.when(pl.col("age") < 50).then(pl.lit("18-49"))
        .when(pl.col("age") < 65).then(pl.lit("50-64"))
        .when(pl.col("age") < 80).then(pl.lit("65-79")).otherwise(pl.lit("80+")),
        setting=pl.when(pl.col("outpatient")).then(pl.lit("Outpatient")).otherwise(pl.lit("Inpatient")),
        rule_flag=~pl.col("tsh").is_between(lo, hi),
    )


def add_days_since_last_order(df: pl.DataFrame, doses: pl.DataFrame) -> pl.DataFrame:
    """Days from the patient's last levothyroxine order (at or before index_time) to index_time.

    `current_dose_mcg` comes from a backward as-of join with no tolerance, so the "current" dose can be
    an order from years earlier; this column lets analyses require a recent order (sensitivity).
    """
    d = doses.select("subject_id", pl.col("starttime").alias("_last_order")).sort("subject_id", "_last_order")
    return (
        df.sort("subject_id", "index_time")
        .join_asof(d, left_on="index_time", right_on="_last_order", by="subject_id", strategy="backward",
                   check_sortedness=False)
        .with_columns(days_since_last_order=(pl.col("index_time") - pl.col("_last_order")).dt.total_hours() / 24)
        .drop("_last_order")
    )


def matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    return df.select(pl.col(c).cast(pl.Float64) for c in cols).to_numpy()


# --------------------------------------------------------------------------- models
def make_xgb(**kw):
    from xgboost import XGBClassifier
    params = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  min_child_weight=5, reg_lambda=1.0, eval_metric="logloss", random_state=SEED, n_jobs=4)
    params.update(kw)
    return XGBClassifier(**params)


def make_logreg():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(max_iter=2000, C=1.0))


def oof_predict(factory, X, y, groups, folds=5) -> np.ndarray:
    """Out-of-fold predictions with patient-grouped folds."""
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=folds).split(X, y, groups):
        m = factory().fit(X[tr], y[tr])
        oof[va] = m.predict_proba(X[va])[:, 1]
    return oof


def tune_xgb(X, y, groups, log) -> dict:
    grid = [dict(max_depth=d, n_estimators=n) for d in (1, 2, 3) for n in (50, 100, 200, 400)]
    best, best_auc = None, -1
    for g in grid:
        auc = roc_auc_score(y, oof_predict(lambda: make_xgb(**g), X, y, groups))
        log(f"    xgb {g}: CV AUROC {auc:.3f}")
        if auc > best_auc:
            best, best_auc = g, auc
    return best


# --------------------------------------------------------------------------- metrics
def metrics(y, p) -> dict:
    return {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p), "brier": brier_score_loss(y, p)}


def bootstrap_ci(y, p, groups, n=1000, seed=SEED) -> dict:
    """Patient-level bootstrap 95% CIs (resample patients, keep all their events)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    idx_by = {g: np.flatnonzero(groups == g) for g in uniq}
    draws = {"auroc": [], "auprc": [], "brier": []}
    for _ in range(n):
        idx = np.concatenate([idx_by[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        if y[idx].min() == y[idx].max():
            continue
        for k, v in metrics(y[idx], p[idx]).items():
            draws[k].append(v)
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


def summarize_model(name, y, p, groups) -> dict:
    m = {k: float(v) for k, v in metrics(y, p).items()}
    m["ci"] = bootstrap_ci(y, p, groups)
    m["name"] = name
    return m


# --------------------------------------------------------------------------- Arm 2
def run_arm2(a2: pl.DataFrame, out: Path, log=print) -> dict:
    df = arm2_dataset(a2)
    # Drop features that are entirely missing in this build (e.g. ICU flag before ICUSTAYS is loaded).
    feats = [f for f in ARM2_FEATURES if df[f].null_count() < df.height and
             (df[f].dtype != pl.Boolean or df[f].fill_null(False).any())]
    dropped = sorted(set(ARM2_FEATURES) - set(feats))
    dev, test = df.filter(pl.col("split") == "train"), df.filter(pl.col("split") == "calibration")
    log(f"  Arm 2 dataset: {df.height} events / {df['subject_id'].n_unique()} patients; "
        f"dev {dev.height}, held-out test {test.height}; outcome rate {df['y'].mean():.1%}")
    if dropped:
        log(f"  (features unavailable in this build, skipped: {', '.join(dropped)})")

    Xd, yd, gd = matrix(dev, feats), dev["y"].to_numpy().astype(int), dev["subject_id"].to_numpy()
    Xt, yt, gt = matrix(test, feats), test["y"].to_numpy().astype(int), test["subject_id"].to_numpy()
    li = [feats.index(f) for f in LOGREG_FEATURES if f in feats]

    log("  tuning XGBoost (patient-grouped 5-fold CV on dev split)")
    best = tune_xgb(Xd, yd, gd, log)

    # Isotonic calibration fitted on out-of-fold dev predictions, applied to test.
    oof = oof_predict(lambda: make_xgb(**best), Xd, yd, gd)
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof, yd)
    xgb = make_xgb(**best).fit(Xd, yd)
    p_xgb_raw = xgb.predict_proba(Xt)[:, 1]
    p_xgb = iso.predict(p_xgb_raw)

    lr = make_logreg().fit(Xd[:, li], yd)
    p_lr = lr.predict_proba(Xt[:, li])[:, 1]
    p_rule = test["rule_flag"].to_numpy().astype(float)

    results = {
        "dataset": {
            "events": df.height, "patients": df["subject_id"].n_unique(),
            "dev_events": dev.height, "dev_patients": dev["subject_id"].n_unique(),
            "test_events": test.height, "test_patients": test["subject_id"].n_unique(),
            "outcome_rate": float(df["y"].mean()), "horizon_days": HORIZON_DAYS, "target": TARGET,
            "features": feats, "features_unavailable": dropped,
        },
        "xgb_params": best,
        "models": [
            summarize_model("Guideline rule (current TSH out of range)", yt, p_rule, gt),
            summarize_model("Logistic regression (6 features)", yt, p_lr, gt),
            summarize_model("XGBoost, uncalibrated", yt, p_xgb_raw, gt),
            summarize_model("XGBoost + isotonic calibration", yt, p_xgb, gt),
        ],
    }
    for m in results["models"]:
        log(f"  {m['name']:<45} AUROC {m['auroc']:.3f} [{m['ci']['auroc'][0]:.3f}-{m['ci']['auroc'][1]:.3f}]"
            f"  AUPRC {m['auprc']:.3f}  Brier {m['brier']:.3f}")

    # Operating point: match the rule's sensitivity, compare false alarms.
    rule_sens = float(p_rule[yt == 1].mean())
    rule_spec = float(1 - p_rule[yt == 0].mean())
    fpr, tpr, thr = roc_curve(yt, p_xgb)
    i = int(np.argmax(tpr >= rule_sens))
    results["operating_point"] = {
        "rule_sensitivity": rule_sens, "rule_specificity": rule_spec,
        "model_specificity_at_rule_sensitivity": float(1 - fpr[i]), "threshold": float(thr[i]),
    }

    # Where the rule says "hold" (TSH in range), how many next-TSH failures does the model catch?
    # p_rank: uncalibrated score, used only for ranking (isotonic calibration creates ties).
    t = test.with_columns(p=pl.Series(p_xgb), p_rank=pl.Series(p_xgb_raw))
    # The rule treats every in-range TSH the same. Does the model separate them?
    held = t.filter(~pl.col("rule_flag")).with_columns(
        tier=pl.col("p_rank").qcut([0.5, 0.75], labels=["low", "middle", "high"]))
    tiers = {k: {"n": int(n), "out_of_range": int(o), "rate": float(o / n)} for k, n, o in
             held.group_by("tier").agg(pl.len(), pl.col("y").sum()).iter_rows()}
    results["rule_misses"] = {
        "rule_hold_events": held.height,
        "rule_hold_went_out_of_range": int(held["y"].sum()),
        "rule_hold_auroc": float(roc_auc_score(held["y"].to_numpy(), held["p_rank"].to_numpy())),
        "tiers": tiers,
    }
    rm = results["rule_misses"]
    log(f"  Rule says 'on target, hold' for {rm['rule_hold_events']} test events; "
        f"{rm['rule_hold_went_out_of_range']} went out of range anyway. Model AUROC within them "
        f"{rm['rule_hold_auroc']:.3f}; out-of-range rate by model tier: "
        + ", ".join(f"{k} {v['rate']:.0%} (n={v['n']})" for k, v in sorted(tiers.items())))

    # Subgroups (held-out test).
    subgroups = []
    for col in ["sex", "race_group", "age_group", "setting", "insurance"]:
        for val in sorted(t[col].drop_nulls().unique().to_list()):
            s = t.filter(pl.col(col) == val)
            n, pos = s.height, int(s["y"].sum())
            row = {"group": col, "value": val, "n": n if n >= SMALL_CELL else None,
                   "outcome_rate": float(s["y"].mean()) if n >= SMALL_CELL else None, "auroc": None,
                   "rule_auroc": None}
            if n >= SMALL_CELL and SMALL_CELL <= pos <= n - SMALL_CELL:
                row["auroc"] = float(roc_auc_score(s["y"].to_numpy(), s["p"].to_numpy()))
                row["rule_auroc"] = float(roc_auc_score(s["y"].to_numpy(), s["rule_flag"].cast(float).to_numpy()))
            subgroups.append(row)
    results["subgroups"] = subgroups

    # Clinician concordance on test: what did clinicians do when the model flagged high risk?
    obs = t.filter(pl.col("dose_direction").is_not_null())
    results["clinician"] = {
        d: {"n": int(obs.filter(pl.col("dose_direction") == d).height),
            "mean_risk": float(obs.filter(pl.col("dose_direction") == d)["p"].mean() or 0)}
        for d in ("rose", "held", "fell")
    }

    # ---- figures
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    _plot_roc(yt, {"Guideline rule": p_rule, "Logistic regression": p_lr, "XGBoost (calibrated)": p_xgb},
              results["models"], fig_dir / "arm2_roc.png")
    _plot_calibration(yt, {"XGBoost uncalibrated": p_xgb_raw, "XGBoost + isotonic": p_xgb, "Logistic regression": p_lr},
                      fig_dir / "arm2_calibration.png")
    results["shap"] = _shap(xgb, Xt, feats, fig_dir / "arm2_shap.png")
    _plot_subgroups(subgroups, results["models"][3]["auroc"], fig_dir / "arm2_subgroups.png")

    # ---- model artifacts for the app
    model_dir = out / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    imp, sc, clf = lr.named_steps["simpleimputer"], lr.named_steps["standardscaler"], lr.named_steps["logisticregression"]
    lr_feats = [feats[i] for i in li]
    (model_dir / "arm2_logreg.json").write_text(json.dumps({
        "model": "logistic regression", "features": lr_feats, "labels": {f: LABELS.get(f, f) for f in lr_feats},
        "impute": imp.statistics_.tolist(),
        "indicators": [lr_feats[i] for i in (imp.indicator_.features_ if imp.indicator_ is not None else [])],
        "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(),
        "coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]),
        "target": TARGET, "horizon_days": HORIZON_DAYS,
        "test_auroc": results["models"][1]["auroc"], "test_auroc_ci": results["models"][1]["ci"]["auroc"],
        "rule_auroc": results["models"][0]["auroc"], "test_events": test.height,
    }, indent=2))
    xgb.save_model(model_dir / "arm2_xgb.json")
    (model_dir / "arm2_meta.json").write_text(json.dumps({
        "features": feats, "labels": {f: LABELS.get(f, f) for f in feats},
        "isotonic_x": iso.X_thresholds_.tolist(), "isotonic_y": iso.y_thresholds_.tolist(),
        "target": TARGET, "horizon_days": HORIZON_DAYS,
        "test_auroc": results["models"][3]["auroc"],
    }, indent=2))
    return results


# --------------------------------------------------------------------------- Arm 1
def run_arm1(a1: pl.DataFrame, out: Path, log=print) -> dict:
    from lifelines import CoxPHFitter, KaplanMeierFitter

    df = a1.filter(~pl.col("pregnant") & (pl.col("tsh") <= config.TSH_TREAT_HIGH)).with_columns(
        band=pl.when(pl.col("tsh") < 2.5).then(pl.lit("TSH < 2.5"))
        .when(pl.col("tsh") < config.GRAY_ZONE[0]).then(pl.lit("TSH 2.5-4.5"))
        .otherwise(pl.lit("TSH 4.5-10 (gray zone)")),
        years=pl.col("tte_days") / 365.25,
    )
    followed = df.filter((pl.col("tte_days") > 0))
    log(f"  Arm 1: {df.height} new patients with TSH <= 10; {followed.height} with any follow-up")

    res = {"n": df.height, "followed": followed.height, "bands": []}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    colors = {"TSH < 2.5": "#8a8994", "TSH 2.5-4.5": "#2a78d6", "TSH 4.5-10 (gray zone)": "#b26b00"}
    for band in colors:
        s = followed.filter(pl.col("band") == band)
        all_band = df.filter(pl.col("band") == band)
        km = KaplanMeierFitter().fit(s["years"].to_numpy(), s["event"].to_numpy(), label=band)
        risk2 = float(1 - km.predict(2.0))
        naive = all_band.filter((pl.col("followup_days") > 0) | pl.col("started_rx_window"))
        res["bands"].append({
            "band": band, "n": all_band.height, "followed": s.height, "events": int(s["event"].sum()),
            "km_2y_progression": risk2,
            "naive_progression_among_retested": float(naive["progressed_2y"].mean()) if naive.height else None,
            "naive_progression_all_unknown_as_negative": float(all_band["progressed_2y"].mean()),
        })
        (1 - km.survival_function_).rename(columns={band: band}).plot(ax=ax, color=colors[band], drawstyle="steps-post")
        log(f"    {band:<24} n={all_band.height:>5} followed={s.height:>5} KM 2y progression {risk2:.1%}")
    ax.set_xlim(0, 5); ax.set_ylim(0, None)
    ax.set_xlabel("Years after first TSH"); ax.set_ylabel("Cumulative progression")
    ax.set_title("Arm 1: progression to TSH > 10 or thyroid hormone", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(out / "figures" / "arm1_km.png", dpi=180); plt.close(fig)

    # Sensitivity: MIMIC follow-up is illness-driven. Drop the acute phase (30-day landmark)
    # and, separately, keep only outpatient index TSHs.
    res["sensitivity"] = []
    for name, sub in {
        "30-day landmark (events after day 30 only)": followed.filter(pl.col("tte_days") > 30)
        .with_columns(years=(pl.col("tte_days") - 30) / 365.25),
        "Outpatient index TSH only": followed.filter(pl.col("outpatient")),
        "Both": followed.filter(pl.col("outpatient") & (pl.col("tte_days") > 30))
        .with_columns(years=(pl.col("tte_days") - 30) / 365.25),
    }.items():
        row = {"analysis": name, "bands": {}}
        for band in colors:
            b = sub.filter(pl.col("band") == band)
            if b.height >= SMALL_CELL:
                km = KaplanMeierFitter().fit(b["years"].to_numpy(), b["event"].to_numpy())
                row["bands"][band] = {"n": b.height, "km_2y_progression": float(1 - km.predict(2.0))}
        res["sensitivity"].append(row)
        log(f"    {name}: " + "; ".join(f"{k} {v['km_2y_progression']:.1%} (n={v['n']})" for k, v in row["bands"].items()))

    res["deploy_model"] = _fit_arm1_deploy(followed, out, log)

    cox_df = followed.select(
        log2_tsh=pl.col("tsh").log(2), age10=pl.col("age") / 10, female=(pl.col("sex") == "F").cast(pl.Int8),
        outpatient=pl.col("outpatient").cast(pl.Int8), tpo_positive=pl.col("tpo_positive").cast(pl.Int8),
        years=pl.col("years"), event=pl.col("event").cast(pl.Int8),
    ).to_pandas()
    cph = CoxPHFitter(penalizer=0.01).fit(cox_df, "years", "event")
    res["cox"] = {
        "c_index": float(cph.concordance_index_),
        "hazard_ratios": {k: {"hr": float(np.exp(cph.params_[k])),
                              "lo": float(np.exp(cph.confidence_intervals_.loc[k].iloc[0])),
                              "hi": float(np.exp(cph.confidence_intervals_.loc[k].iloc[1])),
                              "p": float(cph.summary.loc[k, "p"])} for k in cph.params_.index},
    }
    log(f"    Cox C-index {res['cox']['c_index']:.3f}; HR per doubling of TSH "
        f"{res['cox']['hazard_ratios']['log2_tsh']['hr']:.2f}")
    return res


ARM1_COX_FEATURES = ["log2_tsh", "age10", "female", "tpo_positive"]


def _fit_arm1_deploy(followed: pl.DataFrame, out: Path, log) -> dict:
    """Cox model on the cleaned cohort (outpatient first TSH, events after day 30), exported for the app.

    Trained on a patient-level 70/30 split; reports held-out C-index and 2-year calibration.
    """
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index

    from .cohort import assign_split

    clean = followed.filter(pl.col("outpatient") & (pl.col("tte_days") > 30)).with_columns(
        years=(pl.col("tte_days") - 30) / 365.25)
    clean = clean.with_columns(split=assign_split(clean["subject_id"]))
    frame = lambda df: df.select(
        log2_tsh=pl.col("tsh").log(2), age10=pl.col("age") / 10, female=(pl.col("sex") == "F").cast(pl.Int8),
        tpo_positive=pl.col("tpo_positive").cast(pl.Int8), years="years", event=pl.col("event").cast(pl.Int8),
    ).to_pandas()
    tr, te = frame(clean.filter(pl.col("split") == "train")), frame(clean.filter(pl.col("split") == "calibration"))
    cph = CoxPHFitter(penalizer=0.05).fit(tr, "years", "event")
    c_test = float(concordance_index(te["years"], -cph.predict_partial_hazard(te), te["event"]))

    # Baseline survival at 2 years, centred on training means (lifelines convention).
    s0 = cph.baseline_survival_
    s0_2y = float(s0[s0.index <= 2.0].iloc[-1, 0])
    pred_2y = 1 - cph.predict_survival_function(te, times=[2.0]).T[2.0].to_numpy()
    from lifelines import KaplanMeierFitter
    obs_2y = float(1 - KaplanMeierFitter().fit(te["years"], te["event"]).predict(2.0))

    gz = (te.assign(tsh=2 ** te["log2_tsh"]).query("tsh >= 4.5"))
    model = {
        "model": "Cox proportional hazards", "features": ARM1_COX_FEATURES,
        "coef": [float(cph.params_[f]) for f in ARM1_COX_FEATURES],
        "mean": [float(cph._norm_mean[f]) for f in ARM1_COX_FEATURES],
        "baseline_survival_2y": s0_2y,
        "train_patients": len(tr), "test_patients": len(te), "test_c_index": c_test,
        "test_mean_predicted_2y": float(pred_2y.mean()), "test_observed_km_2y": obs_2y,
        "gray_zone_test_patients": len(gz),
        "hazard_ratios": {f: float(np.exp(cph.params_[f])) for f in ARM1_COX_FEATURES},
        "cohort": "Outpatient first TSH <= 10, not pregnant, event-free and followed beyond day 30",
    }
    (out / "model").mkdir(parents=True, exist_ok=True)
    (out / "model" / "arm1_cox.json").write_text(json.dumps(model, indent=2))
    log(f"    Arm 1 deployable Cox (cleaned cohort): train {len(tr)}, test {len(te)} patients; "
        f"held-out C-index {c_test:.3f}; 2y predicted {pred_2y.mean():.1%} vs observed {obs_2y:.1%}; "
        f"HR per doubling TSH {model['hazard_ratios']['log2_tsh']:.2f}")
    return model


# --------------------------------------------------------------------------- plots
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, linewidth=0.6)


def _plot_roc(y, preds, models, path):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    colors = ["#8a8994", "#6250d6", "#2a78d6"]
    aucs = {"Guideline rule": models[0]["auroc"], "Logistic regression": models[1]["auroc"],
            "XGBoost (calibrated)": models[3]["auroc"]}
    for (name, p), c in zip(preds.items(), colors):
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=c, lw=2, label=f"{name}  (AUROC {aucs[name]:.2f})",
                marker="o" if name == "Guideline rule" else None)
    ax.plot([0, 1], [0, 1], ls=":", color="#bbb")
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title("Arm 2: next TSH out of range (held-out test)", fontsize=11)
    _style(ax); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def _plot_calibration(y, preds, path):
    fig, ax = plt.subplots(figsize=(5, 4.6))
    for (name, p), c in zip(preds.items(), ["#8a8994", "#2a78d6", "#6250d6"]):
        fy, fx = calibration_curve(y, p, n_bins=8, strategy="quantile")
        ax.plot(fx, fy, marker="o", color=c, lw=2, label=f"{name} (Brier {brier_score_loss(y, p):.3f})")
    ax.plot([0, 1], [0, 1], ls=":", color="#bbb")
    ax.set_xlabel("Predicted risk"); ax.set_ylabel("Observed rate")
    ax.set_title("Calibration (held-out test)", fontsize=11)
    _style(ax); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def _shap(model, X, feats, path) -> list[dict]:
    import shap
    from xgboost import DMatrix
    # XGBoost computes exact TreeSHAP itself (last column is the bias term).
    sv = model.get_booster().predict(DMatrix(X), pred_contribs=True)[:, :-1]
    imp = np.abs(sv).mean(axis=0)
    order = np.argsort(imp)[::-1]
    plt.figure()
    shap.summary_plot(sv, X, feature_names=[LABELS.get(f, f) for f in feats], show=False, max_display=12,
                      plot_size=(7, 4.8))
    plt.title("Arm 2 risk drivers (SHAP, held-out test)", fontsize=11)
    plt.tight_layout(); plt.savefig(path, dpi=180); plt.close()
    return [{"feature": feats[i], "label": LABELS.get(feats[i], feats[i]), "mean_abs_shap": float(imp[i])}
            for i in order]


def _plot_subgroups(rows, overall, path):
    rows = [r for r in rows if r["auroc"] is not None]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(rows) + 1.2))
    ys = np.arange(len(rows))[::-1]
    ax.scatter([r["auroc"] for r in rows], ys, color="#2a78d6", zorder=3, label="XGBoost")
    ax.scatter([r["rule_auroc"] for r in rows], ys, color="#8a8994", marker="s", zorder=3, label="Guideline rule")
    ax.axvline(overall, color="#2a78d6", ls=":", lw=1)
    ax.set_yticks(ys, [f"{r['value']}  (n={r['n']})" for r in rows], fontsize=8.5)
    ax.set_xlabel("AUROC"); ax.set_title("Subgroup performance (held-out test)", fontsize=11)
    _style(ax); ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


# --------------------------------------------------------------------------- main
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed", type=Path, default=Path("data/processed"))
    args = ap.parse_args(argv)
    out = args.processed / "results"
    (out / "figures").mkdir(parents=True, exist_ok=True)

    print("Arm 2: next-TSH-out-of-range model")
    arm2 = run_arm2(pl.read_parquet(args.processed / "arm2_events.parquet"), out)
    print("Arm 1: time to progression")
    arm1 = run_arm1(pl.read_parquet(args.processed / "arm1_cohort.parquet"), out)
    (out / "results.json").write_text(json.dumps({"arm2": arm2, "arm1": arm1}, indent=2, default=float))
    print(f"\nWrote {out / 'results.json'} and figures to {out / 'figures'}")


if __name__ == "__main__":
    main()
