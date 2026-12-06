"""Personalized TSH recheck interval (final-report analysis 3).

Question: after an in-range TSH on levothyroxine, when should TSH be rechecked?

Design
  * Start: each patient's first in-range (0.27-4.2) TSH drawn while on levothyroxine (not pregnant).
  * Event: the first later TSH, drawn at least 28 days after the start, that is out of range.
    TSHs in the first 28 days are skipped (acute repeats, same rule as the Arm 2 horizon).
  * Censoring: last TSH at 28 days or later with no event, administratively at 730 days.
    Patients with no TSH at 28 days or later have no follow-up and are excluded (counted and reported
    as a share of the eligible starts).
  * Model: Cox proportional hazards, fit on the MIMIC-III train split. Evaluated on the MIMIC-III
    test split and on MIMIC-IV 2013+ (temporal validation, as in `validate.py`). Secondary: a Cox
    model developed on the MIMIC-IV 2013+ train split, evaluated on its test split. The proportional-
    hazards assumption is checked with the rank-time Schoenfeld residual test (reported, not acted on).
  * Policy: risk tiers (tertiles of predicted 1-year risk on the train split). For a risk budget b,
    each tier is rechecked on the day its TRAIN Kaplan-Meier risk reaches b (clipped to 6 wk-12 mo).
    b is chosen on TRAIN so the tiered policy orders as many tests as a fixed 6-month recheck.
  * Metric: "share with an out-of-range TSH detected by day X" = 1 - KM(X) of the time to the first
    clinician-ordered out-of-range TSH. Every policy, fixed ones included, is scored with the same
    tier-standardized estimator (tier-size-weighted mixture of the per-tier KM curves), so a tiered
    policy that gives every tier the same interval scores exactly like the fixed policy. Test sets are
    only used to evaluate. The frontier sweeps b and the fixed interval.
  * Uncertainty: 95% CI for tiered minus fixed from 1,000 bootstrap resamples of the evaluation
    patients (one row per patient). The Cox model, tier cut-points and intervals are fit on TRAIN and
    held fixed; only the evaluation set is resampled, so the CI covers evaluation-sample noise, not
    model-development noise.
  * Oracle: the best per-tier intervals (7-day grid, 6 wk-12 mo) using no more tests than the fixed
    6-month policy, chosen on the evaluation set itself: an optimistic upper bound on what tiering can do.

Sensitivity analyses
  * Detection lag (interval censoring): onset of the out-of-range episode lies between the last in-range
    TSH and the detecting TSH. Scored by midpoint imputation (KM, bootstrap CI) and by the Turnbull
    NPMLE (point estimate). This removes the clinician-ordering lag, including its tier dependence,
    under non-informative inspection times.
  * Stale dose: start restricted to patients with a levothyroxine order <= 180 days before it (the
    current dose comes from an as-of join without tolerance). Same model and intervals.

Limitations: TSH is only seen when a clinician orders it, so event times are detection times; test
frequency depends on how sick the patient looks (informative observation), and censoring at the last
TSH is likely informative too. An inverse-intensity-of-visit weighted analysis was not done.

Usage: python -m thyroid_cds.monitor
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

from .train import SEED, SMALL_CELL, TARGET, add_days_since_last_order, add_features  # noqa: E402
from .validate import MIMIC3_LAST_YEAR, earliest_real_year  # noqa: E402

SKIP_DAYS = 28
MAX_DAYS = 730
N_BOOT = 1000
DOSE_RECENCY_DAYS = 180
METRIC = "share with an out-of-range TSH detected by the recheck day"
INTERVALS = {"6 wk": 42, "3 mo": 91, "6 mo": 182, "12 mo": 365}
COX_FEATURES = ["edge_margin", "near_upper", "prev_off_target", "prev_missing", "recent_change",
                "current_dose_100", "age10", "female", "outpatient", "in_icu"]
LABELS = {
    "edge_margin": "Distance inside target band (log)", "near_upper": "TSH in upper half of band",
    "prev_off_target": "Previous TSH off target (log distance)", "prev_missing": "No previous TSH",
    "recent_change": "Dose changed < 12 wk ago", "current_dose_100": "Dose (per 100 mcg)",
    "age10": "Age (per 10 y)", "female": "Female", "outpatient": "Outpatient draw", "in_icu": "Drawn in ICU",
    "tpo_positive": "TPO antibody +",
}


# --------------------------------------------------------------------------- cohort
def build_cohort(a2: pl.DataFrame, labs: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    lo, hi = TARGET
    starts = (
        add_features(a2)
        .filter(pl.col("tsh").is_between(lo, hi) & ~pl.col("pregnant") & pl.col("current_dose_mcg").is_not_null())
        .sort("subject_id", "index_time")
        .group_by("subject_id", maintain_order=True).first()
    )
    tsh = labs.filter((pl.col("analyte") == "tsh") & (pl.col("qc_flag") == "ok")).select(
        "subject_id", pl.col("charttime").alias("t"), pl.col("value").alias("v"))
    seen = (
        starts.select("subject_id", "index_time")
        .join(tsh, on="subject_id")
        .with_columns(days=(pl.col("t") - pl.col("index_time")).dt.total_hours() / 24)
        .filter((pl.col("days") > 0) & (pl.col("days") <= MAX_DAYS))
        .with_columns(out=~pl.col("v").is_between(lo, hi))
    )
    fu = (
        seen.filter(pl.col("days") >= SKIP_DAYS)
        .group_by("subject_id")
        .agg(first_out=pl.col("days").filter(pl.col("out")).min(), last=pl.col("days").max())
        .with_columns(
            event=pl.col("first_out").is_not_null(),
            time=pl.coalesce("first_out", "last"),
        )
    )
    # Interval-censoring bounds: onset lies after the last in-range TSH before detection (0 = the start).
    last_in = (
        seen.join(fu.select("subject_id", "first_out"), on="subject_id")
        .filter(~pl.col("out") & (pl.col("days") < pl.col("first_out")))
        .group_by("subject_id").agg(last_in=pl.col("days").max())
    )
    fu = (
        fu.join(last_in, on="subject_id", how="left")
        .with_columns(
            onset_lower=pl.when(pl.col("event")).then(pl.col("last_in").fill_null(0.0)).otherwise(pl.col("time")),
            onset_upper=pl.when(pl.col("event")).then(pl.col("time")).otherwise(float("inf")),
        )
        .select("subject_id", "event", "time", "onset_lower", "onset_upper")
    )
    cohort = starts.join(fu, on="subject_id", how="inner").with_columns(
        edge_margin=pl.min_horizontal(pl.col("tsh").log10() - np.log10(lo), np.log10(hi) - pl.col("tsh").log10()),
        near_upper=pl.col("tsh") > np.sqrt(lo * hi),
        prev_off_target=pl.col("prev_tsh_off_target").fill_null(0.0),
        prev_missing=pl.col("prev_tsh").is_null(),
        recent_change=pl.col("weeks_since_dose_change").fill_null(1e9) < 12,
        current_dose_100=pl.col("current_dose_mcg") / 100,
        age10=pl.col("age") / 10,
        in_icu=pl.col("in_icu").fill_null(False),
        tpo_positive=pl.col("tpo_positive").fill_null(False),
    )
    flow = {"eligible_starts": starts.height, "with_followup": cohort.height,
            "no_followup_excluded": starts.height - cohort.height,
            "no_followup_share": (starts.height - cohort.height) / max(starts.height, 1),
            "events": int(cohort["event"].sum()), "median_followup_days": float(cohort["time"].median())}
    return cohort, flow


def frame(df: pl.DataFrame):
    import pandas as pd  # lifelines needs pandas
    return pd.DataFrame({c: df[c].cast(pl.Float64).to_numpy() for c in [*COX_FEATURES, "time", "event"]})


# --------------------------------------------------------------------------- analysis
def km_curve(time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Kaplan-Meier cumulative risk (1 - S) at each distinct time (numpy; matches lifelines)."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=float)
    ut, inv = np.unique(t, return_inverse=True)
    d = np.bincount(inv, weights=e, minlength=len(ut))
    at_risk = np.bincount(inv, minlength=len(ut))[::-1].cumsum()[::-1]
    return ut, 1 - np.cumprod(1 - d / at_risk)


def km_risk(time: np.ndarray, event: np.ndarray, at: list[float]) -> list[float]:
    ut, risk = km_curve(time, event)
    idx = np.searchsorted(ut, np.asarray(at, dtype=float), side="right") - 1
    return [float(risk[i]) if i >= 0 else 0.0 for i in idx]


TIERS = ("low", "middle", "high")
MIN_IV, MAX_IV = 42, 365
GRID = np.unique(np.r_[np.arange(MIN_IV, MAX_IV, 7), INTERVALS["6 mo"], MAX_IV]).astype(float)


def tier_intervals(train: pl.DataFrame, budget: float) -> dict[str, float]:
    """Per tier, the day the TRAIN Kaplan-Meier risk first reaches `budget` (clipped to 6 wk-12 mo)."""
    out = {}
    for tier in TIERS:
        d = train.filter(pl.col("tier") == tier)
        ut, risk = km_curve(d["time"].to_numpy(), d["event"].to_numpy())
        hit = ut[risk >= budget]
        out[tier] = float(np.clip(hit[0] if len(hit) else MAX_IV, MIN_IV, MAX_IV))
    return out


def _policy(tier: np.ndarray, time: np.ndarray, event: np.ndarray, intervals: dict[str, float]):
    """(tests per patient-year, tier-standardized share detected out of range by the recheck)."""
    tests = missed = 0.0
    for t, iv in intervals.items():
        m = tier == t
        if m.any():
            tests += m.sum() * 365 / iv
            missed += m.sum() * km_risk(time[m], event[m], [iv])[0]
    return tests / len(tier), missed / len(tier)


def _arrays(df: pl.DataFrame, time="time", event="event"):
    return df["tier"].to_numpy(), df[time].to_numpy().astype(float), df[event].to_numpy().astype(bool)


def policy_point(df: pl.DataFrame, intervals: dict[str, float]) -> tuple[float, float]:
    """(tests per patient-year, share detected out of range by the recheck) for a per-tier interval policy."""
    return _policy(*_arrays(df), intervals)


def fixed(days: float) -> dict[str, float]:
    return {t: float(days) for t in TIERS}


def matched_budget(train: pl.DataFrame, tests_target: float) -> float:
    """Risk budget whose tiered policy uses `tests_target` tests per patient-year on TRAIN (bisection)."""
    lo, hi = 0.01, 0.9
    for _ in range(40):
        mid = (lo + hi) / 2
        tests, _ = policy_point(train, tier_intervals(train, mid))
        lo, hi = (mid, hi) if tests > tests_target else (lo, mid)
    return (lo + hi) / 2


def evaluate_policies(df: pl.DataFrame, matched: dict[str, float]) -> list[dict]:
    rows = []
    for name in ("6 mo", "12 mo"):
        iv = INTERVALS[name]
        tests, missed = policy_point(df, fixed(iv))
        rows.append({"policy": f"Fixed {name}", "tests_per_patient_year": tests,
                     "detected_out_of_range_by_recheck": missed,
                     "pooled_km": km_risk(df["time"].to_numpy(), df["event"].to_numpy(), [iv])[0]})
    tests, missed = policy_point(df, matched)
    rows.append({"policy": "Risk-tiered (same tests as 6 mo)", "tests_per_patient_year": tests,
                 "detected_out_of_range_by_recheck": missed, "intervals_days": matched})
    return rows


def bootstrap_difference(df: pl.DataFrame, matched: dict[str, float], time="time", event="event",
                         n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Tiered minus fixed-6-month share detected out of range: point estimate and patient-bootstrap CI.

    Only the evaluation patients are resampled; model, tiers and intervals stay as fit on TRAIN.
    """
    tier, t, e = _arrays(df, time, event)
    six = fixed(INTERVALS["6 mo"])

    def diff(i):
        return _policy(tier[i], t[i], e[i], matched)[1] - _policy(tier[i], t[i], e[i], six)[1]

    point = diff(np.arange(len(t)))
    rng = np.random.default_rng(seed)
    boots = np.array([diff(rng.integers(0, len(t), len(t))) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"tiered_minus_fixed_6mo": float(point), "ci95": [float(lo), float(hi)],
            "share_of_resamples_tiered_better": float((boots < 0).mean()), "resamples": n_boot,
            "resampled": "evaluation patients only (model, tiers, intervals fixed from TRAIN)"}


def oracle(df: pl.DataFrame) -> dict:
    """Best per-tier intervals on a 7-day grid with no more tests than fixed 6 months, chosen on `df` itself."""
    tier, t, e = _arrays(df)
    n = np.array([(tier == k).sum() for k in TIERS], dtype=float)
    risk = np.array([km_risk(t[tier == k], e[tier == k], list(GRID)) for k in TIERS])  # (3, G)
    tests_g, risk_g = (n[:, None] * 365 / GRID[None, :]), n[:, None] * risk
    tests = tests_g[0][:, None, None] + tests_g[1][None, :, None] + tests_g[2][None, None, :]
    missed = risk_g[0][:, None, None] + risk_g[1][None, :, None] + risk_g[2][None, None, :]
    budget = n.sum() * 365 / INTERVALS["6 mo"]
    missed = np.where(tests <= budget + 1e-9, missed, np.inf)
    i = np.unravel_index(np.argmin(missed), missed.shape)
    return {"best_detected_out_of_range": float(missed[i] / n.sum()), "tests_per_patient_year": float(tests[i] / n.sum()),
            "intervals_days": {k: float(GRID[j]) for k, j in zip(TIERS, i)},
            "fixed_6mo": policy_point(df, fixed(INTERVALS["6 mo"]))[1],
            "note": "in-sample oracle on the evaluation set (optimistic upper bound for tiering)"}


def turnbull_risk(lower: np.ndarray, upper: np.ndarray, at: float) -> float:
    """Turnbull NPMLE cumulative risk at `at` (midpoint of lifelines' lower/upper NPMLE bounds)."""
    from lifelines import KaplanMeierFitter
    lower = np.maximum(lower, 1e-6)  # lifelines needs positive bounds
    sf = KaplanMeierFitter().fit_interval_censoring(lower, upper).survival_function_
    i = max(int(np.searchsorted(sf.index.to_numpy(), at, side="right")) - 1, 0)
    return float(1 - sf.iloc[i].mean())


def interval_censored(df: pl.DataFrame, matched: dict[str, float], n_boot: int = N_BOOT) -> dict:
    """Sensitivity: score policies on estimated onset instead of detection time."""
    mid = df.with_columns(onset_mid=pl.when(pl.col("event"))
                          .then((pl.col("onset_lower") + pl.col("onset_upper")) / 2).otherwise(pl.col("time")))
    tier, t, e = _arrays(mid, "onset_mid", "event")
    six = INTERVALS["6 mo"]
    out = {"midpoint": {"fixed_6mo": _policy(tier, t, e, fixed(six))[1], "tiered": _policy(tier, t, e, matched)[1],
                        **bootstrap_difference(mid, matched, "onset_mid", "event", n_boot)}}
    n = df.height
    tb = {}
    for name, ivs in (("fixed_6mo", fixed(six)), ("tiered", matched)):
        acc = 0.0
        for k, iv in ivs.items():
            d = df.filter(pl.col("tier") == k)
            acc += d.height * turnbull_risk(d["onset_lower"].to_numpy(), d["onset_upper"].to_numpy(), iv)
        tb[name] = acc / n
    tb["tiered_minus_fixed_6mo"] = tb["tiered"] - tb["fixed_6mo"]
    out["turnbull"] = tb
    out["metric"] = "share whose TSH had gone out of range (estimated onset) by the recheck day"
    return out


def evaluation_block(df: pl.DataFrame, matched: dict[str, float], grid_iv: dict[str, float], log, label: str,
                     ic: bool = True) -> dict:
    """Policies, bootstrap CI, oracle and sensitivity analyses for one evaluation set.

    `grid_iv`: per-tier intervals grid-searched on TRAIN at the fixed-6-month test budget (honest
    alternative to the matched-risk-budget rule), scored here.
    """
    tests, risk = policy_point(df, grid_iv)
    blk = {"n": df.height, "policies": evaluate_policies(df, matched), "difference": bootstrap_difference(df, matched),
           "oracle": oracle(df),
           "grid_searched_on_train": {"intervals_days": grid_iv, "tests_per_patient_year": tests,
                                      "detected_out_of_range_by_recheck": risk,
                                      "difference": bootstrap_difference(df, grid_iv)}}
    if ic:
        blk["interval_censored"] = interval_censored(df, matched)
    recent = df.filter(pl.col("days_since_last_order") <= DOSE_RECENCY_DAYS)
    blk["dose_recent_180d"] = {
        "n": recent.height if recent.height >= SMALL_CELL else None,
        "share_of_cohort": recent.height / max(df.height, 1),
        "policies": evaluate_policies(recent, matched), "difference": bootstrap_difference(recent, matched)}
    d = blk["difference"]
    log(f"    {label}: tiered - fixed 6 mo {d['tiered_minus_fixed_6mo']:+.1%} "
        f"[{d['ci95'][0]:+.1%}, {d['ci95'][1]:+.1%}]; oracle {blk['oracle']['best_detected_out_of_range']:.1%} "
        f"vs fixed {blk['oracle']['fixed_6mo']:.1%}")
    g = blk["grid_searched_on_train"]["difference"]
    log(f"      intervals grid-searched on train {grid_iv}: tiered - fixed {g['tiered_minus_fixed_6mo']:+.1%} "
        f"[{g['ci95'][0]:+.1%}, {g['ci95'][1]:+.1%}]")
    if ic:
        m, tb = blk["interval_censored"]["midpoint"], blk["interval_censored"]["turnbull"]
        log(f"      onset (midpoint) tiered - fixed {m['tiered_minus_fixed_6mo']:+.1%} [{m['ci95'][0]:+.1%}, "
            f"{m['ci95'][1]:+.1%}]; Turnbull {tb['tiered_minus_fixed_6mo']:+.1%}")
    r = blk["dose_recent_180d"]["difference"]
    log(f"      dose order <=180 d (n {recent.height}): tiered - fixed {r['tiered_minus_fixed_6mo']:+.1%} "
        f"[{r['ci95'][0]:+.1%}, {r['ci95'][1]:+.1%}]")
    return blk


def frontier(df: pl.DataFrame, train: pl.DataFrame) -> dict:
    days = np.linspace(MIN_IV, MAX_IV, 30)
    fx = []
    for d in days:
        tests, risk = policy_point(df, fixed(d))
        fx.append({"tests": tests, "risk": risk})
    tiered = []
    for b in np.linspace(0.05, 0.6, 23):
        tests, risk = policy_point(df, tier_intervals(train, b))
        tiered.append({"budget": float(b), "tests": tests, "risk": risk})
    return {"fixed": fx, "tiered": tiered}


def tier_table(df: pl.DataFrame) -> list[dict]:
    rows = []
    for tier in ("low", "middle", "high"):
        d = df.filter(pl.col("tier") == tier)
        risks = km_risk(d["time"].to_numpy(), d["event"].to_numpy(), list(INTERVALS.values()))
        rows.append({"tier": tier, "n": d.height if d.height >= SMALL_CELL else None,
                     **{f"risk_{k.replace(' ', '')}": r for k, r in zip(INTERVALS, risks)}})
    return rows


def ph_check(cph, train: pl.DataFrame) -> dict:
    """Schoenfeld-residual test of proportional hazards (rank time transform)."""
    from lifelines.statistics import proportional_hazard_test
    s = proportional_hazard_test(cph, frame(train), time_transform="rank").summary
    p = {str(k if not isinstance(k, tuple) else k[0]): float(v) for k, v in s["p"].items()}
    return {"test": "Schoenfeld residuals, rank(time)", "p": p,
            "violations_p_lt_0.05": [k for k, v in p.items() if v < 0.05]}


def develop(train: pl.DataFrame):
    """Fit the Cox model, risk tiers and matched-budget intervals on a TRAIN set."""
    from lifelines import CoxPHFitter
    cph = CoxPHFitter(penalizer=0.01).fit(frame(train), "time", "event")

    def risk1y(df):
        return 1 - cph.predict_survival_function(frame(df), times=[365]).to_numpy()[0]

    cuts = np.quantile(risk1y(train), [1 / 3, 2 / 3])

    def tiered(df):
        r = risk1y(df)
        return df.with_columns(risk_1y=pl.Series(r),
                               tier=pl.Series(np.where(r < cuts[0], "low", np.where(r < cuts[1], "middle", "high"))))

    train = tiered(train)
    budget = matched_budget(train, 365 / INTERVALS["6 mo"])
    return cph, cuts, tiered, train, budget, tier_intervals(train, budget)


def cidx(df: pl.DataFrame) -> float:
    from lifelines.utils import concordance_index
    return float(concordance_index(df["time"].to_numpy(), -df["risk_1y"].to_numpy(), df["event"].to_numpy()))


def run(dev: Path, ext: Path, after: int = MIMIC3_LAST_YEAR, log=print) -> dict:
    def load(root, a2):
        c, f = build_cohort(a2, pl.read_parquet(root / "thyroid_labs.parquet"))
        c = add_days_since_last_order(c, pl.read_parquet(root / "levothyroxine_doses.parquet"))
        f["days_since_last_order_median"] = float(c["days_since_last_order"].median())
        f["share_last_order_within_180d"] = float((c["days_since_last_order"] <= DOSE_RECENCY_DAYS).mean())
        return c, f

    c3, flow3 = load(dev, pl.read_parquet(dev / "arm2_events.parquet"))
    patients = pl.read_parquet(ext / "extracts" / "patients.parquet")
    a4 = earliest_real_year(pl.read_parquet(ext / "arm2_events.parquet"), patients).filter(pl.col("earliest_year") > after)
    c4, flow4 = load(ext, a4)
    log(f"  MIMIC-III: {flow3}\n  MIMIC-IV 2013+: {flow4}")

    # Primary: develop on MIMIC-III train, evaluate on MIMIC-III test and MIMIC-IV 2013+.
    train, test = c3.filter(pl.col("split") == "train"), c3.filter(pl.col("split") != "train")
    cph, cuts, tiered, train, budget, matched = develop(train)
    test, c4t = tiered(test), tiered(c4)
    log(f"  [primary] train {train.height} / test {test.height}; matched budget {budget:.1%}; intervals {matched}")

    # Secondary: develop on the MIMIC-IV train split (10x more patients), evaluate on its test split.
    tr4, te4 = c4.filter(pl.col("split") == "train"), c4.filter(pl.col("split") != "train")
    cph4, cuts4, tiered4, tr4, budget4, matched4 = develop(tr4)
    te4 = tiered4(te4)
    log(f"  [MIMIC-IV dev] train {tr4.height} / test {te4.height}; matched budget {budget4:.1%}; intervals {matched4}")

    grid3, grid4 = oracle(train)["intervals_days"], oracle(tr4)["intervals_days"]

    def hrs(m):
        return [{"feature": f, "label": LABELS[f], "hr": float(np.exp(m.params_[f])),
                 "ci": [float(np.exp(m.confidence_intervals_.loc[f].iloc[0])),
                        float(np.exp(m.confidence_intervals_.loc[f].iloc[1]))],
                 "p": float(m.summary.loc[f, "p"])} for f in COX_FEATURES]

    res = {
        "design": {"skip_days": SKIP_DAYS, "max_days": MAX_DAYS, "interval_bounds_days": [MIN_IV, MAX_IV],
                   "intervals_days": INTERVALS, "target": TARGET, "features": COX_FEATURES, "metric": METRIC,
                   "estimator": "tier-standardized KM (tier-size-weighted mixture of per-tier KM curves) for every policy",
                   "n_boot": N_BOOT, "dose_recency_days": DOSE_RECENCY_DAYS},
        "flow": {"mimic3": flow3, "mimic4_2013plus": flow4},
        "primary": {
            "developed_on": "MIMIC-III train split",
            "n_train": train.height,
            "hazard_ratios": hrs(cph),
            "ph_check": ph_check(cph, train),
            "tier_cuts_1y_risk": [float(c) for c in cuts],
            "matched_budget": budget, "tier_interval_days": matched,
            "c_index": {"mimic3_train": cidx(train), "mimic3_test": cidx(test), "mimic4_2013plus": cidx(c4t)},
            "tiers": {"mimic3_test": tier_table(test), "mimic4_2013plus": tier_table(c4t)},
            "evaluation": {"mimic3_test": evaluation_block(test, matched, grid3, log, "MIMIC-III test", ic=False),
                           "mimic4_2013plus": evaluation_block(c4t, matched, grid3, log, "MIMIC-IV 2013+")},
            "frontier": {"mimic3_test": frontier(test, train), "mimic4_2013plus": frontier(c4t, train)},
        },
        "mimic4_developed": {
            "developed_on": "MIMIC-IV 2013+ train split",
            "n_train": tr4.height, "n_test": te4.height,
            "hazard_ratios": hrs(cph4),
            "ph_check": ph_check(cph4, tr4),
            "matched_budget": budget4, "tier_interval_days": matched4,
            "c_index": {"train": cidx(tr4), "test": cidx(te4)},
            "tiers": {"test": tier_table(te4)},
            "evaluation": {"test": evaluation_block(te4, matched4, grid4, log, "MIMIC-IV test")},
            "frontier": {"test": frontier(te4, tr4)},
        },
    }
    for name, block in (("primary", res["primary"]), ("mimic4_developed", res["mimic4_developed"])):
        log(f"  [{name}] C-index {block['c_index']}; PH violations {block['ph_check']['violations_p_lt_0.05']}")
        for k, ev in block["evaluation"].items():
            for r in ev["policies"]:
                log(f"    {k:16s} {r['policy']:34s} tests/pt-yr {r['tests_per_patient_year']:.2f}  "
                    f"detected out of range by recheck {r['detected_out_of_range_by_recheck']:.1%}")
    return res, {"test": test, "mimic4": c4t, "mimic4_dev_test": te4}


# --------------------------------------------------------------------------- plots
COLORS = {"low": "#2a78d6", "middle": "#8a8994", "high": "#c4472d"}


def plot_km(cohorts: dict[str, pl.DataFrame], titles: dict[str, str], path: Path, intervals: dict[str, float],
            suptitle: str = ""):
    from lifelines import KaplanMeierFitter
    fig, axes = plt.subplots(1, len(cohorts), figsize=(5.2 * len(cohorts), 4.2), sharey=True)
    for ax, (key, df) in zip(np.atleast_1d(axes), cohorts.items()):
        for tier in TIERS:
            d = df.filter(pl.col("tier") == tier)
            sf = KaplanMeierFitter().fit(d["time"].to_numpy(), d["event"].to_numpy()).survival_function_
            ax.step(sf.index, 1 - sf.iloc[:, 0], where="post", color=COLORS[tier], lw=2,
                    label=f"{tier.title()} risk: recheck at {intervals[tier] / 7:.0f} wk")
            ax.axvline(intervals[tier], color=COLORS[tier], ls=":", lw=1)
        ax.set_xlim(0, 400); ax.set_ylim(0, 1)
        ax.set_xlabel("Days since in-range TSH"); ax.set_title(titles[key], fontsize=11)
        ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.25, linewidth=0.6)
    np.atleast_1d(axes)[0].set_ylabel("Share with an out-of-range TSH detected")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8.5, loc="upper left")
    if suptitle:
        fig.suptitle(suptitle, fontsize=11.5)
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def plot_frontier(fr: dict, policies: list[dict], path: Path, title: str):
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    f = sorted(fr["fixed"], key=lambda r: r["tests"])
    t = sorted(fr["tiered"], key=lambda r: r["tests"])
    ax.plot([r["tests"] for r in f], [100 * r["risk"] for r in f], color="#8a8994", lw=2, label="Same interval for everyone")
    ax.plot([r["tests"] for r in t], [100 * r["risk"] for r in t], color="#2a78d6", lw=2, label="Interval set by risk tier")
    for r in policies:
        tiered = r["policy"].startswith("Risk")
        c = "#2a78d6" if tiered else "#8a8994"
        xy = (r["tests_per_patient_year"], 100 * r["detected_out_of_range_by_recheck"])
        ax.scatter(*xy, color=c, s=50, zorder=3)
        # The tiered and fixed-6-month points nearly coincide: label one above, one below.
        off = (8, 9) if tiered else ((-64, -16) if r["policy"] == "Fixed 6 mo" else (8, 5))
        ax.annotate(r["policy"].split(" (")[0], xy, textcoords="offset points", xytext=off, fontsize=8.5, color=c)
    ax.set_xlabel("TSH tests per patient-year"); ax.set_ylabel("% with an out-of-range TSH detected by the recheck")
    ax.set_title(title, fontsize=11); ax.set_xlim(0.8, 6); ax.set_ylim(0, None)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", type=Path, default=Path("data/processed"))
    ap.add_argument("--ext", type=Path, default=Path("data/processed/mimic4"))
    args = ap.parse_args(argv)
    np.random.seed(SEED)
    out = args.dev / "results"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    print("Personalized recheck interval")
    res, cohorts = run(args.dev, args.ext)
    pr, m4 = res["primary"], res["mimic4_developed"]
    plot_km({"test": cohorts["test"], "mimic4": cohorts["mimic4"]},
            {"test": "MIMIC-III held-out test", "mimic4": "MIMIC-IV 2013+ (temporal)"},
            out / "figures" / "monitor_km.png", pr["tier_interval_days"],
            "Risk tiers from the Cox model developed on MIMIC-III")
    plot_frontier(pr["frontier"]["mimic4_2013plus"], pr["evaluation"]["mimic4_2013plus"]["policies"],
                  out / "figures" / "monitor_frontier.png", "Developed on MIMIC-III, tested on MIMIC-IV 2013+")
    plot_frontier(m4["frontier"]["test"], m4["evaluation"]["test"]["policies"],
                  out / "figures" / "monitor_frontier_m4dev.png", "Developed and tested on MIMIC-IV (patient split)")
    (out / "monitoring.json").write_text(json.dumps(res, indent=2))
    print(f"\nWrote {out / 'monitoring.json'} and figures monitor_*.png")


if __name__ == "__main__":
    main()
