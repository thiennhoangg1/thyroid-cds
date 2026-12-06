"""Dose-adjustment treatment effect: target trial emulation (final-report analysis 2).

Target trial (high TSH)
  * Eligible: adult on levothyroxine, not pregnant, TSH 4.2-10 mIU/L. First eligible TSH per patient.
  * Strategies: dose RAISED within 14 days vs. dose HELD (a levothyroxine order in the 14 days, none
    higher or lower). Patients with no order in the 14 days are excluded: MIMIC only records
    hospital prescriptions, so for them the decision is unobserved.
  * Outcome: first TSH 28-120 days (4-17 weeks) later is in range (0.27-4.2). The analysis plan said
    6-12 weeks; we widened it because real-world retests are irregular (guidelines say 6-8 weeks, but
    many retests fall at 4-6 or 12-17 weeks) and a 6-12 week window loses a large share of the few
    retests. The 6-12 week window is reported as a sensitivity analysis.
  * Estimand and target population: risk difference (and ratio) in the share back in range had
    everyone been raised vs. everyone held, AMONG PATIENTS WITH A HOSPITAL LEVOTHYROXINE ORDER IN THE
    14 DAYS AFTER THE INDEX TSH (an observed decision). This is NOT the effect among all eligible
    patients: requiring an inpatient order shifts the population toward inpatients (see `flow`).
Mirror trial (low TSH < 0.27): dose LOWERED vs. HELD. Patients with a thyroid-cancer diagnosis
(ICD-9 193, ICD-10 C73) on an admission starting at or before the index TSH are excluded, because
their TSH is often suppressed on purpose, so "back in range" is not the clinical goal.

Estimators: crude, inverse probability weighting (stabilized, propensity truncated to [0.025, 0.975])
and augmented IPW (doubly robust) with arm-specific outcome models (equivalent to a full treatment-
covariate interaction; the older additive outcome model is kept as `aipw_additive`). Patients without
a retest in the window are handled with inverse probability of censoring weights (IPCW), which assumes
retesting is missing at random given the covariates and the strategy. 95% CIs from a 500-draw
bootstrap of patients (every model refit). E-values for the AIPW risk ratio and for its CI limit
closest to the null.

Balance is checked where the estimate is made: among the RETESTED, weighted by the same IPW x IPCW
weights the estimators use; standardized mean differences use the unweighted pooled SD of the retested
(same denominator before and after weighting). Effective sample sizes per arm are reported.

Sensitivity analyses (each re-emulates the trial with an extra eligibility criterion, so the first
eligible TSH per patient can change): outpatient index TSH only; a levothyroxine order <= 180 days
before the index TSH (the "current dose" otherwise comes from an as-of join without tolerance);
MIMIC-IV 2013+ only; outcome window 6-12 weeks.

MIMIC-IV years: the primary analysis uses all MIMIC-IV years, unlike `monitor.py` (2013+). There, 2013+
is needed because a MIMIC-III-developed model is validated on MIMIC-IV and the 2008-2012 MIMIC-IV
years overlap MIMIC-III. Here no model crosses databases and each database is analysed separately, so
the overlap causes no leakage; keeping all years keeps the (small) sample. Because MIMIC-III and MIMIC-IV
estimates may share 2008-2012 patients, they are not independent replications; the 2013+ restriction
is reported as a sensitivity analysis.

Small cells (PhysioNet rule): counts under 11 are never published, and additional counts are suppressed
so that none can be recovered by subtraction within a flow (`suppress`).

These are observational estimates under no unmeasured confounding, positivity, consistency and
missing-at-random retesting. Not done: clone-censor-weighting with a grace period (which would avoid
conditioning on an observed order).
Usage: python -m thyroid_cds.effect
"""
from __future__ import annotations

import argparse
import contextlib
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from . import config  # noqa: E402
from .train import SEED, SMALL_CELL, TARGET, add_days_since_last_order, add_features  # noqa: E402
from .validate import MIMIC3_LAST_YEAR, earliest_real_year  # noqa: E402

DECISION_DAYS = 14
OUTCOME_DAYS = (28, 120)
TRUNC = (0.025, 0.975)
N_BOOT = 500
MIN_ARM = SMALL_CELL * 3  # fewest treated/held/retested per arm for an adjusted estimate
DOSE_RECENCY_DAYS = 180
THYROID_CANCER = {9: "193", 10: "C73"}
TRIALS = {
    "raise_vs_hold": {"tsh": (TARGET[1], 10.0), "treated": "raised", "label": "TSH 4.2-10: raise vs. hold"},
    "lower_vs_hold": {"tsh": (0.0, TARGET[0]), "treated": "lowered", "label": "TSH < 0.27: lower vs. hold",
                      "exclude_thyroid_cancer": True},
}
SENSITIVITY = {
    "outpatient_index": {"label": "Outpatient index TSH only", "restrict": pl.col("outpatient")},
    "dose_recent_180d": {"label": f"Levothyroxine order <= {DOSE_RECENCY_DAYS} d before index",
                         "restrict": pl.col("days_since_last_order") <= DOSE_RECENCY_DAYS},
    "mimic4_2013plus": {"label": "MIMIC-IV 2013+ only", "restrict": pl.col("earliest_year") > MIMIC3_LAST_YEAR,
                        "datasets": ["MIMIC-IV"]},
    "outcome_6_12wk": {"label": "Outcome window 6-12 weeks", "outcome_days": (42, 84)},
}
COVARIATES = ["log_tsh", "prev_off_target", "prev_missing", "ft4", "ft4_missing", "current_dose_100", "age10",
              "female", "outpatient", "in_icu", "recent_change", "prior_thyroid_dx", "hypo_symptoms",
              "hyper_symptoms", *config.INTERFERING_DRUGS]
COV_LABELS = {"log_tsh": "TSH (log)", "prev_off_target": "Prev. TSH off target", "prev_missing": "No prev. TSH",
              "ft4": "Free T4", "ft4_missing": "No Free T4", "current_dose_100": "Dose", "age10": "Age",
              "female": "Female", "outpatient": "Outpatient", "in_icu": "ICU", "recent_change": "Dose changed <12 wk",
              "prior_thyroid_dx": "Thyroid dx", "hypo_symptoms": "Hypo symptoms", "hyper_symptoms": "Hyper symptoms",
              "rx_amiodarone": "Amiodarone", "rx_glucocorticoid": "Glucocorticoid", "rx_dopamine": "Dopamine",
              "rx_lithium": "Lithium", "rx_binder": "Binder", "rx_ppi": "PPI"}


# --------------------------------------------------------------------------- cohort
def annotate(a2: pl.DataFrame, doses: pl.DataFrame, diagnoses: pl.DataFrame | None = None,
             admissions: pl.DataFrame | None = None) -> pl.DataFrame:
    """Add days since the last levothyroxine order and a thyroid-cancer-on-record-by-index flag."""
    out = add_days_since_last_order(a2, doses)
    if diagnoses is None or admissions is None:
        return out.with_columns(thyroid_cancer=pl.lit(False))
    code = pl.col("icd_code").str.replace_all(".", "", literal=True)
    tc = (
        diagnoses.filter(pl.any_horizontal([(pl.col("icd_version") == v) & code.str.starts_with(c)
                                            for v, c in THYROID_CANCER.items()]))
        .join(admissions.select("hadm_id", pl.col("admittime").cast(pl.Datetime("us"))), on="hadm_id")
        .select("subject_id", "admittime")
    )
    hits = (
        out.select("subject_id", "index_time").join(tc, on="subject_id")
        .filter(pl.col("admittime") <= pl.col("index_time"))
        .select("subject_id", "index_time").unique().with_columns(thyroid_cancer=pl.lit(True))
    )
    return out.join(hits, on=["subject_id", "index_time"], how="left").with_columns(
        thyroid_cancer=pl.col("thyroid_cancer").fill_null(False))


def _first(df: pl.DataFrame) -> pl.DataFrame:
    return df.sort("subject_id", "index_time").group_by("subject_id", maintain_order=True).first()


def build_trial(a2: pl.DataFrame, doses: pl.DataFrame, labs: pl.DataFrame, trial: dict,
                restrict: pl.Expr | None = None, outcome_days: tuple[int, int] = OUTCOME_DAYS
                ) -> tuple[pl.DataFrame, dict]:
    """Emulated trial: one row per patient (first eligible TSH) with strategy, outcome and covariates.

    `restrict` is an extra eligibility criterion (sensitivity analyses), applied before picking the
    first eligible TSH. Returns the analysis frame (raised/lowered vs. held only) and raw flow counts.
    """
    lo, hi = trial["tsh"]
    in_band = (pl.col("tsh") > lo) & (pl.col("tsh") <= hi) if lo > 0 else pl.col("tsh") < hi
    base = add_features(a2).filter(~pl.col("pregnant") & pl.col("current_dose_mcg").is_not_null() & in_band)
    extra = pl.lit(True)
    has_exclusions = restrict is not None
    if trial.get("exclude_thyroid_cancer") and "thyroid_cancer" in base.columns:
        extra = extra & ~pl.col("thyroid_cancer")
        has_exclusions = True
    if restrict is not None:
        extra = extra & restrict.fill_null(False)
    n_base = base["subject_id"].n_unique()
    elig = _first(base.filter(extra))
    dec = (
        elig.select("subject_id", "index_time", "current_dose_mcg")
        .join(doses.select("subject_id", "starttime", "dose_mcg"), on="subject_id")
        .with_columns(d=(pl.col("starttime") - pl.col("index_time")).dt.total_hours() / 24)
        .filter((pl.col("d") > 0) & (pl.col("d") <= DECISION_DAYS))
        .group_by("subject_id")
        .agg(up=(pl.col("dose_mcg") > pl.col("current_dose_mcg")).any(),
             down=(pl.col("dose_mcg") < pl.col("current_dose_mcg")).any())
        .with_columns(strategy=pl.when(pl.col("up") & ~pl.col("down")).then(pl.lit("raised"))
                      .when(pl.col("down") & ~pl.col("up")).then(pl.lit("lowered"))
                      .when(~pl.col("up") & ~pl.col("down")).then(pl.lit("held"))
                      .otherwise(pl.lit("mixed")))
    )
    tsh = labs.filter((pl.col("analyte") == "tsh") & (pl.col("qc_flag") == "ok")).select(
        "subject_id", pl.col("charttime").alias("t"), pl.col("value").alias("v"))
    out = (
        elig.select("subject_id", "index_time").join(tsh, on="subject_id")
        .with_columns(d=(pl.col("t") - pl.col("index_time")).dt.total_hours() / 24)
        .filter(pl.col("d").is_between(*outcome_days))
        .sort("t").group_by("subject_id").first()
        .select("subject_id", in_range=pl.col("v").is_between(*TARGET))
    )
    elig = elig.join(dec.select("subject_id", "strategy"), on="subject_id", how="left")
    df = (
        elig.filter(pl.col("strategy").is_in(["held", trial["treated"]]))
        .join(out, on="subject_id", how="left")
        .with_columns(
            a=pl.col("strategy") == trial["treated"],
            observed=pl.col("in_range").is_not_null(),
            prev_off_target=pl.col("prev_tsh_off_target").fill_null(0.0),
            prev_missing=pl.col("prev_tsh").is_null(),
            ft4=pl.col("free_t4").fill_null(pl.col("free_t4").median()),
            ft4_missing=pl.col("free_t4").is_null(),
            current_dose_100=pl.col("current_dose_mcg") / 100,
            age10=pl.col("age") / 10,
            recent_change=pl.col("weeks_since_dose_change").fill_null(1e9) < 12,
            in_icu=pl.col("in_icu").fill_null(False),
            **{c: pl.col(c).fill_null(False) for c in config.INTERFERING_DRUGS},
        )
    )
    n_t, n_h = int(df["a"].sum()), int((~df["a"]).sum())
    r_t, r_h = int(df.filter(pl.col("a"))["observed"].sum()), int(df.filter(~pl.col("a"))["observed"].sum())
    # (exclusion counts only when an exclusion applies: a structural zero is not a data count)
    flow = {**({"eligible_before_exclusions": n_base, "excluded": n_base - elig.height} if has_exclusions else {}),
            "eligible": elig.height, "decision_observed": dec.height, "no_decision": elig.height - dec.height,
            "treated": n_t, "held": n_h, "other_decision": dec.height - n_t - n_h,
            "retested_treated": r_t, "not_retested_treated": n_t - r_t,
            "retested_held": r_h, "not_retested_held": n_h - r_h,
            # setting mix along the flow (issue: requiring an inpatient order shifts the population)
            "outpatient_eligible": int(elig["outpatient"].sum()),
            "outpatient_decision": int(elig.filter(pl.col("strategy").is_not_null())["outpatient"].sum()),
            "outpatient_analysis": int(df["outpatient"].sum()),
            "outpatient_retested": int(df.filter(pl.col("observed"))["outpatient"].sum())}
    if "days_since_last_order" in elig.columns:
        ds = elig["days_since_last_order"]
        flow["last_order_within_180d"] = int((ds <= DOSE_RECENCY_DAYS).sum())
        flow["last_order_over_365d"] = int((ds > 365).sum())
        flow["days_since_last_order_median"] = float(ds.median())
    return df, flow


FLOW_RELATIONS = [  # total = sum(parts): used to stop small cells being recovered by subtraction
    ("eligible_before_exclusions", ["eligible", "excluded"]),
    ("eligible", ["decision_observed", "no_decision"]),
    ("decision_observed", ["treated", "held", "other_decision"]),
    ("treated", ["retested_treated", "not_retested_treated"]),
    ("held", ["retested_held", "not_retested_held"]),
]
SHARES = {  # published share: (numerator, denominator)
    "outpatient_share_eligible": ("outpatient_eligible", "eligible"),
    "outpatient_share_decision": ("outpatient_decision", "decision_observed"),
    "outpatient_share_analysis": ("outpatient_analysis", ("treated", "held")),
    "outpatient_share_retested": ("outpatient_retested", ("retested_treated", "retested_held")),
    "share_last_order_within_180d": ("last_order_within_180d", "eligible"),
    "share_last_order_over_365d": ("last_order_over_365d", "eligible"),
}


def suppress(cells: dict[str, int], relations=FLOW_RELATIONS, hidden: set[str] = frozenset()
             ) -> dict[str, int | None]:
    """Primary (< 11 -> None; also `hidden`) and secondary suppression: no relation may have exactly one
    hidden cell, so a suppressed count cannot be recovered by subtraction."""
    out = {k: (None if k in hidden or v < SMALL_CELL else v) for k, v in cells.items()}
    changed = True
    while changed:
        changed = False
        for total, parts in relations:
            keys = [k for k in (total, *parts) if k in out]
            hidden = [k for k in keys if out[k] is None]
            if len(hidden) == 1:
                shown = sorted((k for k in keys if out[k] is not None), key=lambda k: (k == total, out[k]))
                if shown:
                    out[shown[0]] = None
                    changed = True
    return out


def flow_counts(flow: dict) -> dict[str, int]:
    return {k: v for k, v in flow.items() if isinstance(v, int) and not k.startswith(("outpatient_", "last_order"))}


def publish_flow(flow: dict, reference: tuple[dict, dict] | None = None) -> dict:
    """Flow counts and shares safe to publish (small-cell rule incl. recovery by subtraction).

    `reference` = (raw, published) primary flow: a sensitivity count is also hidden when it differs from
    the primary count by 1-10, or equals a primary count that was hidden.
    """
    counts = flow_counts(flow)
    hidden = set()
    if reference is not None:
        raw, pub0 = reference
        for k, v in counts.items():
            if k in raw and (0 < abs(raw[k] - v) < SMALL_CELL or (raw[k] == v and pub0.get(k) is None)):
                hidden.add(k)
    pub = suppress(counts, hidden=hidden)

    def den(d):
        return sum(flow[k] for k in d) if isinstance(d, tuple) else flow[d]

    for name, (num, d) in SHARES.items():
        if num in flow:
            n, m = flow[num], den(d)
            # a share with a published denominator gives back its numerator: both sides must be >= 11,
            # and the denominator must itself be published (else the share would reveal it)
            dens_shown = all(pub.get(k) is not None for k in (d if isinstance(d, tuple) else (d,)))
            pub[name] = n / m if min(n, m - n) >= SMALL_CELL and dens_shown else None
    if "days_since_last_order_median" in flow and flow["eligible"] >= SMALL_CELL:
        pub["days_since_last_order_median"] = flow["days_since_last_order_median"]
    return pub


# --------------------------------------------------------------------------- estimators
@contextlib.contextmanager
def quiet_matmul():
    """numpy 2.2 + macOS Accelerate emits spurious divide/overflow/invalid RuntimeWarnings from finite
    matmuls inside sklearn's lbfgs (verified: inputs finite, results identical to an explicit loop)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r".* encountered in matmul", category=RuntimeWarning)
        yield


def _fit(X, y, w=None):
    return LogisticRegression(C=1.0, max_iter=3000).fit(X, y, sample_weight=w)


def _predict(X, y, w, Xnew):
    """P(y=1) from a weighted logistic model; constant if y has one class (tiny bootstrap arms)."""
    if len(np.unique(y)) < 2:
        return np.full(len(Xnew), float(y.mean()) if len(y) else 0.5)
    return _fit(X, y, w).predict_proba(Xnew)[:, 1]


def standardize(X):
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1
    return (X - mu) / sd


def estimate(X: np.ndarray, a: np.ndarray, obs: np.ndarray, y: np.ndarray) -> dict:
    """Crude, IPW and AIPW risk of being back in range under each strategy (IPCW for no retest)."""
    X = standardize(X)
    with quiet_matmul():
        ps = np.clip(_fit(X, a).predict_proba(X)[:, 1], *TRUNC)
        XA = np.column_stack([X, a])
        # P(retested | X, A); with no missing outcomes there is nothing to correct.
        pc_raw = np.ones(len(a)) if obs.all() else _fit(XA, obs).predict_proba(XA)[:, 1]
        pc = np.clip(pc_raw, 0.05, 1)
        yo = np.where(obs, y, 0).astype(float)
        w_c = obs / pc

        # Crude among the retested
        crude1, crude0 = y[obs & (a == 1)].mean(), y[obs & (a == 0)].mean()
        # IPW (Hajek / stabilized) with IPCW
        w1, w0 = a / ps * w_c, (1 - a) / (1 - ps) * w_c
        ipw1, ipw0 = (w1 * yo).sum() / w1.sum(), (w0 * yo).sum() / w0.sum()
        # AIPW, additive outcome model (fit on the retested, weighted by IPCW)
        m = _fit(XA[obs], y[obs].astype(int), 1 / pc[obs])
        m1 = m.predict_proba(np.column_stack([X, np.ones_like(a)]))[:, 1]
        m0 = m.predict_proba(np.column_stack([X, np.zeros_like(a)]))[:, 1]
        # AIPW, arm-specific outcome models (full treatment x covariate interaction)
        s1, s0 = obs & (a == 1), obs & (a == 0)
        q1 = _predict(X[s1], y[s1].astype(int), 1 / pc[s1], X)
        q0 = _predict(X[s0], y[s0].astype(int), 1 / pc[s0], X)

    def aipw(mu1, mu0):
        return (np.mean(mu1 + a * w_c / ps * (yo - mu1)), np.mean(mu0 + (1 - a) * w_c / (1 - ps) * (yo - mu0)))

    return {"crude": (crude1, crude0), "ipw": (ipw1, ipw0), "aipw": aipw(q1, q0), "aipw_additive": aipw(m1, m0),
            "ps": ps, "pc": pc_raw, "w": np.where(a == 1, 1 / ps, 1 / (1 - ps)) * w_c}


def smd(X: np.ndarray, a: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Standardized mean difference (treated - control): weighted means over the UNWEIGHTED pooled SD."""
    w = np.ones(len(a)) if w is None else w
    out = []
    for j in range(X.shape[1]):
        x = X[:, j]
        x1, x0 = x[a == 1], x[a == 0]
        m1 = (w[a == 1] * x1).sum() / w[a == 1].sum()
        m0 = (w[a == 0] * x0).sum() / w[a == 0].sum()
        out.append((m1 - m0) / np.sqrt((x1.var() + x0.var()) / 2 + 1e-12))
    return np.array(out)


def ess(w: np.ndarray) -> float:
    return float(w.sum() ** 2 / (w ** 2).sum()) if len(w) else 0.0


def e_value(rr: float) -> float:
    rr = rr if rr >= 1 else 1 / rr
    return float(rr + np.sqrt(rr * (rr - 1)))


def e_value_ci(lo: float, hi: float) -> float:
    """E-value for the CI limit closest to the null (1 if the CI includes RR = 1)."""
    if lo <= 1 <= hi:
        return 1.0
    return e_value(lo if lo > 1 else hi)


ESTIMATORS = ("crude", "ipw", "aipw", "aipw_additive")


def analyze(df: pl.DataFrame, log, n_boot: int = N_BOOT) -> tuple[dict, np.ndarray, np.ndarray]:
    X = df.select(pl.col(c).cast(pl.Float64) for c in COVARIATES).to_numpy()
    a = df["a"].to_numpy().astype(int)
    obs = df["observed"].to_numpy()
    y = df["in_range"].fill_null(False).to_numpy().astype(int)
    est = estimate(X, a, obs, y)

    rng = np.random.default_rng(SEED)
    boots = {k: [] for k in ESTIMATORS}
    rr_boot = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        if a[i].min() == a[i].max() or min((obs[i] & (a[i] == k)).sum() for k in (0, 1)) < 2:
            continue
        b = estimate(X[i], a[i], obs[i], y[i])
        for k in boots:
            boots[k].append(b[k][0] - b[k][1])
        rr_boot.append(b["aipw"][0] / b["aipw"][1])

    res = {"resamples_used": len(rr_boot)}
    for k in ESTIMATORS:
        p1, p0 = est[k]
        lo_, hi_ = np.percentile(boots[k], [2.5, 97.5])
        res[k] = {"risk_treated": float(p1), "risk_held": float(p0), "risk_difference": float(p1 - p0),
                  "rd_ci95": [float(lo_), float(hi_)], "risk_ratio": float(p1 / p0)}
    # Crude rates times published retest counts would give counts: hide them if any cell is small.
    cells = [int((obs & (a == k) & (y == v)).sum()) for k in (0, 1) for v in (0, 1)]
    if min(cells) < SMALL_CELL:
        res["crude"].update(risk_treated=None, risk_held=None, note="crude risks hidden: small cell")
    rr_lo, rr_hi = np.percentile(rr_boot, [2.5, 97.5])
    res["aipw"]["rr_ci95"] = [float(rr_lo), float(rr_hi)]
    res["e_value_aipw_rr"] = e_value(res["aipw"]["risk_ratio"])
    res["e_value_aipw_rr_ci"] = e_value_ci(rr_lo, rr_hi)

    ps, pc, w = est["ps"], est["pc"], est["w"]
    res["overlap"] = {"ps_treated_q": [float(q) for q in np.quantile(ps[a == 1], [0.05, 0.5, 0.95])],
                      "ps_held_q": [float(q) for q in np.quantile(ps[a == 0], [0.05, 0.5, 0.95])],
                      "share_truncated": float(((ps <= TRUNC[0]) | (ps >= TRUNC[1])).mean())}
    res["retesting"] = {"rate_treated": float(obs[a == 1].mean()), "rate_held": float(obs[a == 0].mean()),
                        "censoring_model_auroc_in_sample": float(roc_auc_score(obs, pc)) if not obs.all() else None,
                        "max_ipcw_weight": float((1 / np.clip(pc, 0.05, 1))[obs].max())}
    Xr, ar, wr = X[obs], a[obs], w[obs]
    s_all = smd(X, a)
    s_all_ps = smd(X, a, np.where(a == 1, 1 / ps, 1 / (1 - ps)))
    s_ret, s_ret_w = smd(Xr, ar), smd(Xr, ar, wr)
    res["balance"] = [{"covariate": c, "label": COV_LABELS[c], "smd_decided_unweighted": float(s0),
                       "smd_decided_ps_weighted": float(s1), "smd_retested_unweighted": float(s2),
                       "smd_retested_weighted": float(s3)}
                      for c, s0, s1, s2, s3 in zip(COVARIATES, s_all, s_all_ps, s_ret, s_ret_w)]
    res["max_abs_smd"] = {"decided_unweighted": float(np.abs(s_all).max()),
                          "decided_ps_weighted": float(np.abs(s_all_ps).max()),
                          "retested_unweighted": float(np.abs(s_ret).max()),
                          "retested_weighted": float(np.abs(s_ret_w).max())}
    res["n_smd_over_0.1_retested_weighted"] = int((np.abs(s_ret_w) > 0.1).sum())
    res["balance_note"] = ("retested_weighted = among the retested, IPW x IPCW weights as used by the "
                           "estimators; SMD denominator = unweighted pooled SD of the same set")
    res["ess_retested"] = {"treated": ess(wr[ar == 1]), "held": ess(wr[ar == 0])}
    for k in ESTIMATORS:
        r = res[k]
        log(f"    {k:13s} RD {r['risk_difference']:+.1%} [{r['rd_ci95'][0]:+.1%}, {r['rd_ci95'][1]:+.1%}]"
            f"  ({r['risk_treated']:.1%} vs {r['risk_held']:.1%})" if r["risk_treated"] is not None else
            f"    {k:13s} RD {r['risk_difference']:+.1%} [{r['rd_ci95'][0]:+.1%}, {r['rd_ci95'][1]:+.1%}]")
    log(f"    E-value {res['e_value_aipw_rr']:.2f} (CI {res['e_value_aipw_rr_ci']:.2f}); max |SMD| "
        f"{ {k: round(v, 3) for k, v in res['max_abs_smd'].items()} }; ESS {res['ess_retested']}; "
        f"retest {res['retesting']}")
    return res, ps, a, obs


# --------------------------------------------------------------------------- plots
SENS_SHORT = {"outpatient_index": "Outpatient TSH only", "dose_recent_180d": "Order <=180 d before",
              "mimic4_2013plus": "2013+ only", "outcome_6_12wk": "Outcome at 6-12 wk"}


def plot_effects(results: dict, path: Path):
    rows = []  # (label, result dict, colour, is_header)
    for ds, trials in results.items():
        for tk, r in trials.items():
            if "aipw" not in r:
                continue
            rows.append((f"{r['label']} ({ds})", None, None))
            rows.append(("   Primary, crude", r["crude"], "#8a8994"))
            rows.append(("   Primary, adjusted (AIPW)", r["aipw"], "#2a78d6"))
            for sk, sr in r.get("sensitivity", {}).items():
                if "aipw" in sr:
                    rows.append((f"   {SENS_SHORT[sk]}, adjusted", sr["aipw"], "#7fa9d9"))
    fig, ax = plt.subplots(figsize=(7.6, 0.36 * len(rows) + 1.3))
    ys = np.arange(len(rows))[::-1]
    for yv, (lab, r, c) in zip(ys, rows):
        if r is None:
            continue
        ax.errorbar(100 * r["risk_difference"], yv, xerr=[[100 * (r["risk_difference"] - r["rd_ci95"][0])],
                                                            [100 * (r["rd_ci95"][1] - r["risk_difference"])]],
                    fmt="o", color=c, capsize=3, lw=1.6)
    ax.set_yticks(ys, [lab for lab, _, _ in rows], fontsize=8)
    for t, (_, r, _) in zip(ax.get_yticklabels(), rows):
        if r is None:
            t.set_fontweight("bold")
    ax.axvline(0, color="#999", lw=1)
    ax.set_xlabel("Difference in % back in range, change − hold (95% CI)\nprimary outcome window 4-17 wk", fontsize=9)
    ax.set_title("Changing the dose vs. holding, among patients with a hospital order", fontsize=10.5)
    ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=0.25, linewidth=0.6, axis="x")
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def plot_primary_forest(r: dict, path: Path):
    """Slide-sized forest plot for one trial: crude, IPW, AIPW (primary) and each adjusted sensitivity."""
    rows = [("Crude", r["crude"], "#8a8994", False), ("IPW", r["ipw"], "#7fa9d9", False),
            ("AIPW (primary)", r["aipw"], "#2a78d6", True)]
    rows += [(SENS_SHORT[k], sr["aipw"], "#7fa9d9", False)
             for k, sr in r.get("sensitivity", {}).items() if "aipw" in sr]
    fig, ax = plt.subplots(figsize=(7.4, 0.5 * len(rows) + 1.0))
    ys = np.arange(len(rows))[::-1].astype(float)
    ys[3:] -= 0.5  # gap between the main estimates and the sensitivity analyses
    for yv, (_, e, c, main) in zip(ys, rows):
        rd, (lo, hi) = 100 * e["risk_difference"], (100 * e["rd_ci95"][0], 100 * e["rd_ci95"][1])
        ax.errorbar(rd, yv, xerr=[[rd - lo], [hi - rd]], fmt="o", color=c, capsize=3,
                    lw=2.4 if main else 1.6, ms=8 if main else 6, zorder=3)
        ax.text(42, yv, f"{rd:+.1f}  ({lo:+.1f} to {hi:+.1f})", va="center", fontsize=9.5,
                color="#172033" if main else "#555")
    ax.set_yticks(ys, [lab for lab, *_ in rows], fontsize=10)
    for t, (*_, main) in zip(ax.get_yticklabels(), rows):
        if main:
            t.set_fontweight("bold")
    ax.axvline(0, color="#999", lw=1)
    ax.set_xlim(-30, 40)
    ax.set_xlabel("Raise − hold, percentage points back in range (95% CI)", fontsize=10)
    ax.spines[["top", "right", "left"]].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.grid(alpha=0.25, linewidth=0.6, axis="x")
    fig.tight_layout(); fig.savefig(path, dpi=200, bbox_inches="tight"); plt.close(fig)


def plot_overlap_balance(ps, a, balance, path, title):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
    bins = np.linspace(0, 1, 26)
    ax1.hist(ps[a == 0], bins=bins, alpha=0.6, color="#8a8994", label="Held", density=True)
    ax1.hist(ps[a == 1], bins=bins, alpha=0.6, color="#2a78d6", label="Raised", density=True)
    ax1.set_xlabel("Propensity to raise the dose"); ax1.set_ylabel("Density"); ax1.legend(frameon=False)
    ax1.set_title(f"Overlap — {title}", fontsize=11)
    b = sorted(balance, key=lambda r: abs(r["smd_retested_weighted"]))
    ys = np.arange(len(b))
    ax2.scatter([abs(r["smd_retested_unweighted"]) for r in b], ys, color="#8a8994", label="Unweighted")
    ax2.scatter([abs(r["smd_retested_weighted"]) for r in b], ys, color="#2a78d6", label="IPW × IPCW weighted")
    ax2.axvline(0.1, ls=":", color="#c4472d")
    ax2.set_yticks(ys, [r["label"] for r in b], fontsize=8)
    ax2.set_xlabel("|Standardized mean difference|")
    ax2.set_title("Balance among the retested (used by the estimate)", fontsize=10.5)
    ax2.legend(frameon=False, fontsize=8.5, loc="center right")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=180); plt.close(fig)


def run_trial(a2, doses, labs, trial, log, restrict=None, outcome_days=OUTCOME_DAYS, n_boot=N_BOOT):
    df, flow = build_trial(a2, doses, labs, trial, restrict, outcome_days)
    log(f"    flow {flow}")
    r = {}
    if min(flow["treated"], flow["held"], flow["retested_treated"], flow["retested_held"]) < MIN_ARM:
        r["note"] = "too few patients for an adjusted estimate"
        log("    skipped: too few patients")
        return r, flow, None
    est, ps, a, obs = analyze(df, log, n_boot)
    r.update(est)
    return r, flow, (ps, a)


def hide_rates(r: dict) -> dict:
    """Retest rates x published arm sizes give retest counts: hide a rate whose count is suppressed."""
    f = r["flow"]
    for arm in ("treated", "held"):
        if "retesting" in r and (f.get(arm) is None or f.get(f"retested_{arm}") is None):
            r["retesting"][f"rate_{arm}"] = None
    return r


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev", type=Path, default=Path("data/processed"))
    ap.add_argument("--ext", type=Path, default=Path("data/processed/mimic4"))
    args = ap.parse_args(argv)
    out = args.dev / "results"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    datasets = {"MIMIC-IV": args.ext, "MIMIC-III": args.dev}
    results: dict = {}
    for name, root in datasets.items():
        doses = pl.read_parquet(root / "levothyroxine_doses.parquet")
        labs = pl.read_parquet(root / "thyroid_labs.parquet")
        a2 = annotate(pl.read_parquet(root / "arm2_events.parquet"), doses,
                      pl.read_parquet(root / "extracts" / "diagnoses_icd.parquet"),
                      pl.read_parquet(root / "extracts" / "admissions.parquet"))
        if name == "MIMIC-IV":
            a2 = earliest_real_year(a2, pl.read_parquet(root / "extracts" / "patients.parquet"))
        results[name] = {}
        for tk, trial in TRIALS.items():
            print(f"{name} — {trial['label']}")
            r, flow, fit = run_trial(a2, doses, labs, trial, print)
            r = hide_rates({"label": trial["label"], "flow": publish_flow(flow), **r})
            if fit is not None and tk == "raise_vs_hold":
                plot_overlap_balance(*fit, r["balance"], out / "figures" / f"effect_overlap_{name.lower().replace('-', '')}.png",
                                     f"{name}, TSH 4.2-10")
            r["sensitivity"] = {}
            for sk, s in SENSITIVITY.items():
                if name not in s.get("datasets", [name]):
                    continue
                print(f"  sensitivity: {s['label']}")
                sr, sflow, _ = run_trial(a2, doses, labs, trial, print, s.get("restrict"),
                                         s.get("outcome_days", OUTCOME_DAYS))
                r["sensitivity"][sk] = hide_rates({"label": s["label"],
                                                   "flow": publish_flow(sflow, (flow_counts(flow), r["flow"])), **sr})
            results[name][tk] = r
    plot_effects(results, out / "figures" / "effect_forest.png")
    if "aipw" in results.get("MIMIC-IV", {}).get("raise_vs_hold", {}):
        plot_primary_forest(results["MIMIC-IV"]["raise_vs_hold"], out / "figures" / "effect_forest_raise.png")
    payload = {"design": {"decision_days": DECISION_DAYS, "outcome_days": OUTCOME_DAYS, "target": TARGET,
                          "ps_truncation": TRUNC, "n_boot": N_BOOT, "covariates": COVARIATES,
                          "min_per_arm_for_estimate": MIN_ARM,
                          "estimand": "risk difference had all been changed vs. all held, among patients with a "
                                      "hospital levothyroxine order within 14 days of the index TSH",
                          "aipw_outcome_model": "arm-specific logistic models (full interaction); additive in aipw_additive",
                          "sensitivity": {k: v["label"] for k, v in SENSITIVITY.items()},
                          "small_cells": "counts 1-10 suppressed, plus secondary suppression within each flow"},
               "results": results}
    (out / "treatment_effect.json").write_text(json.dumps(payload, indent=2))
    print(f"\nWrote {out / 'treatment_effect.json'} and figures effect_*.png")


if __name__ == "__main__":
    main()
