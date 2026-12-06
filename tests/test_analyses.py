"""Synthetic-data checks for the final-report analyses (no MIMIC data needed)."""
import numpy as np
import polars as pl
import pytest

pytest.importorskip("lifelines")

from thyroid_cds import effect, monitor  # noqa: E402


def test_e_value_known_values():
    assert effect.e_value(1.0) == pytest.approx(1.0)
    assert effect.e_value(2.0) == pytest.approx(2 + np.sqrt(2))
    assert effect.e_value(0.5) == pytest.approx(effect.e_value(2.0))


def test_aipw_recovers_confounded_effect():
    rng = np.random.default_rng(0)
    n = 6000
    x = rng.normal(size=(n, 2))
    a = rng.binomial(1, 1 / (1 + np.exp(-1.2 * x[:, 0])))
    p = 1 / (1 + np.exp(-(-0.3 + 1.0 * x[:, 0] + 0.8 * a)))
    y = rng.binomial(1, p)
    obs = np.ones(n, dtype=bool)
    true_rd = np.mean(1 / (1 + np.exp(-(-0.3 + x[:, 0] + 0.8))) - 1 / (1 + np.exp(-(-0.3 + x[:, 0]))))
    est = effect.estimate(x, a, obs, y)
    crude = est["crude"][0] - est["crude"][1]
    aipw = est["aipw"][0] - est["aipw"][1]
    assert abs(aipw - true_rd) < 0.03
    assert abs(crude - true_rd) > abs(aipw - true_rd)  # confounding inflates the crude estimate


def test_smd_zero_for_identical_groups():
    x = np.tile(np.arange(10.0), 2).reshape(-1, 1)
    a = np.repeat([0, 1], 10)
    assert effect.smd(x, a)[0] == pytest.approx(0.0)


def _tiered(n, rate, tier, rng):
    t = rng.exponential(1 / rate, n).clip(28, 730)
    return pl.DataFrame({"time": t, "event": t < 730, "tier": [tier] * n})


def test_tier_intervals_shorter_for_higher_risk():
    rng = np.random.default_rng(1)
    df = pl.concat([_tiered(400, r, t, rng) for r, t in ((1 / 900, "low"), (1 / 500, "middle"), (1 / 200, "high"))])
    iv = monitor.tier_intervals(df, 0.2)
    assert iv["high"] < iv["middle"] < iv["low"]
    assert all(monitor.MIN_IV <= v <= monitor.MAX_IV for v in iv.values())


def test_matched_budget_hits_test_count():
    rng = np.random.default_rng(2)
    df = pl.concat([_tiered(400, r, t, rng) for r, t in ((1 / 900, "low"), (1 / 500, "middle"), (1 / 200, "high"))])
    b = monitor.matched_budget(df, 2.0)
    tests, _ = monitor.policy_point(df, monitor.tier_intervals(df, b))
    assert tests == pytest.approx(2.0, abs=0.15)


# --------------------------------------------------------------------------- tiny polars fixtures
T0 = __import__("datetime").datetime(2020, 1, 1)


def _day(d):
    from datetime import timedelta
    return T0 + timedelta(days=d)


def _a2(rows):
    """Minimal Arm 2 event rows: (subject_id, day, tsh, extra-overrides)."""
    base = {"prev_tsh": None, "sex": "F", "race": "WHITE", "age": 60, "outpatient": True, "pregnant": False,
            "current_dose_mcg": 100.0, "weeks_since_dose_change": None, "in_icu": False, "tpo_positive": None,
            "free_t4": None, "prior_thyroid_dx": True, "hypo_symptoms": 0, "hyper_symptoms": 0, "split": "train"}
    recs = [{**base, "subject_id": s, "index_time": _day(d), "tsh": t, **kw} for s, d, t, kw in rows]
    return pl.DataFrame(recs, schema_overrides={"prev_tsh": pl.Float64, "weeks_since_dose_change": pl.Float64,
                                                "tpo_positive": pl.Boolean, "free_t4": pl.Float64})


def _labs(rows):
    return pl.DataFrame({"subject_id": [r[0] for r in rows], "charttime": [_day(r[1]) for r in rows],
                         "analyte": "tsh", "qc_flag": "ok", "value": [float(r[2]) for r in rows]})


def _doses(rows):
    return pl.DataFrame({"subject_id": [r[0] for r in rows], "starttime": [_day(r[1]) for r in rows],
                         "dose_mcg": [float(r[2]) for r in rows]})


def test_build_cohort_windows_events_and_bounds():
    a2 = _a2([(1, 0, 2.0, {}), (2, 0, 2.0, {}), (3, 0, 2.0, {}), (4, 0, 2.0, {"pregnant": True}),
              (5, 0, 8.0, {}), (5, 30, 1.5, {})])
    labs = _labs([(1, 0, 2.0), (1, 10, 9.0), (1, 40, 3.0), (1, 100, 6.0), (1, 150, 7.0),  # event at 100
                  (2, 0, 2.0), (2, 20, 2.5),                                              # no follow-up >= 28 d
                  (3, 0, 2.0), (3, 60, 2.2), (3, 200, 1.0), (3, 900, 9.0),                # censored at 200
                  (4, 0, 2.0), (4, 60, 9.0),                                              # pregnant: not a start
                  (5, 0, 8.0), (5, 30, 1.5), (5, 50, 0.1)])                               # start at day 30
    cohort, flow = monitor.build_cohort(a2, labs)
    c = {r["subject_id"]: r for r in cohort.to_dicts()}
    assert flow["eligible_starts"] == 4 and flow["with_followup"] == 2 and flow["no_followup_excluded"] == 2
    assert set(c) == {1, 3}
    assert c[1]["event"] and c[1]["time"] == pytest.approx(100)      # day-10 value skipped (< 28 d)
    assert c[1]["onset_lower"] == pytest.approx(40) and c[1]["onset_upper"] == pytest.approx(100)
    assert not c[3]["event"] and c[3]["time"] == pytest.approx(200)  # day 900 beyond the 730-day cap
    assert c[3]["onset_upper"] == float("inf")
    # patient 5's start is day 30; its day-50 TSH is only 20 days later, so no follow-up
    assert 5 not in c


def _trial_fixture():
    a2 = _a2([(1, 0, 6.0, {}), (2, 0, 6.0, {"outpatient": False}), (3, 0, 6.0, {}), (4, 0, 6.0, {}),
              (6, 0, 12.0, {}), (7, 0, 6.0, {}), (7, 50, 7.0, {})])
    doses = _doses([(1, 5, 125), (2, 3, 100), (3, 2, 75), (4, 20, 125), (7, 5, 125), (7, 8, 75), (6, 2, 150)])
    labs = _labs([(1, 60, 2.0), (2, 20, 3.0), (2, 130, 3.0), (3, 60, 5.0), (7, 60, 2.0)])
    return a2, doses, labs


def test_build_trial_classifies_strategies_and_windows():
    a2, doses, labs = _trial_fixture()
    df, flow = effect.build_trial(a2, doses, labs, effect.TRIALS["raise_vs_hold"])
    # eligible: 1,2,3,4,7 (6 has TSH > 10); decisions within 14 d: 1 raised, 2 held, 3 lowered, 7 mixed
    assert flow["eligible"] == 5 and flow["decision_observed"] == 4 and flow["no_decision"] == 1
    assert flow["treated"] == 1 and flow["held"] == 1 and flow["other_decision"] == 2
    rows = {r["subject_id"]: r for r in df.to_dicts()}
    assert set(rows) == {1, 2}
    assert rows[1]["a"] and rows[1]["observed"] and rows[1]["in_range"]
    assert not rows[2]["a"] and not rows[2]["observed"]  # retests at 20 and 130 d are outside 28-120 d
    assert flow["retested_treated"] == 1 and flow["retested_held"] == 0
    assert "excluded" not in flow  # no exclusion criterion -> no structural zero published
    # a narrower outcome window and an extra eligibility restriction
    _, f2 = effect.build_trial(a2, doses, labs, effect.TRIALS["raise_vs_hold"], restrict=pl.col("outpatient"))
    assert f2["eligible"] == 4 and f2["excluded"] == 1 and f2["held"] == 0
    df3, _ = effect.build_trial(a2, doses, labs, effect.TRIALS["raise_vs_hold"], outcome_days=(70, 84))
    assert not df3["observed"].any()


def test_annotate_thyroid_cancer_and_dose_recency():
    a2 = _a2([(1, 0, 0.1, {}), (1, 400, 0.1, {}), (2, 0, 0.1, {})])
    doses = _doses([(1, -30, 100), (1, 100, 100), (2, -500, 100)])
    dx = pl.DataFrame({"subject_id": [1, 2], "hadm_id": [10, 20], "seq_num": [1, 1], "icd_code": ["C73", "2449"],
                       "icd_version": [10, 9]})
    adm = pl.DataFrame({"subject_id": [1, 2], "hadm_id": [10, 20], "admittime": [_day(200), _day(-5)]})
    out = {(r["subject_id"], r["index_time"]): r for r in effect.annotate(a2, doses, dx, adm).to_dicts()}
    assert not out[(1, _day(0))]["thyroid_cancer"] and out[(1, _day(400))]["thyroid_cancer"]
    assert not out[(2, _day(0))]["thyroid_cancer"]  # hypothyroidism code, not cancer
    assert out[(1, _day(0))]["days_since_last_order"] == pytest.approx(30)
    assert out[(1, _day(400))]["days_since_last_order"] == pytest.approx(300)
    assert out[(2, _day(0))]["days_since_last_order"] == pytest.approx(500)
    # low-TSH trial: the day-400 row (cancer on record) is ineligible, but day 0 (before the admission) is not
    lab = _labs([(2, 60, 1.0)])
    _, flow = effect.build_trial(effect.annotate(a2, doses, dx, adm), doses, lab, effect.TRIALS["lower_vs_hold"])
    assert flow["eligible_before_exclusions"] == 2 and flow["eligible"] == 2  # patient 1 still eligible at day 0


def test_aipw_with_missing_outcomes_uses_ipcw():
    rng = np.random.default_rng(3)
    n = 8000
    x = rng.normal(size=(n, 2))
    a = rng.binomial(1, 1 / (1 + np.exp(-0.8 * x[:, 0])))
    p = 1 / (1 + np.exp(-(-0.2 + 1.0 * x[:, 0] + 0.7 * a)))
    y = rng.binomial(1, p)
    # retesting depends on x and a (missing at random): sicker treated patients retested more
    obs = rng.binomial(1, 1 / (1 + np.exp(-(-0.5 + 1.2 * x[:, 0] + 0.5 * a)))).astype(bool)
    true_rd = np.mean(1 / (1 + np.exp(-(-0.2 + x[:, 0] + 0.7))) - 1 / (1 + np.exp(-(-0.2 + x[:, 0]))))
    est = effect.estimate(x, a, obs, y)
    assert not np.allclose(est["pc"], 1)  # the IPCW branch ran
    aipw = est["aipw"][0] - est["aipw"][1]
    crude = est["crude"][0] - est["crude"][1]
    assert abs(aipw - true_rd) < 0.035
    assert abs(est["ipw"][0] - est["ipw"][1] - true_rd) < 0.05
    assert abs(crude - true_rd) > abs(aipw - true_rd)
    # marginal risk under treatment is recovered despite outcomes missing for many patients
    true_r1 = np.mean(1 / (1 + np.exp(-(-0.2 + x[:, 0] + 0.7))))
    assert abs(est["aipw"][0] - true_r1) < 0.03


def test_smd_uses_unweighted_pooled_sd():
    x = np.array([0, 0, 1, 1, 0, 1, 1, 1], dtype=float).reshape(-1, 1)
    a = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    w = np.array([1, 1, 1, 1, 3, 1, 1, 1], dtype=float)
    sd = np.sqrt((x[a == 1].var() + x[a == 0].var()) / 2)
    m1 = (w[a == 1] * x[a == 1, 0]).sum() / w[a == 1].sum()
    assert effect.smd(x, a, w)[0] == pytest.approx((m1 - 0.5) / sd)


def test_e_value_ci_and_ess():
    assert effect.e_value_ci(0.9, 1.5) == 1.0
    assert effect.e_value_ci(1.2, 2.0) == pytest.approx(effect.e_value(1.2))
    assert effect.e_value_ci(0.5, 0.8) == pytest.approx(effect.e_value(0.8))
    assert effect.ess(np.ones(10)) == pytest.approx(10)
    assert effect.ess(np.array([1.0, 0, 0, 0])) == pytest.approx(1)


def _recoverable(pub, relations=effect.FLOW_RELATIONS):
    hid = [k for k, v in pub.items() if v is None]
    rows = [[1 if c == t else (-1 if c in ps else 0) for c in hid] for t, ps in relations]
    A = np.array(rows, dtype=float)
    r = np.linalg.matrix_rank(A)
    return [k for j, k in enumerate(hid) if np.linalg.matrix_rank(np.vstack([A, np.eye(len(hid))[j]])) == r]


def test_flow_suppression_blocks_recovery_by_subtraction():
    # MIMIC-III low-TSH pattern: 55 decisions = 26 lowered + 20 held + 9 other
    cells = {"eligible_before_exclusions": 263, "excluded": 4, "eligible": 259, "decision_observed": 55,
             "no_decision": 204, "treated": 26, "held": 20, "other_decision": 9, "retested_treated": 8,
             "not_retested_treated": 18, "retested_held": 2, "not_retested_held": 18}
    pub = effect.suppress(cells)
    assert all(v is None or v >= 11 for v in pub.values())
    assert pub["other_decision"] is None and pub["excluded"] is None
    assert _recoverable(pub) == []


def test_publish_flow_hides_counts_close_to_primary():
    raw = {"eligible": 500, "decision_observed": 100, "no_decision": 400, "treated": 40, "held": 50,
           "other_decision": 10, "retested_treated": 20, "not_retested_treated": 20, "retested_held": 25,
           "not_retested_held": 25}
    prim = effect.publish_flow(raw)
    sens = dict(raw, retested_treated=15, not_retested_treated=25)  # differs from primary by 5
    pub = effect.publish_flow(sens, (effect.flow_counts(raw), prim))
    assert pub["retested_treated"] is None and pub["not_retested_treated"] is None


def test_numpy_km_matches_lifelines():
    from lifelines import KaplanMeierFitter
    rng = np.random.default_rng(4)
    t = np.round(rng.exponential(200, 300).clip(28, 730))
    e = rng.random(300) < 0.6
    sf = KaplanMeierFitter().fit(t, e)
    at = [42, 91, 182, 365, 500]
    assert monitor.km_risk(t, e, at) == pytest.approx([1 - sf.survival_function_at_times(x).iloc[0] for x in at])


def test_policy_difference_zero_for_identical_policies_and_oracle_bound():
    rng = np.random.default_rng(5)
    df = pl.concat([_tiered(300, r, t, rng) for r, t in ((1 / 900, "low"), (1 / 500, "middle"), (1 / 200, "high"))])
    d = monitor.bootstrap_difference(df, monitor.fixed(182), n_boot=50)
    assert d["tiered_minus_fixed_6mo"] == pytest.approx(0) and d["ci95"] == pytest.approx([0, 0])
    o = monitor.oracle(df)
    assert o["best_detected_out_of_range"] <= o["fixed_6mo"] + 1e-12
    assert o["tests_per_patient_year"] <= 365 / 182 + 1e-9


# --------------------------------------------------------------------------- subgroups (sex)
def test_sex_subgroup_rows_and_bootstrap():
    import polars as pl
    from thyroid_cds.subgroups import boot_by_sex, sex_rows

    rng = np.random.default_rng(0)
    n = 400
    sex = np.where(np.arange(n) < 250, "F", "M")
    p = rng.uniform(size=n)
    y = (rng.uniform(size=n) < p).astype(int)
    df = pl.DataFrame({"sex": sex, "y": y, "rule_flag": p > 0.7, "subject_id": np.arange(n) // 2})
    rows = sex_rows(df, p)
    assert [r["sex"] for r in rows] == ["F", "M"]
    assert all(0.5 < r["auroc"] <= 1 for r in rows)
    ci = boot_by_sex(y, p, (p > 0.7).astype(float), sex == "F", df["subject_id"].to_numpy(), n=50)
    assert ci["diff"][0] <= rows[0]["auroc"] - rows[1]["auroc"] <= ci["diff"][1]


def test_sex_subgroup_small_cells_suppressed():
    import polars as pl
    from thyroid_cds.subgroups import sex_rows

    df = pl.DataFrame({"sex": ["F"] * 40 + ["M"] * 5, "y": [0, 1] * 20 + [1] * 5,
                       "rule_flag": [False] * 45, "subject_id": list(range(45))})
    rows = sex_rows(df, np.linspace(0, 1, 45))
    assert rows[1] == {"sex": "M", "suppressed": True}
