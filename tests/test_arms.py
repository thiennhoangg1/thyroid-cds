import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import render
from thyroid_cds import arms


@pytest.mark.parametrize("kwargs, route", [
    (dict(tsh=7.0, free_t4=1.2, pregnant=True), "pregnancy_ata"),
    (dict(tsh=15.0), "guideline_overt_hypo"),
    (dict(tsh=0.05, symptomatic=True), "guideline_suppressed"),
    (dict(tsh=0.05), "suppressed_asymptomatic"),
    (dict(tsh=7.0, free_t4=1.2), "gray_zone"),
    (dict(tsh=7.0), "gray_zone_needs_ft4"),
    (dict(tsh=7.0, free_t4=0.5), "guideline_overt_hypo"),
    (dict(tsh=7.0, free_t4=2.5), "discordant_review"),
    (dict(tsh=2.0), "no_action"),
])
def test_arm1_routes(kwargs, route):
    assert arms.arm1_route(**kwargs) == route


def test_arm1_risk_only_for_gray_zone():
    assert arms.arm1(15.0)["risk_2y"] is None
    assert arms.arm1(7.0, 1.2, tpo_positive=True)["risk_2y"] > arms.arm1(7.0, 1.2)["risk_2y"]


@pytest.mark.parametrize("kwargs, direction", [
    (dict(tsh=8.0), "consider increase"),
    (dict(tsh=0.1), "consider decrease"),
    (dict(tsh=2.0), "hold"),
    (dict(tsh=8.0, weeks_since_dose_change=3), "wait"),
    (dict(tsh=8.0, pregnant=True), "review"),
])
def test_arm2_direction(kwargs, direction):
    assert arms.arm2(**kwargs)["direction"] == direction


def test_arm1_trace_ends_at_route():
    steps, route = arms.arm1_trace(7.0, None)
    assert route == "gray_zone_needs_ft4"
    assert steps[-1] == ("Free T4 on file?", False)


def test_page_renders():
    assert "Subclinical hypothyroidism" in render("arm=1&tsh=7&ft4=1.2")
    assert "consider increase" in render("arm=2&tsh=8")
    assert "valid TSH" in render("arm=2&tsh=")
    for tab in ("overview", "arm1", "arm2", "cohort"):
        assert "Thyroid CDS" in render(f"tab={tab}")


def test_arm2_risk_scorer_is_monotone_in_distance_from_target():
    from thyroid_cds.arms import arm2_risk
    model = {"target": [0.27, 4.2], "features": ["tsh_above_target", "tsh_below_target", "prev_tsh_off_target"],
             "labels": {}, "impute": [0, 0, 0], "indicators": ["prev_tsh_off_target"],
             "mean": [0, 0, 0, 0], "scale": [1, 1, 1, 1], "coef": [2.0, 2.0, 1.0, 0.3], "intercept": -1.0}
    on = arm2_risk(model, 2.0, prev_tsh=2.0)["risk"]
    assert arm2_risk(model, 9.0, prev_tsh=2.0)["risk"] > on
    assert arm2_risk(model, 0.05, prev_tsh=2.0)["risk"] > on
    assert arm2_risk(model, 2.0, prev_tsh=15.0)["risk"] > on
    assert arm2_risk(model, 2.0)["risk"] > on                     # unknown previous TSH adds the missing-indicator term


def test_arm1_risk_model_rises_with_tsh_and_falls_back_to_mean():
    from thyroid_cds.arms import arm1_risk_model
    m = {"features": ["log2_tsh", "age10", "female", "tpo_positive"], "coef": [0.3, 0.1, 0.0, 0.5],
         "mean": [1.0, 6.0, 0.5, 0.0], "baseline_survival_2y": 0.9}
    assert arm1_risk_model(m, 8.0) > arm1_risk_model(m, 5.0)
    assert arm1_risk_model(m, 2.0, age=60) == pytest.approx(0.1)   # all inputs at the mean -> baseline risk
