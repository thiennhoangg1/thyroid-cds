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
