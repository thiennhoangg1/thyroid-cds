"""The clinician view renders plain-language results and never shows a dose amount."""

import json
from pathlib import Path
from urllib.parse import parse_qs

import pytest

from thyroid_cds import clinic

MODEL = {"target": [0.27, 4.2], "features": ["tsh_above_target", "tsh_below_target", "prev_tsh_off_target"],
         "labels": {"tsh_above_target": "TSH above target (log distance)",
                    "tsh_below_target": "TSH below target (log distance)",
                    "prev_tsh_off_target": "Previous TSH off target (log distance)"},
         "impute": [0, 0, 0], "indicators": ["prev_tsh_off_target"], "mean": [0, 0, 0, 0], "scale": [1, 1, 1, 1],
         "coef": [2.0, 2.0, 1.0, 0.3], "intercept": -1.0, "test_auroc": 0.72, "rule_auroc": 0.67}


@pytest.fixture
def model_dir(tmp_path: Path) -> Path:
    (tmp_path / "arm2_logreg.json").write_text(json.dumps(MODEL))
    return tmp_path


def page(query: str, model_dir: Path) -> str:
    return clinic.shell(clinic.tool_page(parse_qs(query, keep_blank_values=True), model_dir), "tool")


def test_treated_patient_gets_plain_language_result(model_dir):
    html = page("pt=treated&tsh=3.8&prev=14", model_dir)
    assert "Continue current dose" in html
    assert "Chance the next TSH is out of range" in html
    assert "the previous TSH was off target" in html
    assert "mcg" not in html.split('aria-label="Recommendation">')[1].split("</section>")[0]   # no dose amount in the result


def test_high_tsh_suggests_direction_only(model_dir):
    assert "Consider increasing the dose" in page("pt=treated&tsh=9", model_dir)


def test_pregnancy_skips_model(model_dir):
    html = page("pt=treated&tsh=3&pregnant=on", model_dir)
    assert "ATA 2017" in html and "Chance the next TSH" not in html


@pytest.mark.parametrize("q", ["pt=treated&tsh=0", "pt=treated&tsh=abc", "pt=new&tsh=", "pt=treated&tsh=2&prev=-1"])
def test_invalid_input_shows_error_not_crash(q, model_dir):
    assert 'role="alert"' in page(q, model_dir) or "Enter the TSH" in page(q, model_dir)


def test_new_patient_routes_and_explains(model_dir):
    html = page("pt=new&tsh=14&ft4=0.7", model_dir)
    assert "Overt hypothyroidism" in html and "How this was decided" in html


def test_accessibility_basics(model_dir):
    html = page("pt=treated", model_dir)
    assert '<html lang="en">' in html and 'href="#main"' in html and 'aria-live="polite"' in html
    assert '<label for="tsh">' in html and 'rel="manifest"' in html


def test_manifest_is_installable():
    m = json.loads(clinic.manifest())
    assert m["display"] == "standalone" and m["start_url"] == "/" and m["icons"]
