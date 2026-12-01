"""Tests for the FastAPI inference service (service/)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest

pytest.importorskip("fastapi")
xgboost = pytest.importorskip("xgboost")
from fastapi.testclient import TestClient  # noqa: E402

from service.model import Arm2Model, engineer  # noqa: E402
from thyroid_cds.train import ARM2_FEATURES, LABELS, arm2_dataset, matrix  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REAL_MODEL = ROOT / "data/processed/results/model"
REAL_EVENTS = ROOT / "data/processed/arm2_events.parquet"
RAW_FIELDS = ["tsh", "prev_tsh", "days_since_prev_tsh", "n_prior_tsh", "free_t4", "current_dose_mcg",
              "weeks_since_dose_change", "age", "outpatient", "in_icu", "prior_thyroid_dx", "tpo_positive",
              "hypo_symptoms", "hyper_symptoms", "rx_amiodarone", "rx_glucocorticoid", "rx_dopamine",
              "rx_lithium", "rx_binder", "rx_ppi"]

PAYLOAD = {"tsh": 6.8, "prev_tsh": 3.1, "days_since_prev_tsh": 90, "n_prior_tsh": 4, "free_t4": 1.1,
           "current_dose_mcg": 75, "weeks_since_dose_change": 20, "age": 64, "female": True,
           "outpatient": True, "rx_ppi": True}


@pytest.fixture(scope="module")
def synthetic_model_dir(tmp_path_factory) -> Path:
    """A small model with the production feature list, trained on random data (no patient data)."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, len(ARM2_FEATURES))).astype(np.float32)
    X[rng.random(X.shape) < 0.1] = np.nan
    y = (np.nan_to_num(X[:, 0]) + rng.normal(scale=0.5, size=400) > 0).astype(int)
    clf = xgboost.XGBClassifier(n_estimators=20, max_depth=2, random_state=0).fit(X, y)
    d = tmp_path_factory.mktemp("model")
    clf.save_model(d / "arm2_xgb.json")
    (d / "arm2_meta.json").write_text(json.dumps({
        "features": ARM2_FEATURES, "labels": {f: LABELS.get(f, f) for f in ARM2_FEATURES},
        "isotonic_x": [0.0, 0.5, 1.0], "isotonic_y": [0.05, 0.4, 0.9], "target": [0.27, 4.2],
    }))
    return d


@pytest.fixture()
def client(synthetic_model_dir, monkeypatch):
    monkeypatch.setenv("THYROID_MODEL_DIR", str(synthetic_model_dir))
    from service.app import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok" and r.json()["n_features"] == len(ARM2_FEATURES)


def test_predict_ok(client):
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.0 <= body["risk"] <= 1.0 and 0.0 <= body["raw_score"] <= 1.0
    assert body["guideline_flag"] is True  # 6.8 > 4.2
    assert len(body["top_contributions"]) == 5
    mags = [abs(c["shap_log_odds"]) for c in body["top_contributions"]]
    assert mags == sorted(mags, reverse=True)


def test_predict_minimal_payload_handles_missing(client):
    r = client.post("/predict", json={"tsh": 2.0, "current_dose_mcg": 50, "age": 70, "female": False})
    assert r.status_code == 200, r.text
    assert r.json()["guideline_flag"] is False


@pytest.mark.parametrize("bad", [
    {**PAYLOAD, "tsh": 0},            # must be > 0
    {**PAYLOAD, "tsh": "high"},       # wrong type
    {**PAYLOAD, "age": 12},           # adults only
    {**PAYLOAD, "unknown_field": 1},  # extra fields rejected
    {k: v for k, v in PAYLOAD.items() if k != "current_dose_mcg"},  # required field missing
])
def test_predict_rejects_invalid(client, bad):
    assert client.post("/predict", json=bad).status_code == 422


def test_score_matches_xgboost_predict_proba(synthetic_model_dir):
    """sigmoid(sum of TreeSHAP contributions) must equal the classifier's probability."""
    m = Arm2Model(synthetic_model_dir)
    clf = xgboost.XGBClassifier()
    clf.load_model(synthetic_model_dir / "arm2_xgb.json")
    p = m.predict({**PAYLOAD, "female": True})
    expected = float(clf.predict_proba(m.vector({**PAYLOAD, "female": True}))[0, 1])
    assert p.raw_score == pytest.approx(expected, abs=1e-5)
    assert p.risk == pytest.approx(float(np.interp(expected, [0, 0.5, 1], [0.05, 0.4, 0.9])), abs=1e-5)


def test_feature_engineering_matches_training():
    """service.model.engineer must reproduce train.arm2_dataset feature values."""
    rows = [dict(tsh=6.8, prev_tsh=3.1, sex="F"), dict(tsh=0.1, prev_tsh=None, sex="M"),
            dict(tsh=2.0, prev_tsh=12.0, sex="F"), dict(tsh=4.2, prev_tsh=0.2, sex="M")]
    base = dict(days_since_prev_tsh=30.0, n_prior_tsh=2, free_t4=None, current_dose_mcg=50.0,
                weeks_since_dose_change=None, age=60, outpatient=True, in_icu=False, prior_thyroid_dx=True,
                tpo_positive=False, hypo_symptoms=1, hyper_symptoms=0, rx_amiodarone=False,
                rx_glucocorticoid=True, rx_dopamine=False, rx_lithium=False, rx_binder=False, rx_ppi=True)
    df = pl.DataFrame([{**base, **r, "next_tsh": 3.0, "retest_days": 60.0, "pregnant": False, "race": "WHITE"}
                       for r in rows])
    expected = matrix(arm2_dataset(df), ARM2_FEATURES)
    for i, r in enumerate(rows):
        raw = {**base, "tsh": r["tsh"], "prev_tsh": r["prev_tsh"], "female": r["sex"] == "F"}
        f = engineer(raw)
        got = np.array([f[c] for c in ARM2_FEATURES], dtype=float)
        np.testing.assert_allclose(got, expected[i], rtol=1e-9, equal_nan=True)


@pytest.mark.skipif(not (REAL_MODEL / "arm2_xgb.json").exists() or not REAL_EVENTS.exists(),
                    reason="trained model / MIMIC data not available (credentialed data, not in repo)")
def test_service_reproduces_heldout_auroc():
    """End-to-end: scoring the held-out test rows through the service reproduces results.json."""
    from sklearn.metrics import roc_auc_score

    m = Arm2Model(REAL_MODEL)
    test = arm2_dataset(pl.read_parquet(REAL_EVENTS)).filter(pl.col("split") == "calibration")
    risks = [m.predict({**{k: r[k] for k in RAW_FIELDS}, "female": r["sex"] == "F"}).risk
             for r in test.iter_rows(named=True)]
    saved = json.loads((REAL_MODEL.parent / "results.json").read_text())["arm2"]["models"][3]
    assert "isotonic" in saved["name"]
    assert roc_auc_score(test["y"].to_numpy(), risks) == pytest.approx(saved["auroc"], abs=1e-6)
