"""Load the saved XGBoost + isotonic model and score one request.

Feature engineering mirrors ``thyroid_cds.train.arm2_dataset`` (tests check parity) but is
written in plain numpy so the service does not need polars.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Default reference range used in training (overridden by arm2_meta.json["target"]).
DEFAULT_TARGET = (0.27, 4.2)


def engineer(raw: dict, target=DEFAULT_TARGET) -> dict[str, float]:
    """Raw clinical inputs -> model features (NaN = missing, as XGBoost expects)."""
    lo, hi = target
    nan = float("nan")
    tsh, prev = raw["tsh"], raw.get("prev_tsh")
    log_tsh = math.log10(tsh)
    f = {k: (nan if v is None else float(v)) for k, v in raw.items()}
    f.update(
        log_tsh=log_tsh,
        tsh_above_target=max(log_tsh - math.log10(hi), 0.0),
        tsh_below_target=max(math.log10(lo) - log_tsh, 0.0),
    )
    if prev is None:
        f.update(log_prev_tsh=nan, prev_tsh_off_target=nan, tsh_log_change=nan)
    else:
        lp = math.log10(prev)
        f.update(log_prev_tsh=lp, prev_tsh_off_target=max(lp - math.log10(hi), math.log10(lo) - lp, 0.0),
                 tsh_log_change=log_tsh - lp)
    return f


@dataclass
class Prediction:
    risk: float
    raw_score: float
    guideline_flag: bool
    contributions: list[dict]


class Arm2Model:
    def __init__(self, model_dir: str | Path):
        from xgboost import Booster

        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "arm2_meta.json").read_text())
        self.features: list[str] = self.meta["features"]
        self.labels: dict[str, str] = self.meta.get("labels", {})
        self.target = tuple(self.meta.get("target", DEFAULT_TARGET))
        self.iso_x = np.asarray(self.meta["isotonic_x"], dtype=float)
        self.iso_y = np.asarray(self.meta["isotonic_y"], dtype=float)
        self.booster = Booster()
        self.booster.load_model(model_dir / "arm2_xgb.json")
        self.booster.set_param({"nthread": 1})  # one row per request; avoid OpenMP oversubscription
        self.model_dir = str(model_dir)

    def vector(self, raw: dict) -> np.ndarray:
        f = engineer(raw, self.target)
        return np.array([[f.get(c, float("nan")) for c in self.features]], dtype=np.float32)

    def predict(self, raw: dict, top_k: int = 5) -> Prediction:
        from xgboost import DMatrix

        x = self.vector(raw)
        # One TreeSHAP pass gives both the explanation and the score: sum(contribs) = margin.
        contribs = self.booster.predict(DMatrix(x, missing=np.nan), pred_contribs=True)[0]
        margin = float(contribs.sum())
        raw_score = 1.0 / (1.0 + math.exp(-margin))
        risk = float(np.interp(raw_score, self.iso_x, self.iso_y))
        phi = contribs[:-1]
        order = np.argsort(-np.abs(phi))[:top_k]
        top = [{"feature": self.features[i], "label": self.labels.get(self.features[i], self.features[i]),
                "value": None if np.isnan(x[0, i]) else float(x[0, i]), "shap_log_odds": float(phi[i])}
               for i in order]
        lo, hi = self.target
        return Prediction(risk=risk, raw_score=raw_score, guideline_flag=not (lo <= raw["tsh"] <= hi),
                          contributions=top)
