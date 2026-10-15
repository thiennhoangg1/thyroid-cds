"""ROC/AUC helpers for binary classifiers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


@dataclass(frozen=True)
class RocEvaluation:
    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray
    auc: float


def _to_binary_labels(y_true: Iterable[object]) -> np.ndarray:
    values = list(y_true)
    if not values:
        raise ValueError("y_true must contain at least one value.")
    if any(v is None for v in values):
        raise ValueError("y_true contains null values.")
    allowed = {0, 1, False, True}
    if not set(values).issubset(allowed):
        raise ValueError("y_true must be binary (0/1 or bool).")
    labels = np.asarray([1 if bool(v) else 0 for v in values], dtype=np.int64)
    if np.unique(labels).size < 2:
        raise ValueError("ROC/AUC requires both positive and negative outcomes in y_true.")
    return labels


def _to_score_array(y_score: Iterable[object]) -> np.ndarray:
    values = list(y_score)
    if not values:
        raise ValueError("y_score must contain at least one value.")
    if any(v is None for v in values):
        raise ValueError("y_score contains null values.")
    try:
        scores = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "ROC evaluation requires numeric model scores/probabilities; "
            "route labels alone cannot be used as ROC scores."
        ) from exc
    if not np.isfinite(scores).all():
        raise ValueError("y_score contains non-finite values.")
    return scores


def evaluate_binary_roc(y_true: Iterable[object], y_score: Iterable[object]) -> RocEvaluation:
    """Compute ROC points and ROC-AUC from binary outcomes and prediction scores."""
    labels = _to_binary_labels(y_true)
    scores = _to_score_array(y_score)
    if labels.shape[0] != scores.shape[0]:
        raise ValueError("y_true and y_score must have the same length.")
    fpr, tpr, thresholds = roc_curve(labels, scores)
    auc = float(roc_auc_score(labels, scores))
    return RocEvaluation(fpr=fpr, tpr=tpr, thresholds=thresholds, auc=auc)


def save_roc_plot(result: RocEvaluation, output_path: Path | str, title: str = "ROC curve") -> Path:
    """Save ROC plot as a PNG when matplotlib is available."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError("matplotlib is required to save ROC plot artifacts.") from exc

    out = Path(output_path)
    if out.suffix == "":
        out = out.with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(result.fpr, result.tpr, label=f"AUC = {result.auc:.3f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
