from pathlib import Path

import pytest

from thyroid_cds.evaluation import evaluate_binary_roc, save_roc_plot


def test_evaluate_binary_roc_perfect_classifier():
    result = evaluate_binary_roc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert result.auc == pytest.approx(1.0)
    assert result.fpr[0] == 0.0 and result.tpr[0] == 0.0
    assert result.fpr[-1] == 1.0 and result.tpr[-1] == 1.0


def test_evaluate_binary_roc_reversed_classifier():
    result = evaluate_binary_roc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1])
    assert result.auc == pytest.approx(0.0)


def test_evaluate_binary_roc_single_class_error():
    with pytest.raises(ValueError, match="requires both positive and negative"):
        evaluate_binary_roc([1, 1, 1], [0.2, 0.3, 0.8])


def test_evaluate_binary_roc_non_numeric_scores_error_mentions_route():
    with pytest.raises(ValueError, match="route labels alone cannot be used"):
        evaluate_binary_roc([0, 1], ["gray_zone", "guideline_overt_hypo"])


def test_save_roc_plot_png_artifact(tmp_path: Path):
    pytest.importorskip("matplotlib")
    result = evaluate_binary_roc([0, 0, 1, 1], [0.2, 0.4, 0.7, 0.9])
    out = save_roc_plot(result, tmp_path / "roc_curve")
    assert out.suffix == ".png"
    assert out.exists()
    assert out.stat().st_size > 0
