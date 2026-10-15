"""Evaluate Arm 1 progression scores with ROC/AUC.

Examples:
    python -m thyroid_cds.evaluate --arm1-cohort data/processed/arm1_cohort.parquet --score-col model_score
    python -m thyroid_cds.evaluate --arm1-cohort data/processed/arm1_cohort.parquet --scores-file scores.parquet --score-col score --plot-out roc.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl

from .evaluation import evaluate_binary_roc, save_roc_plot


def _read_table(path: Path) -> pl.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pl.read_parquet(path)
    if suffix in {".csv", ".tsv"}:
        return pl.read_csv(path, separator="\t" if suffix == ".tsv" else ",")
    raise ValueError(f"Unsupported file type: {path}. Expected parquet/csv/tsv.")


def _load_labels_and_scores(
    arm1_cohort: Path,
    label_col: str,
    score_col: str,
    scores_file: Path | None,
    id_col: str,
) -> tuple[pl.Series, pl.Series]:
    cohort = _read_table(arm1_cohort)
    if label_col not in cohort.columns:
        raise ValueError(f"{label_col!r} column not found in {arm1_cohort}.")
    if id_col not in cohort.columns:
        raise ValueError(f"{id_col!r} column not found in {arm1_cohort}.")

    if scores_file is None:
        if score_col not in cohort.columns:
            raise ValueError(
                f"{score_col!r} column not found in {arm1_cohort}. "
                "Provide --scores-file or add the score column to arm1_cohort."
            )
        joined = cohort.select(id_col, label_col, score_col)
    else:
        scores = _read_table(scores_file)
        if id_col not in scores.columns:
            raise ValueError(f"{id_col!r} column not found in {scores_file}.")
        if score_col not in scores.columns:
            raise ValueError(f"{score_col!r} column not found in {scores_file}.")
        joined = cohort.select(id_col, label_col).join(
            scores.select(id_col, score_col), on=id_col, how="inner"
        )
        if joined.height != cohort.height:
            raise ValueError(
                "Scores could not be matched to every Arm 1 cohort row. "
                "Ensure one score per subject and avoid leakage by using out-of-sample predictions."
            )

    return joined[label_col], joined[score_col]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm1-cohort", type=Path, required=True, help="arm1_cohort parquet/csv/tsv file")
    ap.add_argument("--score-col", required=True, help="Column containing numeric model score/probability")
    ap.add_argument("--scores-file", type=Path, default=None, help="Optional separate score file to join on --id-col")
    ap.add_argument("--label-col", default="progressed_2y", help="Binary label column (default: progressed_2y)")
    ap.add_argument("--id-col", default="subject_id", help="Join key between cohort and scores (default: subject_id)")
    ap.add_argument("--plot-out", type=Path, default=None, help="Optional ROC plot artifact path (PNG)")
    args = ap.parse_args(argv)

    y_true, y_score = _load_labels_and_scores(
        arm1_cohort=args.arm1_cohort,
        label_col=args.label_col,
        score_col=args.score_col,
        scores_file=args.scores_file,
        id_col=args.id_col,
    )
    result = evaluate_binary_roc(y_true.to_list(), y_score.to_list())

    print(f"Rows evaluated: {len(y_true)}")
    print(f"Positives: {int(sum(bool(v) for v in y_true))}")
    print(f"ROC-AUC: {result.auc:.6f}")
    if args.plot_out is not None:
        out = save_roc_plot(result, args.plot_out, title="Arm 1 progressed_2y ROC")
        print(f"Saved ROC plot: {out}")
    print("Note: ROC requires numeric model scores/probabilities, not the rule-based route string.")


if __name__ == "__main__":
    main()
