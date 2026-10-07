"""Arm 1 deterministic routing (steps 2-4).

Routes never produce a numeric dose: guideline routes point the clinician at
the published guidance, and only `gray_zone` patients go to the ML model.
"""

from __future__ import annotations

import polars as pl

from . import config

ROUTES = {
    "pregnancy_ata": "Pregnant: apply trimester-specific ATA 2017 TSH targets (no model).",
    "guideline_overt_hypo": "TSH > 10: follow ATA/AACE hypothyroidism treatment guideline (no model).",
    "guideline_suppressed": "TSH < 0.1 with symptoms: follow ATA hyperthyroidism evaluation guideline (no model).",
    "gray_zone": "TSH 4.5-10 with normal Free T4: progression-risk model with SHAP drivers.",
    "gray_zone_needs_ft4": "TSH 4.5-10 but no Free T4 on file: order Free T4 before scoring.",
    "discordant_review": "High TSH with high Free T4 (assay interference / TSH-oma?): clinician review.",
    "suppressed_asymptomatic":"TSH < 0.1 without coded symptoms: outside model scope, clinician review.",
    "no_action": "TSH not in an actionable range.",
}


def route_expr() -> pl.Expr:
    """Expects columns: pregnant, tsh, free_t4, ft4_ref_low, ft4_ref_high, hyper_symptoms."""
    tsh, ft4 = pl.col("tsh"), pl.col("free_t4")
    lo, hi = config.GRAY_ZONE
    ft4_lo = pl.col("ft4_ref_low").fill_null(config.DEFAULT_REF_RANGE["free_t4"][0])
    ft4_hi = pl.col("ft4_ref_high").fill_null(config.DEFAULT_REF_RANGE["free_t4"][1])
    in_gray = tsh.is_between(lo, hi)
    return (
        pl.when(pl.col("pregnant")).then(pl.lit("pregnancy_ata"))
        .when(tsh > config.TSH_TREAT_HIGH).then(pl.lit("guideline_overt_hypo"))
        .when((tsh < config.TSH_SUPPRESSED) & (pl.col("hyper_symptoms") > 0)).then(pl.lit("guideline_suppressed"))
        .when(tsh < config.TSH_SUPPRESSED).then(pl.lit("suppressed_asymptomatic"))
        .when(in_gray & ft4.is_null()).then(pl.lit("gray_zone_needs_ft4"))
        .when(in_gray & (ft4 < ft4_lo)).then(pl.lit("guideline_overt_hypo"))
        .when(in_gray & (ft4 > ft4_hi)).then(pl.lit("discordant_review"))
        .when(in_gray).then(pl.lit("gray_zone"))
        .otherwise(pl.lit("no_action"))
    )


def route_patient(
    tsh: float,
    free_t4: float | None = None,
    pregnant: bool = False,
    hyper_symptoms: int = 0,
    ft4_ref_low: float | None = None,
    ft4_ref_high: float | None = None,
) -> str:
    """Route a single patient (for the UI / inference path)."""
    row = pl.DataFrame(
        {"tsh": [tsh], "free_t4": [free_t4], "pregnant": [pregnant], "hyper_symptoms": [hyper_symptoms],
         "ft4_ref_low": [ft4_ref_low], "ft4_ref_high": [ft4_ref_high]},
        schema={"tsh": pl.Float64, "free_t4": pl.Float64, "pregnant": pl.Boolean, "hyper_symptoms": pl.Int64,
                "ft4_ref_low": pl.Float64, "ft4_ref_high": pl.Float64},
    )
    return row.select(route_expr()).item()
