"""Clean thyroid lab results into one tidy long table."""

from __future__ import annotations

import polars as pl

from . import config
from .schema import validate_frame

# Censored results arrive as e.g. "<0.01", "LESS THAN 10.", "GREATER THAN 1000".
_LT = r"(?i)^\s*(?:<|LESS THAN)\s*=?\s*([0-9]*\.?[0-9]+)"
_GT = r"(?i)^\s*(?:>|GREATER THAN)\s*=?\s*([0-9]*\.?[0-9]+)"


def _parse_text(col: str) -> tuple[pl.Expr, pl.Expr]:
    c = pl.col(col)
    lt = c.str.extract(_LT, 1).cast(pl.Float64, strict=False)
    gt = c.str.extract(_GT, 1).cast(pl.Float64, strict=False)
    plain = c.str.strip_chars().cast(pl.Float64, strict=False)
    value = pl.coalesce(lt, gt, plain)
    censored = pl.when(lt.is_not_null()).then(pl.lit("<")).when(gt.is_not_null()).then(pl.lit(">"))
    return value, censored


def clean_labs(labevents: pl.LazyFrame | pl.DataFrame) -> pl.DataFrame:
    lf = labevents.lazy()
    items = pl.DataFrame(
        {"itemid": list(config.LAB_ITEMS), "analyte": list(config.LAB_ITEMS.values())},
        schema={"itemid": pl.Int64, "analyte": pl.String},
    )
    units = pl.DataFrame(
        {"analyte": list(config.EXPECTED_UNITS), "expected_unit": list(config.EXPECTED_UNITS.values())}
    )
    bounds = pl.DataFrame(
        {
            "analyte": list(config.PLAUSIBLE_RANGE),
            "plaus_lo": [v[0] for v in config.PLAUSIBLE_RANGE.values()],
            "plaus_hi": [v[1] for v in config.PLAUSIBLE_RANGE.values()],
        }
    )
    defaults = pl.DataFrame(
        {
            "analyte": list(config.DEFAULT_REF_RANGE),
            "def_lo": [v[0] for v in config.DEFAULT_REF_RANGE.values()],
            "def_hi": [v[1] for v in config.DEFAULT_REF_RANGE.values()],
        }
    )

    v_val, c_val = _parse_text("value")
    v_com, c_com = _parse_text("comments")

    df = (
        lf.join(items.lazy(), on="itemid", how="inner")
        .join(units.lazy(), on="analyte", how="left")
        .join(bounds.lazy(), on="analyte", how="left")
        .join(defaults.lazy(), on="analyte", how="left")
        .with_columns(
            value=pl.coalesce(pl.col("valuenum"), v_val, v_com),
            censored=pl.when(pl.col("valuenum").is_not_null()).then(None).otherwise(pl.coalesce(c_val, c_com)),
            unit=pl.coalesce(
                pl.col("valueuom").str.strip_chars().str.to_lowercase()
                .replace_strict(config.UNIT_ALIASES, default=pl.col("valueuom")),
                pl.col("expected_unit"),
            ),
            ref_low=pl.coalesce(pl.col("ref_range_lower"), pl.col("def_lo")),
            ref_high=pl.coalesce(pl.col("ref_range_upper"), pl.col("def_hi")),
            outpatient=pl.col("hadm_id").is_null(),
        )
        .with_columns(
            qc_flag=pl.when(pl.col("value").is_null()).then(pl.lit("unparsed"))
            .when(pl.col("unit").str.to_lowercase() != pl.col("expected_unit").str.to_lowercase()).then(pl.lit("unit_mismatch"))
            .when(~pl.col("value").is_between(pl.col("plaus_lo"), pl.col("plaus_hi"))).then(pl.lit("implausible"))
            .otherwise(pl.lit("ok"))
        )
        .select(
            "subject_id", "hadm_id", pl.col("charttime").cast(pl.Datetime("us")), "analyte", "value", "censored",
            "unit", "ref_low", "ref_high", "outpatient", "qc_flag",
        )
        # The same specimen can be stored twice (e.g. inpatient + outpatient feeds).
        .unique(subset=["subject_id", "charttime", "analyte", "value"], keep="first")
        .sort("subject_id", "charttime", "analyte")
        .collect()
    )
    return validate_frame("thyroid_labs", df)


def wide_panels(labs: pl.DataFrame) -> pl.DataFrame:
    """One row per (subject, charttime) with tsh / free_t4 / ... side by side.

    Only QC-passing values are used. A Free T4 drawn within 24h of a TSH is
    attached to that TSH draw (reflex testing is often timestamped separately).
    """
    ok = labs.filter(pl.col("qc_flag") == "ok")
    tsh = (
        ok.filter(pl.col("analyte") == "tsh")
        .select("subject_id", "hadm_id", "charttime", "outpatient",
                pl.col("value").alias("tsh"), pl.col("ref_low").alias("tsh_ref_low"),
                pl.col("ref_high").alias("tsh_ref_high"))
        .sort("subject_id", "charttime")
    )
    ft4 = (
        ok.filter(pl.col("analyte") == "free_t4")
        .select("subject_id", pl.col("charttime").alias("ft4_time"),
                pl.col("value").alias("free_t4"), pl.col("ref_low").alias("ft4_ref_low"),
                pl.col("ref_high").alias("ft4_ref_high"))
        .sort("subject_id", "ft4_time")
    )
    return tsh.join_asof(
        ft4, left_on="charttime", right_on="ft4_time", by="subject_id",
        strategy="nearest", tolerance="24h", check_sortedness=False,
    ).drop("ft4_time")
