from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl

from . import config
from .labs import clean_labs, wide_panels
from .routing import route_expr
from .schema import validate_frame

PROGRESSION_WINDOW = "730d"
NEXT_DOSE_WINDOW = "180d"
SYMPTOM_LOOKBACK = "730d"


def _prefix_match(code: pl.Expr, version: pl.Expr, prefixes: dict[int, tuple[str, ...]]) -> pl.Expr:
    expr = pl.lit(False)
    for ver, pfx in prefixes.items():
        expr = expr | ((version == ver) & pl.any_horizontal(code.str.starts_with(p) for p in pfx))
    return expr


def load_extracts(extract_dir: Path) -> dict[str, pl.DataFrame]:
    d = Path(extract_dir)
    return {p.stem: pl.read_parquet(p) for p in d.glob("*.parquet")}


def demographics(patients: pl.DataFrame, admissions: pl.DataFrame) -> pl.DataFrame:
    """Sex plus most-recent race/insurance (for fairness audits)."""
    latest = (
        admissions.sort("admittime")
        .group_by("subject_id")
        .agg(pl.col("race").last(), pl.col("insurance").last())
    )
    return patients.select("subject_id", pl.col("gender").alias("sex"), "anchor_age", "anchor_year").join(
        latest, on="subject_id", how="left"
    )


def coded_events(diagnoses: pl.DataFrame, admissions: pl.DataFrame) -> pl.DataFrame:
    """Diagnoses tagged by category, timestamped at admit and discharge."""
    code, ver = pl.col("icd_code"), pl.col("icd_version")
    return (
        diagnoses.join(admissions.select("hadm_id", "admittime", "dischtime"), on="hadm_id", how="inner")
        .with_columns(pl.col("admittime", "dischtime").cast(pl.Datetime("us")))
        .with_columns(
            thyroid_dx=_prefix_match(code, ver, config.THYROID_DX_PREFIXES),
            pregnancy_dx=_prefix_match(code, ver, config.PREGNANCY_DX_PREFIXES),
            hypo_sx=_prefix_match(code, ver, config.HYPO_SYMPTOM_PREFIXES),
            hyper_sx=_prefix_match(code, ver, config.HYPER_SYMPTOM_PREFIXES),
        )
        .filter(pl.col("thyroid_dx") | pl.col("pregnancy_dx") | pl.col("hypo_sx") | pl.col("hyper_sx"))
        .select("subject_id", "admittime", "dischtime", "icd_code",
                "thyroid_dx", "pregnancy_dx", "hypo_sx", "hyper_sx")
    )


def levothyroxine_doses(prescriptions: pl.DataFrame) -> pl.DataFrame:
    """Enteral levothyroxine orders with a daily dose and a dose-change flag."""
    return (
        prescriptions.filter(
            pl.col("drug").str.contains(config.LEVOTHYROXINE_RE)
            & (pl.col("dose_unit_rx").str.to_lowercase() == "mcg")
            & ~pl.col("route").fill_null("").str.contains("(?i)^IV")
        )
        .with_columns(
            dose_mcg=pl.col("dose_val_rx").str.extract(r"^\s*([0-9]*\.?[0-9]+)", 1).cast(pl.Float64)
            * pl.col("doses_per_24_hrs").fill_null(1.0).clip(lower_bound=1.0)
        )
        .filter(pl.col("dose_mcg").is_between(12.5, 400))
        .with_columns(pl.col("starttime").cast(pl.Datetime("us")))
        .sort("subject_id", "starttime")
        # Collapse duplicate orders at the same start time to the max dose.
        .group_by("subject_id", "starttime", maintain_order=True)
        .agg(pl.col("dose_mcg").max())
        .with_columns(prev=pl.col("dose_mcg").shift(1).over("subject_id"))
        .with_columns(dose_changed=pl.col("prev").is_null() | (pl.col("dose_mcg") != pl.col("prev")))
        # The first observed order is often a home dose continued on admission (MIMIC
        # prescriptions are inpatient-only), so it doesn't start the steady-state clock:
        # time since change stays unknown until we see the dose actually move.
        .with_columns(
            last_change_time=pl.when(pl.col("dose_changed") & pl.col("prev").is_not_null()).then(pl.col("starttime"))
            .forward_fill().over("subject_id")
        )
        .drop("prev")
    )


def _features_at_index(
    idx: pl.DataFrame, events: pl.DataFrame, labs: pl.DataFrame, demo: pl.DataFrame
) -> pl.DataFrame:
    """Age, prior-history flags, symptom proxy, antibody status as of index_time."""
    keys = idx.select("subject_id", "index_time").unique()

    ev = keys.join(events, on="subject_id", how="inner")
    known = pl.col("dischtime") < pl.col("index_time")
    recent = known & (pl.col("dischtime") >= pl.col("index_time").dt.offset_by("-" + SYMPTOM_LOOKBACK))
    hist = ev.group_by("subject_id", "index_time").agg(
        prior_thyroid_dx=(pl.col("thyroid_dx") & known).any(),
        # Approximation: any pregnancy-coded stay from 4 weeks before to 40 weeks after.
        pregnant=(pl.col("pregnancy_dx") & pl.col("admittime").is_between(
            pl.col("index_time").dt.offset_by("-4w"), pl.col("index_time").dt.offset_by("40w"))).any(),
        hypo_symptoms=pl.col("icd_code").filter(pl.col("hypo_sx") & recent).n_unique(),
        hyper_symptoms=pl.col("icd_code").filter(pl.col("hyper_sx") & recent).n_unique(),
    )

    tpo = (
        keys.join(labs.filter((pl.col("analyte") == "tpo_ab") & (pl.col("qc_flag") == "ok")),
                  on="subject_id", how="inner")
        .filter(pl.col("charttime") <= pl.col("index_time"))
        .group_by("subject_id", "index_time")
        .agg(tpo_tested=pl.lit(True), tpo_positive=(pl.col("value") > pl.col("ref_high")).any())
    )

    return (
        idx.join(hist, on=["subject_id", "index_time"], how="left")
        .join(tpo, on=["subject_id", "index_time"], how="left")
        .join(demo, on="subject_id", how="left")
        .with_columns(
            pl.col("prior_thyroid_dx", "pregnant", "tpo_tested", "tpo_positive").fill_null(False),
            pl.col("hypo_symptoms", "hyper_symptoms").fill_null(0).cast(pl.Int64),
            age=(pl.col("anchor_age") + pl.col("index_time").dt.year() - pl.col("anchor_year")).cast(pl.Int64),
        )
        .with_columns(symptom_score=pl.col("hypo_symptoms") + pl.col("hyper_symptoms"))
        .drop("anchor_age", "anchor_year")
    )


def build_arm1(labs: pl.DataFrame, events: pl.DataFrame, doses_any: pl.DataFrame, demo: pl.DataFrame) -> pl.DataFrame:
    """First TSH for each patient with no prior thyroid diagnosis or thyroid medication."""
    panels = wide_panels(labs).rename({"charttime": "index_time"})
    first_rx = doses_any.group_by("subject_id").agg(
        first_rx=pl.col("starttime").min().cast(pl.Datetime("us")),
        first_replacement=pl.col("starttime").filter(pl.col("drug").str.contains(config.THYROID_REPLACEMENT_RE))
        .min().cast(pl.Datetime("us")),
    )

    feats = _features_at_index(panels, events, labs, demo).join(first_rx, on="subject_id", how="left")
    new_pts = feats.filter(
        (pl.col("age") >= config.MIN_AGE)
        & ~pl.col("prior_thyroid_dx")
        & (pl.col("first_rx").is_null() | (pl.col("first_rx") > pl.col("index_time")))
    )
    index = new_pts.sort("index_time").group_by("subject_id", maintain_order=True).first()

    # Progression label for the gray-zone risk model.
    later = (
        index.select("subject_id", "index_time")
        .join(labs.filter((pl.col("analyte") == "tsh") & (pl.col("qc_flag") == "ok")), on="subject_id")
        .filter(pl.col("charttime") > pl.col("index_time"))
        .group_by("subject_id")
        .agg(
            max_tsh_window=pl.col("value").filter(
                pl.col("charttime") <= pl.col("index_time").dt.offset_by(PROGRESSION_WINDOW)).max(),
            followup_days=(pl.col("charttime").max() - pl.col("index_time").first()).dt.total_days(),
            first_overt_time=pl.col("charttime").filter(pl.col("value") > config.TSH_TREAT_HIGH).min(),
        )
    )
    out = (
        index.join(later, on="subject_id", how="left")
        .with_columns(
            started_rx_window=pl.col("first_rx").is_not_null()
            & (pl.col("first_rx") <= pl.col("index_time").dt.offset_by(PROGRESSION_WINDOW)),
            followup_days=pl.col("followup_days").fill_null(0),
        )
        .with_columns(
            progressed_2y=(pl.col("max_tsh_window").fill_null(0) > config.TSH_TREAT_HIGH)
            | pl.col("started_rx_window"),
            route=route_expr(),
            # Time-to-event view of the same outcome: progression = first TSH > 10 or first
            # thyroid-hormone order; otherwise censored at the last TSH we saw. Patients never
            # retested are censored at day 0 instead of being counted as "did not progress".
            event_time=pl.min_horizontal("first_overt_time", "first_replacement"),
        )
        .with_columns(
            event=pl.col("event_time").is_not_null(),
            tte_days=pl.when(pl.col("event_time").is_not_null())
            .then((pl.col("event_time") - pl.col("index_time")).dt.total_hours() / 24)
            .otherwise(pl.col("followup_days").cast(pl.Float64)),
        )
        .drop("event_time", "first_overt_time")
        .sort("subject_id")
    )
    return validate_frame("arm1_cohort", out)


def assign_split(subject_ids: pl.Series, train_fraction=config.ARM2_TRAIN_FRACTION, seed=config.RANDOM_SEED) -> pl.Series:
    """Deterministic patient-level split, stable as the cohort grows."""
    def bucket(sid: int) -> str:
        h = int(hashlib.sha256(f"{seed}:{sid}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        return "train" if h < train_fraction else "calibration"
    return subject_ids.map_elements(bucket, return_dtype=pl.String)


def build_arm2(labs: pl.DataFrame, events: pl.DataFrame, doses: pl.DataFrame, demo: pl.DataFrame) -> pl.DataFrame:
    """One row per TSH drawn while on levothyroxine, with next-step outcomes."""
    tsh = (
        labs.filter((pl.col("analyte") == "tsh") & (pl.col("qc_flag") == "ok"))
        .select("subject_id", pl.col("charttime").alias("index_time"), pl.col("value").alias("tsh"), "outpatient")
        .sort("subject_id", "index_time")
    )
    d = doses.sort("subject_id", "starttime")
    on_tx = tsh.join_asof(
        d.select("subject_id", "starttime", pl.col("dose_mcg").alias("current_dose_mcg"), "last_change_time"),
        left_on="index_time", right_on="starttime", by="subject_id", strategy="backward", check_sortedness=False,
    ).filter(pl.col("starttime").is_not_null())

    nxt_dose = on_tx.select("subject_id", "index_time").join_asof(
        d.select("subject_id", pl.col("starttime").alias("next_time"), pl.col("dose_mcg").alias("next_dose_mcg")),
        left_on="index_time", right_on="next_time", by="subject_id",
        strategy="forward", tolerance=NEXT_DOSE_WINDOW, allow_exact_matches=False, check_sortedness=False,
    )
    traj = tsh.with_columns(
        next_tsh_time=pl.col("index_time").shift(-1).over("subject_id"),
        next_tsh=pl.col("tsh").shift(-1).over("subject_id"),
        prev_tsh=pl.col("tsh").shift(1).over("subject_id"),
        days_since_prev_tsh=(pl.col("index_time") - pl.col("index_time").shift(1).over("subject_id"))
        .dt.total_hours() / 24,
        n_prior_tsh=pl.int_range(pl.len()).over("subject_id").cast(pl.Int64),
    ).select("subject_id", "index_time", "next_tsh_time", "next_tsh", "prev_tsh", "days_since_prev_tsh",
             "n_prior_tsh")
    ft4 = wide_panels(labs).select("subject_id", pl.col("charttime").alias("index_time"), "free_t4").unique(
        subset=["subject_id", "index_time"], keep="first")

    feats = _features_at_index(on_tx, events, labs, demo).filter(pl.col("age") >= config.MIN_AGE)
    out = (
        feats.join(nxt_dose, on=["subject_id", "index_time"], how="left")
        .join(traj, on=["subject_id", "index_time"], how="left")
        .join(ft4, on=["subject_id", "index_time"], how="left")
        .with_columns(
            weeks_since_dose_change=(pl.col("index_time") - pl.col("last_change_time")).dt.total_hours() / (24 * 7),
            dose_direction=pl.when(pl.col("next_dose_mcg").is_null()).then(None)
            .when(pl.col("next_dose_mcg") > pl.col("current_dose_mcg")).then(pl.lit("rose"))
            .when(pl.col("next_dose_mcg") < pl.col("current_dose_mcg")).then(pl.lit("fell"))
            .otherwise(pl.lit("held")),
            retest_days=(pl.col("next_tsh_time") - pl.col("index_time")).dt.total_hours() / 24,
        )
        .drop("starttime", "last_change_time", "next_time", "next_tsh_time")
        .sort("subject_id", "index_time")
    )
    out = out.with_columns(split=assign_split(out["subject_id"]))
    return validate_frame("arm2_events", out)


def add_context(df: pl.DataFrame, prescriptions: pl.DataFrame, icustays: pl.DataFrame | None) -> pl.DataFrame:
    """Flag each TSH draw with interfering drugs and whether it was drawn in the ICU.

    A drug counts if an order was active at index_time or started within
    INTERFERING_LOOKBACK before it. Only information up to index_time is used.
    """
    keys = df.select("subject_id", "index_time").unique()
    lookback = "-" + config.INTERFERING_LOOKBACK
    rx = prescriptions.select(
        "subject_id", pl.col("starttime").cast(pl.Datetime("us")), pl.col("stoptime").cast(pl.Datetime("us")),
        *[pl.col("drug").str.contains(rx).fill_null(False).alias(name) for name, rx in config.INTERFERING_DRUGS.items()],
    ).filter(pl.any_horizontal(list(config.INTERFERING_DRUGS)))
    flags = (
        keys.join(rx, on="subject_id", how="inner")
        .filter(
            (pl.col("starttime") <= pl.col("index_time"))
            & ((pl.col("starttime") >= pl.col("index_time").dt.offset_by(lookback))
               | (pl.col("stoptime") >= pl.col("index_time").dt.truncate("1d")))
        )
        .group_by("subject_id", "index_time")
        .agg(pl.col(list(config.INTERFERING_DRUGS)).any())
    )
    out = df.join(flags, on=["subject_id", "index_time"], how="left").with_columns(
        pl.col(list(config.INTERFERING_DRUGS)).fill_null(False))

    if icustays is None or icustays.is_empty():
        return out.with_columns(in_icu=pl.lit(None, pl.Boolean))
    icu = (
        keys.join(icustays.select("subject_id", pl.col("intime").cast(pl.Datetime("us")),
                                  pl.col("outtime").cast(pl.Datetime("us"))), on="subject_id", how="inner")
        .filter(pl.col("index_time").is_between(pl.col("intime"), pl.col("outtime")))
        .select("subject_id", "index_time", in_icu=pl.lit(True)).unique()
    )
    return out.join(icu, on=["subject_id", "index_time"], how="left").with_columns(pl.col("in_icu").fill_null(False))


def build_all(extract_dir: Path, out_dir: Path) -> dict[str, pl.DataFrame]:
    x = load_extracts(extract_dir)
    labs = clean_labs(x["labevents"])
    demo = demographics(x["patients"], x["admissions"])
    events = coded_events(x["diagnoses_icd"], x["admissions"])
    all_thyroid_rx = x["prescriptions"].filter(
        pl.col("drug").str.contains(config.THYROID_REPLACEMENT_RE)
        | pl.col("drug").str.contains(config.ANTITHYROID_RE)
    )
    doses = levothyroxine_doses(x["prescriptions"])
    icu = x.get("icustays")

    tables = {
        "thyroid_labs": labs,
        "levothyroxine_doses": doses,
        "arm1_cohort": add_context(build_arm1(labs, events, all_thyroid_rx, demo), x["prescriptions"], icu),
        "arm2_events": add_context(build_arm2(labs, events, doses, demo), x["prescriptions"], icu),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.write_parquet(out_dir / f"{name}.parquet")
    return tables
