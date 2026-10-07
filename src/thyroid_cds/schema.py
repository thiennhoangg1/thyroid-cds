"""Schema contracts for raw MIMIC-IV inputs and the processed tables we emit.

Raw schemas pin dtypes for the columns we depend on so a version bump or a
corrupted download fails loudly at ingest instead of silently downstream.
"""

from __future__ import annotations

import polars as pl
import pyarrow as pa


class SchemaError(ValueError):
    pass


_ts = pa.timestamp("s")

RAW_SCHEMAS: dict[str, dict[str, pa.DataType]] = {
    "patients": {
        "subject_id": pa.int64(), "gender": pa.string(), "anchor_age": pa.int64(),
        "anchor_year": pa.int64(), "anchor_year_group": pa.string(), "dod": pa.date32(),
    },
    "admissions": {
        "subject_id": pa.int64(), "hadm_id": pa.int64(), "admittime": _ts,
        "dischtime": _ts, "race": pa.string(), "insurance": pa.string(),
    },
    "d_labitems": {
        "itemid": pa.int64(), "label": pa.string(), "fluid": pa.string(), "category": pa.string(),
    },
    "diagnoses_icd": {
        "subject_id": pa.int64(), "hadm_id": pa.int64(), "seq_num": pa.int64(),
        "icd_code": pa.string(), "icd_version": pa.int64(),
    },
    "labevents": {
        "labevent_id": pa.int64(), "subject_id": pa.int64(), "hadm_id": pa.int64(),
        "specimen_id": pa.int64(), "itemid": pa.int64(), "charttime": _ts,
        "value": pa.string(), "valuenum": pa.float64(), "valueuom": pa.string(),
        "ref_range_lower": pa.float64(), "ref_range_upper": pa.float64(),
        "flag": pa.string(), "priority": pa.string(), "comments": pa.string(),
    },
    "prescriptions": {
        "subject_id": pa.int64(), "hadm_id": pa.int64(), "starttime": _ts, "stoptime": _ts,
        "drug": pa.string(), "dose_val_rx": pa.string(), "dose_unit_rx": pa.string(),
        "doses_per_24_hrs": pa.float64(), "route": pa.string(),
    },
}


def validate_columns(table: str, columns: list[str]) -> None:
    missing = set(RAW_SCHEMAS[table]) - set(columns)
    if missing:
        raise SchemaError(f"{table}: missing required columns {sorted(missing)}")


# --- Processed-table contracts ---------------------------------------------

PROCESSED_SCHEMAS: dict[str, dict[str, type[pl.DataType] | pl.DataType]] = {
    "thyroid_labs": {
        "subject_id": pl.Int64, "hadm_id": pl.Int64, "charttime": pl.Datetime,
        "analyte": pl.String, "value": pl.Float64, "censored": pl.String,
        "unit": pl.String, "ref_low": pl.Float64, "ref_high": pl.Float64,
        "outpatient": pl.Boolean, "qc_flag": pl.String,
    },
    "arm1_cohort": {
        "subject_id": pl.Int64, "index_time": pl.Datetime, "age": pl.Int64,
        "sex": pl.String, "tsh": pl.Float64, "free_t4": pl.Float64,
        "pregnant": pl.Boolean, "route": pl.String,
    },
    "arm2_events": {
        "subject_id": pl.Int64, "index_time": pl.Datetime, "age": pl.Int64,
        "tsh": pl.Float64, "tpo_positive": pl.Boolean, "symptom_score": pl.Int64,
        "weeks_since_dose_change": pl.Float64, "current_dose_mcg": pl.Float64,
        "split": pl.String,
    },
}


def validate_frame(name: str, df: pl.DataFrame) -> pl.DataFrame:
    """Check required columns exist with the expected dtype family."""
    problems = []
    for col, dtype in PROCESSED_SCHEMAS[name].items():
        if col not in df.columns:
            problems.append(f"missing column {col!r}")
        elif not df.schema[col].is_(dtype) and df.schema[col].base_type() != dtype:
            problems.append(f"{col!r} is {df.schema[col]}, expected {dtype}")
    if problems:
        raise SchemaError(f"{name}: " + "; ".join(problems))
    return df
