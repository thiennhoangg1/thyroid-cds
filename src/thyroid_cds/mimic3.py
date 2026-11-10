from __future__ import annotations

import gzip
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

from . import config
from .ingest import BLOCK_SIZE, _regex_mask

_ts = pa.timestamp("s")

# Columns we read from each MIMIC-III table (lower-case name -> Arrow type).
RAW3: dict[str, dict[str, pa.DataType]] = {
    "patients": {"subject_id": pa.int64(), "gender": pa.string(), "dob": _ts, "dod": _ts},
    "admissions": {
        "subject_id": pa.int64(), "hadm_id": pa.int64(), "admittime": _ts, "dischtime": _ts,
        "ethnicity": pa.string(), "insurance": pa.string(),
    },
    "d_labitems": {"itemid": pa.int64(), "label": pa.string(), "fluid": pa.string(), "category": pa.string()},
    "diagnoses_icd": {
        "subject_id": pa.int64(), "hadm_id": pa.int64(), "seq_num": pa.int64(), "icd9_code": pa.string(),
    },
    "labevents": {
        "row_id": pa.int64(), "subject_id": pa.int64(), "hadm_id": pa.int64(), "itemid": pa.int64(),
        "charttime": _ts, "value": pa.string(), "valuenum": pa.float64(), "valueuom": pa.string(),
        "flag": pa.string(),
    },
    "prescriptions": {
        "subject_id": pa.int64(), "hadm_id": pa.int64(), "startdate": _ts, "enddate": _ts,
        "drug": pa.string(), "dose_val_rx": pa.string(), "dose_unit_rx": pa.string(), "route": pa.string(),
    },
    # Optional: used to flag TSH drawn during an ICU stay (non-thyroidal illness).
    "icustays": {"subject_id": pa.int64(), "hadm_id": pa.int64(), "intime": _ts, "outtime": _ts},
}
OPTIONAL = {"icustays"}


def is_mimic3(root: Path) -> bool:
    return not (Path(root) / "hosp").is_dir() and _find(Path(root), "patients") is not None


def _find(root: Path, table: str) -> Path | None:
    for p in root.iterdir():
        if p.name.lower() in (f"{table}.csv", f"{table}.csv.gz"):
            return p
    return None


def _header(src: Path) -> list[str]:
    opener = gzip.open if src.suffix == ".gz" else open
    with opener(src, "rt") as f:
        return f.readline().strip().replace('"', "").split(",")


def read_table(root: Path, table: str, keep=None) -> pl.DataFrame:
    """Stream one MIMIC-III table, keep rows where keep(batch) is true, lower-case columns."""
    src = _find(Path(root), table)
    if src is None:
        raise FileNotFoundError(f"{table.upper()}.csv[.gz] not found under {root}")
    actual = {name.lower(): name for name in _header(src)}
    missing = set(RAW3[table]) - set(actual)
    if missing:
        raise ValueError(f"{src.name}: missing required columns {sorted(missing)}")
    wanted = [actual[c] for c in RAW3[table]]
    reader = pacsv.open_csv(
        src,
        read_options=pacsv.ReadOptions(block_size=BLOCK_SIZE),
        convert_options=pacsv.ConvertOptions(
            column_types={actual[c]: t for c, t in RAW3[table].items()},
            include_columns=wanted,
            strings_can_be_null=True,
            timestamp_parsers=["%Y-%m-%d %H:%M:%S", "%Y-%m-%d"],
        ),
    )
    batches = []
    for batch in reader:
        batch = batch.rename_columns([n.lower() for n in batch.schema.names])
        if keep is not None:
            batch = batch.filter(keep(batch))
        if batch.num_rows:
            batches.append(batch)
    schema = pa.schema([(c, t) for c, t in RAW3[table].items()])
    return pl.from_arrow(pa.Table.from_batches(batches, schema=schema))


def to_mimic4(raw: dict[str, pl.DataFrame]) -> dict[str, pl.DataFrame]:
    """Reshape MIMIC-III tables into the MIMIC-IV columns the pipeline expects."""
    adm = raw["admissions"]
    first_admit = adm.group_by("subject_id").agg(first_admit=pl.col("admittime").min())
    age_at_first = ((pl.col("first_admit") - pl.col("dob")).dt.total_days() / 365.25).floor()
    patients = (
        raw["patients"].join(first_admit, on="subject_id", how="left")
        .with_columns(
            anchor_age=age_at_first.clip(upper_bound=91).cast(pl.Int64),
            anchor_year=pl.col("first_admit").dt.year().cast(pl.Int64),
            anchor_year_group=pl.lit(None, pl.String),
            dod=pl.col("dod").dt.date(),
        )
        .select("subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod")
    )
    admissions = adm.select("subject_id", "hadm_id", "admittime", "dischtime",
                            pl.col("ethnicity").alias("race"), "insurance")
    diagnoses = (
        raw["diagnoses_icd"].filter(pl.col("icd9_code").is_not_null())
        .select("subject_id", "hadm_id", "seq_num", pl.col("icd9_code").alias("icd_code"),
                icd_version=pl.lit(9, pl.Int64))
    )
    null_f, null_s = pl.lit(None, pl.Float64), pl.lit(None, pl.String)
    labevents = raw["labevents"].select(
        pl.col("row_id").alias("labevent_id"), "subject_id", "hadm_id", specimen_id=pl.lit(None, pl.Int64),
        itemid="itemid", charttime="charttime", value="value", valuenum="valuenum", valueuom="valueuom",
        ref_range_lower=null_f, ref_range_upper=null_f, flag="flag", priority=null_s, comments=null_s,
    )
    prescriptions = raw["prescriptions"].select(
        "subject_id", "hadm_id", pl.col("startdate").alias("starttime"), pl.col("enddate").alias("stoptime"),
        "drug", "dose_val_rx", "dose_unit_rx", doses_per_24_hrs=null_f, route="route",
    )
    out = {"patients": patients, "admissions": admissions, "d_labitems": raw["d_labitems"],
           "diagnoses_icd": diagnoses, "labevents": labevents, "prescriptions": prescriptions}
    if "icustays" in raw:
        out["icustays"] = raw["icustays"]
    return out


def extract_all(mimic_root: Path, out_dir: Path, log=print) -> dict[str, int]:
    """MIMIC-III counterpart of `ingest.extract_all`."""
    mimic_root, out_dir = Path(mimic_root), Path(out_dir)
    item_ids = pa.array(list(config.LAB_ITEMS), pa.int64())
    drug_re = config.EXTRACT_DRUG_RE
    filters = {
        "labevents": lambda b: pc.fill_null(pc.is_in(b["itemid"], item_ids), False),
        "prescriptions": lambda b: _regex_mask(b["drug"], drug_re),
    }
    raw = {}
    for table in RAW3:
        if table in OPTIONAL and _find(mimic_root, table) is None:
            log(f"  {table:<14} not found, skipped")
            continue
        log(f"  {table:<14} reading")
        raw[table] = read_table(mimic_root, table, filters.get(table))
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for table, df in to_mimic4(raw).items():
        df.write_parquet(out_dir / f"{table}.parquet")
        counts[table] = df.height
        log(f"  {table:<14} {df.height:>12,} rows")
    return counts
