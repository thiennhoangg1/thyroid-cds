"""Stream raw MIMIC-IV csv.gz files into small, filtered Parquet extracts.

Full MIMIC-IV labevents is ~120M rows (~18 GB uncompressed), so we never load
it whole: pyarrow reads it in batches and we keep only thyroid-relevant rows.
"""

from __future__ import annotations

import re
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from . import config
from .schema import RAW_SCHEMAS, validate_columns

BLOCK_SIZE = 64 << 20  # 64 MiB per CSV block


def _source(mimic_root: Path, module: str, table: str) -> Path:
    for suffix in (".csv.gz", ".csv"):
        p = mimic_root / module / f"{table}{suffix}"
        if p.exists():
            return p
    raise FileNotFoundError(f"{module}/{table}.csv[.gz] not found under {mimic_root}")


def stream_filter(src: Path, dst: Path, table: str, keep=None) -> int:
    """Copy `src` to Parquet at `dst`, keeping rows where `keep(batch)` is true.

    Returns the number of rows written.
    """
    column_types = RAW_SCHEMAS[table]
    reader = pacsv.open_csv(
        src,
        read_options=pacsv.ReadOptions(block_size=BLOCK_SIZE),
        convert_options=pacsv.ConvertOptions(
            column_types=column_types,
            timestamp_parsers=["%Y-%m-%d %H:%M:%S", "%Y-%m-%d"],
        ),
    )
    validate_columns(table, reader.schema.names)

    dst.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with pq.ParquetWriter(dst, reader.schema) as writer:
        for batch in reader:
            if keep is not None:
                batch = batch.filter(keep(batch))
            if batch.num_rows:
                writer.write_batch(batch)
                written += batch.num_rows
    return written


def _regex_mask(col: pa.Array, pattern: str) -> pa.Array:
    ignore_case = pattern.startswith("(?i)")
    pat = pattern.removeprefix("(?i)")
    return pc.fill_null(pc.match_substring_regex(col, pat, ignore_case=ignore_case), False)


def extract_all(mimic_root: Path, out_dir: Path, log=print) -> dict[str, int]:
    """Build the filtered extracts the rest of the pipeline reads."""
    mimic_root, out_dir = Path(mimic_root), Path(out_dir)
    item_ids = pa.array(list(config.LAB_ITEMS), pa.int64())
    drug_re = "|".join(
        p.removeprefix("(?i)")
        for p in (config.THYROID_REPLACEMENT_RE, config.ANTITHYROID_RE)
    )

    jobs = {
        "patients": ("hosp", None),
        "admissions": ("hosp", None),
        "d_labitems": ("hosp", None),
        "diagnoses_icd": ("hosp", None),
        "labevents": ("hosp", lambda b: pc.is_in(b["itemid"], item_ids)),
        "prescriptions": ("hosp", lambda b: _regex_mask(b["drug"], "(?i)" + drug_re)),
    }
    counts = {}
    for table, (module, keep) in jobs.items():
        src = _source(mimic_root, module, table)
        log(f"  {table:<14} <- {src.name}")
        counts[table] = stream_filter(src, out_dir / f"{table}.parquet", table, keep)
        log(f"  {table:<14} {counts[table]:>12,} rows")
    return counts


def find_lab_items(mimic_root: Path, pattern: str = r"thyro|TSH|T4|T3|peroxidase") -> list[tuple[int, str]]:
    """Search d_labitems by label — use this to re-verify item IDs on new versions."""
    t = pacsv.read_csv(_source(Path(mimic_root), "hosp", "d_labitems"))
    rx = re.compile(pattern, re.I)
    return [(i, l) for i, l in zip(t["itemid"].to_pylist(), t["label"].to_pylist()) if l and rx.search(l)]
