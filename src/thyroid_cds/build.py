"""Pipeline entry point.

    python -m thyroid_cds.build --mimic-root data/raw/mimiciii/1.4          # MIMIC-III
    python -m thyroid_cds.build --mimic-root data/raw/mimic-iv-demo/2.2     # MIMIC-IV demo

The source (MIMIC-III vs MIMIC-IV) is detected from the directory layout.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import polars as pl

from . import mimic3
from .cohort import build_all
from .ingest import extract_all, find_lab_items
from .summary import build_summary, write_summary


def detect_source(root: Path) -> str:
    if (root / "hosp").is_dir():
        return "mimic4"
    if mimic3.is_mimic3(root):
        return "mimic3"
    raise SystemExit(f"{root}: no hosp/ (MIMIC-IV) or LABEVENTS.csv[.gz] (MIMIC-III) found")


def source_label(root: Path, source: str) -> str:
    name = "MIMIC-III" if source == "mimic3" else "MIMIC-IV"
    demo = " demo" if "demo" in str(root).lower() else ""
    return f"{name}{demo} v{root.name}" if root.name[:1].isdigit() else f"{name}{demo}"


def summarize(tables: dict[str, pl.DataFrame]) -> None:
    labs = tables["thyroid_labs"]
    print("\nthyroid_labs by analyte / QC:")
    print(labs.group_by("analyte", "qc_flag").agg(n=pl.len(), patients=pl.col("subject_id").n_unique())
          .sort("analyte", "qc_flag"))
    a1 = tables["arm1_cohort"]
    print(f"\nArm 1: {a1.height} new/undiagnosed patients. Routes:")
    print(a1.group_by("route").agg(n=pl.len(), progressed_2y=pl.col("progressed_2y").sum()).sort("n", descending=True))
    a2 = tables["arm2_events"]
    print(f"\nArm 2: {a2.height} on-treatment TSH events from {a2['subject_id'].n_unique()} patients.")
    print(a2.group_by("split").agg(events=pl.len(), patients=pl.col("subject_id").n_unique()).sort("split"))
    print(a2.group_by("dose_direction").agg(n=pl.len()).sort("dose_direction"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mimic-root", type=Path, required=True,
                    help="MIMIC-IV root (contains hosp/) or MIMIC-III root (contains LABEVENTS.csv.gz)")
    ap.add_argument("--out", type=Path, default=Path("data/processed"))
    ap.add_argument("--skip-extract", action="store_true", help="Reuse existing extracts in OUT/extracts")
    ap.add_argument("--list-items", action="store_true", help="Print thyroid-related lab item IDs and exit")
    args = ap.parse_args(argv)

    source = detect_source(args.mimic_root)
    if args.list_items:
        if source == "mimic3":
            items = mimic3.read_table(args.mimic_root, "d_labitems")
            pairs = items.filter(pl.col("label").str.contains(r"(?i)thyro|TSH|T4|T3|peroxidase")) \
                .select("itemid", "label").iter_rows()
        else:
            pairs = find_lab_items(args.mimic_root)
        for itemid, label in pairs:
            print(itemid, label)
        return

    extracts = args.out / "extracts"
    t0 = time.time()
    if not args.skip_extract:
        print(f"Extracting {source} from {args.mimic_root} -> {extracts}")
        (mimic3.extract_all if source == "mimic3" else extract_all)(args.mimic_root, extracts)
    print("Building cohorts...")
    tables = build_all(extracts, args.out)
    summarize(tables)
    n_patients = pl.scan_parquet(extracts / "patients.parquet").select(pl.len()).collect().item()
    path = write_summary(build_summary(tables, source_label(args.mimic_root, source), n_patients), args.out)
    print(f"Wrote web-app summary to {path}")
    print(f"\nWrote {', '.join(tables)} to {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
