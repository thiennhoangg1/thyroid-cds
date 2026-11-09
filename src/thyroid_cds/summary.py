"""Aggregate, display-safe statistics for the web app's Cohort tab.

Only counts and rates leave this module, never row-level data. Counts of 1-10
are suppressed (written as null, shown as "<11"), following the usual small-cell
rule for presenting PhysioNet data.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from . import arms

SMALL_CELL = 11
DIRECTIONS = ["consider increase", "hold", "consider decrease", "wait", "review"]
OBSERVED = ["rose", "held", "fell"]


def safe(n: int) -> int | None:
    n = int(n)
    return n if n == 0 or n >= SMALL_CELL else None


def rate(num: int, den: int) -> float | None:
    return round(num / den, 4) if safe(num) is not None and safe(den) and den else None


def build_summary(tables: dict[str, pl.DataFrame], source: str, n_patients: int) -> dict:
    labs, a1, a2 = tables["thyroid_labs"], tables["arm1_cohort"], tables["arm2_events"]
    tsh_ok = labs.filter((pl.col("analyte") == "tsh") & (pl.col("qc_flag") == "ok"))

    qc = dict(labs.group_by("qc_flag").len().iter_rows())
    routes = dict(a1.group_by("route").len().iter_rows())

    gz = a1.filter(pl.col("route") == "gray_zone")
    gz_fu = gz.filter((pl.col("followup_days") > 0) | pl.col("started_rx_window"))
    gz_prog = int(gz_fu["progressed_2y"].sum())

    # What did clinicians actually do next, versus what Arm 2 would have suggested?
    recs = [arms.arm2(t, w, p)["direction"] for t, w, p in
            a2.select("tsh", "weeks_since_dose_change", "pregnant").iter_rows()]
    a2r = a2.with_columns(recommended=pl.Series(recs, dtype=pl.String))
    observed = a2r.filter(pl.col("dose_direction").is_not_null())
    cells = dict(((r, o), n) for r, o, n in observed.group_by("recommended", "dose_direction").len().iter_rows())
    concordance = {r: {o: safe(cells.get((r, o), 0)) for o in OBSERVED} for r in DIRECTIONS}
    agree = sum(cells.get(k, 0) for k in [("consider increase", "rose"), ("hold", "held"), ("consider decrease", "fell")])
    actionable = sum(n for (r, _), n in cells.items() if r in ("consider increase", "hold", "consider decrease"))

    return {
        "source": source,
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "funnel": {
            "patients": safe(n_patients),
            "patients_with_tsh": safe(tsh_ok["subject_id"].n_unique()),
            "arm1_new": safe(a1.height),
            "arm1_gray_zone": safe(gz.height),
            "arm2_patients": safe(a2["subject_id"].n_unique()),
        },
        "labs": {
            "rows": safe(labs.height),
            "tsh_results": safe(tsh_ok.height),
            "qc": {k: safe(v) for k, v in sorted(qc.items())},
            "outpatient_share": round(float(tsh_ok["outpatient"].mean() or 0), 3),
        },
        "arm1": {
            "n": safe(a1.height),
            "median_age": a1["age"].median(),
            "female_share": round(float((a1["sex"] == "F").mean() or 0), 3),
            "routes": {r: safe(routes.get(r, 0)) for r in arms.ARM1_ROUTES},
            "gray_zone_followed": safe(gz_fu.height),
            "gray_zone_progressed": safe(gz_prog),
            "gray_zone_progression_rate": rate(gz_prog, gz_fu.height),
        },
        "arm2": {
            "events": safe(a2.height),
            "patients": safe(a2["subject_id"].n_unique()),
            "splits": {k: safe(v) for k, v in a2.group_by("split").len().iter_rows()},
            "median_retest_days": a2["retest_days"].median(),
            "with_next_order": safe(observed.height),
            "concordance": concordance,
            "agreement_rate": rate(agree, actionable),
            "agreement_n": safe(actionable),
        },
    }


def write_summary(summary: dict, out_dir: Path) -> Path:
    path = Path(out_dir) / "summary.json"
    path.write_text(json.dumps(summary, indent=2, default=str))
    return path
