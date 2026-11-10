from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from thyroid_cds.cohort import assign_split, build_all, build_arm1, build_arm2, coded_events, demographics, levothyroxine_doses
from thyroid_cds.labs import clean_labs
from thyroid_cds.routing import route_patient

DEMO = Path(__file__).resolve().parents[1] / "data/raw/mimic-iv-demo/2.2"
DEMO3 = Path(__file__).resolve().parents[1] / "data/raw/mimic-iii-demo/1.4"


def T(s):
    return datetime.fromisoformat(s)


def labevents(rows):
    cols = ["subject_id", "hadm_id", "itemid", "charttime", "value", "valuenum", "valueuom",
            "ref_range_lower", "ref_range_upper", "comments"]
    return pl.DataFrame(
        [dict(zip(cols, r)) for r in rows],
        schema={"subject_id": pl.Int64, "hadm_id": pl.Int64, "itemid": pl.Int64, "charttime": pl.Datetime("ms"),
                "value": pl.String, "valuenum": pl.Float64, "valueuom": pl.String,
                "ref_range_lower": pl.Float64, "ref_range_upper": pl.Float64, "comments": pl.String},
    )



def test_censored_values_parsed_from_value_and_comments():
    df = clean_labs(labevents([
        (1, None, 50992, T("2150-01-01"), None, None, "IU/mL", 0, 35, "LESS THAN 10."),
        (1, None, 50993, T("2150-01-01"), "<0.01", None, "uIU/mL", 0.27, 4.2, None),
        (1, None, 50995, T("2150-01-01"), "1.2", 1.2, "ng/dL", 0.93, 1.7, None),
    ]))
    got = {r["analyte"]: (r["value"], r["censored"]) for r in df.iter_rows(named=True)}
    assert got == {"tpo_ab": (10.0, "<"), "tsh": (0.01, "<"), "free_t4": (1.2, None)}
    assert df["outpatient"].all()


def test_qc_flags():
    df = clean_labs(labevents([
        (1, 5, 50993, T("2150-01-01"), "___", None, "uIU/mL", None, None, "___"),
        (1, 5, 50993, T("2150-01-02"), "3", 3.0, "mIU/L", None, None, None),
        (1, 5, 50993, T("2150-01-03"), "9999", 9999.0, "uIU/mL", None, None, None),
    ])).sort("charttime")
    assert df["qc_flag"].to_list() == ["unparsed", "unit_mismatch", "implausible"]
    assert df["ref_high"][0] == 4.2  # default reference range filled



@pytest.mark.parametrize("kwargs, route", [
    (dict(tsh=7.0, free_t4=1.2, pregnant=True), "pregnancy_ata"),
    (dict(tsh=15.0), "guideline_overt_hypo"),
    (dict(tsh=0.05, hyper_symptoms=1), "guideline_suppressed"),
    (dict(tsh=0.05), "suppressed_asymptomatic"),
    (dict(tsh=7.0, free_t4=1.2), "gray_zone"),
    (dict(tsh=7.0), "gray_zone_needs_ft4"),
    (dict(tsh=7.0, free_t4=0.5), "guideline_overt_hypo"),
    (dict(tsh=7.0, free_t4=2.5), "discordant_review"),
    (dict(tsh=10.0, free_t4=1.2), "gray_zone"),   # boundary: 10 is gray, >10 is overt
    (dict(tsh=2.0, free_t4=1.2), "no_action"),
])
def test_routing(kwargs, route):
    assert route_patient(**kwargs) == route



@pytest.fixture
def tiny():
    patients = pl.DataFrame({"subject_id": [1, 2], "gender": ["F", "M"], "anchor_age": [50, 60],
                             "anchor_year": [2150, 2150], "anchor_year_group": ["x", "x"]})
    admissions = pl.DataFrame({
        "subject_id": [1, 2], "hadm_id": [10, 20],
        "admittime": [T("2150-01-01"), T("2149-01-01")], "dischtime": [T("2150-01-05"), T("2149-01-05")],
        "race": ["WHITE", "BLACK"], "insurance": ["Medicare", "Other"],
    })
    # Patient 1 gets a hypothyroid code *after* their first TSH; patient 2 had one *before*.
    diagnoses = pl.DataFrame({"subject_id": [1, 2], "hadm_id": [10, 20], "icd_code": ["E039", "E039"],
                              "icd_version": [10, 10]})
    labs = clean_labs(labevents([
        (1, None, 50993, T("2149-06-01"), "6", 6.0, "uIU/mL", 0.27, 4.2, None),
        (1, None, 50995, T("2149-06-01 02:00"), "1.1", 1.1, "ng/dL", 0.93, 1.7, None),
        (1, None, 50993, T("2150-03-01"), "12", 12.0, "uIU/mL", 0.27, 4.2, None),
        (1, None, 50993, T("2150-06-01"), "3", 3.0, "uIU/mL", 0.27, 4.2, None),
        (2, None, 50993, T("2150-01-01"), "6", 6.0, "uIU/mL", 0.27, 4.2, None),
    ]))
    rx = pl.DataFrame({
        "subject_id": [1, 1], "starttime": [T("2150-01-02"), T("2150-04-01")],
        "drug": ["Levothyroxine Sodium"] * 2, "dose_val_rx": ["50", "75"], "dose_unit_rx": ["mcg"] * 2,
        "doses_per_24_hrs": [1.0, 1.0], "route": ["PO/NG", "PO"],
    })
    return dict(labs=labs, events=coded_events(diagnoses, admissions),
                demo=demographics(patients, admissions), rx=rx)


def test_arm1_excludes_prior_dx_and_does_not_leak(tiny):
    a1 = build_arm1(tiny["labs"], tiny["events"], tiny["rx"], tiny["demo"])
    assert a1["subject_id"].to_list() == [1]          # patient 2 already diagnosed
    row = a1.row(0, named=True)
    assert row["route"] == "gray_zone" and row["free_t4"] == 1.1
    assert row["age"] == 49
    assert row["progressed_2y"]                        # TSH 12 within 2y, rx started


def test_arm2_dose_direction_and_timing(tiny):
    doses = levothyroxine_doses(tiny["rx"])
    a2 = build_arm2(tiny["labs"], tiny["events"], doses, tiny["demo"])
    assert a2["index_time"].to_list() == [T("2150-03-01"), T("2150-06-01")]
    first = a2.row(0, named=True)
    assert first["current_dose_mcg"] == 50 and first["dose_direction"] == "rose"
    assert first["weeks_since_dose_change"] is None   # first order may be a continued home dose
    assert first["retest_days"] == pytest.approx(92)
    second = a2.row(1, named=True)
    assert second["weeks_since_dose_change"] == pytest.approx(61 / 7)
    assert second["dose_direction"] is None           # no later order observed


def test_split_is_patient_level_and_deterministic():
    ids = pl.Series(range(10_000))
    s1, s2 = assign_split(ids), assign_split(ids)
    assert s1.equals(s2)
    assert 0.68 < (s1 == "train").mean() < 0.72


@pytest.mark.skipif(not DEMO.exists(), reason="MIMIC-IV demo not downloaded (scripts/download_demo.sh)")
def test_demo_end_to_end(tmp_path):
    from thyroid_cds.ingest import extract_all
    extract_all(DEMO, tmp_path / "extracts", log=lambda *_: None)
    t = build_all(tmp_path / "extracts", tmp_path)
    assert t["thyroid_labs"].filter(pl.col("analyte") == "tsh").height > 100
    assert t["arm1_cohort"].height > 0 and t["arm2_events"].height > 0
    # No patient appears in both Arm 2 splits.
    a2 = t["arm2_events"]
    assert a2.group_by("subject_id").agg(pl.col("split").n_unique())["split"].max() == 1



def test_mimic3_reshape_matches_mimic4_columns(tmp_path):
    from thyroid_cds.mimic3 import extract_all
    (tmp_path / "raw").mkdir()
    files = {
        "PATIENTS.csv": "ROW_ID,SUBJECT_ID,GENDER,DOB,DOD\n1,1,F,2100-06-01 00:00:00,\n2,2,M,1850-01-01 00:00:00,\n",
        "ADMISSIONS.csv": "SUBJECT_ID,HADM_ID,ADMITTIME,DISCHTIME,ETHNICITY,INSURANCE\n"
                          "1,10,2150-01-01 00:00:00,2150-01-05 00:00:00,WHITE,Medicare\n"
                          "2,20,2150-01-01 00:00:00,2150-01-05 00:00:00,ASIAN,Private\n",
        "D_LABITEMS.csv": "ITEMID,LABEL,FLUID,CATEGORY\n50993,Thyroid Stimulating Hormone,Blood,Chemistry\n",
        "DIAGNOSES_ICD.csv": "SUBJECT_ID,HADM_ID,SEQ_NUM,ICD9_CODE\n1,10,1,2449\n2,20,1,\n",
        "LABEVENTS.csv": "ROW_ID,SUBJECT_ID,HADM_ID,ITEMID,CHARTTIME,VALUE,VALUENUM,VALUEUOM,FLAG\n"
                         "1,1,,50993,2150-02-01 00:00:00,6.1,6.1,uU/ML,abnormal\n"
                         "2,1,,50868,2150-02-01 00:00:00,12,12,mEq/L,\n",
        "PRESCRIPTIONS.csv": "SUBJECT_ID,HADM_ID,STARTDATE,ENDDATE,DRUG,DOSE_VAL_RX,DOSE_UNIT_RX,ROUTE\n"
                             "1,10,2150-01-02 00:00:00,2150-01-04 00:00:00,Levothyroxine Sodium,50,mcg,PO\n"
                             "1,10,2150-01-02 00:00:00,2150-01-04 00:00:00,Heparin,5000,UNIT,SC\n",
    }
    for name, text in files.items():
        (tmp_path / "raw" / name).write_text(text)
    counts = extract_all(tmp_path / "raw", tmp_path / "x", log=lambda *_: None)
    assert counts["labevents"] == 1 and counts["prescriptions"] == 1 and counts["diagnoses_icd"] == 1

    pts = pl.read_parquet(tmp_path / "x/patients.parquet").sort("subject_id")
    assert pts["anchor_age"].to_list() == [49, 91]      # >89 obfuscated DOB is capped
    assert pts["anchor_year"].to_list() == [2150, 2150]
    dx = pl.read_parquet(tmp_path / "x/diagnoses_icd.parquet")
    assert dx.row(0, named=True) == {"subject_id": 1, "hadm_id": 10, "seq_num": 1, "icd_code": "2449", "icd_version": 9}
    labs = clean_labs(pl.read_parquet(tmp_path / "x/labevents.parquet"))
    assert labs["qc_flag"].to_list() == ["ok"] and labs["unit"][0] == "uIU/mL"


@pytest.mark.skipif(not DEMO3.exists(), reason="MIMIC-III demo not downloaded (scripts/download_demo.sh)")
def test_mimic3_demo_end_to_end(tmp_path):
    from thyroid_cds.mimic3 import extract_all
    from thyroid_cds.summary import build_summary
    extract_all(DEMO3, tmp_path / "extracts", log=lambda *_: None)
    t = build_all(tmp_path / "extracts", tmp_path)
    assert t["arm1_cohort"].height > 0 and t["arm1_cohort"]["age"].min() >= 18
    s = build_summary(t, "MIMIC-III demo", 100)
    assert s["funnel"]["patients"] == 100
    assert s["funnel"]["arm2_patients"] is None          # < 11 is suppressed


def test_arm2_next_tsh_and_trajectory(tiny):
    a2 = build_arm2(tiny["labs"], tiny["events"], levothyroxine_doses(tiny["rx"]), tiny["demo"]).sort("index_time")
    first, second = a2.row(0, named=True), a2.row(1, named=True)
    assert first["next_tsh"] == 3.0 and first["prev_tsh"] == 6.0 and first["n_prior_tsh"] == 1
    assert second["next_tsh"] is None and second["prev_tsh"] == 12.0


def test_arm1_time_to_event(tiny):
    row = build_arm1(tiny["labs"], tiny["events"], tiny["rx"], tiny["demo"]).row(0, named=True)
    # Levothyroxine on 2150-01-02 comes before TSH 12 on 2150-03-01: event at day 215.
    assert row["event"] and row["tte_days"] == pytest.approx(215)


def test_add_context_flags_only_prior_interfering_drugs():
    from thyroid_cds.cohort import add_context
    df = pl.DataFrame({"subject_id": [1, 1], "index_time": [T("2150-01-10"), T("2150-06-01")]})
    rx = pl.DataFrame({"subject_id": [1, 1], "starttime": [T("2150-01-05"), T("2150-01-20")],
                       "stoptime": [T("2150-01-08"), T("2150-01-25")], "drug": ["Amiodarone HCl", "Prednisone"]})
    icu = pl.DataFrame({"subject_id": [1], "hadm_id": [1], "intime": [T("2150-01-09")], "outtime": [T("2150-01-12")]})
    out = add_context(df, rx, icu).sort("index_time")
    assert out["rx_amiodarone"].to_list() == [True, False]     # started 5 days before the first draw only
    assert out["rx_glucocorticoid"].to_list() == [False, False]  # prednisone starts after draw 1, ends long before draw 2
    assert out["in_icu"].to_list() == [True, False]
