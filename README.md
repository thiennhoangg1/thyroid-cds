# Thyroid CDS — Decision Support for Thyroid Hormone Testing and Titration

Gabriella Arguello, Thien Hoang, Lian Lian — Washington University in St. Louis

Two-arm, non-device clinical decision support (21st Century Cures Act §3060):
**Arm 1** routes new/undiagnosed patients (guideline thresholds → gray-zone risk model);
**Arm 2** supports titration for patients already on levothyroxine (matched cohort + split-conformal ranges).
Neither arm outputs a directive numeric dose.

This repo currently contains the **data acquisition & ingestion pipeline** (MIMIC-IV → analysis-ready
Parquet tables for both arms) plus Arm 1 routing logic. Model code plugs in on top of `data/processed/`.

## Quick start

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[dev]"   # add ,models for xgboost/catboost/shap

scripts/download_demo.sh                                      # open MIMIC-IV demo, 100 patients, no login
.venv/bin/python -m thyroid_cds.build --mimic-root data/raw/mimic-iv-demo/2.2
.venv/bin/python -m pytest
```

Once credentialed:

```bash
PHYSIONET_USER=<you> scripts/download_mimic.sh                # hosp/ tables only, ~8 GB
.venv/bin/python -m thyroid_cds.build --mimic-root data/raw/mimiciv/3.1 --out data/processed/full
```

The demo has the exact same schema as full MIMIC-IV, so everything can be developed and tested now.

## Getting PhysioNet access (every team member, individually)

1. Create an account at <https://physionet.org/register/> using your WashU email.
2. Complete the CITI course **"Data or Specimens Only Research"** (via CITI, affiliate with WashU) and
   download the **completion report** (not the certificate).
3. Apply for credentialing at <https://physionet.org/settings/credentialing/>. List a supervisor/reference
   (e.g. the course instructor). Approval often takes days to a couple of weeks — start early.
4. Upload the CITI report at <https://physionet.org/settings/training/>.
5. On <https://physionet.org/content/mimiciv/>, sign the data use agreement.

**Access is personal.** Teammates may not receive MIMIC files from someone else; each person needs their
own credentialing and signed DUA.

## Data-use rules

- Never commit data. `data/` is git-ignored.
- Don't share files outside credentialed team members (including via Drive/Slack links).
- Don't paste or upload credentialed rows into online chatbots or LLM APIs. See PhysioNet's
  [responsible-use guidance](https://physionet.org/news/post/gpt-responsible-use). The open demo data is fine.
- Report aggregates only, and suppress cells with < 10 patients in slides and the paper.

## Layout

```
src/thyroid_cds/
  config.py    item IDs, ICD/drug code lists, routing thresholds   <- edit here, not in logic
  schema.py    raw-input dtype contracts + processed-table contracts
  ingest.py    streams csv.gz -> filtered Parquet (labevents never loaded whole)
  labs.py      unit/range QC, censored-value parsing ("LESS THAN 10."), TSH+FT4 panels
  cohort.py    Arm 1 cohort + progression label; Arm 2 events + outcomes + 70/30 split
  routing.py   Arm 1 deterministic routing (steps 2–4)
  build.py     CLI
scripts/       download_demo.sh, download_mimic.sh
tests/         unit tests on synthetic data + demo end-to-end
```

## Output tables (`data/processed/`)

| Table | Grain | Key columns |
|---|---|---|
| `thyroid_labs` | one lab result | `analyte` (tsh, free_t4, total_t4, total_t3, tpo_ab, tg_ab), `value`, `censored` (`<`/`>`), `ref_low/high`, `outpatient`, `qc_flag` (ok / unparsed / unit_mismatch / implausible) |
| `levothyroxine_doses` | one enteral levothyroxine order | `dose_mcg` (daily), `dose_changed`, `last_change_time` |
| `arm1_cohort` | one patient (first TSH with no prior thyroid dx/rx) | `tsh`, `free_t4`, `age`, `sex`, `race`, `pregnant`, `hypo/hyper_symptoms`, `tpo_positive`, **`route`**, **`progressed_2y`**, `followup_days` |
| `arm2_events` | one TSH drawn while on levothyroxine | `age`, `tsh`, `tpo_positive`, `symptom_score`, `weeks_since_dose_change`, `current_dose_mcg`, **`dose_direction`** (rose/fell/held/null), **`retest_days`**, **`split`** (train/calibration) |

Arm 1 routes: `pregnancy_ata`, `guideline_overt_hypo`, `guideline_suppressed`, `gray_zone`,
`gray_zone_needs_ft4`, `discordant_review`, `suppressed_asymptomatic`, `no_action`.
Only `gray_zone` rows go to the classifier.

**Leakage rules.** Diagnoses count only after their admission's discharge time, and medications from
their order start. Features use data strictly before `index_time`; labels use data after it. The Arm 2
split is hashed on `subject_id`, so no patient appears in both train and calibration, and assignments
stay stable as data is added.

## Hand-offs

- **Gabriella (Arm 1):** `arm1_cohort.filter(route == "gray_zone")`, label `progressed_2y`. Filter or
  weight by `followup_days`, because patients with short follow-up are right-censored rather than true negatives.
- **Lian (Arm 2):** `arm2_events.filter(split == "train")` for the model and matching pool;
  `split == "calibration"` is the conformal reserve only. Drop rows with null `dose_direction`/`retest_days`
  for each respective target.

## Known data limitations (MIMIC-IV) — important for the proposal

1. **Prescriptions are inpatient-only.** About two-thirds of TSH draws are outpatient, but outpatient
   dose changes are not recorded. As a result, `dose_direction` is null for many Arm 2 events, and
   true titration history is sparse. This is the strongest argument for UK Biobank primary-care data
   (or another outpatient EHR source) for Arm 2.
2. **No structured symptom score.** `hypo_symptoms`/`hyper_symptoms` count distinct symptom ICD codes
   in the prior 2 years, which is a weak proxy. A better source is NLP over discharge notes in
   [MIMIC-IV-Note](https://physionet.org/content/mimic-iv-note/), which needs a separate DUA.
3. **No symptom-resolution outcome.** The Arm 2 "% reaching symptom resolution" metric cannot be
   measured from MIMIC-IV as is.
4. **Pregnancy is approximated** as any pregnancy-coded admission from 4 weeks before to 40 weeks after
   the index TSH.
5. **Dates are shifted** per patient (years like 2150). Intervals are valid; calendar dates and seasons are not.
   Ages above 89 are capped.
6. **Population skew:** hospital and ICU patients at one Boston center. Report subgroup performance
   by `sex`, `race`, and `insurance` (the fairness audit).
