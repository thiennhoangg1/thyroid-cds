# Final report plan (due ~4 weeks after Demo 2)

**Working title:** What can EHR data support in thyroid decision support? Label validity,
temporal validation, personalized monitoring and treatment effects in MIMIC-III/IV.

**Story:** each analysis answers the question the previous one raises.

| # | Question | Status | Code |
|---|----------|--------|------|
| 5 | Which labels can we trust? (ICU progression labels are mostly acute illness) | Done (Demo 2) | `train.py: run_arm1` |
| — | Can we predict next-TSH out of range? (Arm 2 LR/XGBoost vs. guideline rule) | Done (Demo 2) | `train.py: run_arm2` |
| 1 | Does it transfer to a later era? (MIMIC-III → MIMIC-IV 2013+) | **Done** — LR AUROC 0.717, cal. slope 0.95 on 5,097 patients | `validate.py` |
| 3 | When should TSH be rechecked? (personalized interval) | Planned, week 2 | — |
| 2 | Does raising the dose help vs. holding? (target trial emulation) | Planned, week 3 | — |
| 4 | Can notes fill the gaps? (symptoms, home dose, weight) | Stretch, week 4 | — |

---

## 1. Temporal external validation (week 1)

- Data: MIMIC-IV v3.1 `hosp/` + `icu/icustays`. Build with
  `python -m thyroid_cds.build --mimic-root data/raw/mimiciv/3.1 --out data/processed/mimic4`.
- Overlap control: keep events whose earliest possible real year (from `anchor_year_group`)
  is after 2012, so validation never overlaps MIMIC-III in time.
- Report (TRIPOD): AUROC/AUPRC/Brier with patient bootstrap CIs, calibration intercept and
  slope, calibration plot, subgroup (setting, era, sex), locally retrained reference model.
- Extension: add weight (`omr`) → dose per kg; retrain on MIMIC-IV and test on MIMIC-III
  in reverse? (only features both share).
- Limitation to state: same hospital, so this is temporal, not geographic, validation;
  some patients may appear in both databases (no cross-database ID).

## 3. Personalized recheck interval (week 2)

- Outcome: time from an in-range, on-treatment TSH to the first out-of-range TSH
  (censor at last TSH). Discrete-time or Cox model with the Arm 2 features.
- Policy evaluation: compare fixed rules (6 wk / 6 mo / 12 mo) vs. risk-based interval
  (recheck when predicted risk crosses a threshold). Metrics: tests per patient-year vs.
  out-of-range time missed (days out of range before detection).
- Caveat: retest timing is itself chosen by clinicians (informative observation); report
  inverse-intensity weighting as sensitivity if time allows.

## 2. Dose-adjustment treatment effect (week 3)

- Target trial: patients on levothyroxine with TSH 4.2–10; treatment = dose raised within
  14 days vs. held; outcome = next TSH in range at 6–12 weeks.
- Methods: propensity score (logistic) → IPW and doubly robust (AIPW) estimates; check
  positivity/overlap; E-value for unmeasured confounding.
- Repeat for TSH < 0.27 (decrease vs. hold).
- Framing: observational estimate under stated assumptions, not a causal guarantee.

## 4. Clinical notes (week 4, stretch)

- Data: MIMIC-IV-Note v2.2 discharge summaries (or MIMIC-III NOTEEVENTS).
- Extract: home levothyroxine dose, weight, hypo/hyper symptoms.
- **DUA:** PhysioNet restricts sending credentialed data to third-party services. Use a
  locally run model (or an approved cloud setup) — no consumer chat APIs.
- Evaluate extraction on ~100 hand-labeled notes; then measure gain for analyses 1–3.

## Writing (last days)

Intro/motivation → data & cohorts → label validity (5) → Arm 2 model → temporal validation (1)
→ monitoring (3) → treatment effect (2) → notes (4, if done) → limitations → conclusion.
