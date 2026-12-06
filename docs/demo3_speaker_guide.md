# Demo 3 speaker guide (8 min, 14 slides)

Each slide has three parts: SAY (the script, word for word), POINT AT (what the audience should look at), and EXPAND (background to use if you have spare time or someone asks). Times are rough, at about 140 words a minute.

## 1. Cover (~20 s)
SAY: Hi everyone. At Demo 2 we showed models trained on MIMIC-III that beat the guideline rule and held up on later MIMIC-IV patients. Today: we deployed the model, and we tested two harder questions. Both answers are more cautious than we hoped, and we'll show you why.
POINT AT: the subtitle, which lists the three pieces: API, recheck study, dose trial.
EXPAND:
- "More cautious" is the theme of the talk. Both studies turned out to be honest negative or uncertain results, and that is a finding, not a failure.

## 2. Since Demo 2 (~20 s)
SAY: Demo 2 ended with three next steps: personalize when to recheck TSH, estimate whether raising the dose helps, and pull symptoms and doses out of clinical notes. Today covers the first two, plus the gap between women and men we said we'd check; notes are for the final report. First, the model as a service.
POINT AT: the three cards, two marked "Studied today" and one marked "Final report".
EXPAND:
- Notes are postponed because the PhysioNet data use agreement forbids sending MIMIC text to outside APIs, so the work needs a model that runs locally.
- 4,411 is the number of recheck patients and 932 the number of dose decisions; both are explained later.

## 3. Deployment (~35 s)
SAY: We wrapped the calibrated XGBoost model in a FastAPI service: one TSH and a few fields go in; the risk that the next TSH is out of range, the guideline flag, and the top five drivers come out. In Docker on a laptop it handled 400 to 460 requests a second with no errors in 29,000 requests. The chart is latency: a median around 25 milliseconds, with a tail up to about a quarter of a second. Because of the data use agreement, the model never leaves the machine.
POINT AT: the chart's top row (median), then the bottom rows (the tail).
EXPAND:
- Each row shows the range across runs as a line and the middle run as a dot. Blue is Docker, grey is native uvicorn.
- Docker roughly doubles the median (12 to 25 ms) because of the virtualized network layer on macOS and access logging.
- The load-test numbers are lower bounds: synthetic payloads, 20 concurrent clients, one worker, and the load generator on the same laptop.
- The tail (p95/p99) comes from SHAP explanations plus contention on a single worker. Adding workers would help.
- SHAP values give each feature's push up or down for this specific patient.
- Input validation uses Pydantic. Bad input, such as a negative TSH, gets a 422 response instead of a prediction.

## 4. Live demo (~60 s including the call)
SAY: Let me show it. [Run the request.] This patient has a TSH of 6.8 on 75 micrograms. The rule flags it, and the model gives a 45 percent risk that the next TSH is out of range. The current TSH pushes the risk up; a normal previous TSH pulls it down. Invalid input, like a negative TSH, is rejected.
DO: in a terminal, run `scripts/demo.sh` from the project folder. It starts the API on port 8000, sends this patient, prints the risk and the drivers, sends a negative TSH (HTTP 422), then stops. Tested 2026-12-05: 45%, +0.56, −0.21, 422. If anything fails, point at the slide, which shows the real response.
EXPAND:
- The patient is synthetic, so no real MIMIC data appears on screen.
- "45% risk" is calibrated: of patients the model gives 45%, roughly 45% really do have an out-of-range next TSH.
- The rule and the model can disagree. The rule is a fixed threshold; the model also weighs history, dose and age.

## 5. A fair comparison (~35 s)
SAY: A question from Demo 2: the confidence intervals for the model and the rule overlapped. The right test compares them on the same patients. Resampling patients a thousand times, the model leads by 0.041 on MIMIC-III and won every resample. On five thousand later MIMIC-IV patients the lead is 0.071. We also switched from logistic regression to XGBoost: they tie on MIMIC-III, but XGBoost did better on MIMIC-IV, 0.742 versus 0.717.
POINT AT: the two big numbers, then the footnote on the model switch.
EXPAND:
- Overlapping CIs from two separate bootstraps do not mean "no difference". A paired bootstrap resamples patients once and scores both methods on the same sample, so shared noise cancels out.
- AUROC is the chance the model ranks a random abnormal-next-TSH patient above a random normal one; 0.5 is a coin flip.
- Isotonic calibration lowered calibration error (ECE 0.057 to 0.050) but raised Brier slightly (0.2137 to 0.2156). That is a trade-off, and it is in the footnote on purpose.
- Resampling is at the patient level, because one patient can have several TSH tests.

## 6. Women vs. men (~30 s) (NEW: closes the Demo 2 promise)
SAY: Demo 2 also showed a gap between women and men, and we said we'd check it. For the model we now serve, on later MIMIC-IV patients, the AUROC is 0.735 for women and 0.757 for men. The gap is small but real, about 0.02, and it holds within outpatients, so it isn't just where blood was drawn. Both sexes still beat the rule by about 0.07, and predictions are calibrated in both.
POINT AT: the two MIMIC-IV rows of the chart (narrow intervals), then −0.022.
EXPAND:
- Demo 2's 0.71 vs. 0.74 was for the logistic regression and had no CI. This uses the deployed XGBoost, with patient-level bootstrap CIs.
- The CI for the difference (−0.041 to −0.003) just excludes zero. With 3,766 women and 1,331 men, even small gaps become detectable.
- On the MIMIC-III test set (155 women, 78 men) the gap is similar (−0.017) but the CI is wide (−0.109 to +0.091).
- Calibration-in-the-large holds for both: women 35% predicted vs. 33% observed, men 38% vs. 40%.
- At a 50% threshold, sensitivity is 35% for women vs. 43% for men. Women have fewer out-of-range results (33% vs. 40%), so fewer cross the threshold. A sex-specific threshold would trade this against specificity.
- Possible causes: more women are on levothyroxine for long-term hypothyroidism (more stable, so harder to predict who will drift); men in the data are more often inpatients. We haven't tested these explanations.
- Fairness framing: the model helps both sexes more than the rule does, and it does not under-predict risk for either. The ranking gap is a known limitation to report.

## 7. Question 1 setup (~35 s)
SAY: Question one. Guidelines say recheck a stable patient every 6 to 12 months, the same for everyone. Could we tailor it? From each patient's first normal TSH on treatment, we waited for the first abnormal one, and a survival model sorted patients into three risk tiers. Two caveats. We only see TSH when a doctor orders it, so this measures detection, not onset. And 43 percent of MIMIC-IV patients had no later TSH, so they drop out.
POINT AT: the Start, Event, Model and Metric rows, then the exclusion footnote.
EXPAND:
- Normal means 0.27–4.2 mIU/L, the lab reference range.
- The 28-day minimum skips repeat draws taken before a dose reaches steady state, which takes about 6 weeks. Follow-up runs up to 2 years.
- The Cox model gives each patient a relative hazard of becoming abnormal. Patients are split into tertiles: low, middle and high.
- Detection versus onset: if TSH went abnormal in month 3 but was only drawn in month 9, we record month 9. A sensitivity check that treats onset as interval-censored is in the code.
- The 43% with no later TSH may be healthier, may have left the system, or may be followed elsewhere. We can't tell which, so this is a real selection risk.

## 8. Risk tiers (~25 s)
SAY: This is the model developed on MIMIC-III. On later MIMIC-IV patients the tiers separate: by one year, 26 percent of low-risk patients had an out-of-range TSH detected, versus 47 percent of high-risk patients. But the ranking is modest, a C-index around 0.6, and on the small MIMIC-III test set the tiers aren't even in order.
POINT AT: the gap between the low and high Kaplan–Meier curves at 12 months.
EXPAND:
- The C-index is AUROC for survival data, so 0.59 is weak but better than chance.
- A Kaplan–Meier curve is the share still "not yet detected" over time, and it handles patients who leave follow-up early (censoring).
- The MIMIC-III test set is only 544 patients, which explains the noisy tier order. The model transfers across eras, which matches the Demo 2 temporal-validation story.

## 9. Policy frontier (~40 s)
SAY: So does tiering help? Here we used a second model, developed on MIMIC-IV, which has ten times more patients. Each curve trades tests per year against patients out of range at their recheck; lower is better. At the same number of tests as a 6-month recheck, the fixed rule gives 19.7 percent and tiering 20.2. The half-point difference is within noise, minus 1.4 to plus 2.3. So tiering gives no detectable gain. That doesn't prove 6 months is right; we didn't test that. Now the second question.
POINT AT: the point on each curve where testing equals the fixed 6-month rule.
EXPAND:
- Why match budgets: an early version let tiers order more tests and "won" just by testing more. Matching the number of tests makes the comparison fair.
- The frontier sweeps the fixed interval (and the tier intervals) to show the whole tests-versus-misses trade-off, not just one point.
- Why a second model: MIMIC-IV has 4,411 patients versus 544 in MIMIC-III. It was developed on 3,099 and tested on 1,312 patients, with C-index 0.64.
- The MIMIC-III-developed model gives the same answer (19.0% vs. 19.7%, +0.7, CI −0.1 to +1.5), so the conclusion holds with either model.
- Why no gain: a C-index of 0.6 is too weak to move enough tests to the right patients.
- The model knows only labs, dose and demographics. Notes, with symptoms and adherence, might sharpen it, which ties to the final report.

## 10. Question 2 setup (~35 s)
SAY: Question two: when TSH is mildly high, does raising the dose help, compared to waiting? We can't run that trial, so we emulated one in MIMIC-IV: eligible patients, raise versus hold within 14 days, and the outcome is whether TSH is back in range 4 to 17 weeks later. Doctors chose who got a higher dose, so we adjusted for 20 confounders with propensity weighting and a doubly robust estimator.
POINT AT: the target-trial table, row by row if time allows.
EXPAND:
- Target trial emulation means writing the protocol of the randomized trial you would run, then copying each element in observational data. This avoids immortal-time bias and similar problems.
- TSH 4.2–10 is subclinical hypothyroidism on treatment, where the decision to change dose is genuinely debated. Above 10, raising is standard.
- "Hold" requires an active order at the same dose, so we compare two real decisions instead of "raised" against "no record".
- The 4–17 week outcome window covers the guideline 6–8 week recheck with slack for real-world timing.
- IPW reweights patients so the raised and held groups look alike on the confounders. AIPW adds an outcome model and stays consistent if either the propensity model or the outcome model is right ("doubly robust").
- There is also a mirror trial: TSH below 0.27, lowering versus holding, excluding thyroid cancer, where suppressing TSH is often the goal.

## 11. Who is in the analysis (~30 s)
SAY: Here's the catch. MIMIC only records hospital prescriptions. Of 5,209 eligible patients, only one in five had an order we can see, 932 were raised or held, and only 272 were retested in the window. So this answers a narrower question, mostly about inpatients. We weight for who got retested, but that assumes retesting is random given what we measured.
POINT AT: the funnel from 5,209 to 1,061 to 932 to 272.
EXPAND:
- 63% of eligible TSH draws were outpatient, but only 34% of patients with an order were. The analysis shifts toward inpatients, whose TSH can be distorted by acute illness (non-thyroidal illness).
- Retest rates were 34% for raised and 27% for held, so retesting itself depends on treatment. That is why IPCW (inverse probability of censoring weights) is needed.
- The retesting model is weak (AUROC 0.67), so the weights may not fully correct the selection.
- In MIMIC-III only 202 patients were raised or held, too few retested to estimate anything.
- Every published count is 11 or more (the PhysioNet small-cell rule).

## 12. Result (~40 s)
SAY: The result: 56 percent of raised patients were back in range versus 48 percent of held patients, a point estimate of plus 8 points. But the confidence interval runs from minus 6 to plus 22, so it includes no effect. On the left, every way we checked it, the interval crosses zero; most point the same way, but restricting to 2013 onward flips the sign. For a clinician: this data is consistent with a modest benefit and with none, so guideline practice stands.
POINT AT: the bold AIPW row of the forest plot, then the 4 sensitivity rows below it, all crossing the zero line.
EXPAND:
- Forest plot rows: crude (no adjustment) +5.5, IPW +10.2, AIPW +8.0 (primary). Sensitivity: outpatient TSH only +4.2, last order within 180 days +9.7, 2013+ only −6.6, outcome at 6–12 weeks (the window in our original plan) +8.4.
- The CI comes from 500 bootstrap resamples that refit the whole pipeline (propensity, censoring and outcome models) each time.
- The 2013+ flip comes from a smaller subset whose wide CI (−24.5 to +14.9) overlaps the main one. It is a fragility signal, not proof of harm.
- The mirror trial (lowering for low TSH) also showed nothing detectable: −1.5 points (−17.2 to +21.3). It is in the footnote.
- What would settle it: more decisions, meaning outpatient prescriptions, or a design that doesn't need an observed order (clone-censor-weight, slide 14).
- Pharmacologically, raising the dose should lower TSH. The question is whether it helps more than waiting, given that mildly high TSH often comes back down on its own (regression to the mean). The held arm's 48% shows this.

## 13. Checks (~30 s)
SAY: Is the comparison fair? On the left, the propensity scores overlap well. But among the 272 retested patients the estimate actually uses, 7 of 20 covariates are still imbalanced, the largest at 0.28. That's why we use a doubly robust estimator with a separate outcome model for each arm. And the E-value for the confidence interval is 1, because it already includes no effect.
POINT AT: the overlap plot, then the SMD numbers in the footnote.
EXPAND:
- Overlap (positivity) means every type of patient had some chance of either decision, so no group is compared only to itself.
- SMD is the standardized mean difference between arms, and below 0.1 is the usual bar for balanced. Seven of 20 are above it after weighting the retested group, so some confounding may remain.
- Effective sample size is 78 raised and 131 held. Weighting costs information, which widens the CI.
- E-value 1.61: an unmeasured confounder linked to both the decision and the outcome by a risk ratio of 1.61 could fully explain the +8. For the CI it is 1.00, because no confounding is needed to reach "no effect".
- Arm-specific outcome models were a fix after the internal review. A single shared model forced the same covariate effects in both arms.

## 14. Limitations and next steps (~40 s)
SAY: Limitations: we see when TSH was tested, not when it changed; we see only one in five dose decisions; and it's one hospital. For the final report: home dose, weight and symptoms from clinical notes, using a locally run model as the data use agreement requires; weighting for when doctors test; and a design that doesn't need an observed order. In short: tiering didn't beat a fixed recheck, and raising the dose may help, but we can't tell yet. Thank you.
POINT AT: the bottom-line sentence at the end.
EXPAND:
- "One hospital": MIMIC-IV is the same hospital (Beth Israel Deaconess) in a later era, so it tests temporal shift, not a new site.
- Stale dose: 21% of eligible patients had no levothyroxine order in the previous year, so their "current dose" may be wrong. Home doses from notes would fix this.
- Visit-intensity weighting reweights for how often doctors test, which addresses detection-versus-onset on slide 7.
- Clone-censor-weighting copies each patient into both strategies and censors a copy when the observed care departs from its strategy, so no explicit order is needed and more of the 5,209 can be used.
- Weight is needed because levothyroxine is dosed at about 1.6 mcg/kg, and weight is missing from structured data.


## Likely questions and short answers
- Why didn't you report days out of range before detection (it was in the plan)? We can't see when TSH actually went out of range, only when it was tested, so that number would be made up. We report the share caught at the recheck instead. Visit-intensity weighting in the final report is the honest path to it.
- Is the sex gap a fairness problem? It's small, it's calibrated in both sexes, and the model beats the rule for both. We report it and would monitor it after deployment.
- Why not just use the 12-month guideline interval? We compared against 6 months, the start of the 6–12 month range. The frontier covers the other intervals too, and tiering didn't win anywhere we checked.
- Is the API production-ready? No. It is a research prototype: no auth, no audit log, a single worker, and it runs locally under the DUA.
- Could the negative result mean the model is bad? Partly. With a C-index of about 0.6, there is little signal to tier on. A stronger model could change the answer, which is why notes come next.
- Why trust a +8 with a CI crossing zero? We don't. We report it as inconclusive.
