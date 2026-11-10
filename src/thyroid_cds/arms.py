from __future__ import annotations

import math

# TSH in uIU/mL, Free T4 in ng/dL
TSH_TREAT_HIGH = 10.0
TSH_SUPPRESSED = 0.1
GRAY_ZONE = (4.5, 10.0)
FT4_REF = (0.93, 1.7)
TSH_TARGET = (0.27, 4.2)

# route -> (short title, guidance, tone)  tone: guideline | model | review | ok
ARM1_ROUTES = {
    "pregnancy_ata": ("Pregnancy pathway",
                      "Apply trimester-specific ATA 2017 TSH targets. No model is used in pregnancy.", "guideline"),
    "guideline_overt_hypo": ("Overt hypothyroidism",
                             "Follow the ATA/AACE hypothyroidism treatment guideline.", "guideline"),
    "guideline_suppressed": ("Suppressed TSH with symptoms",
                             "Follow the ATA hyperthyroidism evaluation guideline.", "guideline"),
    "suppressed_asymptomatic": ("Suppressed TSH, no symptoms",
                                "Outside model scope: clinician review.", "review"),
    "gray_zone_needs_ft4": ("Order Free T4",
                            "TSH is in the 4.5-10 gray zone but there is no Free T4. Order one before scoring.", "review"),
    "discordant_review": ("Discordant labs",
                          "High TSH with high Free T4 suggests assay interference or a TSH-secreting tumour: "
                          "clinician review.", "review"),
    "gray_zone": ("Subclinical hypothyroidism",
                  "TSH 4.5-10 with normal Free T4. This is the only group the risk model scores.", "model"),
    "no_action": ("No action", "TSH is not in an actionable range.", "ok"),
}

# Placeholder annual progression to overt hypothyroidism (Vanderpump et al. 1995, Whickham).
_ANNUAL_RISK = {True: 0.043, False: 0.026}


def arm1_trace(tsh: float, free_t4: float | None = None, pregnant: bool = False,
               symptomatic: bool = False) -> tuple[list[tuple[str, bool]], str]:
    """Walk the routing questions in order. Returns ([(question, answer)], route)."""
    steps: list[tuple[str, bool]] = []

    def ask(question: str, answer: bool) -> bool:
        steps.append((question, answer))
        return answer

    lo, hi = GRAY_ZONE
    if ask("Pregnant?", pregnant):
        return steps, "pregnancy_ata"
    if ask(f"TSH > {TSH_TREAT_HIGH:g}?", tsh > TSH_TREAT_HIGH):
        return steps, "guideline_overt_hypo"
    if ask(f"TSH < {TSH_SUPPRESSED:g}?", tsh < TSH_SUPPRESSED):
        return steps, "guideline_suppressed" if ask("Hyperthyroid symptoms?", symptomatic) else "suppressed_asymptomatic"
    if not ask(f"TSH in gray zone {lo:g}-{hi:g}?", lo <= tsh <= hi):
        return steps, "no_action"
    if not ask("Free T4 on file?", free_t4 is not None):
        return steps, "gray_zone_needs_ft4"
    if ask(f"Free T4 < {FT4_REF[0]:g}?", free_t4 < FT4_REF[0]):
        return steps, "guideline_overt_hypo"
    if ask(f"Free T4 > {FT4_REF[1]:g}?", free_t4 > FT4_REF[1]):
        return steps, "discordant_review"
    return steps, "gray_zone"


def arm1_route(tsh: float, free_t4: float | None = None, pregnant: bool = False,
               symptomatic: bool = False) -> str:
    return arm1_trace(tsh, free_t4, pregnant, symptomatic)[1]


def arm1(tsh: float, free_t4: float | None = None, pregnant: bool = False,
         symptomatic: bool = False, tpo_positive: bool = False) -> dict:
    steps, route = arm1_trace(tsh, free_t4, pregnant, symptomatic)
    title, message, tone = ARM1_ROUTES[route]
    out = {"route": route, "title": title, "message": message, "tone": tone, "steps": steps, "risk_2y": None}
    if route == "gray_zone":
        out["risk_2y"] = 1 - (1 - _ANNUAL_RISK[tpo_positive]) ** 2
    return out


def arm2(tsh: float, weeks_since_dose_change: float | None = None, pregnant: bool = False,
         target: tuple[float, float] = TSH_TARGET) -> dict:
    """Direction + retest interval for a patient on levothyroxine. No dose amount."""
    lo, hi = target
    if pregnant:
        return {"direction": "review", "retest_weeks": 4, "tone": "guideline",
                "message": "Pregnant: use trimester-specific ATA 2017 targets; recheck about every 4 weeks."}
    if weeks_since_dose_change is not None and weeks_since_dose_change < 6:
        return {"direction": "wait", "retest_weeks": round(6 - weeks_since_dose_change, 1), "tone": "review",
                "message": "Too soon after a dose change: TSH needs 6-8 weeks to reach steady state."}
    if tsh > hi:
        return {"direction": "consider increase", "retest_weeks": 6, "tone": "model",
                "message": f"TSH above target ({lo}-{hi}). Consider increasing dose; recheck 6-8 weeks after any change."}
    if tsh < lo:
        return {"direction": "consider decrease", "retest_weeks": 6, "tone": "model",
                "message": f"TSH below target ({lo}-{hi}): over-replacement risk (AF, bone loss). "
                           "Consider decreasing dose; recheck 6-8 weeks after any change."}
    return {"direction": "hold", "retest_weeks": 26, "tone": "ok",
            "message": f"TSH within target ({lo}-{hi}). Continue current dose; recheck in 6-12 months."}


def arm2_risk(model: dict, tsh: float, prev_tsh: float | None = None, dose_mcg: float | None = None,
              age: float | None = None, outpatient: bool = True) -> dict:
    """Score the trained Arm 2 logistic regression (exported by `thyroid_cds.train`).

    Returns the probability that the *next* TSH lands outside the target range, plus each
    input's contribution in log-odds relative to an average patient in the training data.
    """
    lo, hi = model["target"]
    lg = math.log10

    def off(v):
        return None if v is None else max(lg(v) - lg(hi), lg(lo) - lg(v), 0.0)

    raw = {
        "tsh_above_target": max(lg(tsh) - lg(hi), 0.0),
        "tsh_below_target": max(lg(lo) - lg(tsh), 0.0),
        "prev_tsh_off_target": off(prev_tsh),
        "current_dose_mcg": dose_mcg,
        "age": age,
        "outpatient": 1.0 if outpatient else 0.0,
    }
    feats = model["features"]
    values = [raw[f] if raw.get(f) is not None else model["impute"][i] for i, f in enumerate(feats)]
    values += [1.0 if raw.get(f) is None else 0.0 for f in model["indicators"]]
    names = feats + [f + "__missing" for f in model["indicators"]]
    contrib: dict[str, float] = {}
    z = model["intercept"]
    for i, (name, v) in enumerate(zip(names, values)):
        c = model["coef"][i] * (v - model["mean"][i]) / model["scale"][i]
        z += c
        base = name.removesuffix("__missing")
        contrib[base] = contrib.get(base, 0.0) + c
    p = 1 / (1 + math.exp(-z))
    drivers = sorted(((model["labels"].get(k, k), c) for k, c in contrib.items()), key=lambda kv: -abs(kv[1]))
    return {"risk": p, "drivers": drivers}


def arm1_risk_model(model: dict, tsh: float, age: float | None = None, female: bool | None = None,
                    tpo_positive: bool = False) -> float:
    """2-year progression risk from the MIMIC-trained Cox model (exported by `thyroid_cds.train`).

    Unknown age/sex fall back to the training mean (zero contribution).
    """
    x = {"log2_tsh": math.log2(tsh), "age10": None if age is None else age / 10,
         "female": None if female is None else float(female), "tpo_positive": float(tpo_positive)}
    lp = sum(c * ((x[f] if x[f] is not None else m) - m)
             for f, c, m in zip(model["features"], model["coef"], model["mean"]))
    return 1 - model["baseline_survival_2y"] ** math.exp(lp)
