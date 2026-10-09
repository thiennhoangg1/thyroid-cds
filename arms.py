"""Arm 1 (new/undiagnosed) and Arm 2 (on levothyroxine) decision logic.

Plain functions, no data pipeline. Neither arm ever returns a numeric dose.
Thresholds match the original pipeline config; the gray-zone risk is a
placeholder from published base rates until a trained model replaces it.
"""

from __future__ import annotations

# TSH in uIU/mL, Free T4 in ng/dL
TSH_TREAT_HIGH = 10.0
TSH_SUPPRESSED = 0.1
GRAY_ZONE = (4.5, 10.0)
FT4_REF = (0.93, 1.7)
TSH_TARGET = (0.27, 4.2)

ARM1_ROUTES = {
    "pregnancy_ata": "Pregnant: apply trimester-specific ATA 2017 TSH targets (no model).",
    "guideline_overt_hypo": "Overt hypothyroidism: follow ATA/AACE hypothyroidism treatment guideline.",
    "guideline_suppressed": "TSH < 0.1 with symptoms: follow ATA hyperthyroidism evaluation guideline.",
    "suppressed_asymptomatic": "TSH < 0.1 without symptoms: outside model scope, clinician review.",
    "gray_zone_needs_ft4": "TSH 4.5-10 but no Free T4: order Free T4 before scoring.",
    "discordant_review": "High TSH with high Free T4 (assay interference / TSH-oma?): clinician review.",
    "gray_zone": "Subclinical hypothyroidism (TSH 4.5-10, normal Free T4): progression risk below.",
    "no_action": "TSH not in an actionable range.",
}

# Placeholder annual progression to overt hypothyroidism (Vanderpump et al. 1995, Whickham).
_ANNUAL_RISK = {True: 0.043, False: 0.026}


def arm1_route(tsh: float, free_t4: float | None = None, pregnant: bool = False,
               symptomatic: bool = False) -> str:
    lo, hi = GRAY_ZONE
    in_gray = lo <= tsh <= hi
    if pregnant:
        return "pregnancy_ata"
    if tsh > TSH_TREAT_HIGH:
        return "guideline_overt_hypo"
    if tsh < TSH_SUPPRESSED:
        return "guideline_suppressed" if symptomatic else "suppressed_asymptomatic"
    if in_gray and free_t4 is None:
        return "gray_zone_needs_ft4"
    if in_gray and free_t4 < FT4_REF[0]:
        return "guideline_overt_hypo"
    if in_gray and free_t4 > FT4_REF[1]:
        return "discordant_review"
    if in_gray:
        return "gray_zone"
    return "no_action"


def arm1(tsh: float, free_t4: float | None = None, pregnant: bool = False,
         symptomatic: bool = False, tpo_positive: bool = False) -> dict:
    route = arm1_route(tsh, free_t4, pregnant, symptomatic)
    out = {"route": route, "message": ARM1_ROUTES[route], "risk_2y": None}
    if route == "gray_zone":
        out["risk_2y"] = 1 - (1 - _ANNUAL_RISK[tpo_positive]) ** 2
    return out


def arm2(tsh: float, weeks_since_dose_change: float | None = None, pregnant: bool = False,
         target: tuple[float, float] = TSH_TARGET) -> dict:
    """Direction + retest interval for a patient on levothyroxine. No dose amount."""
    lo, hi = target
    if pregnant:
        return {"direction": "review", "retest_weeks": 4,
                "message": "Pregnant: use trimester-specific ATA 2017 targets; recheck about every 4 weeks."}
    if weeks_since_dose_change is not None and weeks_since_dose_change < 6:
        return {"direction": "wait", "retest_weeks": round(6 - weeks_since_dose_change, 1),
                "message": "Too soon after a dose change: TSH needs 6-8 weeks to reach steady state."}
    if tsh > hi:
        return {"direction": "consider increase", "retest_weeks": 6,
                "message": f"TSH above target ({lo}-{hi}). Consider increasing dose; recheck 6-8 weeks after any change."}
    if tsh < lo:
        return {"direction": "consider decrease", "retest_weeks": 6,
                "message": f"TSH below target ({lo}-{hi}): over-replacement risk (AF, bone loss). "
                           "Consider decreasing dose; recheck 6-8 weeks after any change."}
    return {"direction": "hold", "retest_weeks": 26,
            "message": f"TSH within target ({lo}-{hi}). Continue current dose; recheck in 6-12 months."}
