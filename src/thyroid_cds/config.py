"""Code lists, item IDs and clinical thresholds.

Item IDs were verified against MIMIC-IV v2.2 `hosp/d_labitems` and MIMIC-III v1.4
`D_LABITEMS` (MIMIC-IV kept the MIMIC-III lab item IDs). If you switch dataset
versions, re-run `python -m thyroid_cds.build --list-items` to confirm.
"""

# --- Labs (labevents itemid -> canonical name) -----------------------------
LAB_ITEMS: dict[int, str] = {
    50993: "tsh",            # Thyroid Stimulating Hormone, uIU/mL
    50995: "free_t4",        # Thyroxine (T4), Free, ng/dL
    50994: "total_t4",       # Thyroxine (T4), ug/dL
    51001: "total_t3",       # Triiodothyronine (T3), ng/dL
    50992: "tpo_ab",         # Thyroid Peroxidase Antibodies, IU/mL
    50877: "tg_ab",          # Anti-Thyroglobulin Antibodies, IU/mL
}

# Expected unit per analyte; rows in any other unit are flagged, not silently used.
EXPECTED_UNITS: dict[str, str] = {
    "tsh": "uIU/mL",
    "free_t4": "ng/dL",
    "total_t4": "ug/dL",
    "total_t3": "ng/dL",
    "tpo_ab": "IU/mL",
    "tg_ab": "IU/mL",
}

# Spellings of the expected unit seen in the wild (compared case-insensitively).
UNIT_ALIASES: dict[str, str] = {
    "uu/ml": "uIU/mL",       # MIMIC-III TSH
}

# Physiologically plausible bounds; values outside are treated as entry errors.
PLAUSIBLE_RANGE: dict[str, tuple[float, float]] = {
    "tsh": (0.0, 500.0),
    "free_t4": (0.0, 10.0),
    "total_t4": (0.0, 40.0),
    "total_t3": (0.0, 1000.0),
    "tpo_ab": (0.0, 100_000.0),
    "tg_ab": (0.0, 100_000.0),
}

# Fallback reference ranges when a row's ref_range_* columns are missing.
DEFAULT_REF_RANGE: dict[str, tuple[float, float]] = {
    "tsh": (0.27, 4.2),
    "free_t4": (0.93, 1.7),
    "tpo_ab": (0.0, 35.0),
    "tg_ab": (0.0, 40.0),
}

# --- Medications (prescriptions.drug, case-insensitive regex) --------------
THYROID_REPLACEMENT_RE = r"(?i)levothyrox|synthroid|levoxyl|unithroid|tirosint|liothyronine|cytomel|^thyroid$|armour thyroid"
LEVOTHYROXINE_RE = r"(?i)levothyrox|synthroid|levoxyl|unithroid|tirosint"
ANTITHYROID_RE = r"(?i)methimazole|propylthiouracil|tapazole"

# Drugs that move TSH or levothyroxine absorption independently of thyroid disease.
# Feature name -> regex on prescriptions.drug. MIMIC prescriptions are inpatient-only,
# so these flag recent in-hospital exposure, not outpatient use.
INTERFERING_DRUGS: dict[str, str] = {
    "rx_amiodarone": r"(?i)amiodarone",
    "rx_glucocorticoid": r"(?i)prednis|hydrocortisone|dexamethasone|methylprednisolone|solu-?medrol",
    "rx_dopamine": r"(?i)^dopamine",
    "rx_lithium": r"(?i)lithium",
    "rx_binder": r"(?i)ferrous|calcium carbonate|sevelamer|cholestyramine|sucralfate",
    "rx_ppi": r"(?i)omeprazole|pantoprazole|lansoprazole|esomeprazole|rabeprazole",
}
INTERFERING_LOOKBACK = "30d"  # order active at, or started within this window before, the TSH

# --- Diagnoses (ICD prefixes, dots removed as in MIMIC) --------------------
THYROID_DX_PREFIXES = {
    9: ("240", "241", "242", "243", "244", "245", "246"),
    10: ("E00", "E01", "E02", "E03", "E04", "E05", "E06", "E07"),
}
PREGNANCY_DX_PREFIXES = {
    9: tuple(str(c) for c in range(630, 680)) + ("V22", "V23", "V24"),
    10: ("O", "Z33", "Z34", "Z3A", "Z36", "Z39"),
}

# Symptom proxy from coded diagnoses: MIMIC has no structured thyroid symptom score.
HYPO_SYMPTOM_PREFIXES = {
    9: ("7807", "7831", "5640", "7040", "2780"),  # fatigue, wt gain, constipation, alopecia, obesity
    10: ("R53", "R635", "K590", "L65", "R6889", "E66"),
}
HYPER_SYMPTOM_PREFIXES = {
    9: ("7850", "7851", "78321", "7810", "78052"),  # tachycardia, palpitations, wt loss, tremor, insomnia
    10: ("R000", "R002", "R634", "R251", "G470", "I48"),
}

# --- Cohorts -------------------------------------------------------------------
MIN_AGE = 18              # MIMIC-III includes neonates; guidelines here are adult-only

# --- Arm 1 routing thresholds (TSH in uIU/mL) ------------------------------
TSH_TREAT_HIGH = 10.0     # TSH > 10 -> guideline pathway (overt / treat)
TSH_SUPPRESSED = 0.1      # TSH < 0.1 with symptoms -> guideline pathway
GRAY_ZONE = (4.5, 10.0)   # subclinical hypothyroid gray zone (normal FT4)

# --- Arm 2 --------------------------------------------------------------------
ARM2_TRAIN_FRACTION = 0.70
RANDOM_SEED = 20261007

# Everything the prescriptions extract keeps (thyroid drugs + interfering drugs).
EXTRACT_DRUG_RE = "(?i)" + "|".join(
    p.removeprefix("(?i)")
    for p in (THYROID_REPLACEMENT_RE, ANTITHYROID_RE, *INTERFERING_DRUGS.values())
)
