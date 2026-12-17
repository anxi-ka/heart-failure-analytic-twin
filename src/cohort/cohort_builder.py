"""
cohort_builder.py
HF Digital Twin — Phase 2: Cohort Construction
Amity University Noida | Ansh, Ritu Chauhan, Dhananjay Singh

Reads MIMIC-IV .csv.gz files directly (no unzipping needed).
Output: data/processed/cohort_raw.csv

Folder assumptions (edit BASE_DIR if different):
  ntcc2026/
    data/
      hosp/   admissions.csv.gz, diagnoses_icd.csv.gz, patients.csv.gz,
               labevents.csv.gz, prescriptions.csv.gz, procedures_icd.csv.gz
      icu/    icustays.csv.gz, chartevents.csv.gz, inputevents.csv.gz,
               outputevents.csv.gz, procedureevents.csv.gz, d_items.csv.gz
      notes/  discharge.csv.gz, radiology.csv.gz
"""

import os
import pandas as pd
import numpy as np
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
# Change this one line if your folder is elsewhere
# --- portable repo-root resolution (override with the NTCC_ROOT env var) ---
import os as _os
from pathlib import Path as _Path
def _repo_root():
    _e = _os.environ.get("NTCC_ROOT")
    if _e:
        return _Path(_e).resolve()
    _p = _Path(__file__).resolve().parent
    for _c in [_p, *_p.parents]:
        if (_c / "models").is_dir() and (_c / "experiments").is_dir():
            return _c
    return _p
BASE_DIR = _repo_root()

HOSP  = BASE_DIR / "data" / "hosp"
ICU   = BASE_DIR / "data" / "icu"
NOTES = BASE_DIR / "data" / "notes"
OUT   = BASE_DIR / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

# ── ICD codes for Heart Failure ───────────────────────────────────────────────
# ICD-10: I50.x | ICD-9: 428.x
HF_ICD10_PREFIX = "I50"
HF_ICD9_PREFIX  = "428"

# ── Vital sign item IDs (chartevents) ────────────────────────────────────────
# Source: MIMIC-IV d_items — these are the most common MetaVision item IDs
VITAL_ITEMS = {
    "heart_rate":     [220045],
    "sbp":            [220179, 220050],   # systolic BP (non-invasive, invasive)
    "dbp":            [220180, 220051],   # diastolic BP
    "mbp":            [220052, 220181],   # mean BP
    "resp_rate":      [220210, 224690],
    "spo2":           [220277],
    "temperature":    [223761, 223762],   # F and C — we normalise to C below
}
ALL_VITAL_IDS = [iid for ids in VITAL_ITEMS.values() for iid in ids]

# ── Lab item IDs (labevents) ──────────────────────────────────────────────────
LAB_ITEMS = {
    "bnp":        [50963],
    "creatinine": [50912],
    "sodium":     [50983],
    "potassium":  [50971],
    "hemoglobin": [51222],
    "lactate":    [50813],
    "wbc":        [51301],
}
ALL_LAB_IDS = [iid for ids in LAB_ITEMS.values() for iid in ids]


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load admissions and filter to HF patients
# ─────────────────────────────────────────────────────────────────────────────
def load_hf_admissions():
    print("Loading admissions...")
    adm = pd.read_csv(HOSP / "admissions.csv.gz",
                      usecols=["subject_id", "hadm_id", "admittime",
                               "dischtime", "deathtime", "hospital_expire_flag",
                               "admission_type", "insurance"],
                      parse_dates=["admittime", "dischtime", "deathtime"])

    print("Loading diagnoses_icd...")
    diag = pd.read_csv(HOSP / "diagnoses_icd.csv.gz",
                       usecols=["subject_id", "hadm_id", "icd_code", "icd_version"])

    # Filter to HF ICD codes
    hf_icd10 = diag[diag["icd_version"] == 10]["hadm_id"][
        diag["icd_code"].str.startswith(HF_ICD10_PREFIX, na=False)
    ]
    hf_icd9  = diag[diag["icd_version"] == 9]["hadm_id"][
        diag["icd_code"].str.startswith(HF_ICD9_PREFIX, na=False)
    ]
    hf_hadm_ids = pd.concat([hf_icd10, hf_icd9]).unique()

    hf_adm = adm[adm["hadm_id"].isin(hf_hadm_ids)].copy()
    print(f"  HF admissions (ICD filter): {len(hf_adm):,}")
    return hf_adm


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Load patients, compute age at admission, restrict adults ≥ 18
# ─────────────────────────────────────────────────────────────────────────────
def filter_adults(hf_adm):
    print("Loading patients...")
    pat = pd.read_csv(HOSP / "patients.csv.gz",
                      usecols=["subject_id", "gender", "anchor_age",
                               "anchor_year", "dod"])

    hf_adm = hf_adm.merge(pat, on="subject_id", how="left")

    # anchor_age = patient's age in anchor_year; admittime year may differ
    hf_adm["age_at_adm"] = (
        hf_adm["anchor_age"]
        + (hf_adm["admittime"].dt.year - hf_adm["anchor_year"])
    )

    before = len(hf_adm)
    hf_adm = hf_adm[hf_adm["age_at_adm"] >= 18].copy()
    print(f"  After adult filter (≥18): {len(hf_adm):,}  (removed {before - len(hf_adm):,})")
    return hf_adm


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Join ICU stays; keep only HF admissions with ≥1 ICU stay ≥24h
# ─────────────────────────────────────────────────────────────────────────────
def filter_icu_stays(hf_adm):
    print("Loading icustays...")
    icu = pd.read_csv(ICU / "icustays.csv.gz",
                      usecols=["subject_id", "hadm_id", "stay_id",
                               "intime", "outtime", "los"],
                      parse_dates=["intime", "outtime"])

    # los = length of stay in days
    icu = icu[icu["los"] >= 1.0].copy()   # ≥ 24 hours

    icu_hf = icu[icu["hadm_id"].isin(hf_adm["hadm_id"])].copy()
    print(f"  ICU stays (≥24h, HF admissions): {len(icu_hf):,}")

    # Keep one row per (subject_id, hadm_id) — longest ICU stay if multiple
    icu_first = (icu_hf.sort_values("los", ascending=False)
                        .drop_duplicates(subset=["hadm_id"], keep="first"))

    cohort = hf_adm.merge(
        icu_first[["hadm_id", "stay_id", "intime", "outtime", "los"]],
        on="hadm_id", how="inner"
    )
    print(f"  Cohort after ICU filter: {len(cohort):,} admissions, "
          f"{cohort['subject_id'].nunique():,} unique patients")
    return cohort


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — 30-day mortality label
# ─────────────────────────────────────────────────────────────────────────────
def add_mortality_label(cohort):
    cohort = cohort.copy()

    # In-hospital death
    cohort["in_hosp_death"] = cohort["hospital_expire_flag"].astype(int)

    # 30-day mortality: in-hospital OR death within 30 days of discharge
    cohort["dod"]       = pd.to_datetime(cohort["dod"], errors="coerce")
    cohort["days_to_death"] = (cohort["dod"] - cohort["dischtime"]).dt.days
    cohort["mort_30d"] = (
        (cohort["in_hosp_death"] == 1)
        | (cohort["days_to_death"].between(0, 30))
    ).astype(int)

    print(f"  30-day mortality rate: "
          f"{cohort['mort_30d'].mean()*100:.1f}%  "
          f"({cohort['mort_30d'].sum():,} / {len(cohort):,})")
    return cohort


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — ICD subtype mapping (coarse — EF-based labeling comes in Phase 2.3)
# ─────────────────────────────────────────────────────────────────────────────
def add_icd_subtype_hint(cohort):
    """
    I50.2x = systolic HF (proxy for HFrEF)
    I50.3x = diastolic HF (proxy for HFpEF)
    I50.4x = combined = HFmrEF placeholder
    I50.1 / I50.9 = unspecified
    This is a HINT only — the definitive subtype label comes from EF extraction.
    """
    print("Loading diagnoses again for subtype hint...")
    diag = pd.read_csv(HOSP / "diagnoses_icd.csv.gz",
                       usecols=["hadm_id", "icd_code", "icd_version"])
    diag = diag[(diag["icd_version"] == 10) &
                diag["icd_code"].str.startswith("I50", na=False)]

    def _subtype(codes):
        codes = list(codes)
        if any(c.startswith("I502") for c in codes):
            return "HFrEF_hint"
        if any(c.startswith("I503") for c in codes):
            return "HFpEF_hint"
        if any(c.startswith("I504") for c in codes):
            return "HFmrEF_hint"
        return "HF_unspecified"

    subtype_map = (diag.groupby("hadm_id")["icd_code"]
                       .apply(_subtype)
                       .reset_index()
                       .rename(columns={"icd_code": "icd_subtype_hint"}))
    cohort = cohort.merge(subtype_map, on="hadm_id", how="left")
    cohort["icd_subtype_hint"] = cohort["icd_subtype_hint"].fillna("HF_unspecified")
    print(cohort["icd_subtype_hint"].value_counts().to_string())
    return cohort


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Summary vitals (mean over full stay) — fast aggregation
#           Full 6-hour windowing comes in Phase 3 (twin encoder prep)
# ─────────────────────────────────────────────────────────────────────────────
def add_summary_vitals(cohort):
    print("Loading chartevents (this may take 1–3 minutes — file is large)...")
    stay_ids = cohort["stay_id"].dropna().astype(int).tolist()

    chunks = []
    chunk_size = 500_000
    reader = pd.read_csv(
        ICU / "chartevents.csv.gz",
        usecols=["stay_id", "itemid", "charttime", "valuenum", "valueuom"],
        dtype={"stay_id": "Int64", "itemid": int, "valuenum": float},
        parse_dates=["charttime"],
        chunksize=chunk_size,
    )
    for i, chunk in enumerate(reader):
        sub = chunk[
            chunk["stay_id"].isin(stay_ids) &
            chunk["itemid"].isin(ALL_VITAL_IDS) &
            chunk["valuenum"].notna()
        ]
        if len(sub) > 0:
            chunks.append(sub)
        if (i + 1) % 10 == 0:
            print(f"    ...processed {(i+1)*chunk_size:,} rows")

    if not chunks:
        print("  WARNING: No chartevents matched — check stay_id types")
        return cohort

    chart = pd.concat(chunks, ignore_index=True)
    print(f"  Chartevents filtered: {len(chart):,} rows")

    # Build reverse map itemid → vital name
    id2vital = {}
    for name, ids in VITAL_ITEMS.items():
        for iid in ids:
            id2vital[iid] = name

    chart["vital"] = chart["itemid"].map(id2vital)

    # Convert Fahrenheit to Celsius for temperature items
    temp_f_ids = {223761}
    mask_f = chart["itemid"].isin(temp_f_ids)
    chart.loc[mask_f, "valuenum"] = (chart.loc[mask_f, "valuenum"] - 32) * 5/9

    # Mean per stay
    vitals_agg = (chart.groupby(["stay_id", "vital"])["valuenum"]
                       .mean()
                       .unstack("vital")
                       .add_prefix("mean_"))
    vitals_agg.columns.name = None
    vitals_agg = vitals_agg.reset_index()

    cohort = cohort.merge(vitals_agg, on="stay_id", how="left")
    print(f"  Vitals columns added: {[c for c in cohort.columns if c.startswith('mean_')]}")
    return cohort


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Summary labs (mean over full stay)
# ─────────────────────────────────────────────────────────────────────────────
def add_summary_labs(cohort):
    print("Loading labevents (this may take 1–2 minutes)...")
    hadm_ids = cohort["hadm_id"].tolist()

    id2lab = {}
    for name, ids in LAB_ITEMS.items():
        for iid in ids:
            id2lab[iid] = name

    chunks = []
    reader = pd.read_csv(
        HOSP / "labevents.csv.gz",
        usecols=["hadm_id", "itemid", "valuenum"],
        dtype={"hadm_id": "Int64", "itemid": int, "valuenum": float},
        chunksize=500_000,
    )
    for chunk in reader:
        sub = chunk[
            chunk["hadm_id"].isin(hadm_ids) &
            chunk["itemid"].isin(ALL_LAB_IDS) &
            chunk["valuenum"].notna()
        ]
        if len(sub) > 0:
            chunks.append(sub)

    if not chunks:
        print("  WARNING: No labevents matched")
        return cohort

    labs = pd.concat(chunks, ignore_index=True)
    labs["lab"] = labs["itemid"].map(id2lab)

    labs_agg = (labs.groupby(["hadm_id", "lab"])["valuenum"]
                    .mean()
                    .unstack("lab")
                    .add_prefix("mean_lab_"))
    labs_agg.columns.name = None
    labs_agg = labs_agg.reset_index()

    cohort = cohort.merge(labs_agg, on="hadm_id", how="left")
    print(f"  Lab columns added: {[c for c in cohort.columns if c.startswith('mean_lab_')]}")
    return cohort


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — Save and report
# ─────────────────────────────────────────────────────────────────────────────
def save_cohort(cohort):
    out_path = OUT / "cohort_raw.csv"
    cohort.to_csv(out_path, index=False)
    print(f"\n✓ Saved: {out_path}")
    print(f"  Shape: {cohort.shape}")
    print(f"  Columns: {list(cohort.columns)}")

    # Quick summary
    print("\n── Cohort Summary ──────────────────────────────")
    print(f"  Total admissions       : {len(cohort):,}")
    print(f"  Unique patients        : {cohort['subject_id'].nunique():,}")
    print(f"  Mean ICU LOS (days)    : {cohort['los'].mean():.1f}")
    print(f"  30-day mortality rate  : {cohort['mort_30d'].mean()*100:.1f}%")
    print(f"  Missing EF label       : will be filled in Phase 2.3 (label_pipeline.py)")
    print("────────────────────────────────────────────────\n")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  HF Twin — Cohort Builder")
    print("=" * 55)

    cohort = load_hf_admissions()
    cohort = filter_adults(cohort)
    cohort = filter_icu_stays(cohort)
    cohort = add_mortality_label(cohort)
    cohort = add_icd_subtype_hint(cohort)
    cohort = add_summary_vitals(cohort)
    cohort = add_summary_labs(cohort)
    save_cohort(cohort)