"""
label_pipeline.py
HF Digital Twin — Phase 2.3: EF Extraction and Subtype Labeling
Amity University Noida | Ansh, Ritu Chauhan, Dhananjay Singh

Reads discharge.csv.gz from notes/, extracts ejection fraction (EF)
values using regex, applies cross-source agreement logic, and assigns
definitive HF subtype labels (HFrEF / HFmrEF / HFpEF).

Input : data/processed/cohort_raw.csv
Output: data/processed/cohort_labeled.csv
"""

import re
import pandas as pd
import numpy as np
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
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
NOTES    = BASE_DIR / "data" / "notes"
PROC     = BASE_DIR / "data" / "processed"

COHORT_IN  = PROC / "cohort_raw.csv"
COHORT_OUT = PROC / "cohort_labeled.csv"
EF_DEBUG   = PROC / "ef_extraction_debug.csv"   # all raw EF mentions for audit


# ── EF Regex Patterns ─────────────────────────────────────────────────────────
# Covers the most common clinical note phrasings in MIMIC-IV discharge summaries
EF_PATTERNS = [
    # "EF of 35%", "EF was 35%", "EF is 35%"
    r'ef\s*(?:of|was|is|=|:)?\s*(\d{1,2})\s*%',

    # "ejection fraction 35%", "ejection fraction of 35%"
    r'ejection\s+fraction\s*(?:of|was|is|=|:)?\s*(\d{1,2})\s*%',

    # "EF 35-45%" — range: take lower bound (conservative)
    r'ef\s*(?:of|was|is|=|:)?\s*(\d{1,2})\s*[-–]\s*\d{1,2}\s*%',

    # "ejection fraction 35-45%"
    r'ejection\s+fraction\s*(?:of|was|is|=|:)?\s*(\d{1,2})\s*[-–]\s*\d{1,2}\s*%',

    # "EF > 55%", "EF >= 55%"
    r'ef\s*[>≥]=?\s*(\d{1,2})\s*%',

    # "EF < 40%", "EF <= 40%"
    r'ef\s*[<≤]=?\s*(\d{1,2})\s*%',

    # "LVEF 35%", "LVEF of 35%"
    r'lvef\s*(?:of|was|is|=|:)?\s*(\d{1,2})\s*%',

    # "LVEF 35-45%"
    r'lvef\s*(?:of|was|is|=|:)?\s*(\d{1,2})\s*[-–]\s*\d{1,2}\s*%',

    # "EF approximately 35%", "EF ~35%"
    r'ef\s*(?:approximately|approx|~|around)?\s*(\d{1,2})\s*%',

    # "preserved EF" → proxy for HFpEF (assign 55 as placeholder)
    # "reduced EF"   → proxy for HFrEF (assign 30 as placeholder)
    # handled separately below as keyword patterns
]

PRESERVED_PATTERN = re.compile(
    r'(?:preserved|normal)\s+(?:ef|ejection\s+fraction|lv\s+function)',
    re.IGNORECASE
)
REDUCED_PATTERN = re.compile(
    r'(?:reduced|depressed|severely\s+reduced|markedly\s+reduced)\s+'
    r'(?:ef|ejection\s+fraction|lv\s+function)',
    re.IGNORECASE
)
MILDLY_REDUCED_PATTERN = re.compile(
    r'(?:mildly\s+reduced|borderline\s+reduced)\s+'
    r'(?:ef|ejection\s+fraction|lv\s+function)',
    re.IGNORECASE
)

COMPILED_PATTERNS = [re.compile(p, re.IGNORECASE) for p in EF_PATTERNS]


# ── EF Extraction ─────────────────────────────────────────────────────────────
def extract_ef_from_text(text: str) -> list[float]:
    """
    Returns a list of all numeric EF values found in one note.
    Values outside [10, 80] are discarded as implausible.
    """
    if not isinstance(text, str) or len(text) < 10:
        return []

    values = []
    for pattern in COMPILED_PATTERNS:
        for match in pattern.finditer(text):
            try:
                val = float(match.group(1))
                if 10.0 <= val <= 80.0:
                    values.append(val)
            except (ValueError, IndexError):
                continue

    # Keyword fallbacks (no numeric value found)
    if not values:
        if PRESERVED_PATTERN.search(text):
            values.append(55.0)   # placeholder for preserved EF
        elif REDUCED_PATTERN.search(text):
            values.append(30.0)   # placeholder for reduced EF
        elif MILDLY_REDUCED_PATTERN.search(text):
            values.append(42.0)   # placeholder for mildly reduced

    return values


# ── Subtype Assignment ────────────────────────────────────────────────────────
def ef_to_subtype(ef_value: float) -> str:
    if ef_value < 40.0:
        return "HFrEF"
    elif ef_value < 50.0:
        return "HFmrEF"
    else:
        return "HFpEF"


# ── Main Pipeline ─────────────────────────────────────────────────────────────
def run_label_pipeline():
    # 1. Load cohort
    print("Loading cohort_raw.csv...")
    cohort = pd.read_csv(COHORT_IN)
    print(f"  Cohort size: {len(cohort):,} admissions")

    hadm_ids = set(cohort["hadm_id"].tolist())

    # 2. Load discharge notes in chunks (file can be large)
    print("Loading discharge notes (chunked)...")
    note_chunks = []
    reader = pd.read_csv(
        NOTES / "discharge.csv.gz",
        usecols=["subject_id", "hadm_id", "note_type", "text"],
        dtype={"hadm_id": "Int64"},
        chunksize=50_000,
    )
    for i, chunk in enumerate(reader):
        sub = chunk[chunk["hadm_id"].isin(hadm_ids)]
        if len(sub) > 0:
            note_chunks.append(sub)
        if (i + 1) % 5 == 0:
            print(f"  ...processed {(i+1)*50_000:,} note rows")

    if not note_chunks:
        print("ERROR: No discharge notes matched cohort hadm_ids.")
        return

    notes = pd.concat(note_chunks, ignore_index=True)
    print(f"  Discharge notes for cohort: {len(notes):,} rows, "
          f"{notes['hadm_id'].nunique():,} unique admissions")

    # 3. Extract EF from each note
    print("Extracting EF values from notes...")
    notes["ef_values"] = notes["text"].apply(extract_ef_from_text)
    notes["ef_count"]  = notes["ef_values"].apply(len)
    notes["ef_mean"]   = notes["ef_values"].apply(
        lambda x: float(np.mean(x)) if x else np.nan
    )

    notes_with_ef = notes[notes["ef_count"] > 0]
    print(f"  Notes with EF mention: {len(notes_with_ef):,} / {len(notes):,} "
          f"({len(notes_with_ef)/len(notes)*100:.1f}%)")

    # 4. Per-admission EF aggregation
    print("Aggregating EF per admission...")
    ef_per_adm = (
        notes_with_ef
        .groupby("hadm_id")["ef_mean"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "ef_mean", "std": "ef_std", "count": "ef_source_count"})
    )

    # 5. Cross-source agreement filter
    #    If std > 5 percentage points → uncertain → exclude from primary cohort
    ef_per_adm["ef_std"] = ef_per_adm["ef_std"].fillna(0.0)

    ef_per_adm["label_confidence"] = "high"
    ef_per_adm.loc[
        (ef_per_adm["ef_source_count"] == 1), "label_confidence"
    ] = "low"
    ef_per_adm.loc[
        (ef_per_adm["ef_std"] > 5.0) & (ef_per_adm["ef_source_count"] > 1),
        "label_confidence"
    ] = "uncertain"

    print("\n  Label confidence breakdown:")
    print(ef_per_adm["label_confidence"].value_counts().to_string())

    # 6. Assign subtype
    ef_per_adm["subtype"] = ef_per_adm["ef_mean"].apply(
        lambda x: ef_to_subtype(x) if pd.notna(x) else "unknown"
    )
    # Uncertain → mark subtype as uncertain (excluded from primary training)
    ef_per_adm.loc[
        ef_per_adm["label_confidence"] == "uncertain", "subtype"
    ] = "uncertain"

    print("\n  Subtype distribution (EF-based):")
    print(ef_per_adm["subtype"].value_counts().to_string())

    # 7. Merge back into cohort
    cohort = cohort.merge(
        ef_per_adm[["hadm_id", "ef_mean", "ef_std",
                    "ef_source_count", "label_confidence", "subtype"]],
        on="hadm_id", how="left"
    )

    # Admissions with no EF found at all
    cohort["subtype"]          = cohort["subtype"].fillna("no_ef_found")
    cohort["label_confidence"] = cohort["label_confidence"].fillna("none")
    cohort["ef_source_count"]  = cohort["ef_source_count"].fillna(0).astype(int)

    # 8. Consistency check: ICD hint vs EF subtype
    #    Flag mismatches for the paper's manual audit section
    def _check_consistency(row):
        hint    = row.get("icd_subtype_hint", "")
        subtype = row.get("subtype", "")
        if subtype in ("no_ef_found", "unknown", "uncertain"):
            return "no_ef"
        if hint == "HF_unspecified":
            return "ok_unspecified"
        hint_base = hint.replace("_hint", "")
        if hint_base == subtype:
            return "consistent"
        return f"mismatch_{hint_base}_vs_{subtype}"

    cohort["icd_ef_consistency"] = cohort.apply(_check_consistency, axis=1)

    print("\n  ICD vs EF consistency check:")
    print(cohort["icd_ef_consistency"].value_counts().to_string())

    # 9. Primary cohort flag
    #    Primary = high or low confidence EF label, not uncertain, not missing
    cohort["primary_cohort"] = (
        cohort["label_confidence"].isin(["high", "low"])
    ).astype(int)

    print(f"\n  Primary cohort (EF labeled, non-uncertain): "
          f"{cohort['primary_cohort'].sum():,} admissions")
    print(f"  Uncertain / excluded: "
          f"{(cohort['label_confidence'] == 'uncertain').sum():,}")
    print(f"  No EF found: "
          f"{(cohort['label_confidence'] == 'none').sum():,}")

    # 10. Save debug file (all EF extractions for manual audit)
    debug_cols = ["hadm_id", "ef_mean", "ef_std",
                  "ef_source_count", "label_confidence", "subtype"]
    ef_per_adm.to_csv(EF_DEBUG, index=False)
    print(f"\n  Debug file saved: {EF_DEBUG}")

    # 11. Save final labeled cohort
    cohort.to_csv(COHORT_OUT, index=False)
    print(f"  Labeled cohort saved: {COHORT_OUT}")
    print(f"  Shape: {cohort.shape}")

    # ── Final Summary ─────────────────────────────────────────────────────────
    print("\n── Label Pipeline Summary ──────────────────────────────")
    print(f"  Total admissions          : {len(cohort):,}")
    print(f"  With EF label (primary)   : {cohort['primary_cohort'].sum():,}")
    prim = cohort[cohort["primary_cohort"] == 1]
    if len(prim) > 0:
        print(f"    HFrEF                   : "
              f"{(prim['subtype']=='HFrEF').sum():,} "
              f"({(prim['subtype']=='HFrEF').mean()*100:.1f}%)")
        print(f"    HFmrEF                  : "
              f"{(prim['subtype']=='HFmrEF').sum():,} "
              f"({(prim['subtype']=='HFmrEF').mean()*100:.1f}%)")
        print(f"    HFpEF                   : "
              f"{(prim['subtype']=='HFpEF').sum():,} "
              f"({(prim['subtype']=='HFpEF').mean()*100:.1f}%)")
    print(f"  Uncertain (excluded)      : "
          f"{(cohort['label_confidence']=='uncertain').sum():,}")
    print(f"  No EF found               : "
          f"{(cohort['label_confidence']=='none').sum():,}")
    print(f"  Mean EF (primary cohort)  : "
          f"{prim['ef_mean'].mean():.1f}% ± {prim['ef_mean'].std():.1f}%"
          if len(prim) > 0 else "  Mean EF: N/A")
    print("────────────────────────────────────────────────────────\n")


# ── Entry Point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 55)
    print("  HF Twin — Label Pipeline (EF Extraction)")
    print("=" * 55)
    run_label_pipeline()