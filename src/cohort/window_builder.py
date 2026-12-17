"""
window_builder.py
HF Digital Twin — Phase 3.0: 6-Hour Window Construction
Amity University Noida | Ansh, Ritu Chauhan, Dhananjay Singh

Converts raw chartevents + labevents into per-patient time-series tensors
of shape [T, F] where:
  T = number of 6-hour windows during ICU stay
  F = number of features (vitals + labs + medication flags)

Memory-safe: processes BATCH_SIZE patients at a time, saves .npz files.

Input : data/processed/cohort_labeled.csv
        data/icu/chartevents.csv.gz
        data/hosp/labevents.csv.gz
        data/hosp/prescriptions.csv.gz
Output: data/processed/windows/  (one .npz per batch + manifest.csv)
"""

import gc
import numpy as np
import pandas as pd
from pathlib import Path

# ── Config ────────────────────────────────────────────────────────────────────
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
BASE_DIR   = _repo_root()
HOSP       = BASE_DIR / "data" / "hosp"
ICU        = BASE_DIR / "data" / "icu"
PROC       = BASE_DIR / "data" / "processed"
WIN_DIR    = PROC / "windows"
WIN_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_HRS   = 6       # window size in hours
MAX_WINDOWS  = 40      # cap at 40 windows = 10 days (covers 95%+ of ICU stays)
BATCH_SIZE   = 200     # patients per batch (safe for 8 GB RAM)
MIN_WINDOWS  = 2       # drop patients with fewer than 2 windows

# ── Feature definitions ───────────────────────────────────────────────────────
VITAL_ITEMS = {
    "heart_rate":   [220045],
    "sbp":          [220179, 220050],
    "dbp":          [220180, 220051],
    "mbp":          [220052, 220181],
    "resp_rate":    [220210, 224690],
    "spo2":         [220277],
    "temperature":  [223761, 223762],
}
LAB_ITEMS = {
    "bnp":          [50963],
    "creatinine":   [50912],
    "sodium":       [50983],
    "potassium":    [50971],
    "hemoglobin":   [51222],
    "lactate":      [50813],
    "wbc":          [51301],
}

# Medication keywords → binary flag per 6h window
MED_FLAGS = {
    "med_diuretic":     ["furosemide", "torsemide", "bumetanide",
                         "metolazone", "hydrochlorothiazide"],
    "med_betablocker":  ["metoprolol", "carvedilol", "bisoprolol",
                         "atenolol", "labetalol"],
    "med_acei":         ["lisinopril", "enalapril", "captopril",
                         "ramipril", "perindopril"],
    "med_arb":          ["losartan", "valsartan", "candesartan",
                         "irbesartan", "olmesartan"],
    "med_arni":         ["sacubitril", "entresto"],
    "med_mra":          ["spironolactone", "eplerenone"],
    "med_sglt2":        ["dapagliflozin", "empagliflozin", "canagliflozin"],
}

# Full feature list — order matters, this is the column order in tensors
VITAL_NAMES = list(VITAL_ITEMS.keys())
LAB_NAMES   = list(LAB_ITEMS.keys())
MED_NAMES   = list(MED_FLAGS.keys())
FEATURE_NAMES = VITAL_NAMES + LAB_NAMES + MED_NAMES
N_FEATURES    = len(FEATURE_NAMES)

ALL_VITAL_IDS = [i for ids in VITAL_ITEMS.values() for i in ids]
ALL_LAB_IDS   = [i for ids in LAB_ITEMS.values()   for i in ids]

# Reverse maps
ID2VITAL = {i: name for name, ids in VITAL_ITEMS.items() for i in ids}
ID2LAB   = {i: name for name, ids in LAB_ITEMS.items()   for i in ids}

TEMP_F_IDS = {223761}   # convert Fahrenheit → Celsius


# ── Helpers ───────────────────────────────────────────────────────────────────
def _window_index(t, intime, window_hrs=WINDOW_HRS):
    """Return 0-based window index for timestamp t given ICU intime."""
    delta_hrs = (t - intime).total_seconds() / 3600.0
    return int(delta_hrs // window_hrs)


def build_patient_tensor(stay_id, intime, outtime,
                         chart_stay, lab_hadm, med_hadm, hadm_id):
    """
    Build a [T, F] numpy array for one patient.
    chart_stay : chartevents rows for this stay_id
    lab_hadm   : labevents rows for this hadm_id
    med_hadm   : prescriptions rows for this hadm_id
    """
    intime  = pd.Timestamp(intime)
    outtime = pd.Timestamp(outtime)
    los_hrs = (outtime - intime).total_seconds() / 3600.0
    n_windows = min(int(np.ceil(los_hrs / WINDOW_HRS)), MAX_WINDOWS)

    if n_windows < MIN_WINDOWS:
        return None

    # tensor: NaN = missing (will be imputed after)
    tensor = np.full((n_windows, N_FEATURES), np.nan, dtype=np.float32)

    # ── Vitals ────────────────────────────────────────────────────────────────
    if chart_stay is not None and len(chart_stay) > 0:
        for _, row in chart_stay.iterrows():
            w = _window_index(row["charttime"], intime)
            if w < 0 or w >= n_windows:
                continue
            feat = ID2VITAL.get(row["itemid"])
            if feat is None:
                continue
            fidx = FEATURE_NAMES.index(feat)
            val  = row["valuenum"]
            if row["itemid"] in TEMP_F_IDS:
                val = (val - 32) * 5 / 9
            # Accumulate mean: store running sum in tensor, count separately
            # Simplified: last-value-in-window (fast, good enough for GRU)
            if 10 <= val <= 300:   # basic plausibility gate
                tensor[w, fidx] = val

    # ── Labs ──────────────────────────────────────────────────────────────────
    if lab_hadm is not None and len(lab_hadm) > 0:
        for _, row in lab_hadm.iterrows():
            w = _window_index(row["charttime"], intime)
            if w < 0 or w >= n_windows:
                continue
            feat = ID2LAB.get(row["itemid"])
            if feat is None:
                continue
            fidx = FEATURE_NAMES.index(feat)
            val  = row["valuenum"]
            if pd.notna(val) and val >= 0:
                tensor[w, fidx] = val

    # ── Medications (binary flags) ────────────────────────────────────────────
    if med_hadm is not None and len(med_hadm) > 0:
        for _, row in med_hadm.iterrows():
            drug = str(row.get("drug", "")).lower()
            start = pd.Timestamp(row["starttime"]) if pd.notna(row.get("starttime")) else None
            stop  = pd.Timestamp(row["stoptime"])  if pd.notna(row.get("stoptime"))  else None
            if start is None:
                continue
            w_start = max(0, _window_index(start, intime))
            w_stop  = min(n_windows, _window_index(stop, intime) + 1) if stop else w_start + 1
            for flag_name, keywords in MED_FLAGS.items():
                if any(kw in drug for kw in keywords):
                    fidx = FEATURE_NAMES.index(flag_name)
                    tensor[w_start:w_stop, fidx] = 1.0

    # ── Imputation ────────────────────────────────────────────────────────────
    # Forward fill then fill remaining NaN with column median (population)
    df_t = pd.DataFrame(tensor, columns=FEATURE_NAMES)
    df_t = df_t.ffill()   # forward fill within patient
    # Remaining NaN → 0 (will be replaced with population median at training time)
    df_t = df_t.fillna(0.0)

    # Flag windows with >50% missingness (before imputation) for quality tracking
    missing_frac = np.isnan(tensor).mean(axis=1)  # original tensor before ffill
    high_missing = (missing_frac > 0.5).astype(np.float32)

    return df_t.values.astype(np.float32), high_missing


# ── Main ──────────────────────────────────────────────────────────────────────
def run_window_builder():
    # 1. Load cohort (primary only)
    print("Loading labeled cohort...")
    cohort = pd.read_csv(PROC / "cohort_labeled.csv",
                         parse_dates=["intime", "outtime"])
    cohort = cohort[cohort["primary_cohort"] == 1].reset_index(drop=True)
    print(f"  Primary cohort: {len(cohort):,} admissions")

    # Save feature name manifest
    feat_df = pd.DataFrame({"feature_index": range(N_FEATURES),
                             "feature_name":  FEATURE_NAMES})
    feat_df.to_csv(WIN_DIR / "feature_names.csv", index=False)
    print(f"  Features ({N_FEATURES}): {FEATURE_NAMES}")

    # 2. Pre-load prescriptions (small enough to fit in RAM)
    print("\nLoading prescriptions...")
    rx = pd.read_csv(HOSP / "prescriptions.csv.gz",
                     usecols=["hadm_id", "drug", "starttime", "stoptime"],
                     dtype={"hadm_id": "Int64"},
                     parse_dates=["starttime", "stoptime"])
    rx_hadm = set(cohort["hadm_id"].tolist())
    rx = rx[rx["hadm_id"].isin(rx_hadm)]
    print(f"  Prescriptions loaded: {len(rx):,} rows")

    # 3. Pre-load labevents (chunked, filter to cohort)
    print("Loading labevents...")
    lab_chunks = []
    reader = pd.read_csv(
        HOSP / "labevents.csv.gz",
        usecols=["hadm_id", "itemid", "charttime", "valuenum"],
        dtype={"hadm_id": "Int64", "itemid": int},
        parse_dates=["charttime"],
        chunksize=500_000,
    )
    for chunk in reader:
        sub = chunk[
            chunk["hadm_id"].isin(rx_hadm) &
            chunk["itemid"].isin(ALL_LAB_IDS) &
            chunk["valuenum"].notna()
        ]
        if len(sub) > 0:
            lab_chunks.append(sub)
    labs = pd.concat(lab_chunks, ignore_index=True) if lab_chunks else pd.DataFrame()
    print(f"  Labevents loaded: {len(labs):,} rows")
    del lab_chunks; gc.collect()

    # 4. Process chartevents in batches
    stay_ids_all = cohort["stay_id"].astype(int).tolist()
    n_batches    = (len(cohort) + BATCH_SIZE - 1) // BATCH_SIZE
    manifest     = []   # track all saved tensors

    print(f"\nProcessing {len(cohort):,} patients in {n_batches} batches "
          f"of {BATCH_SIZE}...")

    for batch_idx in range(n_batches):
        batch_start = batch_idx * BATCH_SIZE
        batch_end   = min(batch_start + BATCH_SIZE, len(cohort))
        batch       = cohort.iloc[batch_start:batch_end]
        batch_stay_ids = batch["stay_id"].astype(int).tolist()
        batch_hadm_ids = batch["hadm_id"].tolist()

        if (WIN_DIR / f"batch_{batch_idx:04d}.npz").exists():
            print(f"  Batch {batch_idx+1}/{n_batches} already exists — skipping.")
            continue
        print(f"  Batch {batch_idx+1}/{n_batches}  "
              f"(patients {batch_start+1}–{batch_end})", end=" ... ")

        # Load chartevents for this batch only
        chart_chunks = []
        reader = pd.read_csv(
            ICU / "chartevents.csv.gz",
            usecols=["stay_id", "itemid", "charttime", "valuenum"],
            dtype={"stay_id": "Int64", "itemid": int},
            parse_dates=["charttime"],
            chunksize=500_000,
        )
        for chunk in reader:
            sub = chunk[
                chunk["stay_id"].isin(batch_stay_ids) &
                chunk["itemid"].isin(ALL_VITAL_IDS) &
                chunk["valuenum"].notna()
            ]
            if len(sub) > 0:
                chart_chunks.append(sub)
        charts = pd.concat(chart_chunks, ignore_index=True) if chart_chunks else pd.DataFrame()
        del chart_chunks; gc.collect()

        # Build tensors for each patient in batch
        batch_tensors = {}
        batch_missing = {}
        skipped = 0

        for _, pat in batch.iterrows():
            sid  = int(pat["stay_id"])
            hid  = pat["hadm_id"]

            c = charts[charts["stay_id"] == sid] if len(charts) > 0 else None
            l = labs[labs["hadm_id"] == hid]     if len(labs) > 0  else None
            m = rx[rx["hadm_id"] == hid]         if len(rx) > 0    else None

            result = build_patient_tensor(
                sid, pat["intime"], pat["outtime"], c, l, m, hid
            )
            if result is None:
                skipped += 1
                continue

            tensor, high_missing = result
            batch_tensors[str(sid)] = tensor
            batch_missing[str(sid)] = high_missing

        # Save batch
        if batch_tensors:
            npz_path = WIN_DIR / f"batch_{batch_idx:04d}.npz"
            np.savez_compressed(npz_path, **batch_tensors)
            mis_path = WIN_DIR / f"batch_{batch_idx:04d}_missing.npz"
            np.savez_compressed(mis_path, **batch_missing)

            for sid_str, tensor in batch_tensors.items():
                pat_row = batch[batch["stay_id"] == int(sid_str)].iloc[0]
                manifest.append({
                    "stay_id":          int(sid_str),
                    "hadm_id":          pat_row["hadm_id"],
                    "subject_id":       pat_row["subject_id"],
                    "subtype":          pat_row["subtype"],
                    "mort_30d":         pat_row["mort_30d"],
                    "label_confidence": pat_row["label_confidence"],
                    "n_windows":        tensor.shape[0],
                    "batch_file":       npz_path.name,
                })

        del charts, batch_tensors, batch_missing; gc.collect()
        print(f"saved {len(batch_tensors) if 'batch_tensors' in dir() else 0} "
              f"tensors, skipped {skipped}")

    # 5. Save manifest
    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(WIN_DIR / "manifest.csv", index=False)

    # 6. Final report
    print("\n── Window Builder Summary ───────────────────────────────")
    print(f"  Patients processed        : {len(manifest_df):,}")
    print(f"  Batches saved             : {n_batches}")
    print(f"  Mean windows per patient  : {manifest_df['n_windows'].mean():.1f}")
    print(f"  Max windows               : {manifest_df['n_windows'].max()}")
    print(f"  Features per window       : {N_FEATURES}")
    print(f"  Subtype breakdown:")
    print(manifest_df["subtype"].value_counts().to_string())
    print(f"  Output dir: {WIN_DIR}")
    print("─────────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    print("=" * 55)
    print("  HF Twin — Window Builder (6h Tensors)")
    print("=" * 55)
    run_window_builder()