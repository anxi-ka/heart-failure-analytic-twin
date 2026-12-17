# Data availability

This directory is intentionally empty in the public repository.

All patient-level data used in this study derive from **MIMIC-IV** (Medical
Information Mart for Intensive Care IV), which is distributed by PhysioNet
under a Data Use Agreement that prohibits redistribution — including of
derived, de-identified, patient-level tables. No cohort files, time-series
windows, or per-patient prediction arrays are included here.

## Obtaining the data

MIMIC-IV is freely available to credentialed researchers:

1. Create a PhysioNet account: https://physionet.org/register/
2. Complete CITI "Data or Specimens Only Research" training and submit the
   completion report to PhysioNet.
3. Sign the MIMIC-IV Data Use Agreement:
   https://physionet.org/content/mimiciv/
4. Download the `hosp/` and `icu/` modules of MIMIC-IV v2.2, and the discharge notes of MIMIC-IV-Note v2.2:
   https://physionet.org/content/mimic-iv-note/2.2/

## Expected layout

```
data/
├── hosp/               # admissions, patients, labevents, diagnoses_icd, prescriptions, ...
├── icu/                # icustays, chartevents, ...
├── notes/              # discharge.csv.gz from MIMIC-IV-Note
└── raw/guidelines/     # the two guideline PDFs (optional)
```

## Clinical guidelines (RAG corpus)

The guideline passage search uses two documents,
which are not redistributed here. Download them into `data/raw/guidelines/`:

- 2022 AHA/ACC/HFSA Guideline for the Management of Heart Failure
  (Heidenreich et al., *Circulation* 2022) — https://doi.org/10.1161/CIR.0000000000001063
- 2021 ESC Guidelines for the diagnosis and treatment of acute and chronic
  heart failure (McDonagh et al., *Eur Heart J* 2021) — https://doi.org/10.1093/eurheartj/ehab368

The commands to run are in the main README.
