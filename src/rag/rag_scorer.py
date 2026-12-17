"""
rag_scorer.py
HF Digital Twin — Phase 4: RAG Guideline Scorer

Indexes ACC/AHA 2022 and ESC 2021 HF guideline PDFs using FAISS,
then scores each patient's treatment profile against retrieved
guideline chunks using Ollama (local, no API key, no rate limits).

Input : data/processed/cohort_labeled.csv
        data/raw/guidelines/*.pdf
Output: data/processed/guideline_scores.csv
        data/processed/rag_index/  (FAISS index + chunks)
"""

import os
import re
import json
import time
import pickle
import requests
import numpy as np
import pandas as pd
from pathlib import Path

import faiss
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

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
BASE_DIR    = _repo_root()
GUIDE_DIR   = BASE_DIR / "data" / "raw" / "guidelines"
PROC        = BASE_DIR / "data" / "processed"
RAG_DIR     = PROC / "rag_index"
RAG_DIR.mkdir(parents=True, exist_ok=True)

COHORT_PATH = PROC / "cohort_labeled.csv"
OUT_PATH    = PROC / "guideline_scores.csv"

# ── Ollama config (local, no API key needed) ──────────────────────────────────
OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:3b"
CHUNK_SIZE   = 400
TOP_K        = 4
RATE_LIMIT_DELAY = 0.5   # local model, no rate limit needed


# ── Step 1: PDF Ingestion ─────────────────────────────────────────────────────
def extract_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages  = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE) -> list:
    words  = text.split()
    chunks = []
    step   = int(chunk_size * 0.8)
    for i in range(0, len(words), step):
        chunk = " ".join(words[i:i + chunk_size])
        if len(chunk.split()) >= 50:
            chunks.append(chunk)
    return chunks


def build_guideline_index():
    index_path  = RAG_DIR / "faiss.index"
    chunks_path = RAG_DIR / "chunks.pkl"
    tfidf_path  = RAG_DIR / "tfidf.pkl"

    if index_path.exists() and chunks_path.exists():
        print("  Guideline index already exists — loading from disk.")
        index  = faiss.read_index(str(index_path))
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)
        with open(tfidf_path, "rb") as f:
            vectorizer = pickle.load(f)
        print(f"  Loaded {len(chunks)} chunks, index size {index.ntotal}")
        return index, chunks, vectorizer

    print("  Parsing guideline PDFs...")
    all_chunks = []
    pdf_files  = list(GUIDE_DIR.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {GUIDE_DIR}")

    for pdf_path in pdf_files:
        print(f"    {pdf_path.name}")
        text   = extract_pdf_text(pdf_path)
        chunks = chunk_text(text)
        source = "ACC_AHA" if "heidenreich" in pdf_path.name.lower() \
                           or "aha" in pdf_path.name.lower() else "ESC"
        all_chunks.extend([{"text": c, "source": source} for c in chunks])

    print(f"  Total chunks: {len(all_chunks)}")

    print("  Building TF-IDF vectors...")
    texts      = [c["text"] for c in all_chunks]
    vectorizer = TfidfVectorizer(max_features=512, stop_words="english",
                                  ngram_range=(1, 2))
    vectors    = vectorizer.fit_transform(texts).toarray().astype(np.float32)
    norms      = np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-8
    vectors    = vectors / norms

    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    faiss.write_index(index, str(index_path))
    with open(chunks_path, "wb") as f:
        pickle.dump(all_chunks, f)
    with open(tfidf_path, "wb") as f:
        pickle.dump(vectorizer, f)

    print(f"  Index saved: {index.ntotal} vectors, dim {vectors.shape[1]}")
    return index, chunks, vectorizer


# ── Step 2: Retrieval ─────────────────────────────────────────────────────────
def retrieve_chunks(query, index, chunks, vectorizer, top_k=TOP_K):
    vec = vectorizer.transform([query]).toarray().astype(np.float32)
    norm = np.linalg.norm(vec) + 1e-8
    vec  = vec / norm
    scores, indices = index.search(vec, top_k)
    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            results.append({
                "text":   chunks[idx]["text"],
                "source": chunks[idx]["source"],
                "score":  float(score),
            })
    return results


# ── Step 3: Patient Profile ───────────────────────────────────────────────────
def build_patient_profile(row):
    subtype = row.get("subtype", "unknown")
    ef      = row.get("ef_mean", None)
    ef_str  = f"{ef:.0f}%" if pd.notna(ef) else "unknown"

    meds = []
    med_map = {
        "med_diuretic":    "loop diuretic",
        "med_betablocker": "beta-blocker",
        "med_acei":        "ACE inhibitor",
        "med_arb":         "ARB",
        "med_arni":        "ARNI",
        "med_mra":         "mineralocorticoid receptor antagonist",
        "med_sglt2":       "SGLT2 inhibitor",
    }
    for col, label in med_map.items():
        if col in row.index and pd.notna(row[col]) and row[col] > 0:
            meds.append(label)

    vitals = {}
    for feat in ["mean_heart_rate", "mean_sbp", "mean_dbp",
                 "mean_resp_rate", "mean_spo2"]:
        if feat in row.index and pd.notna(row[feat]):
            vitals[feat.replace("mean_", "")] = round(float(row[feat]), 1)

    labs = {}
    for feat in ["mean_lab_bnp", "mean_lab_creatinine",
                 "mean_lab_sodium", "mean_lab_potassium"]:
        if feat in row.index and pd.notna(row[feat]):
            labs[feat.replace("mean_lab_", "")] = round(float(row[feat]), 1)

    age_group = "elderly (>=75)"       if row.get("age_at_adm", 0) >= 75 else \
                "middle-aged (55-74)"  if row.get("age_at_adm", 0) >= 55 else \
                "younger adult (<55)"

    return {
        "subtype":      subtype,
        "ef":           ef_str,
        "age_group":    age_group,
        "gender":       row.get("gender", "unknown"),
        "medications":  meds if meds else ["none documented"],
        "vitals":       vitals,
        "labs":         labs,
        "icu_los_days": round(float(row.get("los", 0)), 1),
    }


def profile_to_query(profile):
    meds_str = ", ".join(profile["medications"])
    return (
        f"Heart failure {profile['subtype']} ejection fraction {profile['ef']} "
        f"treatment guidelines medications {meds_str} "
        f"ACC AHA ESC recommendations management"
    )


def profile_to_prompt(profile, retrieved):
    context = "\n\n".join([
        f"[{r['source']} guideline excerpt]:\n{r['text'][:600]}"
        for r in retrieved
    ])
    meds_str   = ", ".join(profile["medications"])
    vitals_str = ", ".join([f"{k}: {v}" for k, v in profile["vitals"].items()])
    labs_str   = ", ".join([f"{k}: {v}" for k, v in profile["labs"].items()])

    return f"""You are a clinical decision support system evaluating heart failure treatment compliance with ACC/AHA 2022 and ESC 2021 guidelines.

PATIENT PROFILE (de-identified):
- HF subtype: {profile['subtype']}
- Ejection fraction: {profile['ef']}
- Age group: {profile['age_group']}
- Current medications: {meds_str}
- Key vitals: {vitals_str if vitals_str else 'not available'}
- Key labs: {labs_str if labs_str else 'not available'}
- ICU length of stay: {profile['icu_los_days']} days

RELEVANT GUIDELINE EXCERPTS:
{context}

TASK:
Based on the guideline excerpts above, evaluate this patient's treatment.
Respond in valid JSON only with this exact structure:
{{
  "compliance_score": <integer 0-100>,
  "missing_therapies": [<list of guideline-recommended drugs not prescribed>],
  "appropriate_therapies": [<list of current meds that match guidelines>],
  "key_recommendation": "<single most important guideline recommendation in one sentence>",
  "confidence": "<high|medium|low>"
}}
Do not include any text outside the JSON."""


# ── Step 4: Ollama Scoring ────────────────────────────────────────────────────
def score_patient(profile, index, chunks, vectorizer):
    query     = profile_to_query(profile)
    retrieved = retrieve_chunks(query, index, chunks, vectorizer)
    prompt    = profile_to_prompt(profile, retrieved)

    try:
        response = requests.post(OLLAMA_URL, json={
            "model":  OLLAMA_MODEL,
            "prompt": prompt,
            "stream": False,
        }, timeout=120)

        raw = response.json()["response"].strip()
        raw = re.sub(r"```json|```", "", raw).strip()
        result = json.loads(raw)

        return {
            "compliance_score":      result.get("compliance_score", -1),
            "missing_therapies":     json.dumps(result.get("missing_therapies", [])),
            "appropriate_therapies": json.dumps(result.get("appropriate_therapies", [])),
            "key_recommendation":    result.get("key_recommendation", ""),
            "confidence":            result.get("confidence", "low"),
            "rag_sources":           json.dumps([r["source"] for r in retrieved]),
            "error":                 "",
        }

    except json.JSONDecodeError as e:
        return {"compliance_score": -1, "missing_therapies": "[]",
                "appropriate_therapies": "[]", "key_recommendation": "",
                "confidence": "error", "rag_sources": "[]",
                "error": f"JSON parse error: {str(e)[:100]}"}
    except Exception as e:
        return {"compliance_score": -1, "missing_therapies": "[]",
                "appropriate_therapies": "[]", "key_recommendation": "",
                "confidence": "error", "rag_sources": "[]",
                "error": str(e)[:200]}


# ── Main ──────────────────────────────────────────────────────────────────────
def run_rag_scorer():
    print("Building guideline index...")
    index, chunks, vectorizer = build_guideline_index()

    print("\nLoading cohort...")
    cohort = pd.read_csv(COHORT_PATH)
    cohort = cohort[cohort["primary_cohort"] == 1].reset_index(drop=True)
    print(f"  Patients: {len(cohort):,}")

    SCORE_LIMIT = int(input(
        "\nHow many patients to score? "
        "(enter 10 for quick test, 2000 for paper cohort, 11294 for full): "
    ).strip())

    # Resume logic — skip already validly scored patients
    if OUT_PATH.exists():
        already  = pd.read_csv(OUT_PATH)
        already  = already[already["compliance_score"] >= 0]
        done_ids = set(already["stay_id"].tolist())
        remaining = SCORE_LIMIT - len(done_ids)
        cohort_sample = cohort[
            ~cohort["stay_id"].isin(done_ids)
        ].head(max(remaining, 0)).copy()
        print(f"  Resuming — {len(done_ids):,} already scored, "
              f"{len(cohort_sample):,} remaining")
    else:
        done_ids      = set()
        cohort_sample = cohort.head(SCORE_LIMIT).copy()

    if len(cohort_sample) == 0:
        print("  All requested patients already scored.")
        return

    print(f"\nScoring {len(cohort_sample):,} patients via Ollama (local)...")
    print(f"(Estimated time: ~{len(cohort_sample) * 20 / 60:.0f} minutes at ~20s/patient)")

    results = []

    for i, (_, row) in enumerate(cohort_sample.iterrows()):
        profile = build_patient_profile(row)
        scores  = score_patient(profile, index, chunks, vectorizer)

        results.append({
            "stay_id":  row["stay_id"],
            "subtype":  row["subtype"],
            "mort_30d": row["mort_30d"],
            "ef_mean":  row.get("ef_mean", None),
            **scores,
        })

        if (i + 1) % 10 == 0:
            valid_so_far  = [r for r in results if r["compliance_score"] >= 0]
            errors_so_far = len(results) - len(valid_so_far)
            mean_c = np.mean([r["compliance_score"]
                              for r in valid_so_far]) if valid_so_far else float("nan")
            print(f"  Scored {i+1}/{len(cohort_sample)} | "
                  f"Errors: {errors_so_far} | "
                  f"Mean compliance: {mean_c:.1f}")

            # Checkpoint save every 10 patients
            checkpoint_df = pd.DataFrame(results)
            if OUT_PATH.exists():
                existing = pd.read_csv(OUT_PATH)
                existing = existing[existing["compliance_score"] >= 0]
                checkpoint_df = pd.concat([existing, checkpoint_df], ignore_index=True)
            checkpoint_df.to_csv(OUT_PATH, index=False)
            results = []  # clear memory

        time.sleep(RATE_LIMIT_DELAY)

    # Save any remaining results
    if results:
        final_df = pd.DataFrame(results)
        if OUT_PATH.exists():
            existing = pd.read_csv(OUT_PATH)
            existing = existing[existing["compliance_score"] >= 0]
            final_df = pd.concat([existing, final_df], ignore_index=True)
        final_df.to_csv(OUT_PATH, index=False)

    print(f"\n  Saved: {OUT_PATH}")

    valid = final_df[final_df["compliance_score"] >= 0]
    print("\n── RAG Scorer Summary ───────────────────────────────────")
    print(f"  Total scored (cumulative) : {len(final_df):,}")
    print(f"  Valid scores              : {len(valid):,}")
    print(f"  Errors                    : {len(final_df) - len(valid):,}")
    if len(valid) > 0:
        print(f"  Mean compliance score     : {valid['compliance_score'].mean():.1f}")
        print(f"  Compliance by subtype:")
        print(valid.groupby("subtype")["compliance_score"].mean().to_string())
        print(f"  Compliance vs mortality:")
        print(valid.groupby("mort_30d")["compliance_score"].mean().to_string())
    print("─────────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    print("=" * 55)
    print("  HF Twin — RAG Guideline Scorer (Ollama Local)")
    print("=" * 55)
    run_rag_scorer()