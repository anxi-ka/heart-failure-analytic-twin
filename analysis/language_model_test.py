"""Test of a local language model as a guideline scorer (rejected, see the paper). Runs locally with Ollama.

    python analysis/language_model_test.py             score the test patients (safe to stop with Ctrl+C and run again later)
    python analysis/language_model_test.py --summary   only print the totals for what is scored so far

The prompt holds the medicines, vital signs and laboratory values from the first 48 hours, for the same test patients as train_and_evaluate.py (run that first).
"""
import json, pickle, re, sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[1]; PROC, PRIV, MOD, OUT = R/"data"/"processed", R/"experiments"/"redo_v2", R/"models_v2", R/"SAFE_TO_SHARE_V2"
sys.path.insert(0, str(R/"src"/"rag")); CSV = PRIV/"guideline_scores_v2.csv"; L = []
DR = ["loop diuretic", "beta-blocker", "ACE inhibitor", "ARB", "ARNI", "mineralocorticoid receptor antagonist", "SGLT2 inhibitor"]


def log(*a): s = " ".join(map(str, a)); print(s, flush=True); L.append(s)
def n_(k): return "<10" if 0 < k < 10 else f"{k:,}"


# ---- the same test patients as train_and_evaluate.py
from sklearn.model_selection import train_test_split
coh = pd.read_csv(PROC/"cohort_labeled.csv"); coh = coh[coh.primary_cohort == 1].drop_duplicates("stay_id").set_index("stay_id"); T = {}
for f in sorted((PROC/"windows").glob("batch_*.npz")):
    if "missing" in f.name: continue
    with np.load(f) as z:
        for k in z.files: T[int(k)] = z[k].astype(np.float32)
coh = coh.loc[[s for s in coh.index if s in T]]; sy = coh.mort_30d.astype(int).groupby(coh.subject_id.values).max()
_, te = train_test_split(sy.index.values, test_size=.15, stratify=sy.values, random_state=42)
t = coh[coh.subject_id.isin(te) & (coh.los >= 2.0)]; X = [T[s][:8] for s in t.index]; P = np.load(PRIV/"pred_48h.npz")
assert len(P["y"]) == len(t) and (P["subject"] == t.subject_id.values).all(), "Patients differ from train_and_evaluate.py: run that script again first."
ON = np.array([x[:, 14:21].max(0) > 0 for x in X]); log(f"Test patients: {len(t):,}; with at least one heart-failure medicine recorded: {100*ON.any(1).mean():.1f}%")


def profile(i):
    r, x = t.iloc[i], X[i]; m = lambda j: round(float(x[x[:, j] > 0, j].mean()), 1) if (x[:, j] > 0).any() else None
    v = {k: m(j) for k, j in (("heart_rate", 0), ("sbp", 1), ("dbp", 2), ("resp_rate", 4), ("spo2", 5))}; l = {k: m(j) for k, j in (("bnp", 7), ("creatinine", 8), ("sodium", 9), ("potassium", 10))}
    a = r.age_at_adm
    return dict(subtype=r.subtype, ef=f"{r.ef_mean:.0f}%" if "ef_mean" in r and pd.notna(r.ef_mean) else "unknown", age_group="elderly (>=75)" if a >= 75 else "middle-aged (55-74)" if a >= 55 else "younger adult (<55)",
                gender=r.get("gender", "unknown"), medications=[d for d, o in zip(DR, ON[i]) if o] or ["none documented"], vitals={k: q for k, q in v.items() if q is not None}, labs={k: q for k, q in l.items() if q is not None}, icu_los_days=2.0)


done = pd.read_csv(CSV) if CSV.exists() else pd.DataFrame(columns=["stay_id"])
if "--summary" not in sys.argv:
    import requests, rag_scorer as G
    index, chunks, vec = G.build_guideline_index()
    if index.ntotal != len(chunks) or not isinstance(chunks[0], dict):
        index, chunks, vec = G.build_guideline_index()
    assert index.ntotal == len(chunks), "The guideline index and its text do not match. Delete data/processed/rag_index and run again."
    log("Guideline excerpts:", len(chunks), dict(pd.Series([c["source"] for c in chunks]).value_counts()))
    try: requests.get(G.OLLAMA_URL.split("/api")[0], timeout=5)
    except Exception: sys.exit("Ollama is not running. Open the Ollama app (or run: ollama serve), then run this again.")
    todo = [i for i, s in enumerate(t.index) if s not in set(done.stay_id)]; rows, t0 = done.to_dict("records"), time.time(); print(f"To score: {len(todo):,}", flush=True)
    try:
        for c, i in enumerate(todo, 1):
            p = profile(i); q = G.retrieve_chunks(G.profile_to_query(p), index, chunks, vec); row = dict(stay_id=int(t.index[i]), score=-1, missing="[]", ok=0)
            try:
                r = requests.post(G.OLLAMA_URL, json=dict(model=G.OLLAMA_MODEL, prompt=G.profile_to_prompt(p, q), stream=False, format="json", options=dict(temperature=0, seed=42)), timeout=300).json()
                if "response" not in r: sys.exit(f"Ollama answered: {r.get('error', r)}\nIf the model is missing, run: ollama pull {G.OLLAMA_MODEL}")
                a = json.loads(re.sub(r"```json|```", "", r["response"])); sc = float(a.get("compliance_score", -1)); row.update(score=sc if 0 <= sc <= 100 else -1, missing=json.dumps(a.get("missing_therapies", [])), ok=int(0 <= sc <= 100))
            except (ValueError, TypeError, AttributeError): pass
            rows.append(row)
            if c % 10 == 0 or c == len(todo) or c == 3:
                pd.DataFrame(rows).to_csv(CSV, index=False); s = (time.time()-t0)/c; print(f"  {c}/{len(todo)}  {s:.1f} s each, about {s*(len(todo)-c)/60:.0f} min left", flush=True)
    except KeyboardInterrupt: print("\nStopped. Progress is saved; run the same command to continue.")
    pd.DataFrame(rows).to_csv(CSV, index=False); done = pd.DataFrame(rows)

# ---- totals
d = done.drop_duplicates("stay_id").set_index("stay_id").reindex(t.index); ok = d.ok.fillna(0).values == 1; sc = d.score.values.astype(float); sc[~ok] = np.nan
log(f"\nScored {int(d.ok.notna().sum()):,} of {len(t):,}; valid answers {ok.sum():,}")
typ = t.subtype.values.astype(str); RAS = ON[:, 2:5].any(1); cls = np.column_stack([RAS, ON[:, 1], ON[:, 5], ON[:, 6]]); k = cls.sum(1)
if ok.sum() >= 30:
    from scipy.stats import spearmanr
    ci = lambda v: "{:.1f} to {:.1f}".format(*np.percentile([np.random.default_rng(b).choice(v, len(v)).mean() for b in range(2000)], [2.5, 97.5]))
    log(f"Mean score {np.nanmean(sc):.1f} ({ci(sc[ok])}), median {np.nanmedian(sc):.0f}, distinct values {len(set(sc[ok]))}")
    for s in ("HFrEF", "HFmrEF", "HFpEF"):
        m = ok & (typ == s)
        if m.sum() >= 10: log(f"  {s}: n={m.sum():,}, mean {sc[m].mean():.1f} ({ci(sc[m])}); correlation with number of recommended drug classes recorded: {spearmanr(sc[m], k[m])[0]:.2f}")
    log(f"Correlation with number of recommended drug classes, all: {spearmanr(sc[ok], k[ok])[0]:.2f}")
    for q in range(5):
        m = ok & (k == q)
        if m.sum() >= 10: log(f"  {q} classes recorded: n={m.sum():,}, mean score {sc[m].mean():.1f}")
    txt = d.missing.fillna("[]").astype(str).str.lower().values
    has = lambda p: np.array([bool(re.search(p, s)) for s in txt]); PAT = [r"\bace\b|acei|ace-i|ace inhib|angiotensin|\barb\b|arbs|arni|sacubitril|raas", r"beta|bisoprolol|carvedilol|metoprolol", r"\bmra|mineralo|aldosterone|spironolactone|eplerenone", r"sglt"]
    log("Does the list of missing drugs agree with the record? (HFrEF, all four classes recommended)"); h = ok & (typ == "HFrEF"); A = []
    for j, n in enumerate(("ACE inhibitor/ARB/ARNI", "beta-blocker", "MRA", "SGLT2 inhibitor")):
        z = has(PAT[j]); on, off = h & cls[:, j], h & ~cls[:, j]; A += [z[off], ~z[on]]
        log(f"  {n}: not recorded and listed as missing {100*z[off].mean() if off.sum() >= 10 else float('nan'):.0f}% (n={n_(int(off.sum()))}); recorded but wrongly listed as missing {100*z[on].mean() if on.sum() >= 10 else float('nan'):.0f}% (n={n_(int(on.sum()))})")
    log(f"  Overall agreement {100*np.concatenate(A).mean():.1f}%")

# ---- the four safety rules again, now with valid scores
import torch, torch.nn as nn
B = pickle.load(open(MOD/"bundle_48h.pkl", "rb")); F = B["features"]; NF = len(F); NM = ["heart rate", "systolic BP", "diastolic BP", "mean BP", "respiratory rate", "SpO2", "temperature", "NT-proBNP", "creatinine", "sodium", "potassium", "haemoglobin", "lactate", "white blood cells", "loop diuretic", "beta-blocker", "ACE inhibitor", "ARB", "ARNI", "MRA", "SGLT2 inhibitor"]
class GRU(nn.Module):
    def __init__(s):
        super().__init__(); s.input_norm = nn.LayerNorm(NF); s.gru = nn.GRU(NF, 64, 2, batch_first=True, dropout=.3); s.classifier = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.3), nn.Linear(32, 1))
    def forward(s, x): return s.classifier(s.gru(s.input_norm(x))[0][:, -1]).squeeze(1)
g = GRU(); g.load_state_dict(torch.load(MOD/"gru_48h.pt", map_location="cpu")); g.eval(); Z = np.stack(X)[:, :, [NM.index(q) for q in F]]
def risk(z):
    with torch.no_grad(): p = torch.sigmoid(g(torch.tensor(B["scaler"].transform(z.reshape(-1, NF)).reshape(z.shape), dtype=torch.float32))).numpy().astype(float)
    return B["calibrators"]["GRU"].predict_proba(p.reshape(-1, 1))[:, 1]
b0 = risk(Z); assert np.abs(b0-P["GRU"]).max() < 1e-3, "Model check failed"; best, what = np.full(len(t), -np.inf), np.array([""]*len(t), object)
for dr in [q for q in ("loop diuretic", "beta-blocker", "ACE inhibitor", "ARB", "MRA") if q in F]:
    j = NM.index(dr)-14; free = ~RAS if dr in ("ACE inhibitor", "ARB") else ~ON[:, j]; z = Z.copy(); z[:, :, F.index(dr)] = 1; v = np.where(free, b0-risk(z), -np.inf); up = v > best; best[up] = v[up]; what[up] = dr
best[~np.isfinite(best)] = 0; e = P["ENS"]; r2 = (e > .35) & (e < .65); r3 = ~r2 & (best < .02); r4 = ~r2 & ~r3 & (e > .5) & (sc > 60) & (best < .05); go = ~(r2 | r3 | r4)
log(f"\nSafety rules, n={len(t):,}: Rule 2 uncertain risk {n_(int(r2.sum()))}; Rule 3 benefit under 2 points {n_(int(r3.sum()))}; Rule 4 disagreement {n_(int(r4.sum()))}; recommendation issued {n_(int(go.sum()))} ({100*go.mean():.1f}%)")
log("Drug suggested when a recommendation is issued:", ", ".join(f"{a} {n_(int(c))}" for a, c in pd.Series(what[go]).value_counts().items()))
log(f"Mean predicted benefit in those patients {100*best[go].mean():.1f} points; mean ensemble risk {100*e[go].mean():.1f}%")
OUT.mkdir(exist_ok=True); (OUT/"rag_summary.txt").write_text("\n".join(L), encoding="utf8"); print("\nSaved to SAFE_TO_SHARE_V2/rag_summary.txt")
