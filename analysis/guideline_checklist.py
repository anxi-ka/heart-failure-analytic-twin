"""Guideline checklist score for the same test patients as train_and_evaluate.py. Takes about a minute; Ollama is not needed.

    python analysis/guideline_checklist.py

Replaces the language-model score with a fixed checklist of the drug classes named in the guidelines
(ACC/AHA/HFSA 2022, ESC 2021), and compares the two for the patients the language model already scored.
"""
import pickle, re, sys, time, warnings, json
from pathlib import Path
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[1]; PROC, PRIV, MOD, OUT = R/"data"/"processed", R/"experiments"/"redo_v2", R/"models_v2", R/"SAFE_TO_SHARE_V2"
CSV = PRIV/"guideline_scores_v2.csv"; L = []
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


# ---- checklist: drug classes recorded in the first 48 hours / drug classes the guidelines name for that subtype
typ = t.subtype.values.astype(str); lastv = lambda j: np.array([x[x[:, j] > 0, j][-1] if (x[:, j] > 0).any() else np.nan for x in X])
RAS = ON[:, 2:5].any(1); C = np.column_stack([RAS, ON[:, 1], ON[:, 5], ON[:, 6]]); NMC = ["ACE inhibitor/ARB/ARNI", "beta-blocker", "MRA", "SGLT2 inhibitor"]
hr, sb, cr, k = lastv(0), lastv(1), lastv(8), lastv(10); low = sb < 90
why = np.column_stack([low | (cr > 2.5) | (k > 5), low | (hr < 50), (cr > 2.5) | (k > 5)]) & ~C[:, :3]
ap = np.isin(typ, ["HFrEF", "HFmrEF"]); sc = np.where(ap, 100*C[:, :3].mean(1), np.nan); s4 = np.where(ap, 100*C.mean(1), np.nan)
need = 3-why.sum(1); sadj = np.where(ap & (need > 0), 100*C[:, :3].sum(1)/np.maximum(need, 1), np.nan)
rng = np.random.default_rng(0); ci = lambda v: "{:.1f} to {:.1f}".format(*np.percentile([rng.choice(v, len(v)).mean() for _ in range(2000)], [2.5, 97.5]))
y = P["y"].astype(int)
for s in ("HFrEF", "HFmrEF"):
    q = typ == s; a = sadj[q][np.isfinite(sadj[q])]
    log(f"\n{s}, n={q.sum():,}\n  Score, 3 classes available in 2008-2019: {sc[q].mean():.1f} ({ci(sc[q])}); with SGLT2 inhibitor as a 4th class {s4[q].mean():.1f}\n  Score, leaving out classes with a recorded reason to withhold: {a.mean():.1f} ({ci(a)}), n={len(a):,}")
    log("  Patients with 0/1/2/3 classes:", " / ".join(n_(int((C[q][:, :3].sum(1) == v).sum())) for v in range(4)))
    for j, n in enumerate(NMC): log(f"  {n}: recorded {100*C[q, j].mean():.1f}%" + (f"; not recorded but with a reason to withhold {100*why[q, j].mean():.1f}%" if j < 3 else ""))
    z = sc[q]; log(f"  Mean score, survived {z[y[q] == 0].mean():.1f}, died {z[y[q] == 1].mean():.1f}")
q = typ == "HFpEF"; log(f"\nHFpEF, n={q.sum():,}: no score (no strongly recommended class in this period). Loop diuretic {100*ON[q, 0].mean():.1f}%, " + ", ".join(f"{n} {100*C[q, j].mean():.1f}%" for j, n in enumerate(NMC)))

# ---- how well did the language model do?
if CSV.exists():
    from scipy.stats import spearmanr
    d = pd.read_csv(CSV).drop_duplicates("stay_id").set_index("stay_id").reindex(t.index); ok = d.ok.fillna(0).values == 1; ls = d.score.values.astype(float); m = ok & (typ == "HFrEF")
    txt = d.missing.fillna("[]").astype(str).str.lower().values; PAT = [r"\bace\b|acei|ace-i|ace inhib|angiotensin|\barb\b|arbs|arni|sacubitril|raas", r"beta|bisoprolol|carvedilol|metoprolol", r"\bmra|mineralo|aldosterone|spironolactone|eplerenone"]
    log(f"\nLanguage model, {ok.sum():,} patients scored; values used: " + ", ".join(f"{v:.0f} ({n_(int(c))})" for v, c in pd.Series(ls[ok]).value_counts().items()))
    if m.sum() >= 20:
        said = np.column_stack([[bool(re.search(p, s)) for s in txt[m]] for p in PAT]); truth = ~C[m][:, :3]; po = (said == truth).mean(); pe = said.mean()*truth.mean()+(1-said.mean())*(1-truth.mean())
        log(f"  HFrEF n={m.sum()}: correlation with checklist {spearmanr(ls[m], sc[m])[0]:.2f}; mean score {ls[m].mean():.1f} against {sc[m].mean():.1f}\n  Missing classes found {100*said[truth].mean():.1f}% ({said[truth].sum()}/{truth.sum()}); recorded classes wrongly called missing {100*said[~truth].mean():.1f}% ({said[~truth].sum()}/{(~truth).sum()}); agreement {100*po:.1f}%, kappa {(po-pe)/(1-pe):.2f}")
        e0 = m & ~ON.any(1); log(f"  HFrEF patients with no heart-failure medicine at all: n={n_(int(e0.sum()))}" + (f", mean language-model score {ls[e0].mean():.1f} (should be 0)" if e0.sum() >= 10 else ""))

# ---- the four safety rules again, now with the checklist score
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
OUT.mkdir(exist_ok=True); (OUT/"rule_summary.txt").write_text("\n".join(L), encoding="utf8"); print("\nSaved to SAFE_TO_SHARE_V2/rule_summary.txt")
