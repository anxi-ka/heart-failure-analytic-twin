"""Four-agent version of the final pipeline, on the corrected 48-hour models. Runs locally.

    python analysis/agents.py        (after train_and_evaluate.py and guideline_checklist.py)

Twin Agent -> Guideline Agent -> Counterfactual Agent -> Safety Agent, orchestrated with LangGraph.
Each test patient passes through all four agents. Only group totals are written to SAFE_TO_SHARE_V2/.
"""
import pickle, re, sys, time, warnings
from pathlib import Path
from typing import Any, TypedDict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
warnings.filterwarnings("ignore")
try: from langgraph.graph import END, StateGraph
except ImportError: sys.exit("LangGraph is missing. Run: pip install langgraph")
R = Path(__file__).resolve().parents[1]; PROC, PRIV, MOD, OUT = R/"data"/"processed", R/"experiments"/"redo_v2", R/"models_v2", R/"SAFE_TO_SHARE_V2"; L = []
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



# ---- models
B = pickle.load(open(MOD/"bundle_48h.pkl", "rb")); F = B["features"]; NF = len(F)
NM = ["heart rate", "systolic BP", "diastolic BP", "mean BP", "respiratory rate", "SpO2", "temperature", "NT-proBNP", "creatinine", "sodium", "potassium", "haemoglobin", "lactate", "white blood cells", "loop diuretic", "beta-blocker", "ACE inhibitor", "ARB", "ARNI", "MRA", "SGLT2 inhibitor"]; IX = [NM.index(f) for f in F]
class GRU(nn.Module):
    def __init__(s):
        super().__init__(); s.input_norm = nn.LayerNorm(NF); s.gru = nn.GRU(NF, 64, 2, batch_first=True, dropout=.3); s.classifier = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.3), nn.Linear(32, 1))
    def forward(s, x): return s.classifier(s.gru(s.input_norm(x))[0][:, -1]).squeeze(1)
NET = GRU(); NET.load_state_dict(torch.load(MOD/"gru_48h.pt", map_location="cpu")); NET.eval()
def cal(q, p): return B["calibrators"][q].predict_proba(np.atleast_1d(p).reshape(-1, 1))[:, 1]
def gru(z):
    with torch.no_grad(): return torch.sigmoid(NET(torch.tensor(B["scaler"].transform(z.reshape(-1, NF)).reshape(z.shape), dtype=torch.float32))).numpy().astype(float)
def flat(x): return B["flat_scaler"].transform(np.concatenate([x.mean(0), x.std(0), x.min(0), x.max(0), x[-1], x[0], x[-1]-x[0]])[None])


class State(TypedDict, total=False):
    tensor: Any; subtype: str; gru_risk: float; risk: float; category: str
    score: Any; missing: list; best_drug: str; benefit: float; rule: int; decision: str


def twin_agent(s):
    if s.get("tensor") is None: return dict(risk=None)
    x = s["tensor"][:, IX]; a = gru(x[None])[0]; b = float(B["xgb"].predict_proba(flat(x))[0, 1]); w = B["weight"]; e = float(cal("ENS", w*a+(1-w)*b)[0])
    return dict(gru_risk=float(cal("GRU", a)[0]), risk=e, category="low" if e < .2 else "moderate" if e < .4 else "high" if e < .6 else "very high")


def guideline_agent(s):
    if s["risk"] is None or s["subtype"] not in ("HFrEF", "HFmrEF"): return dict(score=None, missing=[])
    on = s["tensor"][:, 14:21].max(0) > 0; c = {"ACE inhibitor, ARB, or ARNI": on[2:5].any(), "beta-blocker": on[1], "MRA": on[5]}
    return dict(score=100*sum(c.values())/3, missing=[k for k, v in c.items() if not v])


def counterfactual_agent(s):
    if s["risk"] is None: return dict(best_drug="", benefit=0.)
    on = s["tensor"][:, 14:21].max(0) > 0; x = s["tensor"][:, IX]; D = []; Z = []
    for d in ("loop diuretic", "beta-blocker", "ACE inhibitor", "ARB", "MRA"):
        if d not in F or (on[2:5].any() if d in ("ACE inhibitor", "ARB") else on[NM.index(d)-14]): continue
        z = x.copy(); z[:, F.index(d)] = 1; D.append(d); Z.append(z)
    if not D: return dict(best_drug="", benefit=0.)
    v = s["gru_risk"]-cal("GRU", gru(np.stack(Z))); i = int(np.argmax(v)); return dict(best_drug=D[i], benefit=float(v[i]))


def safety_agent(s):
    r, b, c = s["risk"], s["benefit"], s["score"]
    k = 1 if r is None else 2 if .35 < r < .65 else 3 if b < .02 else 4 if r > .5 and c is not None and c > 60 and b < .05 else 0
    return dict(rule=k, decision=f"withheld (Rule {k})" if k else f"for clinician review: {s['best_drug']}")


g = StateGraph(State); N = [("twin_agent", twin_agent), ("guideline_agent", guideline_agent), ("counterfactual_agent", counterfactual_agent), ("safety_agent", safety_agent)]
for n, f in N: g.add_node(n, f)
g.set_entry_point(N[0][0])
for (a, _), (b, _) in zip(N, N[1:]): g.add_edge(a, b)
g.add_edge(N[-1][0], END); APP = g.compile(); torch.set_num_threads(1)

assert APP.invoke(dict(tensor=None, subtype="HFrEF"))["rule"] == 1, "Rule 1 check failed"
t0, S = time.time(), []
for i, (x, s) in enumerate(zip(X, t.subtype.astype(str)), 1):
    S.append(APP.invoke(dict(tensor=x, subtype=s)))
    if i % 200 == 0 or i == len(X): print(f"  {i}/{len(X)} patients", flush=True)
risk = np.array([s["risk"] for s in S]); rule = np.array([s["rule"] for s in S]); dt = 1000*(time.time()-t0)/len(S)
gap = max(np.abs(risk-P["ENS"]).max(), np.abs(np.array([s["gru_risk"] for s in S])-P["GRU"]).max()); log(f"Largest difference from the risks in train_and_evaluate.py: {gap:.1e}", "(match)" if gap < 1e-3 else "(DOES NOT MATCH)")
log(f"Four agents, n={len(S):,}: Rule 1 {n_(int((rule == 1).sum()))}; Rule 2 {n_(int((rule == 2).sum()))}; Rule 3 {n_(int((rule == 3).sum()))}; Rule 4 {n_(int((rule == 4).sum()))}; recommendation issued {n_(int((rule == 0).sum()))} ({100*(rule == 0).mean():.1f}%)")
ref = OUT/"rule_summary.txt"
if ref.exists():
    m = re.search(r"Rule 2 uncertain risk ([\d,<]+); Rule 3 benefit under 2 points ([\d,<]+); Rule 4 disagreement ([\d,<]+); recommendation issued ([\d,<]+)", ref.read_text(encoding="utf8"))
    if m: log("Same as guideline_checklist.py:", "yes" if [n_(int((rule == k).sum())) for k in (2, 3, 4, 0)] == list(m.groups()) else "NO")
log(f"Mean time per patient: {dt:.0f} ms")
(OUT/"agents_summary.txt").write_text("\n".join(L), encoding="utf8"); print("\nSaved to SAFE_TO_SHARE_V2/agents_summary.txt")
