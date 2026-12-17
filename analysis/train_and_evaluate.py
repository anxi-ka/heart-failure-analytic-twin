"""HF Analytic Twin: training and evaluation. Needs the MIMIC-IV files prepared by src/cohort.

    python analysis/train_and_evaluate.py

  * patients, not admissions, are split, so nobody is in both training and test data
  * main result: prediction at 48 hours, using only the first 48 hours, in patients still in the ICU then
  * secondary results: prediction at 24 hours, and from the whole stay
  * drugs that the training data hardly contain are removed from the models and the simulator
  * every model is trained on training data only and calibrated on validation data
Models go to models_v2/ and per-patient arrays to experiments/redo_v2/. Both are derived from credentialed
data and must stay private. Figures and group totals go to SAFE_TO_SHARE_V2/.
"""
import json, pickle, sys, time, warnings
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP, brier_score_loss, precision_recall_curve, roc_auc_score as AUC, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
R = Path(__file__).resolve().parents[1]
WIN, PROC = R/"data"/"processed"/"windows", R/"data"/"processed"
MOD, PRIV, OUT = R/"models_v2", R/"experiments"/"redo_v2", R/"SAFE_TO_SHARE_V2"
for p in (MOD, PRIV, OUT): p.mkdir(parents=True, exist_ok=True)
SEED, NBOOT = 42, 2000
ALL = ["heart rate", "systolic BP", "diastolic BP", "mean BP", "respiratory rate", "SpO2", "temperature", "NT-proBNP",
       "creatinine", "sodium", "potassium", "haemoglobin", "lactate", "white blood cells",
       "loop diuretic", "beta-blocker", "ACE inhibitor", "ARB", "ARNI", "MRA", "SGLT2 inhibitor"]
DRUGS = ALL[14:]
RES, LINES, T0 = {}, [], time.time()


def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LINES.append(s)


def head(s): log(f"\n== {s}   [{(time.time()-T0)/60:.1f} min]")
def n_(k): return "<10" if 0 < k < 10 else f"{k:,}"


# ---------------------------------------------------------------- data
head("Loading")
coh = pd.read_csv(PROC/"cohort_labeled.csv"); raw_n = len(coh)
coh = coh[coh.primary_cohort == 1].drop_duplicates("stay_id").set_index("stay_id")
ten = {}
for f in sorted(WIN.glob("batch_*.npz")):
    if "missing" in f.name: continue
    with np.load(f) as z:
        for k in z.files: ten[int(k)] = z[k].astype(np.float32)
ids = [s for s in coh.index if s in ten]; coh = coh.loc[ids]
X0 = [ten[s] for s in ids]; Y0 = coh.mort_30d.astype(int).values; SUB = coh.subject_id.values
LOS = coh.los.values; TYPE = coh.subtype.astype(str).values
log(f"HF ICU admissions {raw_n:,}; with usable EF {len(ids):,}, from {len(set(SUB)):,} patients")
if "label_confidence" in coh: log("EF label confidence:", dict(coh.label_confidence.value_counts()))
log("RAG input check: medication columns in cohort_labeled.csv =", [c for c in coh.columns if c.startswith("med_")] or "NONE")

# patient-level split, shared by every analysis
sy = pd.Series(Y0).groupby(SUB).max(); u = sy.index.values
a, te_s = train_test_split(u, test_size=.15, stratify=sy.values, random_state=SEED)
tr_s, va_s = train_test_split(a, test_size=.15/.85, stratify=sy.loc[a].values, random_state=SEED)
SPLIT = np.where(np.isin(SUB, te_s), 2, np.where(np.isin(SUB, va_s), 1, 0))

# drop drugs almost absent from training data
used = np.array([[x[:, 14+j].max() > 0 for j in range(7)] for x in X0])
share = used[SPLIT == 0].mean(0)
KEEP = list(range(14)) + [14+j for j in range(7) if share[j] >= .01]
FEAT = [ALL[i] for i in KEEP]; NF = len(KEEP)
log("Share of training admissions on each drug:", ", ".join(f"{d} {100*s:.1f}%" for d, s in zip(DRUGS, share)))
log("Removed from the models:", [ALL[i] for i in range(21) if i not in KEEP] or "none")
X0 = [x[:, KEEP] for x in X0]


# ---------------------------------------------------------------- models
class GRU(nn.Module):
    def __init__(s):
        super().__init__(); s.input_norm = nn.LayerNorm(NF)
        s.gru = nn.GRU(NF, 64, 2, batch_first=True, dropout=.3)
        s.classifier = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.3), nn.Linear(32, 1))
    def forward(s, x, n):
        h, _ = s.gru(s.input_norm(x)); return s.classifier(h[torch.arange(len(x)), n-1]).squeeze(1)


class Block(nn.Module):
    def __init__(s, i, o, d):
        super().__init__(); s.p = nn.ConstantPad1d((2*d, 0), 0.)
        s.c1, s.c2 = nn.Conv1d(i, o, 3, dilation=d), nn.Conv1d(o, o, 3, dilation=d)
        s.b1, s.b2, s.d, s.r = nn.BatchNorm1d(o), nn.BatchNorm1d(o), nn.Dropout(.2), nn.Conv1d(i, o, 1) if i != o else nn.Identity()
    def forward(s, x):
        h = s.d(torch.relu(s.b1(s.c1(s.p(x))))); h = s.d(torch.relu(s.b2(s.c2(s.p(h))))); return torch.relu(h+s.r(x))


class TCN(nn.Module):
    def __init__(s):
        super().__init__(); s.net = nn.Sequential(Block(NF, 64, 1), Block(64, 64, 2), Block(64, 64, 4), Block(64, 64, 8))
        s.classifier = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.2), nn.Linear(32, 1))
    def forward(s, x, n):
        h = s.net(x.transpose(1, 2)).transpose(1, 2); return s.classifier(h[torch.arange(len(x)), n-1]).squeeze(1)


def pad(xs, sc):
    n = np.array([len(x) for x in xs]); P = np.zeros((len(xs), n.max(), NF), np.float32)
    for i, x in enumerate(xs): P[i, :len(x)] = sc.transform(x)
    return torch.from_numpy(P), torch.from_numpy(n)


def prob(m, P, n):
    m.eval()
    with torch.no_grad(): return np.concatenate([torch.sigmoid(m(P[i:i+512], n[i:i+512])).numpy() for i in range(0, len(P), 512)]).astype(float)


def fit_net(cls, D, seed=SEED, name=""):
    torch.manual_seed(seed); rng = np.random.default_rng(seed); m = cls()
    (P, n), (Pv, nv) = D["Ptr"], D["Pva"]; y = torch.tensor(D["ytr"], dtype=torch.float32)
    w = torch.tensor([(1-D["ytr"].mean())/D["ytr"].mean()], dtype=torch.float32); L = nn.BCEWithLogitsLoss(pos_weight=w)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=.5, patience=5)
    best, state, bad = 0, None, 0
    for ep in range(1, 51):
        m.train(); o = rng.permutation(len(y))
        for i in range(0, len(o), 64):
            b = torch.from_numpy(o[i:i+64])
            if len(b) < 2: continue
            k = int(n[b].max()); opt.zero_grad(); l = L(m(P[b, :k], n[b]), y[b]); l.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
        v = AUC(D["yva"], prob(m, Pv, nv)); sch.step(v)
        if v > best: best, bad, state, be = v, 0, {k: t.clone() for k, t in m.state_dict().items()}, ep
        else: bad += 1
        if bad >= 10: break
    m.load_state_dict(state); m.eval(); log(f"  {name}: best validation AUC {best:.3f} at epoch {be} of {ep}"); return m


def flat(xs): return np.stack([np.concatenate([x.mean(0), x.std(0), x.min(0), x.max(0), x[-1], x[0], x[-1]-x[0]]) for x in xs])


def fit_xgb(A, y, B, yv, seed=SEED):
    m = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=.05, subsample=.8, colsample_bytree=.8, eval_metric="auc",
                          scale_pos_weight=(y == 0).sum()/(y == 1).sum(), early_stopping_rounds=20, random_state=seed)
    m.fit(A, y, eval_set=[(B, yv)], verbose=False); return m


def platt(pv, yv): return LogisticRegression(max_iter=1000).fit(pv.reshape(-1, 1), yv)
def cal(c, p): return c.predict_proba(np.asarray(p).reshape(-1, 1))[:, 1]


def ece(y, p):
    k = np.clip((p*10).astype(int), 0, 9); return sum((k == b).mean()*abs(y[k == b].mean()-p[k == b].mean()) for b in range(10) if (k == b).any())


def p100(y, p): return y[np.argsort(-p, kind="stable")[:100]].mean()
MET = {"AUC": AUC, "AUPRC": AP, "Brier": brier_score_loss, "ECE": ece, "P100": p100}


def boot_index(sub, seed=SEED, B=NBOOT):
    g = [np.flatnonzero(sub == s) for s in np.unique(sub)]; r = np.random.default_rng(seed)
    for _ in range(B): yield np.concatenate([g[i] for i in r.integers(0, len(g), len(g))])


def ci(y, p, sub, keys=MET):
    V = {k: [] for k in keys}
    for i in boot_index(sub):
        if 0 < y[i].sum() < len(i):
            for k in keys: V[k].append(MET[k](y[i], p[i]))
    return {k: (float(MET[k](y, p)), *map(float, np.percentile(V[k], [2.5, 97.5]))) for k in keys}


def delong(y, a, b):
    o = np.argsort(-y, kind="stable"); m = int(y.sum()); n = len(y)-m; S = np.vstack([a, b])[:, o]
    mr = lambda v: stats.rankdata(v); tx = np.array([mr(s[:m]) for s in S]); ty = np.array([mr(s[m:]) for s in S]); tz = np.array([mr(s) for s in S])
    au = tz[:, :m].sum(1)/m/n-(m+1)/2/n; c = np.cov((tz[:, :m]-tx)/n)/m+np.cov(1-(tz[:, m:]-ty)/m)/n
    v = c[0, 0]+c[1, 1]-2*c[0, 1]; return 1. if v <= 0 else float(2*stats.norm.sf(abs((au[0]-au[1])/np.sqrt(v))))


# ---------------------------------------------------------------- one analysis
def analyse(tag, steps, minlos, full):
    head(f"{tag}: training"); k = np.flatnonzero(LOS >= minlos); xs = [X0[i][:steps] for i in k]; sp, y, sub = SPLIT[k], Y0[k], SUB[k]
    assert not (set(sub[sp == 2]) & set(sub[sp < 2])) and not (set(sub[sp == 1]) & set(sub[sp == 0]))
    I = {n: np.flatnonzero(sp == j) for j, n in enumerate(("tr", "va", "te"))}; pick = lambda n: [xs[i] for i in I[n]]
    sc = StandardScaler().fit(np.vstack(pick("tr"))); D = {"P"+n: pad(pick(n), sc) for n in I}; D.update({"y"+n: y[I[n]] for n in I})
    log(f"  admissions {len(k):,} from {len(set(sub)):,} patients, events {y.sum():,} ({100*y.mean():.1f}%); train/validation/test {len(I['tr']):,}/{len(I['va']):,}/{len(I['te']):,}; windows/stay mean {np.mean([len(x) for x in xs]):.1f}")
    F = {n: flat(pick(n)) for n in I}; fs = StandardScaler().fit(F["tr"]); F = {n: fs.transform(v) for n, v in F.items()}
    raw, mods = {}, {}
    m = LogisticRegression(max_iter=3000, class_weight="balanced", random_state=SEED).fit(F["tr"], D["ytr"]); raw["LR"] = [m.predict_proba(F[n])[:, 1] for n in ("va", "te")]; mods["lr"] = m
    m = fit_xgb(F["tr"], D["ytr"], F["va"], D["yva"]); raw["XGB"] = [m.predict_proba(F[n])[:, 1].astype(float) for n in ("va", "te")]; mods["xgb"] = m
    g = fit_net(GRU, D, name="GRU"); raw["GRU"] = [prob(g, *D[n]) for n in ("Pva", "Pte")]
    if full:
        t = fit_net(TCN, D, name="TCN"); raw["TCN"] = [prob(t, *D[n]) for n in ("Pva", "Pte")]; torch.save(t.state_dict(), MOD/f"tcn_{tag}.pt")
    W = np.round(np.arange(0, 1.01, .05), 2); va_auc = [AUC(D["yva"], w*raw["GRU"][0]+(1-w)*raw["XGB"][0]) for w in W]; w = float(W[int(np.argmax(va_auc))])
    raw["ENS"] = [w*raw["GRU"][j]+(1-w)*raw["XGB"][j] for j in (0, 1)]; C = {q: platt(v[0], D["yva"]) for q, v in raw.items()}; P = {q: cal(C[q], v[1]) for q, v in raw.items()}
    log(f"  ensemble weight chosen on validation data: GRU {w:.2f}, XGBoost {1-w:.2f}")
    torch.save(g.state_dict(), MOD/f"gru_{tag}.pt"); pickle.dump(dict(scaler=sc, flat_scaler=fs, calibrators=C, weight=w, features=FEAT, xgb=mods["xgb"], lr=mods["lr"]), open(MOD/f"bundle_{tag}.pkl", "wb"))
    yt, st = D["yte"], sub[I["te"]]; np.savez(PRIV/f"pred_{tag}.npz", y=yt, subject=st, **P)
    return dict(tag=tag, y=yt, sub=st, P=P, I=I, k=k, D=D, F=F, g=g, sc=sc, fs=fs, C=C, w=w, W=W, va_auc=va_auc, xs=xs, xgbm=mods["xgb"], type=TYPE[k][I["te"]], row=k[I["te"]])


NAME = {"LR": "Logistic regression", "XGB": "XGBoost", "TCN": "TCN", "GRU": "GRU", "ENS": "Ensemble"}
COL = {"LR": "#7F8C8D", "XGB": "#E08E0B", "TCN": "#8E44AD", "GRU": "#1E8449", "ENS": "#2471A3"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def save(f, n): f.tight_layout(); f.savefig(OUT/f"{n}.png", dpi=300, facecolor="white"); plt.close(f)


M = analyse("48h", 8, 2.0, True); y, sub, P = M["y"], M["sub"], M["P"]

# ---------------------------------------------------------------- cohort table
head("Cohort table (48-hour cohort, measurements from the first 48 hours)")
k = M["k"]; yk = Y0[k]; c = coh.iloc[k]
def cont(n, v):
    v = np.asarray(v, float); q = lambda z: "{:.1f} [{:.1f}-{:.1f}]".format(*np.nanpercentile(z, [50, 25, 75])); a, b = v[yk == 0], v[yk == 1]
    log(f"  {n}: all {q(v)}; survived {q(a)}; died {q(b)}; p={stats.mannwhitneyu(a[~np.isnan(a)], b[~np.isnan(b)]).pvalue:.3g}; not measured {100*np.isnan(v).mean():.1f}% (survived {100*np.isnan(a).mean():.1f}%, died {100*np.isnan(b).mean():.1f}%)")
def cat(n, v):
    v = np.asarray(v, bool); t = [[(v & (yk == j)).sum(), (~v & (yk == j)).sum()] for j in (0, 1)]
    log(f"  {n}: {v.sum():,} ({100*v.mean():.1f}%); survived {100*v[yk == 0].mean():.1f}%; died {100*v[yk == 1].mean():.1f}%; p={stats.chi2_contingency(t)[1]:.3g}")
cont("Age", c.age_at_adm); cont("ICU stay, days", c.los)
if "gender" in c: cat("Female", c.gender == "F")
for s in ("HFrEF", "HFmrEF", "HFpEF"): cat(s, c.subtype == s)
mean48 = np.array([[np.nan if not (x[:, j] > 0).any() else x[x[:, j] > 0, j].mean() for j in range(14)] for x in M["xs"]])
for j in range(14): cont(ALL[j], mean48[:, j])
on = np.array([[x[:, j].max() > 0 for j in range(14, NF)] for x in M["xs"]])
for j, d in enumerate(FEAT[14:]): cat(d, on[:, j])
for s in ("HFrEF", "HFmrEF", "HFpEF"): log(f"  Drugs in {s}: "+", ".join(f"{d} {100*on[c.subtype.values == s, j].mean():.1f}%" for j, d in enumerate(FEAT[14:])))
r = pd.DataFrame(mean48, columns=ALL[:14]).corr("spearman"); log("  Spearman:", ", ".join(f"{a} vs {b} {r.loc[a, b]:.2f}" for a, b in (("systolic BP", "diastolic BP"), ("systolic BP", "mean BP"), ("heart rate", "systolic BP"), ("NT-proBNP", "creatinine"), ("NT-proBNP", "haemoglobin"))))
if "in_hosp_death" in c: log(f"  Events: in hospital {int(c.in_hosp_death.sum()):,}; after discharge, within 30 days {int(yk.sum()-c.in_hosp_death.sum()):,}")

# ---------------------------------------------------------------- performance
head("Test performance, 48 hours (95% CI: 2,000 patient-level bootstrap samples)")
keep = lambda p: ~((p > .35) & (p < .65)); ROW = [(NAME[q], P[q], np.ones(len(y), bool)) for q in ("LR", "XGB", "TCN", "GRU", "ENS")]+[("GRU + uncertainty veto", P["GRU"], keep(P["GRU"])), ("Ensemble + uncertainty veto", P["ENS"], keep(P["ENS"]))]
RES["perf"] = {}
for n, p, m in ROW:
    z = ci(y[m], p[m], sub[m]); RES["perf"][n] = dict(n=int(m.sum()), coverage=float(m.mean()), **z)
    log(f"  {n:<28} n={m.sum():,} ({100*m.mean():.1f}%) "+"  ".join(f"{q} {v[0]:.3f} ({v[1]:.3f}-{v[2]:.3f})" for q, v in z.items()))
head("Paired differences"); RES["pairs"] = {}; mv = keep(P["ENS"]); mg = keep(P["GRU"])
for n, a, b, m in (("XGBoost - GRU", "XGB", "GRU", None), ("Ensemble - GRU", "ENS", "GRU", None), ("Ensemble - XGBoost", "ENS", "XGB", None), ("Ensemble - logistic regression", "ENS", "LR", None),
                   ("XGBoost - logistic regression", "XGB", "LR", None), ("GRU - TCN", "GRU", "TCN", None), ("Ensemble - XGBoost, ensemble-approved subset", "ENS", "XGB", mv)):
    m = np.ones(len(y), bool) if m is None else m; yy, A, B = y[m], P[a][m], P[b][m]; V = {q: [] for q in ("AUC", "AUPRC", "ECE", "P100")}
    for i in boot_index(sub[m]):
        if 0 < yy[i].sum() < len(i):
            for q in V: V[q].append(MET[q](yy[i], A[i])-MET[q](yy[i], B[i]))
    z = {q: (float(MET[q](yy, A)-MET[q](yy, B)), *map(float, np.percentile(v, [2.5, 97.5]))) for q, v in V.items()}; pv = delong(yy, A, B); RES["pairs"][n] = dict(p=pv, n=int(m.sum()), **z)
    log(f"  {n}: DeLong p={pv:.4f}; "+"; ".join(f"{q} {v[0]:+.3f} ({v[1]:+.3f} to {v[2]:+.3f})" for q, v in z.items()))
head("Subgroups, ensemble AUC"); fem = (coh.gender.values[M["row"]] == "F") if "gender" in coh else None
for n, m in [(s, M["type"] == s) for s in ("HFrEF", "HFmrEF", "HFpEF")]+([("Female", fem), ("Male", ~fem)] if fem is not None else []):
    if m.sum() > 50 and 9 < y[m].sum() < m.sum(): z = ci(y[m], P["ENS"][m], sub[m], ("AUC", "ECE")); log(f"  {n}: n={m.sum():,}, events {y[m].sum():,}, AUC {z['AUC'][0]:.3f} ({z['AUC'][1]:.3f}-{z['AUC'][2]:.3f}), ECE {z['ECE'][0]:.3f}")

# ---------------------------------------------------------------- simulation
head("Treatment simulation (48-hour GRU, calibrated risk, test patients)")
xt = [M["xs"][i] for i in M["I"]["te"]]; tr_on = on[M["I"]["tr"]]; te_on = on[M["I"]["te"]]; ix = {d: FEAT.index(d) for d in FEAT[14:]}; cid = {d: j for j, d in enumerate(FEAT[14:])}
elig = [d for d in FEAT[14:] if tr_on[:, cid[d]].sum() >= 200 and tr_on[:, cid[d]].mean() >= .03]
log("  Drugs with enough data (at least 200 and 3% of training admissions):", ", ".join(f"{d} ({tr_on[:, cid[d]].sum():,})" for d in elig))
log("  Not simulated:", [d for d in DRUGS if d not in elig])
risk = lambda xs: cal(M["C"]["GRU"], prob(M["g"], *pad(xs, M["sc"]))); base = risk(xt); RES["sim"] = {}; RED = {}
RAS = [d for d in ("ACE inhibitor", "ARB", "ARNI") if d in cid]
def sim(sets, m):
    out = np.full(len(xt), np.nan); q = np.flatnonzero(m); zs = []
    for i in q:
        z = xt[i].copy()
        for d, v in sets.items(): z[:, ix[d]] = v
        zs.append(z)
    if len(q): out[q] = base[q]-risk(zs)
    return out
def show(n, d):
    m = ~np.isnan(d)
    if m.sum() < 30: return log(f"  {n}: too few patients")
    V = [np.mean(d[m][i]) for i in boot_index(sub[m], B=1000)]; lo, hi = np.percentile(V, [2.5, 97.5]); per = {}
    for s in ("HFrEF", "HFmrEF", "HFpEF"):
        q = m & (M["type"] == s); per[s] = float(100*d[q].mean()) if q.sum() >= 10 else None
    RES["sim"][n] = dict(n=int(m.sum()), mean=float(100*d[m].mean()), lo=float(100*lo), hi=float(100*hi), **per)
    log(f"  {n}: n={m.sum():,}, mean change in risk {-100*d[m].mean():+.2f} points ({-100*hi:+.2f} to {-100*lo:+.2f}); "+", ".join(f"{s} {-v:+.2f}" for s, v in per.items() if v is not None)+f"; risk falls in {100*(d[m] > 0).mean():.0f}%")
for d in elig:
    free = ~te_on[:, cid[d]] if d not in RAS else ~te_on[:, [cid[q] for q in RAS]].any(1); RED["Add "+d] = sim({d: 1.}, free); show("Add "+d, RED["Add "+d])
for d in ("loop diuretic", "beta-blocker"):
    if d in elig: show("Stop "+d, sim({d: 0.}, te_on[:, cid[d]]))
combo = [d for d in ("beta-blocker", "ACE inhibitor", "MRA") if d in elig]
if len(combo) > 1: show("Combination: "+" + ".join(combo), sim({d: 1. for d in combo}, ~te_on[:, [cid[d] for d in combo]].all(1)))
best = np.nanmax(np.column_stack([np.where(np.isnan(v), -np.inf, v) for v in RED.values()]), axis=1); best[~np.isfinite(best)] = 0
log(f"  Mean risk before {100*base.mean():.1f}%; best single addition lowers it by {100*best.mean():.2f} points on average")

head("Four safety rules on the test set (calibrated ensemble risk)"); e = P["ENS"]; comp = np.full(len(y), np.nan)  # the checklist score is added by guideline_checklist.py
try:
    gs = pd.read_csv(PROC/"guideline_scores.csv"); gs = gs[gs.compliance_score >= 0].drop_duplicates("stay_id").set_index("stay_id").compliance_score; comp = gs.reindex(np.array(ids)[M["row"]]).values.astype(float)
except Exception as err: log("  guideline scores not read:", err)
r2 = ~keep(e); r3 = ~r2 & (best < .02); r4 = ~r2 & ~r3 & (e > .5) & (comp > 60) & (best < .05); okay = ~(r2 | r3 | r4)
log(f"  n={len(y):,}; Rule 1 missing data 0; Rule 2 uncertain risk {n_(int(r2.sum()))}; Rule 3 benefit under 2 points {n_(int(r3.sum()))}; Rule 4 disagreement {n_(int(r4.sum()))}; recommendation issued {n_(int(okay.sum()))} ({100*okay.mean():.1f}%); compliance score available for {n_(int((~np.isnan(comp)).sum()))}")
RES["rules"] = dict(n=len(y), issued=float(okay.mean()), r2=float(r2.mean()), r3=float(r3.mean()))

# ---------------------------------------------------------------- explanations
head("Feature importance"); bo = M["xgbm"].get_booster(); fn = [f"{s} {f}" for s in ("Mean", "SD", "Minimum", "Maximum", "Last", "First", "Trend") for f in FEAT]
imp = M["xgbm"].feature_importances_; o = np.argsort(-imp)[:20]; log("  Gain:", "; ".join(f"{fn[i]} {imp[i]:.4f}" for i in o))
sv = np.abs(bo.predict(xgb.DMatrix(M["F"]["te"]), pred_contribs=True)[:, :-1]).mean(0); s = np.argsort(-sv)[:20]; log("  Mean |SHAP|:", "; ".join(f"{fn[i]} {sv[i]:.3f}" for i in s))

# ---------------------------------------------------------------- figures
f, ax = plt.subplots(1, 2, figsize=(9, 4))
for q in ("GRU", "XGB", "ENS"): a, b, _ = roc_curve(y, P[q]); ax[0].plot(a, b, color=COL[q], label=f"{NAME[q]} (AUC={AUC(y, P[q]):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set(xlabel="False positive rate", ylabel="True positive rate"); ax[0].legend(fontsize=9)
ax[1].plot(M["W"], M["va_auc"], marker="o", ms=4, color=COL["ENS"]); ax[1].axvline(M["w"], color="#C0392B", ls="--", label=f"Selected weight = {M['w']:.2f}"); ax[1].set(xlabel="GRU weight (XGBoost weight = 1 − w)", ylabel="Validation AUC"); ax[1].legend(fontsize=9); save(f, "fig_ensemble")
f, ax = plt.subplots(figsize=(7.5, 5.6)); ax.barh([fn[i] for i in s][::-1], sv[s][::-1], color="#2471A3"); ax.set_xlabel("Mean absolute SHAP value (test set)"); save(f, "fig_features")
for kind, fnc, n in (("roc", roc_curve, "fig_roc"), ("pr", precision_recall_curve, "fig_pr")):
    f, ax = plt.subplots(figsize=(6.2, 5.2))
    for q in ("LR", "XGB", "TCN", "GRU", "ENS"):
        a, b, _ = fnc(y, P[q]); u, v = (a, b) if kind == "roc" else (b, a); ax.plot(u, v, color=COL[q], lw=1.5, label=f"{NAME[q]} ({'AUC' if kind == 'roc' else 'AUPRC'}={(AUC if kind == 'roc' else AP)(y, P[q]):.3f})")
    if kind == "roc": ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.set(xlabel="False positive rate", ylabel="True positive rate")
    else: ax.axhline(y.mean(), color="k", ls="--", lw=.8); ax.set(xlabel="Recall", ylabel="Precision")
    ax.legend(fontsize=9); save(f, n)
f, ax = plt.subplots(figsize=(6.2, 5.2)); ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
for q in ("LR", "XGB", "TCN", "GRU", "ENS"):
    b = np.clip((P[q]*10).astype(int), 0, 9); t = [(P[q][b == j].mean(), y[b == j].mean()) for j in range(10) if (b == j).sum() >= 10]; ax.plot(*zip(*t), marker="o", ms=4, color=COL[q], label=f"{NAME[q]} (ECE={ece(y, P[q]):.3f})")
ax.set(xlabel="Mean predicted probability", ylabel="Observed event rate"); ax.legend(fontsize=9); save(f, "fig_calibration")
f, ax = plt.subplots(figsize=(7.8, 4.2)); N = list(RES["perf"])[::-1]
for j, n in enumerate(N): v = RES["perf"][n]["AUC"]; ax.errorbar(v[0], j, xerr=[[v[0]-v[1]], [v[2]-v[0]]], fmt="o", capsize=4, color="#2471A3" if "veto" not in n else "#C0392B"); ax.text(v[2]+.003, j, f"{v[0]:.3f}", va="center", fontsize=9)
ax.set_yticks(range(len(N)), N); ax.set_xlabel("AUC-ROC (95% CI)"); ax.grid(alpha=.3, axis="x"); save(f, "fig_auc")
f, ax = plt.subplots(1, 2, figsize=(9, 4))
for q in ("XGB", "GRU", "ENS"):
    o = np.argsort(-np.abs(P[q]-.5)); A = []
    for fr in np.linspace(1, .2, 33):
        i = o[:int(round(fr*len(y)))]
        if 9 < y[i].sum() < len(i): A.append((100*fr, AUC(y[i], P[q][i]), AP(y[i], P[q][i])))
    A = np.array(A); ax[0].plot(A[:, 0], A[:, 1], marker=".", color=COL[q], label=NAME[q]); ax[1].plot(A[:, 0], A[:, 2], marker=".", color=COL[q], label=NAME[q])
for a, fx, l in ((ax[0], AUC, "AUC-ROC"), (ax[1], AP, "AUPRC")): a.scatter([100*mv.mean()], [fx(y[mv], e[mv])], marker="*", s=90, color="k", zorder=5, label="Ensemble + veto"); a.set(xlabel="Coverage (%)", ylabel=l); a.invert_xaxis(); a.legend(fontsize=8); a.grid(alpha=.3)
save(f, "fig_coverage")
f, ax = plt.subplots(figsize=(7.8, 4)); N = list(RES["pairs"])[::-1]
for j, n in enumerate(N): v, pv = RES["pairs"][n]["AUC"], RES["pairs"][n]["p"]; ax.errorbar(v[0], j, xerr=[[v[0]-v[1]], [v[2]-v[0]]], fmt="o", capsize=4, color="#1E8449" if pv < .05 else "#7F8C8D"); ax.text(v[2]+.002, j, "p<0.001" if pv < .001 else f"p={pv:.3f}", va="center", fontsize=9)
ax.axvline(0, color="k", lw=.8); ax.set_yticks(range(len(N)), [n.replace(", ", ",\n") for n in N]); ax.set_xlabel("Difference in AUC-ROC (95% CI)"); ax.margins(x=.15); save(f, "fig_pairs")
f, ax = plt.subplots(figsize=(7.8, 4.2)); N = list(RES["sim"])[::-1]
for j, n in enumerate(N): v = RES["sim"][n]; ax.errorbar(-v["mean"], j, xerr=[[v["hi"]-v["mean"]], [v["mean"]-v["lo"]]], fmt="o", capsize=4, color="#A84C08")
ax.axvline(0, color="k", lw=.8); ax.set_yticks(range(len(N)), N); ax.set_xlabel("Mean change in predicted risk, percentage points (95% CI)\n← lower risk          higher risk →"); save(f, "fig_simulation")

# ---------------------------------------------------------------- sensitivity
S = {"48 h": {q: ci(y, P[q], sub, ("AUC", "AUPRC", "ECE")) for q in ("XGB", "GRU", "ENS")}}
for tag, st, l in (("24h", 4, "24 h"), ("whole", 99, "whole stay")):
    Z = analyse(tag, st, 0, False); S[l] = {q: ci(Z["y"], Z["P"][q], Z["sub"], ("AUC", "AUPRC", "ECE")) for q in ("LR", "XGB", "GRU", "ENS")}
    for q, v in S[l].items(): log(f"  {l}, {NAME[q]}: "+"  ".join(f"{m} {t[0]:.3f} ({t[1]:.3f}-{t[2]:.3f})" for m, t in v.items()))
RES["time"] = S; f, ax = plt.subplots(figsize=(6.2, 4.2)); L = ["24 h", "48 h", "whole stay"]
for d, q in enumerate(("XGB", "GRU", "ENS")): v = np.array([S[l][q]["AUC"] for l in L]); ax.errorbar(np.arange(3)+.07*(d-1), v[:, 0], yerr=[v[:, 0]-v[:, 1], v[:, 2]-v[:, 0]], fmt="o-", capsize=4, color=COL[q], label=NAME[q])
ax.set_xticks(range(3), ["First 24 h", "First 48 h", "Whole stay"]); ax.set_ylabel("AUC-ROC (95% CI)"); ax.legend(); ax.grid(alpha=.3, axis="y"); save(f, "fig_time")
head("Stability over 10 other patient-level splits (48 hours, XGBoost)"); G = flat(M["xs"]); sk, yk2 = SUB[k], Y0[k]; ys = pd.Series(yk2).groupby(sk).max(); A = []
for sd in range(10):
    a, t = train_test_split(ys.index.values, test_size=.15, stratify=ys.values, random_state=sd); a, v = train_test_split(a, test_size=.15/.85, stratify=ys.loc[a].values, random_state=sd)
    i, j, h = (np.isin(sk, q) for q in (a, v, t)); z = fit_xgb(G[i], yk2[i], G[j], yk2[j], sd); A.append(AUC(yk2[h], z.predict_proba(G[h])[:, 1]))
log(f"  AUC mean {np.mean(A):.3f}, SD {np.std(A, ddof=1):.3f}, range {min(A):.3f}-{max(A):.3f}")
head("Finished"); json.dump(RES, open(OUT/"results.json", "w"), indent=1); (OUT/"summary.txt").write_text("\n".join(LINES), encoding="utf8")
print(f"\nDone. Results and figures are in {OUT}\nKeep models_v2 and experiments/redo_v2 private.")
