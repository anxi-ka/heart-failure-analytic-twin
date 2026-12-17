"""HF Analytic Twin, version 2: local research interface. Keep it on your own computer (the models come from MIMIC-IV).

    streamlit run analysis/app.py
"""
import json, pickle, sys
from pathlib import Path
import matplotlib.pyplot as plt, numpy as np, pandas as pd, streamlit as st, torch, torch.nn as nn, xgboost as xgb

FULL = {"width": "stretch"} if tuple(map(int, st.__version__.split(".")[:2])) >= (1, 50) else {"use_container_width": True}
R = Path(__file__).resolve().parents[1]; MOD, OUT = R/"models_v2", R/"SAFE_TO_SHARE_V2"
st.set_page_config("HF Analytic Twin", layout="wide")
st.markdown("<style>#MainMenu,header,footer{visibility:hidden}.block-container{padding-top:1.2rem;max-width:1250px}</style>", unsafe_allow_html=True)
ROWS = [("heart rate", "Heart rate (bpm)"), ("systolic BP", "Systolic BP (mmHg)"), ("diastolic BP", "Diastolic BP (mmHg)"), ("mean BP", "Mean BP (mmHg)"), ("respiratory rate", "Respiratory rate (/min)"), ("SpO2", "SpO2 (%)"), ("temperature", "Temperature (°C)"),
        ("NT-proBNP", "NT-proBNP (pg/mL)"), ("creatinine", "Creatinine (mg/dL)"), ("sodium", "Sodium (mmol/L)"), ("potassium", "Potassium (mmol/L)"), ("haemoglobin", "Haemoglobin (g/dL)"), ("lactate", "Lactate (mmol/L)"), ("white blood cells", "White blood cells (×10⁹/L)")]
DRUGS = ["loop diuretic", "beta-blocker", "ACE inhibitor", "ARB", "MRA"]; WIN = [f"{6*i}-{6*i+6} h" for i in range(8)]
EX = dict(zip([r[0] for r in ROWS], [[96, 98, 101, 99, 102, 104, 103, 105], [112, 108, 104, 102, 99, 98, 97, 95], [62, 60, 58, 57, 55, 55, 54, 53], [78, 75, 73, 71, 69, 69, 68, 67], [22, 23, 24, 24, 25, 25, 26, 26], [95, 94, 94, 93, 93, 92, 92, 92], [36.8, 36.7, 36.7, 36.6, 36.6, 36.5, 36.5, 36.5],
      [9800] + [None]*7, [1.6, None, 1.8, None, 2.0, None, 2.3, None], [136, None, 135, None, 134, None, 133, None], [4.3, None, 4.4, None, 4.6, None, 4.7, None], [10.4, None, 10.1, None, 9.9, None, 9.8, None], [2.1, None, 2.4, None, 2.7, None, 3.1, None], [12.4, None, 13.0, None, 13.9, None, 14.6, None]]))
EXD = {"loop diuretic": [1]*8, "beta-blocker": [1, 1, 1, 1, 0, 0, 0, 0]}


@st.cache_resource
def load():
    B = pickle.load(open(MOD/"bundle_48h.pkl", "rb")); NF = len(B["features"])
    class GRU(nn.Module):
        def __init__(s):
            super().__init__(); s.input_norm = nn.LayerNorm(NF); s.gru = nn.GRU(NF, 64, 2, batch_first=True, dropout=.3); s.classifier = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Dropout(.3), nn.Linear(32, 1))
        def forward(s, x): return s.classifier(s.gru(s.input_norm(x))[0][:, -1]).squeeze(1)
    g = GRU(); g.load_state_dict(torch.load(MOD/"gru_48h.pt", map_location="cpu")); g.eval(); return B, g


B, G = load(); F = B["features"]
def cal(q, p): return float(B["calibrators"][q].predict_proba([[p]])[0, 1])
def raw_gru(x):
    with torch.no_grad(): return float(torch.sigmoid(G(torch.tensor(B["scaler"].transform(x)[None], dtype=torch.float32)))[0])
def flat(x): return B["flat_scaler"].transform(np.concatenate([x.mean(0), x.std(0), x.min(0), x.max(0), x[-1], x[0], x[-1]-x[0]])[None].astype(np.float32))


st.title("HF Analytic Twin"); st.caption("Research prototype. Not for clinical use. Estimates the risk of death in hospital or within 30 days of discharge, from the first 48 hours in intensive care.")
demo = st.query_params.get("demo"); tabs = st.tabs(["Patient", "Model evaluation"]) if not demo else [st.container()]
with tabs[0]:
    if demo != "result":
        st.subheader("1. Patient data, first 48 hours"); st.caption("Leave a cell empty if nothing was measured. The example values are invented and do not describe a real patient.")
        c1, c2 = st.columns([1, 3]); sub = c1.selectbox("Heart failure subtype", ["HFrEF", "HFmrEF", "HFpEF"])
        c2.markdown("<br>", unsafe_allow_html=True)
        v = st.data_editor(pd.DataFrame([EX[k] for k, _ in ROWS], index=[n for _, n in ROWS], columns=WIN, dtype=float), **FULL, height=528)
        st.markdown("**Medicines ordered in each window**")
        m = st.data_editor(pd.DataFrame([EXD.get(d, [0]*8) for d in DRUGS], index=[d[0].upper()+d[1:] for d in DRUGS], columns=WIN).astype(bool), **FULL)
    else:
        sub = "HFrEF"; v = pd.DataFrame([EX[k] for k, _ in ROWS], columns=WIN, dtype=float); m = pd.DataFrame([EXD.get(d, [0]*8) for d in DRUGS], columns=WIN).astype(bool)
    if demo == "entry": st.stop()
    if demo or st.button("Analyse", type="primary"):
        val = v.astype(float).ffill(axis=1).fillna(0).values.T; full = {k: val[:, i] for i, (k, _) in enumerate(ROWS)} | {d: m.values[i].astype(float) for i, d in enumerate(DRUGS)}
        X = np.stack([full[f] for f in F], 1).astype(np.float32); on = {d: bool(full[d].max()) for d in DRUGS}; last = lambda k: full[k][-1]
        a, b = raw_gru(X), float(B["xgb"].predict_proba(flat(X))[0, 1]); g, x_, e = cal("GRU", a), cal("XGB", b), cal("ENS", B["weight"]*a+(1-B["weight"])*b)
        st.subheader("Result" if demo else "2. Result"); c = st.columns(4); c[0].metric("Ensemble risk", f"{100*e:.1f}%", help="Used for the safety check"); c[1].metric("GRU risk", f"{100*g:.1f}%"); c[2].metric("XGBoost risk", f"{100*x_:.1f}%")
        c[3].metric("Risk category", "Low" if e < .2 else "Moderate" if e < .4 else "High" if e < .6 else "Very high")
        ras = on["ACE inhibitor"] or on["ARB"]; low = 0 < last("systolic BP") < 90; hk, cr = last("potassium") > 5, last("creatinine") > 2.5
        why = {"ACE inhibitor": low or hk or cr, "ARB": low or hk or cr, "MRA": hk or cr, "beta-blocker": low or 0 < last("heart rate") < 50, "loop diuretic": low}
        res = []
        for d in DRUGS:
            if d not in F or ((d in ("ACE inhibitor", "ARB") and ras) or on[d]): continue
            z = X.copy(); z[:, F.index(d)] = 1; q = cal("GRU", raw_gru(z)); res.append((d, 100*(q-g), "Yes" if why[d] else "No"))
        res.sort(key=lambda r: r[1]); best = -res[0][1]/100 if res else 0
        chk = {"ACE inhibitor or ARB": ras, "Beta-blocker": on["beta-blocker"], "MRA": on["MRA"]}; score = 100*sum(chk.values())/3 if sub != "HFpEF" else None
        if .35 < e < .65: msg = "Rule 2: the predicted risk is in the uncertain zone (35% to 65%). No recommendation is given; a clinician should review this patient."
        elif best < .02: msg = "Rule 3: no single drug addition lowers the predicted risk by at least 2 points. No recommendation is given."
        elif e > .5 and score is not None and score > 60 and best < .05: msg = "Rule 4: high risk despite most recommended drug classes. The cause may not be drug treatment. No recommendation is given."
        else: msg = None
        show = st.warning if msg else st.info
        show("**Safety check.** "+(msg or f"No rule was triggered. Drug addition with the largest predicted change: {res[0][0]} ({res[0][1]:+.1f} points). This is an association, not a proven effect. A clinician must check it."))
        l, r = st.columns(2)
        with l:
            st.markdown("#### Guideline checklist")
            if score is None: st.write("No score for HFpEF: the guidelines named no strongly recommended drug class for it in the study period.")
            else: st.metric("Recommended drug classes recorded", f"{sum(chk.values())} of 3 ({score:.0f}/100)"); st.markdown("\n".join(f"- {'✅' if o else '⬜'} {n}" for n, o in chk.items()))
            st.markdown("#### Simulated drug additions")
            if res: st.table(pd.DataFrame([(d[0].upper()+d[1:], f"{q:+.1f}", w) for d, q, w in res], columns=["Drug added", "Change in risk (points)", "Reason to withhold?"]).set_index("Drug added"))
            else: st.write("Every simulated drug is already recorded.")
            st.caption("Reason to withhold: potassium > 5.0 mmol/L, creatinine > 2.5 mg/dL, systolic BP < 90 mmHg or heart rate < 50 bpm, as relevant to the drug.")
        with r:
            st.markdown("#### What moved the XGBoost risk"); s = B["xgb"].get_booster().predict(xgb.DMatrix(flat(X)), pred_contribs=True)[0, :-1]; fn = [f"{p} {f}" for p in ("Mean", "SD", "Minimum", "Maximum", "Last", "First", "Trend") for f in F]
            o = np.argsort(-np.abs(s))[:12][::-1]; f, ax = plt.subplots(figsize=(6, 5)); ax.barh([fn[i] for i in o], s[o], color=["#C0392B" if s[i] > 0 else "#1E8449" for i in o]); ax.axvline(0, color="k", lw=.8); ax.set_xlabel("SHAP value (red raises risk, green lowers it)")
            for q in ("top", "right"): ax.spines[q].set_visible(False)
            f.tight_layout(); st.pyplot(f)
        if not demo:
            with st.expander("Guideline passages for this patient"):
                try:
                    sys.path.insert(0, str(R/"src"/"rag")); import rag_scorer as Q; ix, ch, ve = Q.build_guideline_index()
                    for p in Q.retrieve_chunks(f"Heart failure {sub} treatment recommendation "+" ".join(n for n, o in chk.items() if not o), ix, ch, ve)[:3]: st.markdown(f"**{p['source'].replace('_', '/')}**"); st.write(p["text"][:600]+"…")
                except Exception as err: st.write("The guideline index is not available:", err)
if not demo:
    with tabs[1]:
        st.subheader("Test patients, 48-hour prediction"); D = json.load(open(OUT/"results.json")); f3 = lambda t: f"{t[0]:.3f} ({t[1]:.3f}-{t[2]:.3f})"
        st.table(pd.DataFrame([(n, f"{z['n']:,} ({100*z['coverage']:.1f}%)", f3(z["AUC"]), f3(z["AUPRC"]), f3(z["Brier"]), f3(z["ECE"])) for n, z in D["perf"].items()], columns=["Model", "Patients", "AUC-ROC (95% CI)", "AUPRC", "Brier score", "ECE"]).set_index("Model"))
        for a, b in (("fig_roc", "fig_calibration"), ("fig_pairs", "fig_simulation"), ("fig_features", "fig_time")):
            for c, n in zip(st.columns(2), (a, b)): c.image(str(OUT/f"{n}.png"))
