import numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="Telemedicine Sustainability Simulator", layout="wide")

BASE = dict(d=48, car=88.7, comp=0.25, efc=0.14, efr=0.012, room=0.48, dev=0.06, cap=12,
            w=1.0, k=0.30, cv2=39, cv3=30, cv4=55, y1=12.0, gain=9, y3=10.8,
            t1=25, t2=21, t4=36, sd=90, sc=80, sl=70, sp=85)

@st.cache_data
def model(N=1000, **over):
    g = {**BASE, **over}
    c, d = g["comp"], g["d"]
    fm = g["car"] / 100 * g["efc"] + (1 - g["car"] / 100) * g["efr"]
    att, attE = (1 + c) * d * fm, (1 + c) * d * g["k"]
    y1 = g["y1"]; y2 = y1 * (1 + g["gain"] / 100); rm = g["room"] / 60
    spec = {"P1 Direct": (1.0, y1, g["t1"], 0, 0),
            "P2 Remote, diagnostic": (g["cv2"] / 100, y2, g["t2"], 1, 0),
            "P3 Remote, consumer": (g["cv3"] / 100, g["y3"], g["t2"], 1, 0),
            "P4 Hybrid": (g["cv4"] / 100, y2 * 12.6 / 13.08, g["t4"], 2, 1)}
    rows = []
    for name, (cv, y, mins, con, cap) in spec.items():
        canc = N * y / 100
        travel = N * cv * att + (N * (1 + c) * g["cap"] * fm if cap else 0)
        E = travel + N * mins * rm + N * con * g["dev"]
        staff = N * g["t1"] if name.startswith("P1") else N * mins + N * cv * g["t1"]
        cost_tr = N * cv * attE + (N * (1 + c) * g["cap"] * g["k"] if cap else 0)
        cost = staff * g["w"] + cost_tr
        rows.append(dict(Pathway=name, Admissible=y >= y1 - 1e-9, Cancers=canc, Visits=N * cv,
                         Carbon_total=E, Carbon_per_cancer=E / canc, Visits_per_cancer=N * cv / canc,
                         Staff_min=staff, Patient_travel_EUR=cost_tr, Cost_total=cost, Cost_per_cancer=cost / canc))
    eps = g["sd"] / 100 * g["sc"] / 100 * g["sl"] / 100 * g["sp"] / 100
    return pd.DataFrame(rows).set_index("Pathway"), eps

def routing(df, eps):
    adm = df[df.Admissible]
    best = adm.Carbon_per_cancer.idxmin()
    r, p1 = df.loc[best], df.iloc[0]
    mix = lambda col: (eps * r[col] + (1 - eps) * p1[col])
    cancers = eps * r.Cancers + (1 - eps) * p1.Cancers
    carbon = mix("Carbon_total") / cancers
    cost = mix("Cost_total") / cancers
    return best, carbon, cost

def solve_cross(f, lo, hi, n=400):
    xs = np.linspace(lo, hi, n); v = np.array([f(x) for x in xs])
    idx = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]
    return [round(float(xs[i]), 1) for i in idx]

st.title("Telemedicine sustainability simulator")
st.caption("Dermatological triage: remote vs face-to-face. Environmental, social and economic results are shown separately. Illustrative inputs, not local measurements.")

SC = {"Custom (sliders)": {},
      "Urban, digitally able": dict(d=10, car=50, sd=95, sc=90, sl=85, sp=90),
      "Rural baseline": {},
      "Rural, 100 km": dict(d=100, sc=60),
      "Mobility-limited": dict(car=100, comp=1.0, sd=90, sc=80, sl=85, sp=90),
      "Digitally excluded": dict(sd=40, sc=50, sl=30, sp=70)}
with st.sidebar:
    st.header("Parameters")
    scen = st.selectbox("Scenario preset", list(SC))
    P = {**BASE, **SC[scen]}
    def S(label, key, lo, hi, step):
        P[key] = st.slider(label, float(lo), float(hi), float(P[key]), float(step), key=f"{scen}_{key}")
    with st.expander("Travel and environment", True):
        S("Round-trip distance (km)", "d", 2, 200, 1); S("Car share (%)", "car", 0, 100, 1)
        S("Companion rate", "comp", 0, 1, 0.05); S("Car factor kg/km", "efc", 0.05, 0.25, 0.005)
        S("Rail/bus factor kg/km", "efr", 0.005, 0.05, 0.001); S("Room energy kg/h", "room", 0.2, 1, 0.01)
        S("Device and network kg/contact", "dev", 0.01, 0.5, 0.01); S("Capture-site trip km (P4)", "cap", 0, 30, 1)
    with st.expander("Time and cost"):
        S("Staff cost EUR/min", "w", 0.5, 2, 0.05); S("Travel cost EUR/km", "k", 0.2, 0.38, 0.01)
        S("Clinic minutes (P1)", "t1", 10, 60, 1); S("Reading + admin min (P2/P3)", "t2", 5, 40, 1); S("Staff min (P4)", "t4", 10, 60, 1)
    with st.expander("Clinical"):
        S("Conversion P2 (%)", "cv2", 0, 100, 1); S("Conversion P3 (%)", "cv3", 0, 100, 1); S("Conversion P4 (%)", "cv4", 0, 100, 1)
        S("Direct yield (%)", "y1", 2, 20, 0.1); S("Diagnostic-grade gain (rel. %)", "gain", 0, 20, 1); S("Consumer-grade yield (%)", "y3", 2, 20, 0.1)
    with st.expander("Accessibility (% of referrals)"):
        S("Suitable device", "sd", 0, 100, 1); S("Reliable upload", "sc", 0, 100, 1)
        S("Digital confidence/help", "sl", 0, 100, 1); S("Consent and privacy", "sp", 0, 100, 1)

df, eps = model(**P)
best, pc, pg = routing(df, eps)
p1 = df.iloc[0]

tabs = st.tabs(["Results", "Sensitivity", "Thresholds", "Scenarios", "Triage aid", "About"])

with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cheapest admissible pathway", best)
    c2.metric("Carbon per cancer", f"{df.loc[best].Carbon_per_cancer:.1f} kg", f"{100*(df.loc[best].Carbon_per_cancer/p1.Carbon_per_cancer-1):.0f}% vs direct", delta_color="inverse")
    c3.metric("Eligible share", f"{eps*100:.1f}%")
    c4.metric("Routing-rule carbon cut", f"{100*(1-pc/p1.Carbon_per_cancer):.0f}%", f"pathway level {100*(1-df.loc[best].Carbon_per_cancer/p1.Carbon_per_cancer):.0f}%")
    show = df.copy(); show["Admissible"] = show.Admissible.map({True: "yes", False: "fails yield floor"})
    st.dataframe(show.round(2), use_container_width=True)
    a, b, c = st.columns(3)
    for col, key, ttl in ((a, "Carbon_per_cancer", "Environmental: kg CO2e per cancer"), (b, "Visits_per_cancer", "Social/clinical: visits per cancer"), (c, "Cost_per_cancer", "Economic: EUR per cancer")):
        col.subheader(ttl); col.bar_chart(df[key])
    st.info(f"Routing rule: {eps*100:.1f}% of referrals eligible. Population carbon {pc:.1f} kg per cancer ({100*(1-pc/p1.Carbon_per_cancer):.0f}% below direct); cost EUR {pg:.0f} per cancer ({100*(1-pg/p1.Cost_per_cancer):.0f}% below direct). The rest stay on direct referral and are reported as the eligibility gap.")
    st.download_button("Download results (CSV)", df.round(3).to_csv().encode(), "results.csv")

with tabs[1]:
    st.subheader("One-at-a-time sensitivity, +/-25%, P2 remote diagnostic")
    keys = {"Distance": "d", "Car share": "car", "Car factor": "efc", "Companion rate": "comp", "Room energy": "room", "Device energy": "dev",
            "Conversion P2": "cv2", "Staff cost/min": "w", "Travel cost/km": "k", "Staff minutes P2": "t2", "Yield gain": "gain"}
    rows = []
    for n, k in keys.items():
        lo = model(**{**P, k: P[k] * 0.75})[0].iloc[1]; hi = model(**{**P, k: P[k] * 1.25})[0].iloc[1]
        rows.append((n, lo.Carbon_per_cancer, hi.Carbon_per_cancer, lo.Cost_per_cancer, hi.Cost_per_cancer))
    t = pd.DataFrame(rows, columns=["Parameter", "C-25", "C+25", "E-25", "E+25"])
    b0 = df.iloc[1]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a_, (lo_, hi_, base, ttl) in zip(ax, (("C-25", "C+25", b0.Carbon_per_cancer, "Carbon per cancer"), ("E-25", "E+25", b0.Cost_per_cancer, "Cost per cancer (EUR)"))):
        s = t.assign(r=(t[hi_] - t[lo_]).abs()).sort_values("r")
        a_.barh(s.Parameter, s[hi_] - base, left=base, color="#14365a"); a_.barh(s.Parameter, s[lo_] - base, left=base, color="#8fb3c9")
        a_.axvline(base, color="k", lw=.8); a_.set_title(ttl)
    plt.tight_layout(); st.pyplot(fig)
    st.dataframe(t.round(1), use_container_width=True)

with tabs[2]:
    st.subheader("Break-even analysis (all other parameters as set)")
    rows = []
    for p_i, nm in ((1, "P2"), (3, "P4")):
        for col, lab in (("Carbon_per_cancer", "carbon"), ("Cost_per_cancer", "cost")):
            f = lambda x, i=p_i, c=col: model(**{**P, "d": x})[0].iloc[i][c] - model(**{**P, "d": x})[0].iloc[0][c]
            rows.append((f"{nm} vs P1", f"{lab}, distance (km)", solve_cross(f, 1, 250) or "no crossover in 1-250 km"))
        cvk = "cv2" if p_i == 1 else "cv4"
        for col, lab in (("Carbon_per_cancer", "carbon"), ("Cost_per_cancer", "cost")):
            f = lambda x, i=p_i, c=col, k=cvk: model(**{**P, k: x})[0].iloc[i][c] - model(**{**P, k: x})[0].iloc[0][c]
            rows.append((f"{nm} vs P1", f"{lab}, conversion (%)", solve_cross(f, 0, 100) or "no crossover in 0-100%"))
    st.table(pd.DataFrame(rows, columns=["Comparison", "Threshold", "Value"]))
    xs = np.arange(2, 151, 2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for i in (0, 1, 3):
        ax[0].plot(xs, [model(**{**P, "d": x})[0].iloc[i].Carbon_per_cancer for x in xs], label=df.index[i])
        ax[1].plot(xs, [model(**{**P, "d": x})[0].iloc[i].Cost_per_cancer for x in xs], label=df.index[i])
    ax[0].set_title("Carbon per cancer vs distance"); ax[1].set_title("Cost per cancer vs distance")
    for a_ in ax: a_.set_xlabel("round-trip km"); a_.legend()
    st.pyplot(fig)

with tabs[3]:
    st.subheader("Scenario comparison (presets, sliders for non-preset values stay at baseline)")
    rows = []
    for n, o in SC.items():
        if n.startswith("Custom"): continue
        d_, e_ = model(**{**BASE, **o}); b_, pc_, pg_ = routing(d_, e_); q = d_.iloc[0]
        rows.append(dict(Scenario=n, Best=b_, Eligible_pct=round(e_*100, 1), Carbon_direct=round(q.Carbon_per_cancer, 1),
                         Carbon_routing=round(pc_, 1), Carbon_cut_pct=round(100*(1-pc_/q.Carbon_per_cancer)), Cost_cut_pct=round(100*(1-pg_/q.Cost_per_cancer))))
    sc_df = pd.DataFrame(rows); st.dataframe(sc_df, use_container_width=True)
    st.bar_chart(sc_df.set_index("Scenario")[["Carbon_cut_pct", "Cost_cut_pct"]])

with tabs[4]:
    st.subheader("Triage aid: one patient")
    a, b = st.columns(2)
    dist = a.number_input("Round-trip distance (km)", 0, 300, 48)
    dev = a.checkbox("Suitable device with camera", True); con = a.checkbox("Reliable home upload", True)
    lit = a.checkbox("Digital confidence or help at home", True); priv = a.checkbox("Privacy at home", True)
    lang = b.checkbox("Language/cognition needs support", False); mob = b.checkbox("Mobility limited", False)
    pref = b.checkbox("Agrees to remote assessment", True); site = b.checkbox("Can reach a local capture site", True)
    red = b.checkbox("Red-flag lesion (urgent)", False)
    why = []
    if red: rec = "Physical"; why.append("Red-flag lesion: direct examination, no delay.")
    elif not pref: rec = "Physical"; why.append("Declines remote: never assigned against preference.")
    elif dev and con and lit and priv and not lang:
        rec = "Remote, diagnostic-grade (P2)"; why.append("All digital conditions are met.")
        why.append("Distance above ~40 km: travel avoided is the main gain." if dist >= 40 else "Short distance: gain is small, staff time decides.")
        if mob: why.append("Mobility limited: remote care also removes a burdensome journey.")
    elif site:
        rec = "Hybrid: assisted capture (P4)"
        why += [m for ok, m in ((dev, ""), ) if False]
        for ok, m in ((dev, "No suitable device."), (con, "Upload unreliable."), (lit, "Low confidence, no help."), (priv, "No privacy."), (not lang, "Needs language/cognition support.")):
            if not ok: why.append(m)
        why.append("A capture site is reachable.")
    else: rec = "Physical"; why.append("Remote conditions not met and no capture site: eligibility gap, record it.")
    st.success(f"Recommendation: {rec}"); st.write("\n".join(f"- {w_}" for w_ in why))
    st.caption("Rules are a design proposal from the accessibility screen, not clinically validated.")

with tabs[5]:
    st.markdown("""**Method.** Carbon = travel (distance x mode factor x (1+companion) x in-person attendances) + room energy + device/network. Cost = staff minutes x rate + patient travel x rate. Everything is divided by cancers detected, and a pathway below the direct-referral yield is inadmissible.
**Limits.** Illustrative inputs; no rebound effects, patient time, caregiver burden or waiting time modelled; staff cost is an assumption.
**AI use.** Generative AI assisted code and documentation; disclose in your appendix.""")
