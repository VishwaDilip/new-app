import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Telemedicine Sustainability Simulator", layout="wide")

BASE = dict(d=48.0, car=88.7, comp=0.25, efc=0.14, efr=0.012, room=0.48, dev=0.06, cap=12.0,
            w=1.0, k=0.30, cv2=39.0, cv3=30.0, cv4=55.0, y1=12.0, gain=9.0, y3=10.8,
            t1=25.0, t2=21.0, t4=36.0, sd=90.0, sc=80.0, sl=70.0, sp=85.0)
NAMES = ["P1 Direct", "P2 Remote, diagnostic", "P3 Remote, consumer", "P4 Hybrid"]
N = 1000


def core(g):
    """Pure-Python model: fast enough to call thousands of times."""
    c, d = g["comp"], g["d"]
    fm = g["car"] / 100 * g["efc"] + (1 - g["car"] / 100) * g["efr"]
    att, attE = (1 + c) * d * fm, (1 + c) * d * g["k"]
    y1 = g["y1"]
    y2 = y1 * (1 + g["gain"] / 100)
    rm = g["room"] / 60
    spec = [(1.0, y1, g["t1"], 0, 0),
            (g["cv2"] / 100, y2, g["t2"], 1, 0),
            (g["cv3"] / 100, g["y3"], g["t2"], 1, 0),
            (g["cv4"] / 100, y2 * 12.6 / 13.08, g["t4"], 2, 1)]
    out = []
    for i, (cv, y, mins, con, cap) in enumerate(spec):
        canc = N * y / 100
        travel = N * cv * att + (N * (1 + c) * g["cap"] * fm if cap else 0)
        E = travel + N * mins * rm + N * con * g["dev"]
        staff = N * g["t1"] if i == 0 else N * mins + N * cv * g["t1"]
        ctr = N * cv * attE + (N * (1 + c) * g["cap"] * g["k"] if cap else 0)
        cost = staff * g["w"] + ctr
        out.append(dict(canc=canc, visits=N * cv, E=E, phi=E / canc, psi=N * cv / canc,
                        staff=staff, trav=ctr, cost=cost, gam=cost / canc, adm=y >= y1 - 1e-9))
    eps = g["sd"] / 100 * g["sc"] / 100 * g["sl"] / 100 * g["sp"] / 100
    return out, eps


def table(g):
    out, eps = core(g)
    df = pd.DataFrame(out, index=NAMES)
    df.columns = ["Cancers found", "Visits", "Carbon total (kg)", "Carbon per cancer (kg)", "Visits per cancer",
                  "Staff minutes", "Patient travel (EUR)", "Cost total (EUR)", "Cost per cancer (EUR)", "Admissible"]
    return df, eps


def routing(out, eps):
    best = min((i for i, p in enumerate(out) if p["adm"]), key=lambda i: out[i]["phi"])
    r, p1 = out[best], out[0]
    canc = eps * r["canc"] + (1 - eps) * p1["canc"]
    return (best, (eps * r["E"] + (1 - eps) * p1["E"]) / canc,
            (eps * r["cost"] + (1 - eps) * p1["cost"]) / canc)


def crossings(f, lo, hi, n=300):
    xs = np.linspace(lo, hi, n)
    v = np.array([f(x) for x in xs])
    idx = np.where(np.sign(v[:-1]) * np.sign(v[1:]) < 0)[0]
    return ", ".join(f"{xs[i]:.1f}" for i in idx) if len(idx) else "no crossover in range"


@st.cache_data(show_spinner=False)
def thresholds(gt):
    g = dict(gt)
    rows = []
    for i, nm, ck in ((1, "P2", "cv2"), (3, "P4", "cv4")):
        for key, lab in (("phi", "carbon"), ("gam", "cost")):
            fd = lambda x, i=i, key=key: (lambda o: o[i][key] - o[0][key])(core({**g, "d": x})[0])
            fc = lambda x, i=i, key=key, ck=ck: (lambda o: o[i][key] - o[0][key])(core({**g, ck: x})[0])
            rows.append((f"{nm} vs P1", f"{lab}: distance (km)", crossings(fd, 1, 250)))
            rows.append((f"{nm} vs P1", f"{lab}: conversion (%)", crossings(fc, 0, 100)))
    return pd.DataFrame(rows, columns=["Comparison", "Break-even on", "Value"])


@st.cache_data(show_spinner=False)
def sweep(gt, xs):
    g = dict(gt)
    carbon = {NAMES[i]: [core({**g, "d": x})[0][i]["phi"] for x in xs] for i in (0, 1, 3)}
    cost = {NAMES[i]: [core({**g, "d": x})[0][i]["gam"] for x in xs] for i in (0, 1, 3)}
    return pd.DataFrame(carbon, index=list(xs)), pd.DataFrame(cost, index=list(xs))


@st.cache_data(show_spinner=False)
def sensitivity(gt):
    g = dict(gt)
    own = [("", "t1", "y1"), ("cv2", "t2", "gain"), ("cv3", "t2", "y3"), ("cv4", "t4", "gain")]
    common = {"Distance": "d", "Car share": "car", "Car factor": "efc", "Companion rate": "comp",
              "Room energy": "room", "Device energy": "dev", "Staff cost/min": "w", "Travel cost/km": "k"}
    rows = []
    for i, nm in enumerate(NAMES):
        keys = dict(common)
        if own[i][0]:
            keys["Conversion"] = own[i][0]
        keys["Staff minutes"] = own[i][1]
        keys["Yield input"] = own[i][2]
        for n, k in keys.items():
            lo = core({**g, k: g[k] * 0.75})[0][i]
            hi = core({**g, k: g[k] * 1.25})[0][i]
            rows.append(dict(Pathway=nm, Parameter=n, Carbon_low=lo["phi"], Carbon_high=hi["phi"],
                             Cost_low=lo["gam"], Cost_high=hi["gam"],
                             Carbon_swing=abs(hi["phi"] - lo["phi"]), Cost_swing=abs(hi["gam"] - lo["gam"])))
    return pd.DataFrame(rows)


SC = {"Custom (sliders)": {}, "Urban, digitally able": dict(d=10.0, car=50.0, sd=95.0, sc=90.0, sl=85.0, sp=90.0),
      "Rural baseline": {}, "Rural, 100 km": dict(d=100.0, sc=60.0),
      "Mobility-limited": dict(car=100.0, comp=1.0, sd=90.0, sc=80.0, sl=85.0, sp=90.0),
      "Digitally excluded": dict(sd=40.0, sc=50.0, sl=30.0, sp=70.0)}

st.title("Telemedicine sustainability simulator")
st.caption("Dermatological triage: remote vs face-to-face. Environmental, social and economic results are shown "
           "separately. Illustrative inputs from the Milestone 2 register, not local measurements.")

with st.sidebar:
    st.header("Parameters")
    scen = st.selectbox("Scenario preset", list(SC))
    P = {**BASE, **SC[scen]}

    def S(label, key, lo, hi, step):
        P[key] = float(st.slider(label, float(lo), float(hi), float(P[key]), float(step), key=f"{scen}|{key}"))

    with st.expander("Travel and environment", expanded=True):
        S("Round-trip distance (km)", "d", 2, 200, 1)
        S("Car share (%)", "car", 0, 100, 1)
        S("Companion rate", "comp", 0, 1, 0.05)
        S("Car factor (kg/km)", "efc", 0.05, 0.25, 0.005)
        S("Rail/bus factor (kg/km)", "efr", 0.005, 0.05, 0.001)
        S("Room energy (kg/h)", "room", 0.2, 1, 0.01)
        S("Device and network (kg/contact)", "dev", 0.01, 0.5, 0.01)
        S("Capture-site trip (km, P4)", "cap", 0, 30, 1)
    with st.expander("Time and cost"):
        S("Staff cost (EUR/min)", "w", 0.5, 2, 0.05)
        S("Travel cost (EUR/km)", "k", 0.2, 0.38, 0.01)
        S("Clinic minutes (P1)", "t1", 10, 60, 1)
        S("Reading + admin minutes (P2/P3)", "t2", 5, 40, 1)
        S("Staff minutes (P4)", "t4", 10, 60, 1)
    with st.expander("Clinical"):
        S("Conversion P2 (%)", "cv2", 0, 100, 1)
        S("Conversion P3 (%)", "cv3", 0, 100, 1)
        S("Conversion P4 (%)", "cv4", 0, 100, 1)
        S("Direct yield (%)", "y1", 2, 20, 0.1)
        S("Diagnostic-grade gain (relative %)", "gain", 0, 20, 1)
        S("Consumer-grade yield (%)", "y3", 2, 20, 0.1)
    with st.expander("Accessibility (% of referrals)"):
        S("Suitable device", "sd", 0, 100, 1)
        S("Reliable upload", "sc", 0, 100, 1)
        S("Digital confidence or help", "sl", 0, 100, 1)
        S("Consent and privacy", "sp", 0, 100, 1)

GT = tuple(sorted(P.items()))
out, eps = core(P)
df, _ = table(P)
best, pc, pg = routing(out, eps)
p1 = out[0]
tabs = st.tabs(["Results", "Sensitivity", "Thresholds", "Scenarios", "Triage aid", "About"])

with tabs[0]:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Cheapest admissible pathway", NAMES[best])
    m2.metric("Carbon per cancer", f"{out[best]['phi']:.1f} kg",
              f"{100 * (out[best]['phi'] / p1['phi'] - 1):.0f}% vs direct", delta_color="inverse")
    m3.metric("Eligible share", f"{eps * 100:.1f}%")
    m4.metric("Routing-rule carbon cut", f"{100 * (1 - pc / p1['phi']):.0f}%",
              f"pathway level {100 * (1 - out[best]['phi'] / p1['phi']):.0f}%")
    show = df.copy()
    show["Admissible"] = show["Admissible"].map({True: "yes", False: "fails yield floor"})
    st.dataframe(show.round(2), use_container_width=True)
    a, b, c = st.columns(3)
    a.subheader("Environmental")
    a.caption("kg CO2e per cancer")
    a.bar_chart(df["Carbon per cancer (kg)"])
    b.subheader("Social / clinical")
    b.caption("visits per cancer")
    b.bar_chart(df["Visits per cancer"])
    c.subheader("Economic")
    c.caption("EUR per cancer")
    c.bar_chart(df["Cost per cancer (EUR)"])
    st.info(f"Routing rule: {eps * 100:.1f}% of referrals are eligible. Population carbon is {pc:.1f} kg per cancer "
            f"({100 * (1 - pc / p1['phi']):.0f}% below direct) and cost is EUR {pg:.0f} per cancer "
            f"({100 * (1 - pg / p1['gam']):.0f}% below direct). The rest stay on direct referral and are reported as "
            f"the eligibility gap.")
    st.download_button("Download results (CSV)", df.round(3).to_csv().encode(), "results.csv")

with tabs[1]:
    st.subheader("One-at-a-time sensitivity, +/-25%, all pathways")
    T = sensitivity(GT)
    view = st.radio("View", ["All pathways side by side", "One pathway in detail"], horizontal=True)
    if view == "All pathways side by side":
        c1, c2 = st.columns(2)
        c1.caption("Carbon per cancer: swing in kg CO2e")
        c1.bar_chart(T.pivot(index="Parameter", columns="Pathway", values="Carbon_swing").fillna(0))
        c2.caption("Cost per cancer: swing in EUR")
        c2.bar_chart(T.pivot(index="Parameter", columns="Pathway", values="Cost_swing").fillna(0))
        st.caption("A missing bar means the parameter does not enter that pathway.")
    else:
        pick = st.selectbox("Pathway", NAMES, index=1)
        D = T[T.Pathway == pick].set_index("Parameter").drop(columns=["Pathway"])
        c1, c2 = st.columns(2)
        c1.caption(f"{pick}: carbon swing (kg)")
        c1.bar_chart(D["Carbon_swing"].sort_values())
        c2.caption(f"{pick}: cost swing (EUR)")
        c2.bar_chart(D["Cost_swing"].sort_values())
        st.dataframe(D.round(1), use_container_width=True)
    st.download_button("Download sensitivity (CSV)", T.round(3).to_csv(index=False).encode(), "sensitivity.csv")

with tabs[2]:
    st.subheader("Break-even analysis (all other parameters as set)")
    st.dataframe(thresholds(GT), use_container_width=True, hide_index=True)
    xs = tuple(range(2, 151, 2))
    cc, ee = sweep(GT, xs)
    l1, l2 = st.columns(2)
    l1.caption("Carbon per cancer (kg) vs round-trip km")
    l1.line_chart(cc)
    l2.caption("Cost per cancer (EUR) vs round-trip km")
    l2.line_chart(ee)

with tabs[3]:
    st.subheader("Scenario comparison")
    rows = []
    for n, o in SC.items():
        if n.startswith("Custom"):
            continue
        og, e_ = core({**BASE, **o})
        b_, pc_, pg_ = routing(og, e_)
        rows.append({"Scenario": n, "Best pathway": NAMES[b_], "Eligible %": round(e_ * 100, 1),
                     "Carbon, direct (kg)": round(og[0]["phi"], 1), "Carbon, routing rule (kg)": round(pc_, 1),
                     "Carbon cut %": round(100 * (1 - pc_ / og[0]["phi"])),
                     "Cost cut %": round(100 * (1 - pg_ / og[0]["gam"]))})
    sc_df = pd.DataFrame(rows)
    st.dataframe(sc_df, use_container_width=True, hide_index=True)
    st.bar_chart(sc_df.set_index("Scenario")[["Carbon cut %", "Cost cut %"]])
    st.caption("Presets start from the baseline values, not from your current sliders.")

with tabs[4]:
    st.subheader("Triage aid: one patient")
    a, b = st.columns(2)
    dist = a.number_input("Round-trip distance (km)", 0, 300, 48)
    dev = a.checkbox("Suitable device with camera", True)
    con = a.checkbox("Reliable home upload", True)
    lit = a.checkbox("Digital confidence or help at home", True)
    priv = a.checkbox("Privacy at home", True)
    lang = b.checkbox("Language or cognition needs support", False)
    mob = b.checkbox("Mobility limited", False)
    pref = b.checkbox("Agrees to remote assessment", True)
    site = b.checkbox("Can reach a local capture site", True)
    red = b.checkbox("Red-flag lesion (urgent)", False)
    why = []
    if red:
        rec = "Physical (face-to-face)"
        why.append("Red-flag lesion: direct examination, no delay.")
    elif not pref:
        rec = "Physical (face-to-face)"
        why.append("Declines remote assessment: never assigned against stated preference.")
    elif dev and con and lit and priv and not lang:
        rec = "Remote, diagnostic-grade capture (P2)"
        why.append("Device, upload, confidence and privacy are all in place.")
        why.append("Distance above about 40 km: travel avoided is the main gain." if dist >= 40
                   else "Short distance: the gain is small and staff time decides.")
        if mob:
            why.append("Mobility limited: remote care also removes a burdensome journey.")
    elif site:
        rec = "Hybrid: assisted capture at a local site (P4)"
        for ok, m in ((dev, "No suitable device."), (con, "Upload unreliable."), (lit, "Low confidence and no help."),
                      (priv, "No privacy at home."), (not lang, "Needs language or cognition support.")):
            if not ok:
                why.append(m)
        why.append("A capture site is reachable.")
    else:
        rec = "Physical (face-to-face)"
        why.append("Remote conditions not met and no capture site reachable: record an eligibility gap.")
    st.success(f"Recommendation: {rec}")
    st.write("\n".join(f"- {w}" for w in why))
    st.caption("Rules are a design proposal from the accessibility screen, not clinically validated.")

with tabs[5]:
    st.markdown(
        "**Method.** Carbon = travel (distance x mode factor x (1 + companion) x in-person attendances) + room energy "
        "+ device and network. Cost = staff minutes x rate + patient travel x rate. Both are divided by cancers "
        "detected, and a pathway below the direct-referral yield is inadmissible.\n\n"
        "**Limits.** Illustrative inputs; no rebound effects, patient time, caregiver burden or waiting time; staff "
        "cost is an assumption.\n\n**AI use.** Generative AI assisted the code and documentation; disclose it in your appendix.")
