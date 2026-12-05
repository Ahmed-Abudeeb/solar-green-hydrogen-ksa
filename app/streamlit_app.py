"""Streamlit explorer for the solar-to-hydrogen study.

    streamlit run app/streamlit_app.py

Runs from the committed results only (no raw data download needed).
"""
import copy
import sys
from dataclasses import replace
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from h2opt.config import SITES, TABLES, Plant, default_assumptions  # noqa: E402
from h2opt.economics import annual_kpis, crf  # noqa: E402
from h2opt.simulate import simulate_year  # noqa: E402

FC_DIR = ROOT / "results" / "forecasts"
MODELS = {"persistence": "Persistence", "smart_persistence": "Smart persistence",
          "lightgbm": "LightGBM", "lstm": "LSTM"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

st.set_page_config(page_title="Solar H2 KSA", layout="wide")


@st.cache_data
def load_fc(site, name):
    df = pd.read_csv(FC_DIR / f"{site}_{name}.csv", index_col=0)
    df.index = pd.to_datetime(df.index)
    df.columns = df.columns.astype(int)
    return df


@st.cache_data
def load_table(name):
    return pd.read_csv(TABLES / name)


def hourly(df, start, days):
    sub = df.loc[start: start + pd.Timedelta(days=days - 1)]
    return pd.Series(sub.values.ravel(), index=pd.date_range(sub.index[0], periods=sub.size, freq="h"))


st.title("Solar-powered green hydrogen in Saudi Arabia")
st.caption("PVGIS-SARAH3 hourly PV · day-ahead ML forecasting · PEM electrolyser MILP (Pyomo + HiGHS) · LCOH")

site = st.sidebar.selectbox("Site", list(SITES), format_func=lambda k: SITES[k].name)
regime = st.sidebar.radio("Grid regime", ["grid_backed", "low_carbon"],
                          format_func=lambda r: "Grid-backed (unconstrained)" if r == "grid_backed"
                          else "Low-carbon (CI ≤ 3.38 kgCO₂/kg)")

tab1, tab2, tab3 = st.tabs(["1 · PV forecasts", "2 · Design & economics explorer", "3 · Run a scheduling scenario"])

# ---------------------------------------------------------------- forecasts
with tab1:
    m = load_table("forecast_metrics.csv")
    st.subheader("Test-year (2023) day-ahead forecast skill, daylight hours")
    st.dataframe(m[m.site == SITES[site].name].drop(columns="site").set_index("model").round(3),
                 use_container_width=True)
    act = load_fc(site, "actual")
    c1, c2 = st.columns([1, 3])
    start = c1.date_input("Week starting", value=pd.Timestamp("2023-04-15"),
                          min_value=act.index[0].date(), max_value=(act.index[-1] - pd.Timedelta(days=7)).date())
    chosen = c1.multiselect("Models", list(MODELS), default=["persistence", "lightgbm", "lstm"],
                            format_func=MODELS.get)
    start = pd.Timestamp(start)
    frames = [pd.DataFrame({"time": hourly(act, start, 7).index, "PV (kW/kWp)": hourly(act, start, 7).values,
                            "series": "Actual"})]
    for k in chosen:
        s = hourly(load_fc(site, k), start, 7)
        frames.append(pd.DataFrame({"time": s.index, "PV (kW/kWp)": s.values, "series": MODELS[k]}))
    data = pd.concat(frames)
    domain = ["Actual"] + [MODELS[k] for k in MODELS]
    chart = alt.Chart(data).mark_line(strokeWidth=2).encode(
        x="time:T", y="PV (kW/kWp):Q",
        color=alt.Color("series:N", scale=alt.Scale(domain=domain, range=["#9c9c9c", COLORS[1], COLORS[3], COLORS[0], COLORS[6]])),
        tooltip=["time:T", "series:N", alt.Tooltip("PV (kW/kWp):Q", format=".3f")]).properties(height=320)
    c2.altair_chart(chart, use_container_width=True)

# ---------------------------------------------------------------- explorer
with tab2:
    sens = load_table("sensitivity.csv")
    A0 = default_assumptions()
    st.subheader("Re-price the simulated designs")
    st.caption("Each design below was simulated for a full year (perfect foresight). Changing costs here re-prices "
               "the stored energy flows instantly; the dispatch itself is not re-optimised (a good approximation "
               "because capex barely affects hourly dispatch).")
    c = st.columns(5)
    pv_cx = c[0].slider("PV capex ($/kW)", 300, 1000, int(A0.pv.capex_per_kW), 25)
    el_cx = c[1].slider("Electrolyser capex ($/kW)", 400, 2500, int(A0.el.capex_per_kW), 50)
    bat_f = c[2].slider("Battery cost (× base)", 0.4, 1.6, 1.0, 0.05)
    grid_p = c[3].slider("Grid tariff ($/MWh)", 20, 120, int(A0.grid.tariff_per_MWh), 2)
    wacc = c[4].slider("WACC (%)", 3.0, 12.0, 100 * A0.fin.wacc, 0.5) / 100

    def reprice(df):
        f_crf = lambda n: crf(wacc, n) / crf(A0.fin.wacc, n)
        out = df.copy()
        k_pv, k_el = pv_cx / A0.pv.capex_per_kW, el_cx / A0.el.capex_per_kW
        out["LCOH PV capex ($/kg)"] *= k_pv * f_crf(A0.pv.lifetime_yr)
        out["LCOH Electrolyser capex ($/kg)"] *= k_el * f_crf(A0.el.lifetime_yr)
        out["LCOH Electrolyser O&M ($/kg)"] *= k_el
        out["LCOH Stack replacement ($/kg)"] *= k_el
        bat_capex_share = 1 / (1 + A0.bat.fixed_om_frac / crf(A0.fin.wacc, A0.bat.lifetime_yr))
        out["LCOH Battery capex+O&M ($/kg)"] *= bat_f * (bat_capex_share * f_crf(A0.bat.lifetime_yr) + (1 - bat_capex_share))
        out["LCOH Grid electricity ($/kg)"] *= grid_p / A0.grid.tariff_per_MWh
        comps = [k for k in out.columns if k.startswith("LCOH ") and k != "LCOH ($/kg)"]
        out["LCOH ($/kg)"] = out[comps].sum(axis=1)
        return out

    sub = reprice(sens[(sens.site == site) & (sens.regime == regime)])
    pv_el = sub[sub.study == "pv_el"]
    st.markdown("**LCOH ($/kg) vs PV and electrolyser size** (battery 40 MWh, tank 8 t)")
    heat = alt.Chart(pv_el).mark_rect().encode(
        x=alt.X("el_MW:O", title="Electrolyser (MW)"), y=alt.Y("pv_MWp:O", title="PV (MWp)", sort="descending"),
        color=alt.Color("LCOH ($/kg):Q", scale=alt.Scale(scheme="blues", reverse=True)),
        tooltip=["pv_MWp", "el_MW", alt.Tooltip("LCOH ($/kg):Q", format=".2f"),
                 alt.Tooltip("Grid share of electricity (%):Q", format=".1f"),
                 alt.Tooltip("PV curtailment (%):Q", format=".1f"),
                 alt.Tooltip("Carbon intensity (kgCO2/kgH2):Q", format=".2f"),
                 alt.Tooltip("Unmet demand (%):Q", format=".2f")])
    text = heat.mark_text(fontSize=12).encode(text=alt.Text("LCOH ($/kg):Q", format=".2f"),
                                              color=alt.value("#191919"))
    st.altair_chart((heat + text).properties(height=280), use_container_width=True)
    best = pv_el.loc[pv_el["LCOH ($/kg)"].idxmin()]
    st.success(f"Cheapest design at these prices: **{best.pv_MWp:.0f} MWp PV + {best.el_MW:.0f} MW PEM → "
               f"{best['LCOH ($/kg)']:.2f} $/kg**, grid share {best['Grid share of electricity (%)']:.1f} %, "
               f"{best['Carbon intensity (kgCO2/kgH2)']:.2f} kgCO₂/kg H₂")
    stor = sub[sub.study == "storage"]
    if len(stor):
        st.markdown("**LCOH ($/kg) vs storage** (120 MWp PV, 50 MW PEM)")
        h2 = alt.Chart(stor).mark_rect().encode(
            x=alt.X("tank_t:O", title="H₂ tank (t)"), y=alt.Y("bat_MWh:O", title="Battery (MWh)", sort="descending"),
            color=alt.Color("LCOH ($/kg):Q", scale=alt.Scale(scheme="blues", reverse=True)),
            tooltip=["bat_MWh", "tank_t", alt.Tooltip("LCOH ($/kg):Q", format=".2f"),
                     alt.Tooltip("Unmet demand (%):Q", format=".2f")])
        st.altair_chart((h2 + h2.mark_text(fontSize=12).encode(text=alt.Text("LCOH ($/kg):Q", format=".2f"),
                                                                color=alt.value("#191919"))).properties(height=260),
                        use_container_width=True)
    else:
        st.info("Storage sweep was run for Riyadh only.")

# ---------------------------------------------------------------- live scenario
with tab3:
    st.subheader("Solve the two-stage MILP live")
    st.caption("Day-ahead commitment with the chosen forecast, real-time re-dispatch with actual PV. "
               "Costs are annualised from the simulated window.")
    c = st.columns(4)
    pv = c[0].number_input("PV (MWp)", 20.0, 400.0, 120.0, 10.0)
    el = c[1].number_input("Electrolyser (MW)", 10.0, 200.0, 50.0, 5.0)
    bat = c[2].number_input("Battery (MWh, 4-h)", 0.0, 400.0, 40.0, 10.0)
    tank = c[3].number_input("H₂ tank (t)", 0.5, 50.0, 8.0, 0.5)
    c = st.columns(4)
    model = c[0].selectbox("Forecast", ["perfect"] + list(MODELS),
                           format_func=lambda k: "Perfect foresight" if k == "perfect" else MODELS[k])
    start = pd.Timestamp(c[1].date_input("Start", value=pd.Timestamp("2023-04-12"), key="s3"))
    days = c[2].slider("Days", 1, 21, 7)
    demand = c[3].number_input("H₂ demand (t/day)", 1.0, 50.0, 10.0, 1.0)
    c = st.columns(4)
    min_load = c[0].slider("Min load (%)", 0, 40, 10) / 100
    ramp = c[1].slider("Ramp limit (%/h)", 10, 100, 50) / 100
    tariff = c[2].slider("Grid tariff ($/MWh) ", 20, 150, 48, 2)
    imb = c[3].slider("Imbalance price multiplier", 1.0, 3.0, 1.5, 0.1)
    if st.button("Run optimisation", type="primary"):
        A = copy.deepcopy(default_assumptions())
        A.el.min_load, A.el.ramp_rate = min_load, ramp
        A.grid.tariff_per_MWh, A.grid.imbalance_mult = tariff, imb
        A.demand.h2_t_per_day = demand
        if regime == "low_carbon":
            A.grid.ci_cap_kg_per_kg = 3.38
        plant = replace(Plant(), pv_MWp=pv, el_MW=el, bat_MWh=bat, bat_MW=bat / 4, tank_t=tank)
        act = load_fc(site, "actual").loc[start: start + pd.Timedelta(days=days - 1)]
        fc = None if model == "perfect" else load_fc(site, model).loc[act.index]
        with st.spinner(f"Solving {2 * days} MILPs with HiGHS..."):
            real, plan = simulate_year(act, fc, plant, A)
        k = annual_kpis(real, plant, A)
        cols = st.columns(5)
        cols[0].metric("LCOH", f"{k['LCOH ($/kg)']:.2f} $/kg")
        cols[1].metric("Grid share", f"{k['Grid share of electricity (%)']:.1f} %")
        cols[2].metric("PV curtailed", f"{k['PV curtailment (%)']:.1f} %")
        cols[3].metric("Carbon intensity", f"{k['Carbon intensity (kgCO2/kgH2)']:.2f} kg/kg")
        cols[4].metric("Unmet demand", f"{k['Unmet demand (%)']:.2f} %")
        df = real.reset_index(names="time")
        src = df.melt("time", ["pv", "d", "g"], "source", "MW").replace(
            {"pv": "PV used", "d": "Battery discharge", "g": "Grid import"})
        area = alt.Chart(src).mark_area(opacity=0.85).encode(
            x="time:T", y=alt.Y("MW:Q", stack=True, title="Power (MW)"),
            color=alt.Color("source:N", scale=alt.Scale(domain=["PV used", "Battery discharge", "Grid import"],
                                                        range=[COLORS[3], COLORS[2], COLORS[0]])),
            tooltip=["time:T", "source:N", alt.Tooltip("MW:Q", format=".1f")])
        load_line = alt.Chart(df).mark_line(color=COLORS[6], strokeWidth=2, interpolate="step-after").encode(
            x="time:T", y=alt.Y("p:Q", title="Power (MW)"), tooltip=[alt.Tooltip("p:Q", title="Electrolyser MW", format=".1f")])
        pv_line = alt.Chart(df).mark_line(color="#191919", strokeWidth=1).encode(x="time:T", y=alt.Y("pv_av:Q", title="Power (MW)"))
        st.altair_chart((area + load_line + pv_line).properties(height=300, title="Power balance (black = PV available, violet = electrolyser)"),
                        use_container_width=True)
        tank_df = pd.DataFrame({"time": real.index, "Realised": real["L"] / 1000, "Day-ahead plan": plan["L"] / 1000}
                               ).melt("time", var_name="series", value_name="t H2")
        st.altair_chart(alt.Chart(tank_df).mark_line(strokeWidth=2).encode(
            x="time:T", y="t H2:Q", strokeDash="series:N", color=alt.value(COLORS[0]),
            tooltip=["time:T", "series:N", alt.Tooltip("t H2:Q", format=".2f")]).properties(height=200, title="H₂ tank level"),
            use_container_width=True)
        with st.expander("LCOH breakdown"):
            st.dataframe(pd.Series({kk.replace("LCOH ", "").replace(" ($/kg)", ""): v for kk, v in k.items()
                                    if kk.startswith("LCOH ") and kk != "LCOH ($/kg)"}, name="$/kg").round(3))
