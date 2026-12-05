"""Rolling day-ahead MILP scheduling for the test year with each PV forecast.

For every site x grid regime x design x forecast: day-ahead commitment with the forecast,
real-time re-dispatch with actual PV, then LCOH. 'perfect' = perfect foresight.

Designs
  * reference : 120 MWp PV / 50 MW PEM / 10 MW-40 MWh battery / 8 t tank (grid-backed only)
  * optimised : cheapest PV x electrolyser combination from run_sensitivity.py that meets
                >= 99.5 % of demand (run that script first).

    python scripts/run_sensitivity.py && python scripts/run_scheduling.py
Outputs: results/tables/scheduling_forecast_comparison.csv, results/tables/designs.csv,
         results/dispatch/*.parquet (git-ignored)
"""
from dataclasses import replace

import pandas as pd

from _common import CI_CAP, FORECASTS, load_fc, regime_assumptions
from h2opt.config import RESULTS, SITES, TABLES, Plant
from h2opt.economics import annual_kpis
from h2opt.simulate import run_parallel

REGIMES = ["grid_backed", "low_carbon"]
MAX_UNMET = 0.5   # % of demand


def optimised_designs() -> dict:
    sens = pd.read_csv(TABLES / "sensitivity.csv")
    ok = (sens["Unmet demand (%)"] <= MAX_UNMET) & ((sens.regime != "low_carbon") |
                                                    (sens["Carbon intensity (kgCO2/kgH2)"] <= CI_CAP + 1e-3))
    sens = sens[(sens.study == "pv_el") & ok]
    out = {}
    for (site, regime), d in sens.groupby(["site", "regime"]):
        b = d.loc[d["LCOH ($/kg)"].idxmin()]
        out[(site, regime)] = replace(Plant(), pv_MWp=float(b.pv_MWp), el_MW=float(b.el_MW))
    return out


if __name__ == "__main__":
    opt = optimised_designs()
    jobs, meta, designs = [], {}, []
    for site in SITES:
        actual = load_fc(site, "actual")
        for regime in REGIMES:
            A = regime_assumptions(regime)
            plants = {"optimised": opt[(site, regime)]}
            if regime == "grid_backed":
                plants["reference"] = Plant()
            for dname, plant in plants.items():
                designs.append(dict(site=site, regime=regime, design=dname, **plant.__dict__))
                for fc in FORECASTS:
                    name = f"{site}|{regime}|{dname}|{fc}"
                    jobs.append((name, actual, None if fc == "perfect" else load_fc(site, fc), plant, A))
                    meta[name] = (site, regime, dname, fc, A, plant)
    pd.DataFrame(designs).to_csv(TABLES / "designs.csv", index=False)
    print(pd.DataFrame(designs).to_string(index=False))
    res = run_parallel(jobs)
    rows = []
    out = RESULTS / "dispatch"
    out.mkdir(exist_ok=True)
    for name, (real, plan) in res.items():
        site, regime, dname, fc, A, plant = meta[name]
        rows.append({"site": site, "regime": regime, "design": dname, "forecast": fc,
                     "pv_MWp": plant.pv_MWp, "el_MW": plant.el_MW, **annual_kpis(real, plant, A)})
        if site == "riyadh" and fc in ("perfect", "persistence", "lightgbm"):
            real.to_parquet(out / f"{site}_{regime}_{dname}_{fc}_realised.parquet")
            plan.to_parquet(out / f"{site}_{regime}_{dname}_{fc}_plan.parquet")
    df = pd.DataFrame(rows)
    ref = df[df.forecast == "perfect"].set_index(["site", "regime", "design"])["LCOH ($/kg)"]
    df["LCOH penalty vs perfect ($/kg)"] = df.apply(
        lambda r: r["LCOH ($/kg)"] - ref[(r.site, r.regime, r.design)], axis=1)
    df.to_csv(TABLES / "scheduling_forecast_comparison.csv", index=False, float_format="%.4f")
    cols = ["site", "regime", "design", "forecast", "LCOH ($/kg)", "LCOH penalty vs perfect ($/kg)",
            "Imbalance energy (GWh/yr)", "Grid share of electricity (%)", "Carbon intensity (kgCO2/kgH2)",
            "Unmet demand (%)"]
    print(df[cols].round(3).to_string(index=False))
