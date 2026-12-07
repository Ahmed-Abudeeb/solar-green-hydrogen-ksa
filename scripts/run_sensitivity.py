"""Design sensitivity: PV size x electrolyzer size, and battery x H2 tank size.

Runs the full test year with perfect foresight (design question, separated from the
forecasting question) for each regime.

    python scripts/run_sensitivity.py
Output: results/tables/sensitivity.csv
"""
from dataclasses import replace

import pandas as pd

from _common import load_fc, regime_assumptions
from h2opt.config import TABLES, Plant
from h2opt.simulate import run_kpis_parallel

PV_GRID = [80, 100, 120, 150, 180]
EL_GRID = [35, 45, 55, 70]
BAT_GRID = [0, 20, 40, 80, 160]          # MWh, 4-hour systems (MW = MWh/4)
TANK_GRID = [2, 4, 8, 16, 24]            # metric tons H2

PLAN = {  # site -> regime -> studies
    "riyadh": {"grid_backed": ["pv_el", "storage"], "low_carbon": ["pv_el", "storage"]},
    "neom": {"grid_backed": ["pv_el"], "low_carbon": ["pv_el"]},
}

if __name__ == "__main__":
    import sys
    only = sys.argv[1] if len(sys.argv) > 1 else None   # e.g. "low_carbon": re-run one regime
    base = Plant()
    jobs = []
    for site, regimes in PLAN.items():
        actual = load_fc(site, "actual")
        for regime, studies in regimes.items():
            if only and regime != only:
                continue
            A = regime_assumptions(regime)
            for study in studies:
                if study == "pv_el":
                    plants = [replace(base, pv_MWp=p, el_MW=e) for p in PV_GRID for e in EL_GRID]
                else:
                    plants = [replace(base, bat_MWh=b, bat_MW=b / 4, tank_t=t) for b in BAT_GRID for t in TANK_GRID]
                for pl in plants:
                    meta = dict(site=site, regime=regime, study=study, pv_MWp=pl.pv_MWp, el_MW=pl.el_MW,
                                bat_MW=pl.bat_MW, bat_MWh=pl.bat_MWh, tank_t=pl.tank_t)
                    jobs.append((meta, actual, None, pl, A))
    print(f"{len(jobs)} scenarios")
    rows = run_kpis_parallel(jobs)
    df = pd.DataFrame(rows)
    if only and (TABLES / "sensitivity.csv").exists():
        old = pd.read_csv(TABLES / "sensitivity.csv")
        df = pd.concat([old[old.regime != only], df], ignore_index=True)
    df.to_csv(TABLES / "sensitivity.csv", index=False, float_format="%.4f")
    print(df.groupby(["site", "regime", "study"])["LCOH ($/kg)"].describe().round(2))
