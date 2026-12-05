"""Train/evaluate day-ahead PV forecasters for every site; save test-year forecasts + metrics.

    python scripts/run_forecasting.py
Outputs: results/forecasts/<site>_<model>.csv, results/tables/forecast_metrics.csv
"""
import warnings

import numpy as np
import pandas as pd

from h2opt import forecast as F
from h2opt.config import RESULTS, SITES, TABLES, TEST_YEAR
from h2opt.data import load_site

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")

OUT = RESULTS / "forecasts"
LSTM_SEEDS = (0, 1, 2)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, site in SITES.items():
        fr = F.build_daily_frames(load_site(key))
        te = pd.to_datetime(fr["pv"].index).year == TEST_YEAR
        fcs = {
            "persistence": F.forecast_persistence(fr),
            "smart_persistence": F.forecast_smart_persistence(fr),
        }
        fcs["lightgbm"], model = F.forecast_lgbm(fr, return_model=True)
        imp = pd.Series(model.booster_.feature_importance("gain"), index=F.FEATURES)
        (imp / imp.sum()).sort_values(ascending=False).to_csv(TABLES / f"lgbm_importance_{key}.csv")
        lstm_runs = [F.forecast_lstm(fr, seed=s) for s in LSTM_SEEDS]
        for s, run in zip(LSTM_SEEDS, lstm_runs):
            m = F.metrics(fr["pv"][te], run[te], fr["cs"][te])
            print(f"  {key} LSTM seed {s}: RMSE {m['RMSE (kW/kWp)']:.4f}")
        fcs["lstm"] = sum(lstm_runs) / len(lstm_runs)          # 3-seed ensemble
        fr["pv"][te].to_csv(OUT / f"{key}_actual.csv")
        fr["cs"][te].to_csv(OUT / f"{key}_clearsky.csv")
        base = None
        for name, fc in fcs.items():
            fc[te].to_csv(OUT / f"{key}_{name}.csv")
            m = F.metrics(fr["pv"][te], fc[te], fr["cs"][te])
            if name == "persistence":
                base = m["RMSE (kW/kWp)"]
            m["Skill vs persistence (%)"] = 100 * (1 - m["RMSE (kW/kWp)"] / base)
            rows.append({"site": site.name, "model": name, **m})
            print(f"{site.name:14s} {name:18s} RMSE {m['RMSE (kW/kWp)']:.4f}  skill {m['Skill vs persistence (%)']:5.1f}%")
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "forecast_metrics.csv", index=False, float_format="%.4f")
    print(df.round(3).to_string(index=False))
