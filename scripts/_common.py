"""Shared helpers for the experiment scripts."""
import copy

import pandas as pd

from h2opt.config import RESULTS, default_assumptions

FC_DIR = RESULTS / "forecasts"
FORECASTS = ["perfect", "persistence", "smart_persistence", "lightgbm", "lstm"]
CI_CAP = 3.38   # kgCO2/kgH2, EU low-carbon threshold


def load_fc(site: str, name: str) -> pd.DataFrame:
    df = pd.read_csv(FC_DIR / f"{site}_{name}.csv", index_col=0)
    df.index = pd.to_datetime(df.index)
    df.columns = df.columns.astype(int)
    return df


def regime_assumptions(regime: str):
    A = default_assumptions()
    if regime == "low_carbon":
        A = copy.deepcopy(A)
        A.grid.ci_cap_kg_per_kg = CI_CAP
    return A
