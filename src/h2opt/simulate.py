"""Rolling-horizon simulation of a full year: day-ahead commitment + real-time re-dispatch."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import Assumptions, Plant
from .milp import DaySolver

COLS = ["u", "s", "y", "p", "h", "pv", "pv_av", "g", "g_da", "g_up", "g_dn", "c", "d", "E", "L", "unmet"]


def simulate_year(actual_pu: pd.DataFrame, forecast_pu: pd.DataFrame | None, plant: Plant,
                  A: Assumptions, two_stage: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate day by day.

    actual_pu, forecast_pu : (days x 24) PV in MW per MWp (= kW/kWp).
    forecast_pu = None      -> perfect foresight (DA plan = realised dispatch).
    Returns (realised hourly results, day-ahead plan hourly results).
    """
    S = DaySolver(plant, A)
    st = S.initial_state()
    real, plan = [], []
    for date in actual_pu.index:
        act = actual_pu.loc[date].values * plant.pv_MWp
        if forecast_pu is None:
            da = S.solve_da(act, st)
            da["g_da"] = da["g"].copy()
            da["g_up"] = np.zeros(24); da["g_dn"] = np.zeros(24)
            rt = da
        else:
            fc = np.nan_to_num(forecast_pu.loc[date].values) * plant.pv_MWp
            da = S.solve_da(fc, st)
            da_copy = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in da.items()}
            rt = S.solve_rt(act, st, da_copy) if two_stage else da
            da = da_copy
        st = S.next_state(rt, st)
        idx = pd.date_range(pd.Timestamp(date), periods=24, freq="h")
        real.append(pd.DataFrame({k: rt[k] for k in COLS}, index=idx))
        plan.append(pd.DataFrame({k: da[k] for k in COLS if k in da}, index=idx))
    return pd.concat(real), pd.concat(plan)


def _job(args):
    name, actual, fc, plant, A = args
    real, plan = simulate_year(actual, fc, plant, A)
    return name, real, plan


def run_parallel(jobs: list, workers: int = 4) -> dict:
    """jobs: list of (name, actual_pu, forecast_pu|None, plant, A)."""
    out = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for name, real, plan in ex.map(_job, jobs):
            out[name] = (real, plan)
    return out


def _kpi_job(args):
    """Worker that returns only KPIs (keeps inter-process traffic small)."""
    from .economics import annual_kpis
    meta, actual, fc, plant, A = args
    real, _ = simulate_year(actual, fc, plant, A)
    return {**meta, **annual_kpis(real, plant, A)}


def run_kpis_parallel(jobs: list, workers: int = 4) -> list[dict]:
    """jobs: list of (meta_dict, actual_pu, forecast_pu|None, plant, A) -> list of KPI dicts."""
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_kpi_job, jobs))
