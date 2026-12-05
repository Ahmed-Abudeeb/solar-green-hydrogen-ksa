import numpy as np
import pytest

from h2opt.config import Plant, default_assumptions
from h2opt.milp import DaySolver

PV_SHAPE = np.clip(np.sin(np.linspace(-np.pi / 2, 3 * np.pi / 2, 24)), 0, None)  # midday peak


@pytest.fixture(scope="module")
def solved():
    A, pl = default_assumptions(), Plant()
    S = DaySolver(pl, A)
    st = S.initial_state()
    res = S.solve_da(PV_SHAPE * 0.85 * pl.pv_MWp, st)
    return A, pl, st, res


def test_demand_met(solved):
    A, pl, st, r = solved
    assert r["unmet"].sum() < 1e-6


def test_operating_window_and_ramps(solved):
    A, pl, st, r = solved
    on = r["u"] > 0.5
    assert np.all(r["p"][on] >= A.el.min_load * pl.el_MW - 1e-6)
    assert np.all(r["p"][~on] <= 1e-6)
    dp = np.diff(np.r_[st.p, r["p"]])
    assert np.all(dp <= A.el.ramp_rate * pl.el_MW + 1e-6)


def test_mass_and_energy_balance(solved):
    A, pl, st, r = solved
    D = A.demand.h2_t_per_day * 1000 / 24
    L = st.tank_kg + np.cumsum(r["h"] - (D - r["unmet"]))
    assert np.allclose(L, r["L"], atol=1e-3)
    supply = r["pv"] + r["g"] + r["d"]
    load = r["p"] + A.el.standby_power * pl.el_MW * r["s"] + A.el.compression_kWh_per_kg / 1000 * r["h"] + r["c"]
    assert np.allclose(supply, load, atol=1e-4)
    assert np.all(r["pv"] <= r["pv_av"] + 1e-6)


def test_real_time_keeps_commitment():
    A, pl = default_assumptions(), Plant()
    S = DaySolver(pl, A)
    st = S.initial_state()
    da = S.solve_da(PV_SHAPE * pl.pv_MWp, st)
    rt = S.solve_rt(PV_SHAPE * 0.5 * pl.pv_MWp, st, da)      # cloudy reality
    assert np.array_equal(np.round(da["u"]), np.round(rt["u"]))
    assert rt["g_up"].sum() > 0                                  # shortfall bought at imbalance price
    assert rt["unmet"].sum() < 1e-6


def test_low_carbon_budget_banks_unused_allowance():
    import copy
    A = copy.deepcopy(default_assumptions())
    A.grid.ci_cap_kg_per_kg = 3.38
    A.grid.ci_carryover_days = 0.0
    S = DaySolver(Plant(), A)
    st = S.initial_state()
    r = S.solve_da(PV_SHAPE * 0.9 * Plant().pv_MWp, st)
    assert r["g"].sum() <= S.daily_allow + 1e-6            # cap respected
    nxt = S.next_state(r, st)
    assert abs(nxt.grid_bank_MWh - (S.daily_allow - r["g"].sum())) < 1e-6
