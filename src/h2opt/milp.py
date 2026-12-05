"""Daily MILP for PV + battery + PEM electrolyser + H2 tank + grid backup (Pyomo / HiGHS).

Time step: 1 h, horizon: one local day (t = 0..23).

Decision variables (per hour t)
  u_t, s_t in {0,1}, y_t in [0,1]   electrolyser on / hot-standby / cold start
  p_t   >= 0  [MW]          electrolyser system power (stack + BoP)
  h_t   >= 0  [kg/h]        H2 production
  pv_t  >= 0  [MW]          PV power used (rest is curtailed; no export)
  g_t   >= 0  [MW]          grid import
  c_t, d_t >= 0 [MW]        battery charge / discharge
  E_t   [MWh], L_t [kg]     battery energy, tank inventory

Key constraints
  power balance  pv_t + g_t + d_t = p_t + P_sb*s_t + e_comp*h_t + c_t
  load window    p_min*u_t <= p_t <= P_el*u_t
  efficiency     h_t <= a_k p_t + b_k P_el u_t        for each PWL segment k (concave curve)
  states         u_t + s_t <= 1 ;  s_t <= u_{t-1} + s_{t-1}  (standby only from a warm stack)
  cold start     y_t >= u_t - u_{t-1} - s_{t-1}
  ramping        p_t - p_{t-1} <= R ;  p_{t-1} - p_t <= R + P_el (1 - u_t)
  battery        E_t = E_{t-1} + eta c_t - d_t / eta,  SOC limits, power limits
  tank           L_t = L_{t-1} + h_t - (D - unmet_t), L_min <= L_t <= L_max
  terminal       E_23 >= E_ref - slack,  L_23 >= L_ref - slack   (no "borrowing" from tomorrow)
  optional CI    sum_t g_t <= daily allowance + banked unused allowance   (low-carbon H2 policy,
                 allowance = CI_cap * D_day / EF_grid; annual compliance, no borrowing)

Objective: grid energy cost + cold-start cost + stack-wear cost per operating hour
           + water cost + penalties on unmet demand / terminal slack
           - terminal credit for ending the day warm (avoids end-of-horizon myopia).

Two modes
  * "da" (day-ahead): PV = forecast. Gives the commitment (u, s) and the grid purchase plan.
  * "rt" (real-time): PV = actual, (u, s) FIXED to the day-ahead decision. Grid deviations
    from the day-ahead plan are settled at an imbalance price. The RT stage sees the whole
    actual day, so it is an optimistic (lower-bound) estimate of forecast-error cost.

The model is built once and re-solved day after day with a *persistent* HiGHS
interface (only mutable parameters change), which is ~10x faster than rebuilding.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyomo.environ as pyo

from .config import Assumptions, Plant
from .electrolyzer import pwl_segments

T = range(24)


@dataclass
class State:
    """Carried from one day to the next."""
    tank_kg: float
    bat_MWh: float
    u: int = 0
    s: int = 0
    p: float = 0.0
    grid_bank_MWh: float = 0.0   # unused low-carbon grid allowance carried forward


def build_day_model(plant: Plant, A: Assumptions) -> pyo.ConcreteModel:
    el, bat, tank, grid = A.el, A.bat, A.tank, A.grid
    segs, _, _ = pwl_segments(el)
    m = pyo.ConcreteModel()
    m.T = pyo.Set(initialize=T, ordered=True)
    P_el = plant.el_MW
    D = A.demand.h2_t_per_day * 1000 / 24.0  # kg/h constant offtake
    eta = np.sqrt(bat.rte)
    L_max = plant.tank_t * 1000
    L_min = tank.min_level * L_max
    E_max = plant.bat_MWh
    E_min = bat.soc_min * E_max
    G_max = grid.max_import_MW if grid.max_import_MW is not None else \
        P_el * (1 + el.compression_kWh_per_kg * 20 / 1000) + plant.bat_MW + 1
    m.L_ref = 0.5 * (L_max + L_min) if L_max > 0 else 0.0
    m.E_ref = 0.5 * (E_max + E_min) if E_max > 0 else 0.0

    # ---- mutable parameters (updated every day) ----
    m.pv_av = pyo.Param(m.T, initialize=0.0, mutable=True)
    m.L0 = pyo.Param(initialize=m.L_ref, mutable=True)
    m.E0 = pyo.Param(initialize=m.E_ref, mutable=True)
    m.u0 = pyo.Param(initialize=0, mutable=True)
    m.s0 = pyo.Param(initialize=0, mutable=True)
    m.p0 = pyo.Param(initialize=0.0, mutable=True)
    m.g_da = pyo.Param(m.T, initialize=0.0, mutable=True)     # used in RT mode
    m.rt = pyo.Param(initialize=0, mutable=True)                # 0 = DA, 1 = RT

    # ---- variables ----
    m.u = pyo.Var(m.T, domain=pyo.Binary)
    m.s = pyo.Var(m.T, domain=pyo.Binary)
    m.y = pyo.Var(m.T, bounds=(0, 1))   # continuous: integral at optimum since u, s are binary and y is penalised
    m.p = pyo.Var(m.T, bounds=(0, P_el))
    m.h = pyo.Var(m.T, bounds=(0, None))
    m.pv = pyo.Var(m.T, bounds=(0, None))
    m.g = pyo.Var(m.T, bounds=(0, G_max))
    m.g_up = pyo.Var(m.T, bounds=(0, None))     # RT import above DA plan
    m.g_dn = pyo.Var(m.T, bounds=(0, None))     # RT import below DA plan
    m.c = pyo.Var(m.T, bounds=(0, plant.bat_MW))
    m.d = pyo.Var(m.T, bounds=(0, plant.bat_MW))
    m.E = pyo.Var(m.T, bounds=(E_min, E_max))
    m.L = pyo.Var(m.T, bounds=(L_min, L_max))
    m.unmet = pyo.Var(m.T, bounds=(0, D))
    m.slack_L = pyo.Var(bounds=(0, None))
    m.slack_E = pyo.Var(bounds=(0, None))

    e_comp = el.compression_kWh_per_kg / 1000.0   # MWh/kg

    def prev(var, t, init):
        return init if t == 0 else var[t - 1]

    m.pv_lim = pyo.Constraint(m.T, rule=lambda m, t: m.pv[t] <= m.pv_av[t])
    m.balance = pyo.Constraint(m.T, rule=lambda m, t:
                               m.pv[t] + m.g[t] + m.d[t] ==
                               m.p[t] + el.standby_power * P_el * m.s[t] + e_comp * m.h[t] + m.c[t])
    m.p_min = pyo.Constraint(m.T, rule=lambda m, t: m.p[t] >= el.min_load * P_el * m.u[t])
    m.p_max = pyo.Constraint(m.T, rule=lambda m, t: m.p[t] <= P_el * m.u[t])
    m.K = pyo.RangeSet(0, len(segs) - 1)
    m.eff = pyo.Constraint(m.T, m.K, rule=lambda m, t, k:
                           m.h[t] <= segs[k][0] * m.p[t] + segs[k][1] * P_el * m.u[t])
    m.excl = pyo.Constraint(m.T, rule=lambda m, t: m.u[t] + m.s[t] <= 1)
    m.sb_warm = pyo.Constraint(m.T, rule=lambda m, t: m.s[t] <= prev(m.u, t, m.u0) + prev(m.s, t, m.s0))
    m.start = pyo.Constraint(m.T, rule=lambda m, t: m.y[t] >= m.u[t] - prev(m.u, t, m.u0) - prev(m.s, t, m.s0))
    R = el.ramp_rate * P_el
    m.ramp_up = pyo.Constraint(m.T, rule=lambda m, t: m.p[t] - prev(m.p, t, m.p0) <= R)
    m.ramp_dn = pyo.Constraint(m.T, rule=lambda m, t: prev(m.p, t, m.p0) - m.p[t] <= R + P_el * (1 - m.u[t]))
    m.bat = pyo.Constraint(m.T, rule=lambda m, t: m.E[t] == prev(m.E, t, m.E0) + eta * m.c[t] - m.d[t] / eta)
    m.tank = pyo.Constraint(m.T, rule=lambda m, t: m.L[t] == prev(m.L, t, m.L0) + m.h[t] - (D - m.unmet[t]))
    m.term_L = pyo.Constraint(expr=m.L[23] + m.slack_L >= m.L_ref)
    m.term_E = pyo.Constraint(expr=m.E[23] + m.slack_E >= m.E_ref)
    # RT settlement: g = g_da + g_up - g_dn  (in DA mode g_up = g_dn = 0 via big penalty-free bound)
    m.imb = pyo.Constraint(m.T, rule=lambda m, t: m.g[t] == m.g_da[t] + m.g_up[t] - m.g_dn[t])
    # Optional low-carbon policy: cap daily grid energy so that scope-2 emissions stay
    # below a carbon-intensity limit (kgCO2 per kg H2), enforced day by day.
    # The budget is a mutable parameter = today's allowance + unused allowance banked from
    # earlier days (no borrowing from the future), i.e. annual compliance enforced causally.
    m.slack_ci = pyo.Var(bounds=(0, None))
    m.ci_budget = pyo.Param(initialize=1e6, mutable=True)
    if grid.ci_cap_kg_per_kg is not None:
        m.ci_cap = pyo.Constraint(expr=sum(m.g[t] for t in m.T) <= m.ci_budget + m.slack_ci)

    # ---- objective ----
    tariff = grid.tariff_per_MWh
    mult = grid.imbalance_mult
    wear_per_h = el.stack_replacement_frac * el.capex_per_kW * 1000 * P_el / el.stack_lifetime_h  # $/h on
    start_cost = el.cold_start_cost_per_MW * P_el
    water = el.water_L_per_kg / 1000 * el.water_cost_per_m3
    pen = A.demand.unserved_penalty_per_kg
    # In DA mode g_da = 0 and imports are paid at the tariff through g_up (coefficient
    # switches with m.rt, keeping the model linear because m.rt is a parameter).
    m.obj = pyo.Objective(expr=sum(
        tariff * m.g_da[t]
        + (tariff * (1 - m.rt) + mult * tariff * m.rt) * m.g_up[t]
        - (tariff / mult) * m.rt * m.g_dn[t]
        + start_cost * m.y[t] + wear_per_h * m.u[t] + water * m.h[t]
        + pen * m.unmet[t] + 1e-3 * (m.c[t] + m.d[t])      # tiny tie-breaker against cycling
        for t in m.T) + pen * m.slack_L + 200.0 * m.slack_E + 1000.0 * m.slack_ci
        # Terminal credit: ending the day warm (on/standby) avoids tomorrow's cold start.
        # Without it the 24-h horizon is myopic and shuts down every night.
        - start_cost * (m.u[23] + m.s[23]),
        sense=pyo.minimize)
    m._meta = dict(D=D, wear_per_h=wear_per_h, start_cost=start_cost, water=water,
                   tariff=tariff, mult=mult, P_el=P_el, e_comp=e_comp)
    return m


class DaySolver:
    """Persistent HiGHS wrapper: set parameters, solve, read results."""

    def __init__(self, plant: Plant, A: Assumptions, mip_gap: float = 5e-3, time_limit: float = 20.0):
        # 0.5 % relative MIP gap: the last fraction of a percent costs most of the
        # solve time (HiGHS sub-MIP heuristics) and is far below forecast-error effects.
        self.plant, self.A = plant, A
        self.mip_gap, self.time_limit = mip_gap, time_limit
        g = A.grid
        self.daily_allow = (None if g.ci_cap_kg_per_kg is None else
                            g.ci_cap_kg_per_kg * A.demand.h2_t_per_day * 1000 / g.co2_kg_per_MWh)
        self._build()

    def _build(self):
        self.m = build_day_model(self.plant, self.A)
        self.opt = pyo.SolverFactory("appsi_highs")
        self.opt.config.mip_gap = self.mip_gap
        self.opt.config.time_limit = self.time_limit
        self.opt.config.load_solution = True
        self.opt.highs_options = {"threads": 1}   # we parallelise over scenarios instead

    def _solve(self):
        try:
            self.opt.solve(self.m)
        except RuntimeError:
            # Rare failure of the persistent interface after many fix/unfix cycles:
            # rebuild the model from scratch and solve once more.
            snap = {k: pyo.value(getattr(self.m, k)) for k in ["L0", "E0", "u0", "s0", "p0", "rt", "ci_budget"]}
            pv = [pyo.value(self.m.pv_av[t]) for t in T]
            gda = [pyo.value(self.m.g_da[t]) for t in T]
            fixed = {t: (self.m.u[t].fixed, pyo.value(self.m.u[t]), pyo.value(self.m.s[t])) for t in T}
            self._build()
            m = self.m
            for k, v in snap.items():
                getattr(m, k).set_value(v)
            for t in T:
                m.pv_av[t] = pv[t]; m.g_da[t] = gda[t]
                if fixed[t][0]:
                    m.u[t].fix(int(round(fixed[t][1]))); m.s[t].fix(int(round(fixed[t][2])))
                elif snap["rt"] == 0:
                    m.g_dn[t].fix(0.0)
            self.opt.solve(m)

    def initial_state(self) -> State:
        bank = 0.0 if self.daily_allow is None else self.A.grid.ci_carryover_days * self.daily_allow
        return State(tank_kg=pyo.value(self.m.L_ref), bat_MWh=pyo.value(self.m.E_ref), grid_bank_MWh=bank)

    def _set_common(self, pv_MW: np.ndarray, st: State):
        m = self.m
        for t in T:
            m.pv_av[t] = float(max(pv_MW[t], 0.0))
        m.L0 = st.tank_kg
        m.E0 = st.bat_MWh
        m.u0, m.s0, m.p0 = int(st.u), int(st.s), float(st.p)
        if self.daily_allow is not None:
            m.ci_budget = st.grid_bank_MWh + self.daily_allow

    def solve_da(self, pv_fc_MW: np.ndarray, st: State) -> dict:
        m = self.m
        self._set_common(pv_fc_MW, st)
        m.rt = 0
        for t in T:
            m.g_da[t] = 0.0
            m.g_dn[t].fix(0.0)
            m.u[t].unfix(); m.s[t].unfix()
        self._solve()
        return self._collect()

    def solve_rt(self, pv_act_MW: np.ndarray, st: State, da: dict) -> dict:
        """Re-dispatch with actual PV, commitment fixed to the DA decision."""
        m = self.m
        self._set_common(pv_act_MW, st)
        m.rt = 1
        for t in T:
            m.g_da[t] = float(da["g"][t])
            m.u[t].fix(int(round(da["u"][t])))
            m.s[t].fix(int(round(da["s"][t])))
            m.g_dn[t].unfix()
        self._solve()
        out = self._collect()
        m = self.m
        for t in T:
            m.u[t].unfix(); m.s[t].unfix()
        return out

    def _collect(self) -> dict:
        m = self.m
        g = lambda v: np.array([pyo.value(v[t]) for t in T])
        out = {k: g(getattr(m, k)) for k in ["u", "s", "y", "p", "h", "pv", "g", "g_up", "g_dn",
                                             "c", "d", "E", "L", "unmet"]}
        out["pv_av"] = np.array([pyo.value(m.pv_av[t]) for t in T])
        out["g_da"] = np.array([pyo.value(m.g_da[t]) for t in T])
        out["slack_L"] = pyo.value(m.slack_L)
        out["slack_E"] = pyo.value(m.slack_E)
        out["obj"] = pyo.value(m.obj)
        return out

    def next_state(self, res: dict, prev: State | None = None) -> State:
        bank = 0.0
        if self.daily_allow is not None and prev is not None:
            bank = max(0.0, prev.grid_bank_MWh + self.daily_allow - float(res["g"].sum()))
        return State(tank_kg=float(res["L"][-1]), bat_MWh=float(res["E"][-1]),
                     u=int(round(res["u"][-1])), s=int(round(res["s"][-1])), p=float(res["p"][-1]),
                     grid_bank_MWh=bank)
