"""Levelized cost of hydrogen (LCOH) and KPIs from a simulated operating year.

LCOH = [ sum_i CRF_i * CAPEX_i + fixed O&M + variable costs ] / H2 delivered

with CRF = r(1+r)^n / ((1+r)^n - 1) per component lifetime n and WACC r.
Variable costs: grid energy (day-ahead + imbalance), cold starts, stack
replacement (charged per operating hour, i.e. stack wear scales with use),
desalinated water.
"""
from __future__ import annotations

import pandas as pd

from .config import Assumptions, Plant


def crf(r: float, n: int) -> float:
    return r * (1 + r) ** n / ((1 + r) ** n - 1)


def annual_kpis(hourly: pd.DataFrame, plant: Plant, A: Assumptions, n_days: int | None = None) -> dict:
    """Compute LCOH breakdown ($/kg) and operating KPIs from the realized (RT) hourly results."""
    el, pv, bat, tank, grid, fin = A.el, A.pv, A.bat, A.tank, A.grid, A.fin
    n_days = n_days or len(hourly) // 24
    scale = 365.0 / n_days                     # annualize if a partial year was simulated
    r = fin.wacc
    tariff, mult = grid.tariff_per_MWh, grid.imbalance_mult

    demand_kg = A.demand.h2_t_per_day * 1000 * n_days
    unmet_kg = hourly["unmet"].sum()
    delivered = (demand_kg - unmet_kg) * scale
    produced = hourly["h"].sum() * scale

    capex = {
        "PV": plant.pv_MWp * 1000 * pv.capex_per_kW,
        "Electrolyzer": plant.el_MW * 1000 * el.capex_per_kW,
        "Battery": plant.bat_MWh * 1000 * bat.capex_per_kWh + plant.bat_MW * 1000 * bat.capex_per_kW,
        "H2 tank": plant.tank_t * 1000 * tank.capex_per_kg,
    }
    life = {"PV": pv.lifetime_yr, "Electrolyzer": el.lifetime_yr, "Battery": bat.lifetime_yr,
            "H2 tank": tank.lifetime_yr}
    ann = {k: capex[k] * crf(r, life[k]) for k in capex}
    om = {
        "PV": plant.pv_MWp * 1000 * pv.fixed_om_per_kW_yr,
        "Electrolyzer": capex["Electrolyzer"] * el.fixed_om_frac,
        "Battery": capex["Battery"] * bat.fixed_om_frac,
        "H2 tank": capex["H2 tank"] * tank.fixed_om_frac,
    }
    grid_da = (hourly["g_da"].sum() if "g_da" in hourly and hourly["g_da"].sum() > 0 else hourly["g"].sum())
    grid_cost = (tariff * grid_da + mult * tariff * hourly.get("g_up", 0).sum()
                 - tariff / mult * hourly.get("g_dn", 0).sum()) * scale
    on_hours = hourly["u"].sum() * scale
    starts = hourly["y"].sum() * scale
    stack = el.stack_replacement_frac * capex["Electrolyzer"] / el.stack_lifetime_h * on_hours
    start_cost = el.cold_start_cost_per_MW * plant.el_MW * starts
    water = produced * el.water_L_per_kg / 1000 * el.water_cost_per_m3

    parts = {
        "PV capex": ann["PV"], "PV O&M": om["PV"],
        "Electrolyzer capex": ann["Electrolyzer"], "Electrolyzer O&M": om["Electrolyzer"],
        "Stack replacement": stack,
        "Battery capex+O&M": ann["Battery"] + om["Battery"],
        "H2 tank capex+O&M": ann["H2 tank"] + om["H2 tank"],
        "Grid electricity": grid_cost, "Cold starts": start_cost, "Water": water,
    }
    total = sum(parts.values())
    grid_MWh = hourly["g"].sum() * scale
    pv_used = hourly["pv"].sum() * scale
    pv_av = hourly["pv_av"].sum() * scale
    el_MWh = hourly["p"].sum() * scale
    out = {f"LCOH {k} ($/kg)": v / delivered for k, v in parts.items()}
    out.update({
        "LCOH ($/kg)": total / delivered,
        "Annual cost (M$)": total / 1e6,
        "Total CAPEX (M$)": sum(capex.values()) / 1e6,
        "H2 delivered (t/yr)": delivered / 1000,
        "Unmet demand (%)": 100 * unmet_kg / demand_kg,
        "Grid import (GWh/yr)": grid_MWh / 1000,
        "Grid share of electricity (%)": 100 * grid_MWh / max(grid_MWh + pv_used, 1e-9),
        "PV curtailment (%)": 100 * (1 - pv_used / max(pv_av, 1e-9)),
        "Electrolyzer capacity factor (%)": 100 * el_MWh / (plant.el_MW * 8760),
        "Electrolyzer operating hours (h/yr)": on_hours,
        "Cold starts (/yr)": starts,
        "Imbalance energy (GWh/yr)": (hourly.get("g_up", 0).sum() + hourly.get("g_dn", 0).sum()) * scale / 1000,
        "Specific energy (kWh/kg, system)": 1000 * el_MWh / max(produced, 1e-9),
        "Carbon intensity (kgCO2/kgH2)": grid_MWh * grid.co2_kg_per_MWh / delivered,
    })
    return out
