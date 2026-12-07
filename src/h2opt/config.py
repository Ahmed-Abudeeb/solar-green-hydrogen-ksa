"""Central configuration: sites, paths and ALL techno-economic assumptions.

Every number used in the optimization or the LCOH calculation lives here so
that it can be audited, cited and changed in one place. Sources are given next
to each value; see also the "Assumptions" table in the README.

Currency: 2023 US dollars. 1 USD = 3.75 SAR (fixed peg).
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"

LOCAL_TZ = "Asia/Riyadh"  # UTC+3, no daylight-saving time

# --------------------------------------------------------------------------
# Sites
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Site:
    key: str
    name: str
    lat: float
    lon: float


SITES = {
    # Riyadh: central Najd plateau, hot-desert climate, frequent dust events.
    "riyadh": Site("riyadh", "Riyadh", 24.71, 46.68),
    # NEOM / Oxagon area on the Red Sea coast, near the NEOM Green Hydrogen
    # Company (NGHC) project site.
    "neom": Site("neom", "NEOM (Oxagon)", 28.00, 35.20),
}

YEARS = (2016, 2023)          # PVGIS-SARAH3 covers 2005-2023
TRAIN_YEARS = range(2016, 2022)
VAL_YEAR = 2022
TEST_YEAR = 2023

# PVGIS request: 1 kWp single-axis horizontal N-S tracker, 14 % system losses
# (PVGIS default; covers soiling, wiring, inverter, mismatch). Output is scaled
# linearly to the plant size, i.e. P_pv[MW] = PV_MWp * p_per_kWp / 1000.
PVGIS_PARAMS = dict(pvcalculation=1, peakpower=1, loss=14, trackingtype=1,
                    pvtechchoice="crystSi", mountingplace="free", components=1)


# --------------------------------------------------------------------------
# Techno-economic assumptions
# --------------------------------------------------------------------------
@dataclass
class Electrolyzer:
    """PEM electrolyzer system (stack + balance of plant)."""
    min_load: float = 0.10          # fraction of rated power. PEM: 0-10 % (IRENA 2020, Table 4.1; IEA GHR 2023)
    standby_power: float = 0.01     # fraction of rated kept hot in standby (assumption; keeps stack warm, no H2 out)
    ramp_rate: float = 0.50         # max change in load per hour, fraction of rated.
    #   PEM stacks can ramp 100 %/s (IRENA 2020); the hourly limit here is a
    #   conservative plant-level constraint (thermal management, compressors,
    #   downstream users). Exposed as a parameter for sensitivity.
    cold_start_cost_per_MW: float = 15.0   # $/MW per cold start (degradation proxy, assumption)
    # Electrochemistry (used to derive the efficiency curve, see electrolyzer.py)
    j_rated: float = 2.0            # A/cm2 at rated power (IRENA 2020: PEM 1-2 A/cm2 today)
    T_stack_C: float = 70.0         # operating temperature (IRENA 2020: 50-80 C)
    bop_fixed_frac: float = 0.03    # BoP load independent of current (pumps, controls), fraction of rated
    bop_prop_frac: float = 0.05     # BoP load proportional to stack power (rectifier, cooling)
    faradaic_eff: float = 0.98
    compression_kWh_per_kg: float = 2.0    # 30 -> 200 bar, multi-stage w/ intercooling (~1.5-2.5 kWh/kg; DOE HDSAM)
    # Economics
    capex_per_kW: float = 1400.0    # installed system, $/kW. IEA GHR 2023: 1,700-2,000 $/kW installed
    #   for PEM (2022), IRENA 2020: 700-1,400 $/kW system. 1,400 = optimistic installed value for a
    #   large GCC project with low EPC cost.
    fixed_om_frac: float = 0.03     # of capex per year (IRENA 2020; IEA Future of Hydrogen 2019: 1.5-4 %)
    stack_replacement_frac: float = 0.35   # stack ~ 35 % of system capex (IRENA 2020)
    stack_lifetime_h: float = 70000.0      # 50-80 kh (IEA Future of Hydrogen 2019, Table A.1)
    lifetime_yr: int = 20
    water_L_per_kg: float = 15.0    # 9 L stoichiometric + purification reject (IRENA 2020)
    water_cost_per_m3: float = 1.5  # desalinated seawater, $/m3 (KSA SWPC IWP tariffs ~0.4-0.6 $/m3 + transport)


@dataclass
class PV:
    capex_per_kW: float = 600.0     # $/kWdc, single-axis tracker. IRENA Renewable Power Generation Costs
    #   2023: global weighted avg 758 $/kW; GCC projects among the cheapest worldwide (Sudair, Al Shuaibah).
    fixed_om_per_kW_yr: float = 9.0  # $/kW-yr (IRENA 2023: 7-17 $/kW-yr in the region; NREL ATB 2024 ~ 20)
    lifetime_yr: int = 25


@dataclass
class Battery:
    """Utility-scale Li-ion (LFP)."""
    capex_per_kWh: float = 250.0    # $/kWh energy component
    capex_per_kW: float = 150.0     # $/kW power component  -> 4-h system ~1,150 $/kW,
    #   consistent with NREL ATB 2024 utility-scale 4-h battery (moderate, 2024).
    fixed_om_frac: float = 0.025    # of capex per year (NREL ATB 2024)
    rte: float = 0.90               # round-trip efficiency (AC-AC); split sqrt() charge/discharge
    soc_min: float = 0.10
    lifetime_yr: int = 15


@dataclass
class H2Tank:
    """Compressed-gas storage (~200 bar, steel pressure vessels)."""
    capex_per_kg: float = 500.0     # $/kg H2 capacity, incl. compressor share
    #   (DOE HFTO targets/HDSAM: 400-700 $/kg for pressurized steel; IEA Future of Hydrogen 2019)
    fixed_om_frac: float = 0.02
    min_level: float = 0.10         # cushion gas, fraction of capacity
    lifetime_yr: int = 25


@dataclass
class Grid:
    tariff_per_MWh: float = 48.0    # SEC industrial tariff 0.18 SAR/kWh = 48 $/MWh (ECRA / SEC, since 2018)
    imbalance_mult: float = 1.5     # real-time deviation from day-ahead purchase priced at 1.5x (assumption)
    co2_kg_per_MWh: float = 560.0   # Saudi grid average (Ember / IEA 2023: ~0.55-0.57 kgCO2/kWh)
    max_import_MW: float | None = None   # None = sized to electrolyzer + battery
    ci_cap_kg_per_kg: float | None = None  # optional carbon-intensity cap on grid use (kgCO2/kgH2).
    #   3.38 = EU low-carbon/RFNBO threshold (70 % below the 94 gCO2e/MJ fossil comparator,
    #   Delegated Reg. (EU) 2023/1185). Only scope-2 grid emissions are counted here.
    ci_carryover_days: float = 90.0  # allowance banked from the previous year at 1 Jan (steady
    #   state: every design ends the year with a larger surplus). Compliance is checked on the
    #   reported annual carbon intensity (<= cap  <=>  year-end bank >= opening bank).


@dataclass
class Finance:
    wacc: float = 0.07              # real, project-finance in KSA (IRENA/IEA GCC studies use 5-8 %)


@dataclass
class Demand:
    h2_t_per_day: float = 10.0      # constant offtake (e.g. an ammonia or refinery user), metric tons/day
    unserved_penalty_per_kg: float = 20.0   # $/kg, very high -> demand is effectively hard


@dataclass
class Plant:
    """Plant sizes (the design decision explored in the sensitivity study)."""
    pv_MWp: float = 120.0
    el_MW: float = 50.0
    bat_MW: float = 10.0
    bat_MWh: float = 40.0
    tank_t: float = 8.0


@dataclass
class Assumptions:
    el: Electrolyzer = field(default_factory=Electrolyzer)
    pv: PV = field(default_factory=PV)
    bat: Battery = field(default_factory=Battery)
    tank: H2Tank = field(default_factory=H2Tank)
    grid: Grid = field(default_factory=Grid)
    fin: Finance = field(default_factory=Finance)
    demand: Demand = field(default_factory=Demand)

    def to_dict(self) -> dict:
        return asdict(self)


def default_assumptions() -> Assumptions:
    return Assumptions()


__all__ = [
    "ROOT", "DATA_RAW", "DATA_PROC", "RESULTS", "FIGURES", "TABLES", "LOCAL_TZ",
    "Site", "SITES", "YEARS", "TRAIN_YEARS", "VAL_YEAR", "TEST_YEAR", "PVGIS_PARAMS",
    "Electrolyzer", "PV", "Battery", "H2Tank", "Grid", "Finance", "Demand", "Plant",
    "Assumptions", "default_assumptions", "replace",
]
