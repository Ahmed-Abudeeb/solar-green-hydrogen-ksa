"""PEM electrolyzer part-load efficiency, derived from a polarization curve.

Why not a constant efficiency? Two effects pull in opposite directions:
  * Stack: cell voltage rises with current density (activation + ohmic
    overpotential), so the *stack* is MORE efficient at part load.
  * Balance of plant: pumps, controls, rectifier standby draw a roughly fixed
    load, so the *system* becomes LESS efficient near minimum load.
The result is a concave H2-vs-power curve with a peak system efficiency at
~25-40 % load. A schedule optimizer that ignores this will mis-value part-load
operation -- which is exactly what a solar-following electrolyzer does.

Cell model (per cell, T = 70 C, 30 bar cathode):
    V(j) = E_rev + b * ln(j / j0) + R_ohm * j
with Tafel-like slope b, exchange current density j0 and area-specific
resistance R_ohm chosen so that V(2 A/cm2) ~ 1.9 V, within the 1.8-2.2 V
range reported for commercial PEM stacks (IRENA 2020, Green Hydrogen Cost
Reduction, Fig. 3.4; Carmo et al. 2013, Int. J. Hydrogen Energy 38, 4901).

H2 production follows Faraday's law: n_H2 = eta_F * I / (2F).
"""
from __future__ import annotations

import numpy as np

from .config import Electrolyzer

F = 96485.0          # C/mol
M_H2 = 2.016e-3      # kg/mol
LHV_kWh_per_kg = 33.33

E_REV = 1.23         # V, incl. ~+0.05 V Nernst term at 30 bar and T-correction at 70 C
B_TAFEL = 0.030      # V (natural-log slope)
J0 = 1e-6            # A/cm2 (effective, lumped anode+cathode)
R_OHM = 0.12         # ohm cm2 (membrane + contacts, Nafion ~ 100-180 um)


def cell_voltage(j: np.ndarray) -> np.ndarray:
    j = np.maximum(j, 1e-9)
    return E_REV + B_TAFEL * np.log(j / J0) + R_OHM * j


def system_curve(el: Electrolyzer, n: int = 200):
    """Return (load_pu, h2_kg_per_MWh_rated_per_h, sec_kWh_per_kg).

    load_pu  : system electrical input as a fraction of rated system power
    h2       : H2 output in kg/h per MW of rated system power
    sec      : specific energy consumption (system, excl. compression), kWh/kg
    """
    j = np.linspace(0.02, el.j_rated, n)
    v = cell_voltage(j)
    p_stack = v * j                          # W/cm2, proportional to stack power
    p_stack_rated = cell_voltage(np.array([el.j_rated]))[0] * el.j_rated
    # System power, normalized so that rated system power = 1
    p_sys_rated = p_stack_rated * (1 + el.bop_prop_frac) / (1 - el.bop_fixed_frac)
    p_sys = (p_stack * (1 + el.bop_prop_frac) + el.bop_fixed_frac * p_sys_rated) / p_sys_rated
    # kg/h per W of stack ... -> per MW rated system
    kg_per_s_per_A = el.faradaic_eff * M_H2 / (2 * F)
    # Stack current per MW rated system: I = P_stack / V ; scale p_stack (W/cm2) -> MW
    scale_MW = 1e6 / p_sys_rated             # cm2 of active area per MW rated system
    current_A = j * scale_MW
    h2 = current_A * kg_per_s_per_A * 3600.0  # kg/h per MW rated
    sec = p_sys * 1000.0 / h2                # kWh/kg
    return p_sys, h2, sec


def pwl_segments(el: Electrolyzer, breakpoints=(None, 0.30, 0.60, 1.0)):
    """Secant (chord) piecewise-linear approximation of the concave H2(P) curve.

    Returns list of (a, b) such that   h <= a * P + b * P_rated * u   for every
    segment, with P in MW, h in kg/h. Because the true curve is concave, the
    minimum over chords is a slight *under*-estimate of production
    (conservative), and the MILP needs no extra binaries for the segments.
    """
    load, h2, _ = system_curve(el)
    bps = [el.min_load if b is None else b for b in breakpoints]
    hp = np.interp(bps, load, h2)
    segs = []
    for i in range(len(bps) - 1):
        a = (hp[i + 1] - hp[i]) / (bps[i + 1] - bps[i])   # kg/h per MW (== kg/MWh)
        b = hp[i] - a * bps[i]                             # kg/h per MW rated (intercept)
        segs.append((float(a), float(b)))
    return segs, np.array(bps), hp


def pwl_eval(segs, load_pu: np.ndarray) -> np.ndarray:
    return np.min([a * load_pu + b for a, b in segs], axis=0)
