import numpy as np

from h2opt.config import Electrolyzer
from h2opt.electrolyzer import cell_voltage, pwl_eval, pwl_segments, system_curve


def test_voltage_in_commercial_range():
    v = cell_voltage(np.array([2.0]))[0]
    assert 1.8 < v < 2.1


def test_system_sec_realistic():
    _, _, sec = system_curve(Electrolyzer())
    assert 50 < sec[-1] < 60          # rated, kWh/kg (IRENA 2020: 50-83)


def test_pwl_is_conservative_and_accurate():
    el = Electrolyzer()
    load, h2, _ = system_curve(el)
    segs, _, _ = pwl_segments(el)
    ll = np.linspace(el.min_load, 1, 100)
    true = np.interp(ll, load, h2)
    approx = pwl_eval(segs, ll)
    assert np.all(approx <= true + 1e-6)              # chords under a concave curve
    assert np.max((true - approx) / true) < 0.02      # < 2 % error
