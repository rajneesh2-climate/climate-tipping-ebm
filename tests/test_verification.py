"""Verification tests V1-V7 (Section 5 of the project plan).

Run from the project folder:   ~/climate-env/bin/python -m pytest -v tests/
Takes about a minute. Every test should say PASSED.
"""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp, trapezoid
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import constants as c   # noqa: E402
import model as md      # noqa: E402

YEAR = c.SECONDS_PER_YEAR


# ---------------------------------------------------------------------------
# helpers: the R-tipping set-up (same as 03_reproduce_fig7.py)
# ---------------------------------------------------------------------------
def _b_m(b2):
    return c.M * c.I0 * b2 / (4 * c.E_SA * c.SIGMA)


D_FIXED = _b_m(c.B2_INIT) ** 2 - 4 * c.M * c.I0 * (c.A2_INIT - 1) / (4 * c.E_SA * c.SIGMA)


def _a2_for(b2):
    return 1 + c.E_SA * c.SIGMA * (_b_m(b2) ** 2 - D_FIXED) / (c.M * c.I0)


def _tips(r, C=c.C, rtol=1e-9, max_step=0.1):
    def rhs(t, y):
        b2 = (1 - y[1]) * c.B2_INIT + y[1] * c.B2_FINAL
        return [md.dTdt(y[0], a2=_a2_for(b2), b2=b2, C=C), r * y[1] * (1 - y[1])]
    ev = lambda t, y: y[0] - 250.0
    ev.terminal = True
    sol = solve_ivp(rhs, [0, 400], [c.T0_R, c.L0_R], events=ev,
                    rtol=rtol, atol=rtol * 1e-3, max_step=max_step)
    return sol.y[0, -1] < 251


def _critical_rate(C=c.C, rtol=1e-9, max_step=0.1, tol=1e-5):
    lo, hi = 0.05, 0.5
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if _tips(mid, C, rtol, max_step):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# V1: equilibria - closed form, root finder and long simulation agree
# ---------------------------------------------------------------------------
def test_V1_equilibria():
    Tp, Tm = md.equilibria()
    root_p = brentq(md.net_flux, 286.5, 300.0)
    root_m = brentq(md.net_flux, 270.0, 286.5)
    long_run = solve_ivp(lambda t, y: [md.dTdt(y[0])], [0, 2000], [288.0],
                         rtol=1e-12, atol=1e-12).y[0, -1]
    assert abs(Tp - root_p) < 1e-6
    assert abs(Tm - root_m) < 1e-6
    assert abs(Tp - long_run) < 1e-6


# ---------------------------------------------------------------------------
# V2: a small kick decays at the linear rate g'(T+)
# ---------------------------------------------------------------------------
def test_V2_linear_stability():
    Tp = md.equilibria()[0]
    slope = 0.25 * c.M * c.I0 * 2 * c.B2 * Tp - 4 * c.E_SA * c.SIGMA * Tp**3
    g_prime = slope / c.C * YEAR
    sol = solve_ivp(lambda t, y: [md.dTdt(y[0])], [0, 20], [Tp + 0.01],
                    t_eval=np.linspace(0, 20, 201), rtol=1e-11, atol=1e-13)
    fitted = np.polyfit(sol.t, np.log(sol.y[0] - Tp), 1)[0]
    assert abs(fitted - g_prime) / abs(g_prime) < 0.01


# ---------------------------------------------------------------------------
# V3: critical rate does not depend on solver settings
# ---------------------------------------------------------------------------
def test_V3_solver_convergence():
    standard = _critical_rate(rtol=1e-9, max_step=0.1)
    strict = _critical_rate(rtol=1e-11, max_step=0.05)
    assert abs(standard - strict) / strict < 0.001


# ---------------------------------------------------------------------------
# V4: r_c x C is constant (C only sets the time unit)
# ---------------------------------------------------------------------------
def test_V4_scaling_law():
    products = [_critical_rate(C=Cv) * Cv for Cv in (0.8e8, 1.0e8, 1.2e8)]
    assert (max(products) - min(products)) / np.mean(products) < 0.005


# ---------------------------------------------------------------------------
# V5: energy conservation - stored heat equals integrated net flux
# ---------------------------------------------------------------------------
def test_V5_energy_budget():
    F = 1.0
    T0 = md.equilibria()[0]
    sol = solve_ivp(lambda t, y: [md.dTdt(y[0], F=F)], [0, 200], [T0],
                    rtol=1e-11, atol=1e-12, dense_output=True)
    t = np.linspace(0, 200, 200001)                       # years
    T = sol.sol(t)[0]
    heat_stored = c.C * (T[-1] - T[0])                    # J m^-2
    flux_integral = trapezoid(md.net_flux(T, F=F), t * YEAR)   # J m^-2
    assert abs(heat_stored - flux_integral) / abs(heat_stored) < 1e-4


# ---------------------------------------------------------------------------
# V6: noise-induced tipping statistics do not depend on the time step
# ---------------------------------------------------------------------------
def _tipped_fraction(dt, runs=2000, years=200.0, seed=7):
    rng = np.random.default_rng(seed)
    T = np.full(runs, md.equilibria()[0])
    tipped = np.zeros(runs, dtype=bool)
    for _ in range(int(years / dt)):
        T = T + md.dTdt(T) * dt + np.sqrt(c.NOISE_N * dt) * rng.standard_normal(runs)
        tipped |= T < 270.0
        T = np.where(tipped, 270.0, T)                    # freeze tipped runs
    return tipped.mean()


def test_V6_noise_time_step():
    p1, p2 = _tipped_fraction(0.01), _tipped_fraction(0.005)
    p = 0.5 * (p1 + p2)
    standard_error = np.sqrt(2 * p * (1 - p) / 2000)
    assert 0.05 < p < 0.95                                # the test is informative
    assert abs(p1 - p2) < 3 * standard_error


# ---------------------------------------------------------------------------
# V7: reproduction of Ashwin et al. (2012)
# ---------------------------------------------------------------------------
def test_V7_reproduction():
    # with C = 1e8 our critical rate is 0.176 per year (paper: 0.185) ...
    assert abs(_critical_rate(C=1.0e8) - 0.1759) < 0.001
    # ... and r_c x C = const means the paper's value corresponds to C = 9.5e7
    assert abs(_critical_rate(C=0.95e8) - 0.185) < 0.002