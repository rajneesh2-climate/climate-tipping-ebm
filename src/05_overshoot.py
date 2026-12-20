"""E4: Overshoot experiment - magnitude x duration (Section 3.8, headline result).

The forcing briefly crosses the tipping threshold F_c (a cooling), stays beyond it
for a time t_e with peak exceedance A, then returns:
    F(t) = F_c - A * [1 - (2t / t_e)^2]
Theory (Ritchie, Karabacak & Sieber 2019): tipping is avoided when A * t_e^2 < 16 / d_b.

Makes:  results/figures/fig08_overshoot.png
        results/numerical_results/e4_overshoot.csv

Run from the src folder:   ~/climate-env/bin/python 05_overshoot.py   (about a minute)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import constants as c
import model as md

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"
NUM_DIR = ROOT / "results" / "numerical_results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
NUM_DIR.mkdir(parents=True, exist_ok=True)
T_TIPPED = 250.0

# ---------------------------------------------------------------------------
# 1. Fold forcing F_c and the constant d_b (Section 3.8)
# ---------------------------------------------------------------------------
b_m0 = c.M * c.I0 * c.B2 / (4 * c.E_SA * c.SIGMA)
F_c = c.I0 * (c.A2 - 1) / 4 - c.E_SA * c.SIGMA * b_m0**2 / 4


def decay_rate(F):
    """g'(T+) in 1/year at forcing F."""
    Tp = md.equilibria(F=F)[0]
    slope = 0.25 * c.M * c.I0 * 2 * c.B2 * Tp - 4 * c.E_SA * c.SIGMA * Tp**3
    return slope / c.C * c.SECONDS_PER_YEAR


# d_b = (decay rate)^2 / (distance to fold), measured just on the safe side
d_b_values = [decay_rate(F_c + dF) ** 2 / dF for dF in (1e-3, 1e-4, 1e-5)]
d_b = d_b_values[-1]
critical_product = 16 / d_b                     # predicted critical A * t_e^2


# ---------------------------------------------------------------------------
# 2. One overshoot run
# ---------------------------------------------------------------------------
def forcing(t, A, t_e):
    return F_c - A * (1 - (2 * t / t_e) ** 2)


def run(A, t_e, dense=False):
    t0, t1 = -1.5 * t_e, 3.0 * t_e
    T_start = md.equilibria(F=forcing(t0, A, t_e))[0]
    ev = lambda t, y: y[0] - T_TIPPED
    ev.terminal = True
    return solve_ivp(lambda t, y: [md.dTdt(y[0], F=forcing(t, A, t_e))], [t0, t1], [T_start],
                     events=ev, rtol=1e-9, atol=1e-11, max_step=t_e / 200,
                     dense_output=dense)


def tips(A, t_e):
    return run(A, t_e).y[0, -1] < T_TIPPED + 1


def critical_te(A, lo=1.0, hi=5000.0):
    """Longest time beyond the threshold that still avoids tipping (bisection in log t_e)."""
    for _ in range(30):
        mid = np.sqrt(lo * hi)
        if tips(A, mid):
            hi = mid
        else:
            lo = mid
    return np.sqrt(lo * hi)


# ---------------------------------------------------------------------------
# 3. Find the tip / no-tip boundary for a range of amplitudes
# ---------------------------------------------------------------------------
amplitudes = np.geomspace(0.002, 0.5, 14)       # peak exceedance A [W m^-2]
te_crit = np.array([critical_te(A) for A in amplitudes])
products = amplitudes * te_crit**2

with open(NUM_DIR / "e4_overshoot.csv", "w") as f:
    f.write("A_W_m2,te_crit_years,A_times_te2,theory_16_over_db\n")
    for A, te, p in zip(amplitudes, te_crit, products):
        f.write(f"{A:.5f},{te:.3f},{p:.2f},{critical_product:.2f}\n")

print(f"F_c = {F_c:.4f} W m^-2")
print(f"d_b estimates (dF = 1e-3, 1e-4, 1e-5): {[round(v, 6) for v in d_b_values]}")
print(f"Theory: critical A * t_e^2 = 16 / d_b = {critical_product:.1f}")
print("\n   A (W m^-2)   critical t_e (yr)   A * t_e^2")
for A, te, p in zip(amplitudes, te_crit, products):
    print(f"   {A:9.4f}   {te:15.1f}   {p:11.1f}")

# ---------------------------------------------------------------------------
# 4. Figure 8: (a) two example runs either side of the boundary, (b) the map
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

A_ex = 0.02
te_ex = critical_te(A_ex)
for factor, colour, name in [(0.9, "tab:blue", "0.9 x critical duration: recovers"),
                             (1.1, "tab:red", "1.1 x critical duration: tips")]:
    sol = run(A_ex, factor * te_ex)
    ax1.plot(sol.t, sol.y[0], color=colour, lw=1.8, label=name)
ax1.set_xlabel("Time relative to peak forcing (years)")
ax1.set_ylabel("Temperature (K)")
ax1.set_ylim(270, 295)
ax1.set_title(f"(a) Overshoot with peak exceedance A = {A_ex} W m$^{{-2}}$")
ax1.legend(fontsize=8, loc="lower left")

# coarse tip / no-tip background
A_grid = np.geomspace(0.002, 0.5, 18)
te_grid = np.geomspace(5, 2000, 18)
tipped = np.array([[tips(A, te) for A in A_grid] for te in te_grid])
ax2.pcolormesh(A_grid, te_grid, tipped, cmap="RdBu_r", alpha=0.25, shading="nearest")
ax2.plot(amplitudes, te_crit, "ko", label="simulated boundary")
A_line = np.geomspace(0.002, 0.5, 200)
ax2.plot(A_line, np.sqrt(critical_product / A_line), "k--",
         label=r"theory: $A\,t_e^2 = 16/d_b$")
ax2.set_xscale("log")
ax2.set_yscale("log")
ax2.set_xlabel("Peak exceedance beyond threshold A (W m$^{-2}$)")
ax2.set_ylabel("Time beyond threshold t$_e$ (years)")
ax2.set_title("(b) Red: tips   Blue: recovers")
ax2.legend(fontsize=8, loc="upper right")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig08_overshoot.png", dpi=300)
print(f"\nFigure saved to: {FIG_DIR / 'fig08_overshoot.png'}")