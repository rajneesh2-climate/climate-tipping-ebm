"""E5: Forcing magnitude and sign - step forcings from cooling to warming.

For each step forcing F (switched on at year 0, starting from today's warm state):
new equilibrium, warming or cooling, time to reach 95% of the change, and whether it tips.
Also gives the model's equilibrium climate sensitivity (warming for doubled CO2).

Makes:  results/figures/fig09_magnitude.png
        results/numerical_results/e5_magnitude.txt

Run from the src folder:   ~/climate-env/bin/python 06_magnitude.py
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
F_2X = 3.93          # ERF for doubled CO2 [W m^-2], IPCC AR6 WGI Ch. 7 (3.93 +/- 0.47)
AR6_ECS = 3.0        # AR6 best estimate of ECS [K], likely range 2.5-4.0
AR6_ECS_RANGE = (2.5, 4.0)

T0 = md.equilibria()[0]                               # today's warm state, F = 0
b_m0 = c.M * c.I0 * c.B2 / (4 * c.E_SA * c.SIGMA)
F_c = c.I0 * (c.A2 - 1) / 4 - c.E_SA * c.SIGMA * b_m0**2 / 4


def step_run(F, t_end=1000.0):
    ev = lambda t, y: y[0] - T_TIPPED
    ev.terminal = True
    return solve_ivp(lambda t, y: [md.dTdt(y[0], F=F)], [0, t_end], [T0], events=ev,
                     rtol=1e-9, atol=1e-11, max_step=0.5, dense_output=True)


def time_to_95(sol, T_new):
    t = np.linspace(0, sol.t[-1], 20001)
    T = sol.sol(t)[0]
    done = np.abs(T - T_new) <= 0.05 * abs(T_new - T0)
    return t[np.argmax(done)] if done.any() else np.nan


F_values = [-1.0, -0.5, -0.31, -0.29, -0.2, -0.1, 0.5, 1.0, 2.0, 3.0, F_2X, 4.0]
rows = []
for F in F_values:
    T_new = md.equilibria(F=F)[0]
    sol = step_run(F)
    tipped = sol.y[0, -1] < T_TIPPED + 1
    t95 = np.nan if (tipped or T_new is None) else time_to_95(sol, T_new)
    t_tip = sol.t[-1] if tipped else np.nan
    rows.append((F, T_new, tipped, t95, t_tip))

ecs_model = md.equilibria(F=F_2X)[0] - T0
slope = 0.25 * c.M * c.I0 * 2 * c.B2 * T0 - 4 * c.E_SA * c.SIGMA * T0**3
ecs_linear = -F_2X / slope

lines = ["E5: step forcings, starting from today's warm state "
         f"T0 = {T0:.2f} K   (tipping threshold F_c = {F_c:.4f} W m^-2)",
         "   F (W m^-2)   new T+ (K)   change (K)   95% time (yr)   outcome"]
for F, T_new, tipped, t95, t_tip in rows:
    if tipped or T_new is None:
        lines.append(f"   {F:9.2f}    {'none':>9}    {'-':>9}    {'-':>12}    "
                     f"TIPS after {t_tip:.0f} yr")
    else:
        lines.append(f"   {F:9.2f}    {T_new:9.2f}    {T_new - T0:+9.2f}    {t95:12.0f}    stays warm")
lines += [f"Model climate sensitivity (F = {F_2X} W m^-2): {ecs_model:.1f} K",
          f"Linear estimate -F_2x / lambda at today's state: {ecs_linear:.1f} K",
          f"IPCC AR6: best estimate {AR6_ECS} K, likely range {AR6_ECS_RANGE[0]}-{AR6_ECS_RANGE[1]} K"]
(NUM_DIR / "e5_magnitude.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------------------------------------------------------------------------
# Figure 9
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

colours = {-0.5: "tab:red", -0.29: "tab:orange", -0.1: "tab:olive",
           1.0: "tab:cyan", 2.0: "tab:blue", F_2X: "navy"}
for F, col in colours.items():
    sol = step_run(F, t_end=600.0)
    ax1.plot(sol.t, sol.y[0], color=col, lw=1.6, label=f"F = {F:+.2f} W m$^{{-2}}$")
ax1.axhline(T0, color="grey", ls=":", lw=1)
ax1.set_ylim(270, 310)
ax1.set_xlabel("Years after the forcing is switched on")
ax1.set_ylabel("Temperature (K)")
ax1.set_title("(a) Step forcings: cooling past F$_c$ tips; near F$_c$ the response slows")
ax1.legend(fontsize=8, loc="lower right", ncol=2)

F_line = np.linspace(F_c + 1e-6, 4.0, 400)
dT_line = np.array([md.equilibria(F=F)[0] - T0 for F in F_line])
ax2.plot(F_line, dT_line, "k-", lw=2, label="model equilibrium change")
ax2.plot(F_line, -F_line / slope, "k:", lw=1, label="linear estimate at today's state")
ax2.axvspan(-1.0, F_c, color="tab:red", alpha=0.15, label="no warm state: tips")
ax2.errorbar([F_2X], [AR6_ECS],
             yerr=[[AR6_ECS - AR6_ECS_RANGE[0]], [AR6_ECS_RANGE[1] - AR6_ECS]],
             fmt="s", color="tab:green", capsize=4, label="IPCC AR6 ECS (likely range)")
ax2.plot([F_2X], [ecs_model], "o", color="navy", label=f"model ECS = {ecs_model:.1f} K")
ax2.set_xlim(-1.0, 4.2)
ax2.set_ylim(-6, 20)
ax2.set_xlabel("Step forcing F (W m$^{-2}$)")
ax2.set_ylabel("Equilibrium temperature change (K)")
ax2.set_title("(b) Equilibrium response and climate sensitivity")
ax2.legend(fontsize=8, loc="upper left")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig09_magnitude.png", dpi=300)
print(f"\nFigure saved to: {FIG_DIR / 'fig09_magnitude.png'}")