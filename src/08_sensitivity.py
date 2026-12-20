"""E7: Parameter sensitivity - how far is each parameter from the tipping point?

For each parameter (I0, e_SA, a2, b2) finds the exact value at which the warm state
disappears (the fold), and how big a change that is. Compares with what CERES measures.
Heat capacity C only changes time scales: r_c ~ 1/C and critical overshoot time ~ C.

Needs:  data/processed/ceres_annual.csv  (made by 01b_process_ceres.py)
Makes:  results/figures/fig11_sensitivity.png
        results/numerical_results/e7_sensitivity.txt

Run from the src folder:   ~/climate-env/bin/python 08_sensitivity.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import constants as c

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"
NUM_DIR = ROOT / "results" / "numerical_results"
obs = pd.read_csv(ROOT / "data" / "processed" / "ceres_annual.csv")

BASE = {"I0": c.I0, "e": c.E_SA, "a2": c.A2, "b2": c.B2}


def warm_state(I0, e, a2, b2):
    """T+ in K, or nan if the warm state does not exist (Section 3.6)."""
    b_m = I0 * b2 / (4 * e * c.SIGMA)
    d_m = I0 * (a2 - 1) / (4 * e * c.SIGMA)
    disc = b_m**2 - 4 * d_m
    if disc < -1e-9 * b_m**2:          # tolerance for rounding exactly at the fold
        return np.nan
    return np.sqrt((b_m + np.sqrt(max(disc, 0.0))) / 2)


# ---------------------------------------------------------------------------
# 1. Exact fold value of each parameter (set b_m^2 = 4 d_m and solve)
# ---------------------------------------------------------------------------
fold = {
    "I0": 16 * c.E_SA * c.SIGMA * (c.A2 - 1) / c.B2**2,
    "e": c.I0 * c.B2**2 / (16 * c.SIGMA * (c.A2 - 1)),
    "a2": 1 + c.I0 * c.B2**2 / (16 * c.E_SA * c.SIGMA),
    "b2": np.sqrt(16 * c.E_SA * c.SIGMA * (c.A2 - 1) / c.I0),
}
change_pct = {k: (fold[k] - BASE[k]) / BASE[k] * 100 for k in BASE}

# observed values from CERES
I0_obs = 4 * obs["S_in"].mean()                        # S_in = I0 / 4
e_obs_min, e_obs_max = obs["e_obs"].min(), obs["e_obs"].max()
T_with_obs_I0 = warm_state(I0_obs, c.E_SA, c.A2, c.B2)

# ---------------------------------------------------------------------------
# 2. Heat capacity: time scales only (tests V4 and E4 showed the scalings)
# ---------------------------------------------------------------------------
R_C_TIMES_C = 1.7594e7            # r_c x C from E3 (per year x J m^-2 K^-1)
PRODUCT_E4 = 3479.0               # critical A * t_e^2 at C = 1e8, from E4
A_EXAMPLE = 0.02                  # W m^-2
depths = [20, 30, 50, 100]        # mixed-layer depth [m]
C_vals = [c.RHO_W * c.C_W * h * c.F_OCEAN for h in depths]

lines = ["E7: distance from baseline to the fold (warm state disappears) for each parameter",
         f"{'Parameter':12s}{'Baseline':>14s}{'Fold value':>14s}{'Change needed':>16s}"]
units = {"I0": "W m^-2", "e": "", "a2": "", "b2": "K^-2"}
for k in BASE:
    lines.append(f"{k:12s}{BASE[k]:14.6g}{fold[k]:14.6g}{change_pct[k]:+15.3f}%")
lines += [
    "",
    f"CERES solar input 2001-2025: I0 = 4 x S_in = {I0_obs:.2f} W m^-2 "
    f"({(I0_obs - c.I0) / c.I0 * 100:+.3f}% vs the paper's {c.I0})",
    f"  warm state with the observed I0: "
    f"{'NONE - beyond the fold' if np.isnan(T_with_obs_I0) else f'{T_with_obs_I0:.2f} K'}",
    f"Observed effective emissivity range 2001-2025: {e_obs_min:.4f} to {e_obs_max:.4f}",
    f"  T+ at those values: {warm_state(c.I0, e_obs_min, c.A2, c.B2):.2f} K and "
    f"{warm_state(c.I0, e_obs_max, c.A2, c.B2):.2f} K  (baseline {warm_state(**BASE):.2f} K)",
    "",
    "Heat capacity C changes only time scales:",
    f"{'depth (m)':>10s}{'C (J m^-2 K^-1)':>18s}{'r_c (per yr)':>14s}"
    f"{'crit. t_e at A=0.02 (yr)':>26s}",
]
for h, Cv in zip(depths, C_vals):
    r_c = R_C_TIMES_C / Cv
    t_e = np.sqrt(PRODUCT_E4 / A_EXAMPLE) * Cv / 1e8
    lines.append(f"{h:10d}{Cv:18.3e}{r_c:14.4f}{t_e:26.0f}")
(NUM_DIR / "e7_sensitivity.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------------------------------------------------------------------------
# 3. Figure 11
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
pct = np.linspace(-0.5, 0.5, 2001)
styles = {"I0": ("tab:orange", "solar constant I$_0$"), "e": ("tab:red", "emissivity e$_{SA}$"),
          "a2": ("tab:blue", "albedo intercept a$_2$"), "b2": ("tab:green", "albedo curvature b$_2$")}
for k, (col, name) in styles.items():
    T = []
    for p in pct:
        args = dict(BASE)
        args[k] = BASE[k] * (1 + p / 100)
        T.append(warm_state(**args))
    ax1.plot(pct, T, color=col, lw=2, label=name)
    ax1.plot([change_pct[k]], [warm_state(**{**BASE, k: fold[k]})], "o", color=col)
ax1.axvline(0, color="grey", ls=":", lw=1)
ax1.set_xlabel("Change in one parameter (%)")
ax1.set_ylabel("Warm equilibrium T+ (K)")
ax1.set_title("(a) Warm state against each parameter (dots: fold)")
ax1.legend(fontsize=8)

names = [styles[k][1] for k in BASE]
ax2.barh(names, [abs(change_pct[k]) for k in BASE], color=[styles[k][0] for k in BASE], alpha=0.8)
ax2.axvline(abs((I0_obs - c.I0) / c.I0 * 100), color="k", ls="--",
            label=f"paper I$_0$ vs CERES I$_0$ ({abs((I0_obs - c.I0) / c.I0 * 100):.2f}%)")
ax2.set_xscale("log")
ax2.set_xlim(0.03, 0.6)
ax2.set_xticks([0.05, 0.1, 0.2, 0.4])
ax2.set_xticklabels(["0.05", "0.1", "0.2", "0.4"])
ax2.minorticks_off()
ax2.set_xlabel("Size of change that removes the warm state (%, log scale)")
ax2.set_title("(b) Distance to the tipping point in each parameter")
ax2.legend(fontsize=8, loc="lower right")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig11_sensitivity.png", dpi=300)
print(f"\nFigure saved to: {FIG_DIR / 'fig11_sensitivity.png'}")