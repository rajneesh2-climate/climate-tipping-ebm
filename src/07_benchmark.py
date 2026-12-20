"""E6: Observational benchmark - is the model's present-day climate realistic? (H4)

Compares the model's warm state with CERES + HadCRUT5 (2001-2025):
temperature, albedo, emissivity, albedo sensitivity d(alpha)/dT and climate sensitivity.

Needs:  data/processed/ceres_annual.csv  (made by 01b_process_ceres.py)
Makes:  results/figures/fig10_benchmark.png
        results/numerical_results/e6_benchmark.txt

Run from the src folder:   ~/climate-env/bin/python 07_benchmark.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import constants as c
import model as md

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"
NUM_DIR = ROOT / "results" / "numerical_results"
obs = pd.read_csv(ROOT / "data" / "processed" / "ceres_annual.csv")

F_2X = 3.93                     # IPCC AR6 ERF for doubled CO2 [W m^-2]
AR6_ECS, AR6_LIKELY = 3.0, (2.5, 4.0)

# ---------------------------------------------------------------------------
# 1. Model values at its warm equilibrium
# ---------------------------------------------------------------------------
Tp = md.equilibria()[0]
model = {
    "T": Tp,
    "alpha": md.albedo(Tp),
    "e": c.E_SA,
    "dalpha_dT": -2 * c.B2 * Tp,
    "ECS": md.equilibria(F=F_2X)[0] - Tp,
}

# ---------------------------------------------------------------------------
# 2. Observed values, 2001-2025
# ---------------------------------------------------------------------------
fit_raw = stats.linregress(obs["anomaly"], obs["alpha_obs"])


def detrend(y, x=obs["year"]):
    return y - np.polyval(np.polyfit(x, y, 1), x)


fit_detr = stats.linregress(detrend(obs["anomaly"]), detrend(obs["alpha_obs"]))
observed = {
    "T": obs["T_s"].mean(),
    "alpha": obs["alpha_obs"].mean(),
    "e": obs["e_obs"].mean(),
    "dalpha_dT": fit_raw.slope,
    "ECS": AR6_ECS,
}
model_at_Tobs = -2 * c.B2 * observed["T"]

# ---------------------------------------------------------------------------
# 3. Table
# ---------------------------------------------------------------------------
lines = [
    "E6: model (warm equilibrium) against observations (CERES + HadCRUT5, 2001-2025)",
    f"{'Quantity':34s}{'Model':>12s}{'Observed':>14s}",
    f"{'Global mean temperature (K)':34s}{model['T']:12.2f}{observed['T']:14.2f}",
    f"{'Planetary albedo':34s}{model['alpha']:12.4f}{observed['alpha']:14.4f}",
    f"{'Effective emissivity':34s}{model['e']:12.4f}{observed['e']:14.4f}",
    f"{'d(alpha)/dT (per K)':34s}{model['dalpha_dT']:12.5f}{observed['dalpha_dT']:14.5f}"
    f"  +/- {fit_raw.stderr:.5f} (1 s.e.)",
    f"{'  detrended regression':34s}{'':12s}{fit_detr.slope:14.5f}  +/- {fit_detr.stderr:.5f}",
    f"{'  model value at observed T':34s}{model_at_Tobs:12.5f}",
    f"{'Climate sensitivity ECS (K)':34s}{model['ECS']:12.1f}{observed['ECS']:14.1f}"
    f"  (IPCC AR6, likely {AR6_LIKELY[0]}-{AR6_LIKELY[1]})",
    f"Regression of albedo on temperature: r = {fit_raw.rvalue:.2f}, p = {fit_raw.pvalue:.3f}, "
    f"n = {len(obs)} years",
]
(NUM_DIR / "e6_benchmark.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------------------------------------------------------------------------
# 4. Figure 10
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

sc = ax1.scatter(obs["anomaly"], obs["alpha_obs"], c=obs["year"], cmap="viridis", s=28,
                 label="CERES annual means")
x = np.linspace(obs["anomaly"].min() - 0.05, obs["anomaly"].max() + 0.05, 50)
ax1.plot(x, fit_raw.intercept + fit_raw.slope * x, "k-",
         label=f"observed slope {fit_raw.slope:+.4f} per K")
x0, y0 = obs["anomaly"].mean(), obs["alpha_obs"].mean()
ax1.plot(x, y0 + model_at_Tobs * (x - x0), "r--",
         label=f"model slope {model_at_Tobs:+.4f} per K")
fig.colorbar(sc, ax=ax1, label="Year")
ax1.set_xlabel("HadCRUT5 temperature anomaly (K, vs 1961-1990)")
ax1.set_ylabel("Observed planetary albedo")
ax1.set_title("(a) Albedo sensitivity: model against observations")
ax1.legend(fontsize=8, loc="lower left")

names = ["Temperature", "Albedo", "Emissivity", "Climate sensitivity"]
keys = ["T", "alpha", "e", "ECS"]
ratios = [model[k] / observed[k] for k in keys]
ax2.scatter(ratios, range(len(names)), color="k", zorder=3)
ax2.errorbar([model["ECS"] / AR6_ECS], [3],
             xerr=[[model["ECS"] / AR6_ECS - model["ECS"] / AR6_LIKELY[1]],
                   [model["ECS"] / AR6_LIKELY[0] - model["ECS"] / AR6_ECS]],
             fmt="none", color="k", capsize=4)
ax2.axvline(1.0, color="tab:green", lw=1.5, label="perfect agreement")
ax2.set_xscale("log")
ax2.set_yticks(range(len(names)))
ax2.set_yticklabels(names)
ax2.set_xlabel("Model / observed (log scale)")
ax2.set_title("(b) Model divided by observation (1 = agreement)")
ax2.set_xticks([0.8, 1, 2, 3, 4, 5])
ax2.set_xticklabels(["0.8", "1", "2", "3", "4", "5"])
ax2.minorticks_off()
for i, r in enumerate(ratios):
    ax2.annotate(f"{r:.2f}", (r, i), textcoords="offset points", xytext=(8, 6), fontsize=8)
ax2.legend(fontsize=8, loc="lower right")

fig.tight_layout()
fig.savefig(FIG_DIR / "fig10_benchmark.png", dpi=300)
print(f"\nFigure saved to: {FIG_DIR / 'fig10_benchmark.png'}")