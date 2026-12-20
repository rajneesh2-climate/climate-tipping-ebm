"""Data processing, part 2: CERES EBAF-TOA Ed4.2.1 global monthly means (Section 2).

Needs: data/raw/ceres_ebaf_toa_ed4.2.1_global_monthly.csv  (raw values, left untouched)
       data/processed/hadcrut5_annual.csv  (made by 01_process_data.py - run that first)

Makes:  data/processed/ceres_annual.csv
        results/figures/fig02_ceres_fluxes.png
        results/figures/fig03_albedo_emissivity.png
        results/numerical_results/data_ceres.txt

Run from the src folder:   ~/climate-env/bin/python 01b_process_ceres.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import constants as c

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figures"
NUM_DIR = ROOT / "results" / "numerical_results"
for d in (PROC_DIR, FIG_DIR, NUM_DIR):
    d.mkdir(parents=True, exist_ok=True)

FIRST_YEAR, LAST_YEAR = 2001, 2025          # complete years only
T_CLIM_K = 273.15 + 14.0                    # 1961-1990 global mean, 14.0 C (Jones et al. 1999)
AR6_N_2006_2018 = 0.79                      # Earth energy imbalance 2006-2018, IPCC AR6 Ch. 7

# ---------------------------------------------------------------------------
# 1. Read the raw CERES data (global monthly means, copied as text from the NetCDF file)
# ---------------------------------------------------------------------------
path = RAW_DIR / "ceres_ebaf_toa_ed4.2.1_global_monthly.csv"
print("Reading:", path.name)
monthly = pd.read_csv(path)       # columns: year, month, S_in, S_up, OLR, N  [W m^-2]

# ---------------------------------------------------------------------------
# 2. Checks: coverage, missing values, energy closure
# ---------------------------------------------------------------------------
missing = int(monthly[["S_in", "S_up", "OLR", "N"]].isna().sum().sum())
closure = (monthly["N"] - (monthly["S_in"] - monthly["S_up"] - monthly["OLR"])).abs().max()

# ---------------------------------------------------------------------------
# 3. Annual means of complete years, observed albedo and emissivity
# ---------------------------------------------------------------------------
counts = monthly.groupby("year").size()
full_years = [y for y in range(FIRST_YEAR, LAST_YEAR + 1) if counts.get(y, 0) == 12]
annual = (monthly[monthly["year"].isin(full_years)]
          .groupby("year")[["S_in", "S_up", "OLR", "N"]].mean().reset_index())
annual["alpha_obs"] = annual["S_up"] / annual["S_in"]

hadcrut = pd.read_csv(PROC_DIR / "hadcrut5_annual.csv")
annual = annual.merge(hadcrut[["year", "anomaly"]], on="year", how="left")
annual["T_s"] = T_CLIM_K + annual["anomaly"]
annual["e_obs"] = annual["OLR"] / (c.SIGMA * annual["T_s"] ** 4)
annual.to_csv(PROC_DIR / "ceres_annual.csv", index=False)

n_0618 = annual[(annual["year"] >= 2006) & (annual["year"] <= 2018)]["N"].mean()
trend_N = np.polyfit(annual["year"], annual["N"], 1)[0] * 10       # per decade

lines = [
    f"CERES EBAF-TOA Ed4.2.1 global means: {len(monthly)} months "
    f"({monthly['year'].min()}-{monthly['month'].iloc[0]:02d} to "
    f"{monthly['year'].max()}-{monthly['month'].iloc[-1]:02d}); missing values: {missing}",
    f"Complete years used: {full_years[0]}-{full_years[-1]} ({len(full_years)} years)",
    f"Energy closure check: max |N - (S_in - S_up - OLR)| = {closure:.4f} W m^-2",
    f"Mean 2001-2025:  S_in = {annual['S_in'].mean():.2f}   S_up = {annual['S_up'].mean():.2f}   "
    f"OLR = {annual['OLR'].mean():.2f}   N = {annual['N'].mean():+.2f}  W m^-2",
    f"Mean N 2006-2018 = {n_0618:+.2f} W m^-2   (IPCC AR6: {AR6_N_2006_2018} [0.52 to 1.06])",
    f"Trend in N 2001-2025 = {trend_N:+.2f} W m^-2 per decade",
    f"Planetary albedo alpha_obs: mean {annual['alpha_obs'].mean():.4f}, "
    f"range {annual['alpha_obs'].min():.4f} to {annual['alpha_obs'].max():.4f}",
    f"Effective emissivity e_obs (T_clim = 14.0 C): mean {annual['e_obs'].mean():.4f}, "
    f"range {annual['e_obs'].min():.4f} to {annual['e_obs'].max():.4f}",
]
(NUM_DIR / "data_ceres.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------------------------------------------------------------------------
# 4. Figure 2: radiation budget
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.4))
for col, colour, name in [("S_in", "tab:orange", "Incoming solar S$_{in}$"),
                          ("OLR", "tab:red", "Outgoing longwave OLR"),
                          ("S_up", "tab:blue", "Reflected shortwave S$_{up}$")]:
    ax1.plot(annual["year"], annual[col], "o-", color=colour, ms=3, label=name)
ax1.set_xlabel("Year")
ax1.set_ylabel("Global annual mean flux (W m$^{-2}$)")
ax1.set_title("(a) Top-of-atmosphere energy flows, CERES EBAF")
ax1.set_ylim(80, 380)
ax1.legend(fontsize=8, loc="center right")

ax2.bar(annual["year"], annual["N"], color="tab:purple", alpha=0.7,
        label="Net downward flux N (energy imbalance)")
ax2.hlines(AR6_N_2006_2018, 2006, 2018, color="k", ls="--",
           label="IPCC AR6 imbalance, 2006-2018")
ax2.axhline(0, color="grey", lw=0.8)
ax2.set_xlabel("Year")
ax2.set_ylabel("N (W m$^{-2}$)")
ax2.set_title(f"(b) Earth gains energy every year (trend {trend_N:+.2f} W m$^{{-2}}$ per decade)")
ax2.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig02_ceres_fluxes.png", dpi=300)

# ---------------------------------------------------------------------------
# 5. Figure 3: observed albedo and emissivity
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2))
ax1.plot(annual["year"], annual["alpha_obs"], "o-", color="tab:blue", ms=4)
ax1.axhline(annual["alpha_obs"].mean(), color="tab:blue", ls=":", lw=1,
            label=f"mean {annual['alpha_obs'].mean():.4f}")
ax1.set_xlabel("Year")
ax1.set_ylabel(r"Planetary albedo $\alpha_{obs} = S_{up}/S_{in}$")
ax1.set_title("(a) Observed planetary albedo")
ax1.legend(fontsize=8)

ax2.plot(annual["year"], annual["e_obs"], "o-", color="tab:red", ms=4, label="observed e$_{obs}$")
ax2.axhline(c.E_SA, color="k", ls="--", lw=1, label=f"model e$_{{SA}}$ = {c.E_SA}")
ax2.set_xlabel("Year")
ax2.set_ylabel(r"Effective emissivity $e_{obs} = OLR / \sigma T_s^4$")
ax2.set_title("(b) Observed effective emissivity")
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig03_albedo_emissivity.png", dpi=300)
print(f"\nFigures saved to: {FIG_DIR}")