"""Data processing, part 1: HadCRUT5 global annual temperature (Section 2).

Reads the raw HadCRUT5 file (left untouched), keeps complete years only, saves a clean
copy, computes summary numbers and draws Figure 1.

Makes:  data/processed/hadcrut5_annual.csv
        results/figures/fig01_hadcrut5.png
        results/numerical_results/data_hadcrut5.txt

Run from the src folder:   ~/climate-env/bin/python 01_process_data.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "HadCRUT.5.2.0.0.analysis.summary_series.global.annual.csv"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "results" / "figures"
NUM_DIR = ROOT / "results" / "numerical_results"
for d in (PROC_DIR, FIG_DIR, NUM_DIR):
    d.mkdir(parents=True, exist_ok=True)

LAST_FULL_YEAR = 2025          # 2026 is not complete yet

# ---------------------------------------------------------------------------
# 1. Read, rename columns, keep complete years, check for gaps
# ---------------------------------------------------------------------------
raw = pd.read_csv(RAW)
print("Columns in the raw file:", list(raw.columns))
df = raw.copy()
df.columns = ["year", "anomaly", "lower_95", "upper_95"]    # K, relative to 1961-1990
df = df[df["year"] <= LAST_FULL_YEAR].reset_index(drop=True)

missing_values = int(df.isna().sum().sum())
expected_years = set(range(int(df["year"].min()), LAST_FULL_YEAR + 1))
missing_years = sorted(expected_years - set(df["year"].astype(int)))

df.to_csv(PROC_DIR / "hadcrut5_annual.csv", index=False)

# ---------------------------------------------------------------------------
# 2. Summary numbers
# ---------------------------------------------------------------------------
def mean_between(first, last, column="anomaly"):
    rows = df[(df["year"] >= first) & (df["year"] <= last)]
    return rows[column].mean()


pre_industrial = mean_between(1850, 1900)
recent = mean_between(2016, 2025)
ceres_period = mean_between(2001, 2025)
width_1850s = (df["upper_95"] - df["lower_95"])[df["year"] <= 1859].mean()
width_2010s = (df["upper_95"] - df["lower_95"])[(df["year"] >= 2016)].mean()

lines = [
    "HadCRUT5 5.2.0.0 global annual mean (anomalies relative to 1961-1990)",
    f"Years kept: {int(df['year'].min())}-{int(df['year'].max())} "
    f"({len(df)} years; {len(raw) - len(df)} incomplete year(s) dropped)",
    f"Missing values: {missing_values}   Missing years: {missing_years if missing_years else 'none'}",
    f"Mean anomaly 1850-1900 (pre-industrial reference): {pre_industrial:+.3f} K",
    f"Mean anomaly 2016-2025:                            {recent:+.3f} K",
    f"Warming 2016-2025 relative to 1850-1900:           {recent - pre_industrial:+.3f} K",
    f"Mean anomaly 2001-2025 (CERES period, used in E6): {ceres_period:+.3f} K",
    f"Average width of 95% range, 1850s: {width_1850s:.3f} K;  2016-2025: {width_2010s:.3f} K",
]
(NUM_DIR / "data_hadcrut5.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------------------------------------------------------------------------
# 3. Figure 1
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.fill_between(df["year"], df["lower_95"], df["upper_95"], color="tab:red", alpha=0.25,
                label="95% uncertainty range")
ax.plot(df["year"], df["anomaly"], color="tab:red", lw=1.5, label="HadCRUT5 annual mean")
ax.axhline(0, color="grey", lw=0.8, label="1961-1990 average")
ax.axhline(pre_industrial, color="k", ls="--", lw=1, label="1850-1900 average")
ax.axvspan(2001, 2025, color="tab:blue", alpha=0.08, label="CERES period (2001-2025)")
ax.set_xlim(1850, LAST_FULL_YEAR)
ax.set_xlabel("Year")
ax.set_ylabel("Temperature anomaly (K, relative to 1961-1990)")
ax.set_title(f"Global mean surface temperature, HadCRUT5: "
             f"{recent - pre_industrial:+.2f} K in 2016-2025 relative to 1850-1900")
ax.legend(fontsize=8, loc="upper left")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig01_hadcrut5.png", dpi=300)
print(f"\nFigure saved to: {FIG_DIR / 'fig01_hadcrut5.png'}")