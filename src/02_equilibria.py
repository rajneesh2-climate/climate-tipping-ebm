"""E2: Equilibria, stability and bifurcation diagram (Sections 3.6-3.8).

Makes:  results/figures/fig04_net_flux_potential.png
        results/figures/fig05_bifurcation.png
        results/numerical_results/e2_equilibria.txt
Also runs verification test V2 (a small kick decays at the rate g'(T+)).

Run from the src folder:   ~/climate-env/bin/python 02_equilibria.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp, cumulative_trapezoid

import constants as c
import model as md

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "results" / "figures"
NUM_DIR = ROOT / "results" / "numerical_results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
NUM_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Baseline equilibria and their stability (Section 3.7)
# ---------------------------------------------------------------------------
def dN_dT(T, m=c.M, a2=c.A2, b2=c.B2, e=c.E_SA):
    """Slope of the net flux, d(R_down - R_up)/dT  [W m^-2 K^-1]."""
    return 0.25 * m * c.I0 * 2 * b2 * T - 4 * e * c.SIGMA * T**3


Tp, Tm = md.equilibria()
lam = dN_dT(Tp)                                   # climate feedback parameter
g_prime = lam / c.C * c.SECONDS_PER_YEAR          # g'(T+) in 1/year
tau = -1 / g_prime                                # relaxation time in years

# ---------------------------------------------------------------------------
# 2. Where the fold (B-tipping point) is (Section 3.8)
# ---------------------------------------------------------------------------
b_m0 = c.M * c.I0 * c.B2 / (4 * c.E_SA * c.SIGMA)
m_c = 16 * c.E_SA * c.SIGMA * (c.A2 - 1) / (c.I0 * c.B2**2)
F_c = c.I0 * (c.A2 - 1) / 4 - c.E_SA * c.SIGMA * b_m0**2 / 4

# numerical check of F_c: bisection on "do equilibria exist?"
lo, hi = -5.0, 0.0
for _ in range(60):
    mid = 0.5 * (lo + hi)
    if md.equilibria(F=mid)[0] is None:
        lo = mid
    else:
        hi = mid
F_c_numeric = 0.5 * (lo + hi)

# ---------------------------------------------------------------------------
# 3. Verification test V2: a 0.01 K kick decays at rate g'(T+)
# ---------------------------------------------------------------------------
sol = solve_ivp(lambda t, y: [md.dTdt(y[0])], [0, 20], [Tp + 0.01],
                t_eval=np.linspace(0, 20, 201), rtol=1e-11, atol=1e-13)
kick = sol.y[0] - Tp
fitted_rate = np.polyfit(sol.t, np.log(kick), 1)[0]
v2_error = abs(fitted_rate - g_prime) / abs(g_prime) * 100

# ---------------------------------------------------------------------------
# 4. Save and print the numbers
# ---------------------------------------------------------------------------
lines = [
    "E2: equilibria and stability at baseline (Ashwin et al. 2012, Table 1 values)",
    f"T+ (stable warm state)        = {Tp:.3f} K",
    f"T- (unstable threshold)       = {Tm:.3f} K",
    f"albedo at T+                  = {md.albedo(Tp):.4f}",
    f"feedback parameter lambda     = {lam:.4f} W m^-2 K^-1",
    f"g'(T+)                        = {g_prime:.5f} per year",
    f"relaxation time tau           = {tau:.2f} years",
    f"critical solar factor m_c     = {m_c:.5f}",
    f"critical forcing F_c (formula)= {F_c:.4f} W m^-2",
    f"critical forcing F_c (numeric)= {F_c_numeric:.4f} W m^-2",
    f"V2 kick decay rate (fitted)   = {fitted_rate:.5f} per year",
    f"V2 difference from g'(T+)     = {v2_error:.3f} %  ({'PASS' if v2_error < 1 else 'FAIL'})",
]
(NUM_DIR / "e2_equilibria.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------------------------------------------------------------------------
# 5. Figure 4: net flux and potential
# ---------------------------------------------------------------------------
T = np.linspace(255, 310, 1000)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

for F, style, name in [(0.0, "k-", "F = 0 (baseline)"),
                       (0.8 * F_c, "m-", f"F = {0.8 * F_c:.2f} W m$^{{-2}}$ (near fold)")]:
    ax1.plot(T, md.net_flux(T, F=F), style, lw=1.5, label=name)
    V = -cumulative_trapezoid(md.dTdt(T, F=F), T, initial=0)    # V(T) = -integral of dT/dt
    V -= V[np.argmin(abs(T - md.equilibria(F=F)[0]))]           # zero at T+
    ax2.plot(T, V, style, lw=1.5, label=name)

ax1.axhline(0, color="grey", lw=0.8)
ax1.plot([Tp], [0], "bo", label=f"T+ = {Tp:.1f} K (stable)")
ax1.plot([Tm], [0], "ro", label=f"T- = {Tm:.1f} K (unstable)")
ax1.set_xlabel("Temperature T (K)")
ax1.set_ylabel("Net flux R$_\\downarrow$ - R$_\\uparrow$ + F (W m$^{-2}$)")
ax1.set_title("(a) Net energy flux: warming above 0, cooling below")
ax1.set_ylim(-3, 1)
ax1.legend(fontsize=8)

ax2.set_xlabel("Temperature T (K)")
ax2.set_ylabel("Potential V(T) (K$^2$ yr$^{-1}$)")
ax2.set_title("(b) Potential: the climate sits in the valley at T+")
ax2.set_ylim(-0.5, 3)
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig04_net_flux_potential.png", dpi=300)

# ---------------------------------------------------------------------------
# 6. Figure 5: bifurcation diagrams against F and against m
# ---------------------------------------------------------------------------
def branches(values, key):
    up, down = [], []
    for v in values:
        p, q = md.equilibria(**{key: v})
        up.append(np.nan if p is None else p)
        down.append(np.nan if q is None else q)
    return np.array(up), np.array(down)


F_vals = np.linspace(F_c - 0.1, 4.0, 2000)
m_vals = np.linspace(m_c - 0.0005, 1.01, 2000)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))

for ax, vals, key, crit, xlabel in [
        (ax1, F_vals, "F", F_c, "External forcing F (W m$^{-2}$)"),
        (ax2, m_vals, "m", m_c, "Solar factor m")]:
    up, down = branches(vals, key)
    ax.plot(vals, up, "b-", lw=2, label="T+ (stable)")
    ax.plot(vals, down, "r--", lw=1.5, label="T- (unstable)")
    T_fold = np.sqrt(b_m0 / 2) if key == "F" else np.sqrt(m_c * c.I0 * c.B2 / (8 * c.E_SA * c.SIGMA))
    ax.plot([crit], [T_fold], "ko", label=f"fold at {key} = {crit:.4f}")
    ax.axvline(0.0 if key == "F" else 1.0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Equilibrium temperature (K)")
    ax.legend(fontsize=8)

ax1.set_title("(a) Equilibria against forcing (dotted: today, F = 0)")
ax2.set_title("(b) Equilibria against solar factor (dotted: m = 1)")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig05_bifurcation.png", dpi=300)

print(f"\nFigures saved in: {FIG_DIR}")