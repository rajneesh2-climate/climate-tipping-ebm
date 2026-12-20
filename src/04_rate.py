"""E3: Rate - same end state, different speeds (Section 3.8, R-tipping).

(a) Your original question: linear ramps of the SAME parameter shift over different durations.
(b) Critical rate r_c against the size of the shift (logistic path, as in the paper).
(c) Verification V4: r_c x C must stay constant when the heat capacity C changes.

Makes:  results/figures/fig07_rate.png
        results/numerical_results/e3_rate.txt

Run from the src folder:   ~/climate-env/bin/python 04_rate.py   (about a minute)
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
# Parameter path (same construction as 03_reproduce_fig7.py)
# ---------------------------------------------------------------------------
def b_m(b2):
    return c.M * c.I0 * b2 / (4 * c.E_SA * c.SIGMA)


D_FIXED = b_m(c.B2_INIT) ** 2 - 4 * c.M * c.I0 * (c.A2_INIT - 1) / (4 * c.E_SA * c.SIGMA)


def a2_for(b2):
    return 1 + c.E_SA * c.SIGMA * (b_m(b2) ** 2 - D_FIXED) / (c.M * c.I0)


def params(l, b2_final):
    b2 = (1 - l) * c.B2_INIT + l * b2_final
    return a2_for(b2), b2


def ended_tipped(sol):
    return sol.y[0, -1] < T_TIPPED + 1


def stop_event(t, y, *args):
    return y[0] - T_TIPPED
stop_event.terminal = True


# logistic path dl/dt = r l (1 - l)
def run_logistic(r, b2_final=c.B2_FINAL, C=c.C):
    def rhs(t, y):
        a2, b2 = params(y[1], b2_final)
        return [md.dTdt(y[0], a2=a2, b2=b2, C=C), r * y[1] * (1 - y[1])]
    t_end = (np.log(1 / c.L0_R) + 20) / r + 300      # long enough for the shift to finish
    return solve_ivp(rhs, [0, t_end], [c.T0_R, c.L0_R], events=stop_event,
                     rtol=1e-9, atol=1e-12, max_step=min(1.0, 0.5 / r))


# linear ramp: l goes from 0 to 1 in 'duration' years, starting at year 10
def run_linear(duration, b2_final=c.B2_FINAL, t_end=400.0):
    T_start = md.equilibria(a2=c.A2_INIT, b2=c.B2_INIT)[0]
    l_of = lambda t: float(np.clip((t - 10.0) / duration, 0.0, 1.0))
    def rhs(t, y):
        a2, b2 = params(l_of(t), b2_final)
        return [md.dTdt(y[0], a2=a2, b2=b2)]
    return solve_ivp(rhs, [0, t_end], [T_start], events=stop_event,
                     rtol=1e-9, atol=1e-12, max_step=0.25)


def bisect(tips_at, lo, hi, iterations=30):
    """Boundary between 'recovers' (at lo) and 'tips' (at hi)."""
    if not tips_at(hi):
        return np.inf                      # no tipping in the range tested
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        if tips_at(mid):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# (a) Linear ramps of the same shift: critical duration
# ---------------------------------------------------------------------------
# shorter duration = faster ramp; tipping happens BELOW the critical duration
dur_c = bisect(lambda d: not ended_tipped(run_linear(d)), lo=1.0, hi=200.0)

# ---------------------------------------------------------------------------
# (b) Critical rate against the size of the shift
# ---------------------------------------------------------------------------
Tp_start = md.equilibria(a2=c.A2_INIT, b2=c.B2_INIT)[0]
# smallest shift for which the final threshold T- lies above the starting state
def final_threshold(b2_final):
    a2, b2 = params(1.0, b2_final)
    return md.equilibria(a2=a2, b2=b2)[1]


b2_threshold = bisect(lambda b: final_threshold(b) > Tp_start,
                      lo=c.B2_INIT, hi=2.0e-5, iterations=50)
b2_finals = np.linspace(b2_threshold * 1.003, 1.95e-5, 10)
r_c_shift = np.array([bisect(lambda r: ended_tipped(run_logistic(r, b2_final=bf)),
                             lo=0.001, hi=5.0) for bf in b2_finals])

# ---------------------------------------------------------------------------
# (c) V4: r_c x C should be constant
# ---------------------------------------------------------------------------
C_values = np.array([0.8, 0.9, 0.95, 1.0, 1.1, 1.2]) * 1e8
r_c_C = np.array([bisect(lambda r: ended_tipped(run_logistic(r, C=Cv)), lo=0.01, hi=1.0)
                  for Cv in C_values])
products = r_c_C * C_values
v4_spread = (products.max() - products.min()) / products.mean() * 100

# ---------------------------------------------------------------------------
# Save and print
# ---------------------------------------------------------------------------
lines = ["E3: rate-induced tipping",
         f"(a) linear ramp of the default shift: critical duration = {dur_c:.2f} years",
         f"    ramps FASTER than this tip; slower ramps recover",
         f"(b) smallest b2_final allowing R-tipping = {b2_threshold:.4e} K^-2",
         "    (final threshold T- just reaches the starting warm state)",
         "    b2_final (K^-2)   r_c (per year)"]
lines += [f"    {bf:.4e}      {rc:.4f}" for bf, rc in zip(b2_finals, r_c_shift)]
lines += ["(c) V4 scaling test: r_c x C",
          "    C (J m^-2 K^-1)   r_c (per year)   r_c x C"]
lines += [f"    {Cv:.3e}        {rc:.4f}          {p:.4e}" for Cv, rc, p in zip(C_values, r_c_C, products)]
lines += [f"    spread of r_c x C = {v4_spread:.3f} %  ({'PASS' if v4_spread < 0.5 else 'CHECK'})"]
(NUM_DIR / "e3_rate.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))

# ---------------------------------------------------------------------------
# Figure 7
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

ax = axes[0]
for d, colour in [(10.0, "tab:red"), (20.0, "tab:orange"), (40.0, "tab:blue")]:
    sol = run_linear(d)
    status = "tips" if ended_tipped(sol) else "recovers"
    ax.plot(sol.t, sol.y[0], color=colour, lw=1.8, label=f"ramp over {d:.0f} years: {status}")
ax.set_xlim(0, 200)
ax.set_ylim(270, 306)
ax.set_xlabel("Time (years)")
ax.set_ylabel("Temperature (K)")
ax.set_title(f"(a) Same shift, different speeds\n(critical ramp duration {dur_c:.1f} years)")
ax.legend(fontsize=8, loc="lower left")

ax = axes[1]
ax.plot(b2_finals * 1e5, r_c_shift, "ko-")
ax.axvline(b2_threshold * 1e5, color="grey", ls="--", lw=1,
           label="smallest shift that can tip")
ax.axvline(c.B2_FINAL * 1e5, color="tab:green", ls=":", lw=1.5, label="paper's shift")
ax.set_xlabel(r"Final albedo curvature $b_2$ ($\times 10^{-5}$ K$^{-2}$)")
ax.set_ylabel("Critical rate r$_c$ (per year)")
ax.set_yscale("log")
ax.set_title("(b) Bigger shifts tip at slower rates")
ax.legend(fontsize=8)

ax = axes[2]
ax.plot(C_values, r_c_C, "ko", label="simulated r$_c$")
C_line = np.linspace(C_values.min(), C_values.max(), 100)
ax.plot(C_line, products.mean() / C_line, "k--", label=r"r$_c \propto 1/C$")
ax.axhline(0.185, color="tab:green", ls=":", label="paper: r$_c$ = 0.185")
ax.set_xlabel("Heat capacity C (J m$^{-2}$ K$^{-1}$)")
ax.set_ylabel("Critical rate r$_c$ (per year)")
ax.set_title("(c) Test V4: r$_c$ scales as 1/C")
ax.legend(fontsize=8)

fig.tight_layout()
fig.savefig(FIG_DIR / "fig07_rate.png", dpi=300)
print(f"\nFigure saved to: {FIG_DIR / 'fig07_rate.png'}")