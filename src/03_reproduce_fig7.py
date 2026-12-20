"""E1: Reproduce Figure 7 of Ashwin et al. (2012).

Panels:  (a) R-tipping, r = 0.18 per year   (b) R-tipping, r = 0.19 per year
         (c) N-tipping (noise)              (d) B-tipping (slow drop in m)
Also finds the critical rate r_c by bisection (paper: about 0.185 per year).

Run from the src folder:   ~/climate-env/bin/python 03_reproduce_fig7.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # save figures to file, no window needed
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_ivp

import constants as c
import model as md

FIG_DIR = Path(__file__).resolve().parent.parent / "results" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
T_TIPPED = 250.0                           # a run counts as tipped if T falls below this [K]


# ---------------------------------------------------------------------------
# R-tipping (Section 3.8): b2 moves along l(t), a2 keeps b_m^2 - 4 d_m fixed
# ---------------------------------------------------------------------------
def b_m(b2, m=c.M, e=c.E_SA):
    return m * c.I0 * b2 / (4 * e * c.SIGMA)


def d_m(a2, m=c.M, e=c.E_SA):
    return m * c.I0 * (a2 - 1) / (4 * e * c.SIGMA)


D_FIXED = b_m(c.B2_INIT) ** 2 - 4 * d_m(c.A2_INIT)


def a2_for(b2, m=c.M, e=c.E_SA):
    """a2 that keeps the discriminant D fixed (Section 3.8, R-tipping)."""
    return 1 + e * c.SIGMA * (b_m(b2) ** 2 - D_FIXED) / (m * c.I0)


def b2_of(l):
    return (1 - l) * c.B2_INIT + l * c.B2_FINAL


def r_tipping_rhs(t, y, r):
    T, l = y
    b2 = b2_of(l)
    return [md.dTdt(T, a2=a2_for(b2), b2=b2), r * l * (1 - l)]


def tipped_event(t, y, r):
    return y[0] - T_TIPPED
tipped_event.terminal = True


def run_r_tipping(r, t_end=300.0):
    return solve_ivp(r_tipping_rhs, [0, t_end], [c.T0_R, c.L0_R], args=(r,),
                     events=tipped_event, rtol=1e-9, atol=1e-12, max_step=0.1)


def tips(r):
    return run_r_tipping(r).y[0, -1] < T_TIPPED + 1


def critical_rate(lo=0.05, hi=0.40, tol=1e-4):
    """Bisection: largest r that still recovers."""
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if tips(mid):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# N-tipping: Euler-Maruyama with noise intensity n (Section 3.8)
# ---------------------------------------------------------------------------
def run_n_tipping(n=c.NOISE_N, t_end=500.0, dt=0.01, seed=1):
    rng = np.random.default_rng(seed)
    steps = int(t_end / dt)
    t = np.arange(steps + 1) * dt
    T = np.full(steps + 1, np.nan)
    T[0] = md.equilibria()[0]
    for k in range(steps):
        T[k + 1] = T[k] + md.dTdt(T[k]) * dt + np.sqrt(n * dt) * rng.standard_normal()
        if T[k + 1] < T_TIPPED:
            break
    return t, T


# ---------------------------------------------------------------------------
# B-tipping: m falls linearly, with the Fig. 7d values of a2 and b2
# ---------------------------------------------------------------------------
def m_of(t):
    return c.M + c.M_RATE_B * t


def b_tipping_rhs(t, y):
    return [md.dTdt(y[0], m=m_of(t), a2=c.A2_B, b2=c.B2_B)]


def run_b_tipping(t_end=900.0):
    T0 = md.equilibria(m=c.M, a2=c.A2_B, b2=c.B2_B)[0]
    ev = lambda t, y: y[0] - 100.0      # this set-up has a colder threshold
    ev.terminal = True
    return solve_ivp(b_tipping_rhs, [0, t_end], [T0], events=ev,
                     rtol=1e-9, atol=1e-12, max_step=0.5)


# ---------------------------------------------------------------------------
# Run everything and plot
# ---------------------------------------------------------------------------
def equilibria_along(t, params):
    """T+ and T- at each time, given a function returning model parameters."""
    Tp, Tm = [], []
    for ti in t:
        p, q = md.equilibria(**params(ti))
        Tp.append(np.nan if p is None else p)
        Tm.append(np.nan if q is None else q)
    return np.array(Tp), np.array(Tm)


fig, axes = plt.subplots(2, 2, figsize=(11, 8))

for ax, r, label in [(axes[0, 0], c.R_VALUES[0], "(a)"), (axes[0, 1], c.R_VALUES[1], "(b)")]:
    sol = run_r_tipping(r)
    l_t = sol.y[1]
    Tp, Tm = equilibria_along(range(len(l_t)),
                              lambda i: {"a2": a2_for(b2_of(l_t[i])), "b2": b2_of(l_t[i])})
    ax.plot(sol.t, sol.y[0], "k", lw=1.5, label="T(t)")
    ax.plot(sol.t, Tp, "b--", lw=1, label="T+ (stable)")
    ax.plot(sol.t, Tm, "r--", lw=1, label="T- (unstable)")
    outcome = "TIPS" if sol.y[0, -1] < T_TIPPED + 1 else "recovers"
    ax.set_title(f"{label} R-tipping, r = {r} per year: {outcome}")
    ax.set_ylim(260, 310)

t_n, T_n = run_n_tipping()
Tp0, Tm0 = md.equilibria()
axes[1, 0].plot(t_n, T_n, "k", lw=0.6, label="T(t)")
axes[1, 0].axhline(Tp0, color="b", ls="--", lw=1, label="T+ (stable)")
axes[1, 0].axhline(Tm0, color="r", ls="--", lw=1, label="T- (unstable)")
axes[1, 0].set_title(f"(c) N-tipping, noise n = {c.NOISE_N}")
axes[1, 0].set_ylim(260, 300)

sol_b = run_b_tipping()
Tp_b, Tm_b = equilibria_along(sol_b.t, lambda ti: {"m": m_of(ti), "a2": c.A2_B, "b2": c.B2_B})
axes[1, 1].plot(sol_b.t, sol_b.y[0], "k", lw=1.5, label="T(t)")
axes[1, 1].plot(sol_b.t, Tp_b, "b--", lw=1, label="T+ (stable)")
axes[1, 1].plot(sol_b.t, Tm_b, "r--", lw=1, label="T- (unstable)")
axes[1, 1].set_title(f"(d) B-tipping, m falls {abs(c.M_RATE_B)} per year")

for ax in axes.flat:
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Temperature (K)")
    ax.legend(fontsize=8, loc="lower left")

fig.suptitle("Reproduction of Ashwin et al. (2012), Figure 7")
fig.tight_layout()
out = FIG_DIR / "fig06_reproduction_ashwin_fig7.png"
fig.savefig(out, dpi=300)

r_c = critical_rate()
print(f"Figure saved to: {out}")
print(f"Critical rate r_c = {r_c:.4f} per year   (paper: about 0.185)")
print(f"Heat capacity used: C = {c.C:.3g} J m^-2 K^-1")