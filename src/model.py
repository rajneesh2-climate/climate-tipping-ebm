"""Fraedrich (1978) energy balance model, as used in Ashwin et al. (2012).
Equations follow Section 3 of the project plan."""

import numpy as np
import constants as c


def albedo(T, a2=c.A2, b2=c.B2):
    """Planetary albedo a_p(T) = a2 - b2*T^2  (Section 3.3)."""
    return a2 - b2 * T**2


def absorbed_solar(T, m=c.M, a2=c.A2, b2=c.B2):
    """R_down = (1/4) m I0 [1 - a_p(T)]  (Section 3.2), W m^-2."""
    return 0.25 * m * c.I0 * (1.0 - albedo(T, a2, b2))


def outgoing_longwave(T, e=c.E_SA):
    """R_up = e_SA sigma T^4  (Section 3.4), W m^-2."""
    return e * c.SIGMA * T**4


def net_flux(T, F=0.0, m=c.M, a2=c.A2, b2=c.B2, e=c.E_SA):
    """R_down - R_up + F  (Section 3.1), W m^-2. Positive = planet warming."""
    return absorbed_solar(T, m, a2, b2) - outgoing_longwave(T, e) + F


def dTdt(T, F=0.0, m=c.M, a2=c.A2, b2=c.B2, e=c.E_SA, C=c.C):
    """Rate of temperature change in kelvin per YEAR (Section 3.1)."""
    return net_flux(T, F, m, a2, b2, e) / C * c.SECONDS_PER_YEAR


def equilibria(F=0.0, m=c.M, a2=c.A2, b2=c.B2, e=c.E_SA):
    """Warm (stable) T+ and cold (unstable) T- equilibria in K (Section 3.6)."""
    b_m = m * c.I0 * b2 / (4 * e * c.SIGMA)
    d_m = (m * c.I0 * (a2 - 1) / 4 - F) / (e * c.SIGMA)
    disc = b_m**2 - 4 * d_m
    if disc < 0:
        return None, None  # past the tipping point: no equilibria exist
    T_plus = np.sqrt((b_m + np.sqrt(disc)) / 2)
    T_minus = np.sqrt((b_m - np.sqrt(disc)) / 2)
    return T_plus, T_minus
