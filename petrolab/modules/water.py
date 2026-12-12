"""Formation water: Rw, NaCl salinity and temperature.

Rw of an NaCl solution at 75 degF (Bateman & Konen, 1977, fit to the Arps chart):

    Rw75 = 0.0123 + 3647.5 / C^0.955        C in ppm NaCl

Temperature correction (Arps, 1953), T in degF:

    Rw2 = Rw1 (T1 + 6.77) / (T2 + 6.77)

Given any two of Rw, salinity and temperature, the third follows.
"""
from __future__ import annotations

import numpy as np

ARPS_F = 6.77     # degF
REF_F = 75.0


def c_to_f(t):
    return np.asarray(t, float) * 9.0 / 5.0 + 32.0


def f_to_c(t):
    return (np.asarray(t, float) - 32.0) * 5.0 / 9.0


def rw_at_temperature(rw1, t1_f, t2_f):
    """Arps temperature correction of Rw from T1 to T2 (degF)."""
    return np.asarray(rw1, float) * (np.asarray(t1_f, float) + ARPS_F) / (
        np.asarray(t2_f, float) + ARPS_F)


def rw75_from_salinity(ppm):
    ppm = np.asarray(ppm, float)
    if np.any(ppm <= 0):
        raise ValueError("salinity must be positive")
    return 0.0123 + 3647.5 / ppm ** 0.955


def salinity_from_rw75(rw75):
    rw75 = np.asarray(rw75, float)
    if np.any(rw75 <= 0.0123):
        raise ValueError("Rw at 75 degF must exceed 0.0123 ohm.m (saturated brine limit)")
    return (3647.5 / (rw75 - 0.0123)) ** (1.0 / 0.955)


def rw_from_salinity(ppm, t_f):
    return rw_at_temperature(rw75_from_salinity(ppm), REF_F, t_f)


def salinity_from_rw(rw, t_f):
    return salinity_from_rw75(rw_at_temperature(rw, t_f, REF_F))


def temperature_from_rw(rw, ppm):
    """Temperature (degF) at which brine of this salinity has this Rw."""
    rw75 = rw75_from_salinity(ppm)
    return (REF_F + ARPS_F) * rw75 / np.asarray(rw, float) - ARPS_F


def solve(rw=None, ppm=None, t_f=None) -> dict:
    """Give exactly two of rw, ppm, t_f; returns all three."""
    given = sum(v is not None for v in (rw, ppm, t_f))
    if given != 2:
        raise ValueError("give exactly two of rw, ppm and t_f")
    if rw is None:
        rw = float(rw_from_salinity(ppm, t_f))
    elif ppm is None:
        ppm = float(salinity_from_rw(rw, t_f))
    else:
        t_f = float(temperature_from_rw(rw, ppm))
    return {"rw": float(rw), "ppm": float(ppm), "t_f": float(t_f),
            "t_c": float(f_to_c(t_f))}


def formation_temperature(depth, surface_t: float, gradient: float):
    """Linear temperature with depth, in the units given (e.g. degC and degC/m)."""
    return surface_t + gradient * np.asarray(depth, float)
