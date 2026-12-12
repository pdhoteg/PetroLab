"""Sandstone permeability from porosity and irreducible water saturation.

All three equations take phi and Swi as fractions and give k in md:

- Timur (1968):   k = 0.136 phi%^4.4 / Swi%^2   =  8581 phi^4.4 / Swi^2
- Tixier (1949):  k = (250 phi^3 / Swi)^2
- Coates (1981):  k = (100 phi^2 (1 - Swi) / Swi)^2

They need Swi, the irreducible water saturation. In a zone at irreducible
saturation the bulk volume of water, BVW = phi Sw, is roughly constant (the
Buckles number), so Swi can be taken from the Sw curve or as Swi = C / phi.
"""
from __future__ import annotations

import numpy as np

MODELS = ("timur", "tixier", "coates")
LABELS = {"timur": "Timur", "tixier": "Tixier", "coates": "Coates"}
K_MIN, K_MAX = 1e-4, 1e5


def timur(phi, swi):
    return 8581.0 * np.asarray(phi, float) ** 4.4 / np.asarray(swi, float) ** 2


def tixier(phi, swi):
    return (250.0 * np.asarray(phi, float) ** 3 / np.asarray(swi, float)) ** 2


def coates(phi, swi):
    phi, swi = np.asarray(phi, float), np.asarray(swi, float)
    return (100.0 * phi ** 2 * (1.0 - swi) / swi) ** 2


FUNCS = {"timur": timur, "tixier": tixier, "coates": coates}


def permeability(phi, swi, model: str = "timur") -> np.ndarray:
    if model not in FUNCS:
        raise ValueError(f"unknown model {model!r}; use one of {MODELS}")
    with np.errstate(divide="ignore", invalid="ignore"):
        k = FUNCS[model](phi, swi)
    return np.clip(k, K_MIN, K_MAX)


# ----- irreducible water ---------------------------------------------------------
def buckles_number(phi, sw, mask=None, percentile: float = 10.0) -> float:
    """Low percentile of BVW = phi Sw: the BVW of rock at irreducible saturation."""
    bvw = np.asarray(phi, float) * np.asarray(sw, float)
    ok = np.isfinite(bvw) & (bvw > 0)
    if mask is not None:
        ok &= mask
    return float(np.percentile(bvw[ok], percentile)) if ok.any() else float("nan")


def swi_from_buckles(phi, c: float, swi_min: float = 0.05) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip(c / np.asarray(phi, float), swi_min, 1.0)


def swi_from_sw(sw, swi_min: float = 0.05) -> np.ndarray:
    return np.clip(np.asarray(sw, float), swi_min, 1.0)


def apply_cutoffs(k, vsh=None, phi=None, vsh_cut: float | None = None,
                  phi_cut: float | None = None) -> np.ndarray:
    """Set k to NaN in shale or tight rock, where these equations do not apply."""
    k = np.array(k, float)
    if vsh is not None and vsh_cut is not None:
        k[np.asarray(vsh) > vsh_cut] = np.nan
    if phi is not None and phi_cut is not None:
        k[np.asarray(phi) < phi_cut] = np.nan
    return k


# ----- core calibration ----------------------------------------------------------
def calibrate(k_log, k_core, fit_slope: bool = True) -> dict:
    """Fit log10 k_core = a + b log10 k_log over pairs where both exist.

    With fit_slope False, b = 1 and only a multiplier 10^a is fitted.
    Returns a, b, R2 and the RMS error in log10 units before and after.
    """
    x = np.log10(np.asarray(k_log, float))
    y = np.log10(np.asarray(k_core, float))
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = x.size
    if n < 2:
        return {"a": 0.0, "b": 1.0, "n": n, "r2": float("nan"),
                "rms_before": float("nan"), "rms_after": float("nan")}
    if fit_slope and np.ptp(x) > 0:
        b, a = np.polyfit(x, y, 1)
    else:
        b, a = 1.0, float(np.mean(y - x))
    pred = a + b * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return {"a": float(a), "b": float(b), "n": int(n),
            "r2": 1 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
            "rms_before": float(np.sqrt(np.mean((y - x) ** 2))),
            "rms_after": float(np.sqrt(ss_res / n))}


def apply_calibration(k_log, cal: dict) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip(10 ** (cal["a"] + cal["b"] * np.log10(np.asarray(k_log, float))),
                       K_MIN, K_MAX)
