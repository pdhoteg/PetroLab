"""Archie water saturation, Pickett plot lines and uncertainty.

    Sw = ( a Rw / (phi^m Rt) )^(1/n)

On a Pickett plot (log Rt against log phi) the lines of constant Sw are

    log Rt = log(a Rw) - m log phi - n log Sw
"""
from __future__ import annotations

import numpy as np

PARAMS = ("a", "m", "n", "rw", "rt", "phi")


def sw_archie(rt, phi, rw: float, a: float = 1.0, m: float = 2.0, n: float = 2.0,
              clip: bool = True) -> np.ndarray:
    rt = np.asarray(rt, float)
    phi = np.asarray(phi, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sw = (a * rw / (phi ** m * rt)) ** (1.0 / n)
    return np.clip(sw, 0.0, 1.0) if clip else sw


def ro(phi, rw: float, a: float = 1.0, m: float = 2.0):
    """Resistivity of the rock if fully water-filled."""
    return a * rw / np.asarray(phi, float) ** m


def pickett_lines(rw: float, a: float = 1.0, m: float = 2.0, n: float = 2.0,
                  sw_values=(1.0, 0.75, 0.5, 0.3, 0.2), phi_range=(0.01, 0.5)) -> dict:
    """Rt along each constant-Sw line, for plotting against phi."""
    phi = np.logspace(np.log10(phi_range[0]), np.log10(phi_range[1]), 50)
    return {sw: (phi, a * rw / (phi ** m * sw ** n)) for sw in sw_values}


def hydrocarbon_pore_thickness(phi, sw, step: float, mask=None) -> float:
    """Sum of phi (1 - Sw) dh over the samples in mask."""
    phi = np.asarray(phi, float)
    sw = np.asarray(sw, float)
    ok = np.isfinite(phi) & np.isfinite(sw)
    if mask is not None:
        ok &= mask
    return float(np.sum(phi[ok] * (1.0 - sw[ok])) * step)


def _sw_scalar(p: dict) -> float:
    return float(sw_archie(p["rt"], p["phi"], p["rw"], p["a"], p["m"], p["n"]))


def tornado(base: dict, low: dict, high: dict) -> list[dict]:
    """Sw at the low and high value of each parameter, others at base.

    Returns rows sorted by swing, largest first.
    """
    sw0 = _sw_scalar(base)
    rows = []
    for k in PARAMS:
        lo = _sw_scalar({**base, k: low[k]})
        hi = _sw_scalar({**base, k: high[k]})
        rows.append({"param": k, "low_value": low[k], "high_value": high[k],
                     "sw_low": lo, "sw_high": hi, "swing": abs(hi - lo), "base": sw0})
    return sorted(rows, key=lambda r: r["swing"], reverse=True)


def monte_carlo(low: dict, mode: dict, high: dict, n_samples: int = 10000,
                seed: int | None = 0) -> dict:
    """Sample each parameter from a triangular(low, mode, high) distribution.

    Returns the Sw and hydrocarbon-fraction samples and their P10/P50/P90
    (P10 is the low-Sw, i.e. optimistic, case).
    """
    rng = np.random.default_rng(seed)
    draws = {}
    for k in PARAMS:
        lo, mo, hi = sorted((low[k], mode[k], high[k]))
        draws[k] = mo * np.ones(n_samples) if hi == lo else rng.triangular(lo, mo, hi, n_samples)
    sw = sw_archie(draws["rt"], draws["phi"], draws["rw"], draws["a"], draws["m"], draws["n"])
    hc = draws["phi"] * (1.0 - sw)
    pct = lambda x: {"P10": float(np.percentile(x, 10)), "P50": float(np.percentile(x, 50)),
                     "P90": float(np.percentile(x, 90))}
    return {"sw": sw, "phi_hc": hc, "draws": draws, "sw_pct": pct(sw), "phi_hc_pct": pct(hc)}
