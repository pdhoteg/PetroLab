"""Pore pressure and fracture gradient from logs.

Depths are true vertical depths in m below the depth datum (ground level
onshore, sea level offshore). Pressures are in MPa; equivalent mud weights in
g/cc (sg). 1 MPa = 145.038 psi; 1 sg = 8.345 ppg.

Overburden Sv = integral of rho g dz: sea water over the water depth, then
the density log, with a straight line from a mudline density to the top of
the log where the log does not reach the mudline.

Shale trends. Pore pressure comes from shale only: shale porosity follows
effective stress, and overpressure from undercompaction leaves shale more
porous, slower and less resistive than its normal compaction trend (NCT).

    sonic NCT        DT_n = DT_ma + (DT_0 - DT_ma) exp(-c z)
    resistivity NCT  log10 R_n = a + b z

Eaton (1975):
    Pp = Sv - (Sv - Ph) (DT_n / DT)^3        (sonic)
    Pp = Sv - (Sv - Ph) (R / R_n)^1.2        (resistivity)

Bowers (1995), with velocity V in ft/s and effective stress in psi:
    virgin curve   V = V0 + A sigma^B,  so  sigma = ((V - V0) / A)^(1/B)
    unloading      sigma = sigma_max (sigma_v / sigma_max)^U,
                   sigma_v = the virgin-curve stress for V,
                   sigma_max = the virgin stress at the velocity where
                   unloading starts
    Pp = Sv - sigma

Fracture pressure:
    Eaton           Pf = Pp + nu / (1 - nu) (Sv - Pp)
    Matthews-Kelly  Pf = Pp + K0 (Sv - Pp)
"""
from __future__ import annotations

import numpy as np

G = 0.00980665                  # MPa per m per g/cc
PSI_PER_MPA = 145.0377
FT_PER_M = 1 / 0.3048


def emw(pressure, tvd):
    """Equivalent mud weight (g/cc) of a pressure (MPa) at a depth (m)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(pressure, float) / (G * np.asarray(tvd, float))


def from_emw(sg, tvd):
    return np.asarray(sg, float) * G * np.asarray(tvd, float)


def hydrostatic(tvd, rho_w: float = 1.03):
    return rho_w * G * np.asarray(tvd, float)


def _fill(values):
    """Fill NaNs by linear interpolation (ends held flat)."""
    v = np.asarray(values, float).copy()
    ok = np.isfinite(v)
    if ok.sum() == 0:
        return v
    idx = np.arange(v.size)
    v[~ok] = np.interp(idx[~ok], idx[ok], v[ok])
    return v


def overburden(tvd, rhob, water_depth: float = 0.0, rho_mudline: float = 1.8,
               rho_water: float = 1.03, top_window: int = 40):
    """Vertical stress (MPa) at each log depth.

    tvd must increase. Between the mudline and the top of the log the
    density is a straight line from rho_mudline to the median of the first
    top_window log samples.
    """
    z = np.asarray(tvd, float)
    rho = _fill(rhob)
    sv_water = rho_water * G * water_depth
    z0 = z[0]
    rho_top = float(np.nanmedian(rho[:top_window]))
    gap = max(z0 - water_depth, 0.0)
    sv_top = sv_water + G * gap * 0.5 * (rho_mudline + rho_top)
    inc = G * 0.5 * (rho[1:] + rho[:-1]) * np.diff(z)
    return sv_top + np.concatenate(([0.0], np.cumsum(inc)))


def shale_points(values, tvd, mask, window: float = 10.0):
    """Shale-only values smoothed by a running median over window m.

    Returns an array that is NaN off shale."""
    v = np.where(mask, np.asarray(values, float), np.nan)
    z = np.asarray(tvd, float)
    out = np.full_like(v, np.nan)
    idx = np.flatnonzero(np.isfinite(v))
    if idx.size == 0:
        return out
    zs = z[idx]
    lo = np.searchsorted(zs, zs - window / 2)
    hi = np.searchsorted(zs, zs + window / 2, side="right")
    vs = v[idx]
    out[idx] = [np.median(vs[a:b]) for a, b in zip(lo, hi)]
    return out


def fit_sonic_nct(tvd, dt, dt_ma: float = 55.0):
    """Fit DT_n = DT_ma + (DT_0 - DT_ma) exp(-c z) to normally pressured shale.

    Returns (dt0, c)."""
    z, d = np.asarray(tvd, float), np.asarray(dt, float)
    ok = np.isfinite(z) & np.isfinite(d) & (d > dt_ma)
    slope, icpt = np.polyfit(z[ok], np.log(d[ok] - dt_ma), 1)
    return float(dt_ma + np.exp(icpt)), float(-slope)


def sonic_nct(tvd, dt0: float, c: float, dt_ma: float = 55.0):
    return dt_ma + (dt0 - dt_ma) * np.exp(-c * np.asarray(tvd, float))


def fit_res_nct(tvd, rt):
    """Fit log10 R_n = a + b z. Returns (a, b)."""
    z, r = np.asarray(tvd, float), np.asarray(rt, float)
    ok = np.isfinite(z) & np.isfinite(r) & (r > 0)
    b, a = np.polyfit(z[ok], np.log10(r[ok]), 1)
    return float(a), float(b)


def res_nct(tvd, a: float, b: float):
    return 10 ** (a + b * np.asarray(tvd, float))


def eaton_sonic(sv, ph, dt, dt_n, n: float = 3.0):
    with np.errstate(divide="ignore", invalid="ignore"):
        return sv - (sv - ph) * (np.asarray(dt_n, float) / np.asarray(dt, float)) ** n


def eaton_res(sv, ph, rt, rt_n, n: float = 1.2):
    with np.errstate(divide="ignore", invalid="ignore"):
        return sv - (sv - ph) * (np.asarray(rt, float) / np.asarray(rt_n, float)) ** n


def fit_bowers(sigma_mpa, dt, v0: float = 5000.0):
    """Fit Bowers' virgin curve V = V0 + A sigma^B on normally pressured
    shale (sigma = Sv - Ph). Returns (A, B) in ft/s and psi."""
    s = np.asarray(sigma_mpa, float) * PSI_PER_MPA
    v = 1e6 / np.asarray(dt, float)
    ok = np.isfinite(s) & np.isfinite(v) & (s > 0) & (v > v0)
    b, loga = np.polyfit(np.log(s[ok]), np.log(v[ok] - v0), 1)
    return float(np.exp(loga)), float(b)


def bowers_velocity(sigma_mpa, a: float, b: float, v0: float = 5000.0):
    """Virgin-curve slowness (us/ft) at an effective stress (MPa)."""
    s = np.clip(np.asarray(sigma_mpa, float), 0, None) * PSI_PER_MPA
    return 1e6 / (v0 + a * s ** b)


def bowers_stress(dt, a: float, b: float, v0: float = 5000.0, u: float | None = None,
                  dt_max: float | None = None):
    """Effective stress (MPa) from shale slowness by Bowers' method.

    With u and dt_max given, slowness above dt_max (velocity below the
    velocity where unloading started) follows the unloading curve."""
    v = 1e6 / np.asarray(dt, float)
    with np.errstate(invalid="ignore"):
        s_v = (np.clip(v - v0, 0, None) / a) ** (1 / b)
    if u is not None and dt_max is not None:
        vmax = 1e6 / dt_max
        s_max = ((vmax - v0) / a) ** (1 / b)
        unl = v < vmax
        s_v = np.where(unl, s_max * (s_v / s_max) ** u, s_v)
    return s_v / PSI_PER_MPA


def bowers(sv, dt, a: float, b: float, v0: float = 5000.0, u=None, dt_max=None):
    return np.asarray(sv, float) - bowers_stress(dt, a, b, v0, u, dt_max)


def frac_eaton(pp, sv, nu):
    nu = np.asarray(nu, float)
    return np.asarray(pp) + nu / (1 - nu) * (np.asarray(sv) - np.asarray(pp))


def frac_matthews_kelly(pp, sv, k0: float = 0.7):
    return np.asarray(pp) + k0 * (np.asarray(sv) - np.asarray(pp))
