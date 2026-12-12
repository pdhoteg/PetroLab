"""Total organic carbon from logs.

Passey et al. (1990), the delta log R method. Sonic and resistivity are
overlaid so that 50 us/ft spans one decade of resistivity, and aligned in a
non-source shale (the baselines). Organic-rich rock separates the curves:

    dlogR = log10(R / R_base) + 0.02 (DT - DT_base)
    TOC   = dlogR * 10^(2.297 - 0.1688 LOM) + TOC_background

LOM is the level of organic maturity (about 7 at the onset of oil
generation, about 12 at its end).

Density method: kerogen is light (about 1.1-1.4 g/cc), so organic-rich shale
is lighter than its organic-lean equivalent (the baseline density). The
kerogen volume and TOC follow from

    V_ker = (rho_base - rho) / (rho_base - rho_ker)
    TOC   = 100 V_ker rho_ker / (K rho)

where K is the kerogen to organic-carbon ratio (about 1.2 for mature
kerogen, 1.4 for immature).
"""
from __future__ import annotations

import numpy as np

DT_PER_DECADE = 50.0            # us/ft of sonic per decade of resistivity


def delta_log_r(rt, dt, rt_base: float, dt_base: float):
    rt, dt = np.asarray(rt, float), np.asarray(dt, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log10(rt / rt_base) + (dt - dt_base) / DT_PER_DECADE


def toc_passey(dlogr, lom: float, background: float = 0.0):
    """TOC (wt %) from delta log R and maturity."""
    return np.asarray(dlogr, float) * 10 ** (2.297 - 0.1688 * lom) + background


def lom_from_toc(dlogr, toc):
    """Maturity that makes Passey's TOC match measured core TOC (least squares
    on the log of the ratio). Points with dlogR <= 0.05 are ignored."""
    d, t = np.asarray(dlogr, float), np.asarray(toc, float)
    ok = np.isfinite(d) & np.isfinite(t) & (d > 0.05) & (t > 0)
    if ok.sum() < 2:
        return float("nan")
    # log10(toc/d) = 2.297 - 0.1688 LOM
    return float((2.297 - np.mean(np.log10(t[ok] / d[ok]))) / 0.1688)


def toc_density(rhob, rho_base: float, rho_ker: float = 1.25, k: float = 1.2):
    """TOC (wt %) from the density deficit against an organic-lean baseline."""
    rho = np.asarray(rhob, float)
    v = np.clip((rho_base - rho) / (rho_base - rho_ker), 0, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 * v * rho_ker / (k * rho)


def kerogen_volume(toc, rhob, rho_ker: float = 1.25, k: float = 1.2):
    """Kerogen volume fraction from TOC (wt %) and bulk density."""
    return np.asarray(toc, float) * k * np.asarray(rhob, float) / (100 * rho_ker)


def baselines(rt, dt, rhob=None, mask=None) -> dict[str, float]:
    """Baselines as medians over a chosen non-source shale interval."""
    m = np.ones(np.shape(rt), bool) if mask is None else np.asarray(mask, bool)
    out = {"rt": float(np.nanmedian(np.asarray(rt, float)[m])),
           "dt": float(np.nanmedian(np.asarray(dt, float)[m]))}
    if rhob is not None:
        out["rhob"] = float(np.nanmedian(np.asarray(rhob, float)[m]))
    return out


def dt_as_resistivity(dt, rt_base: float, dt_base: float):
    """Sonic mapped onto the resistivity scale of Passey's overlay, so both
    curves can share one log axis and coincide in the baseline shale."""
    return rt_base * 10 ** ((np.asarray(dt, float) - dt_base) / DT_PER_DECADE)


def trend_baselines(depth, rt, dt, rhob=None, mask=None, n_iter: int = 3):
    """Baselines that follow the shale compaction trend: straight lines in
    depth for DT, log10 R (and density), fitted to shale. Organic-rich points
    sit off the trend (slower, more resistive, lighter), so after each fit
    the points above the trend in delta log R by more than one standard
    deviation are dropped and the lines refitted.

    Returns arrays (rt_base, dt_base[, rhob_base]) for every depth."""
    z = np.asarray(depth, float)
    m = np.ones(z.shape, bool) if mask is None else np.asarray(mask, bool).copy()
    lr, d = np.log10(np.asarray(rt, float)), np.asarray(dt, float)
    rho = None if rhob is None else np.asarray(rhob, float)
    m &= np.isfinite(lr) & np.isfinite(d) & np.isfinite(z)
    if rho is not None:
        m &= np.isfinite(rho)
    for _ in range(n_iter + 1):
        pr, pd_ = np.polyfit(z[m], lr[m], 1), np.polyfit(z[m], d[m], 1)
        dl = (lr - np.polyval(pr, z)) + (d - np.polyval(pd_, z)) / DT_PER_DECADE
        s = np.nanstd(dl[m])
        m &= dl < s
    out = [10 ** np.polyval(pr, z), np.polyval(pd_, z)]
    if rho is not None:
        out.append(np.polyval(np.polyfit(z[m], rho[m], 1), z))
    return tuple(out)
