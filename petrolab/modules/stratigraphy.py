"""Stratigraphy in space and time from a series of surfaces.

The views of Sylvester, Straub & Covault (2024, Earth-Science Reviews 250,
104706): a cross section of the preserved layers, Barrell's (1917) plot of
the elevation history at a point, and Wheeler's (1964) chronostratigraphic
diagram. Implemented from their definitions:

- The stratigraphy is each surface cut by every later one (erosion).
- An elevation history is first held until it moves by at least the
  resolution ``res``, so small fluctuations are neither deposition nor
  erosion. Each step is then deposition (the surface rose), erosion (fell)
  or stasis (held).
- Deposition is preserved where its layer survives and is vacuity where
  later erosion removed it all.
- Facies follow the water depth at deposition: topset at or above sea level,
  foreset down to a chosen depth, deep below.

Surfaces are arrays with the time step on axis 0, e.g. (n,), (n, m) along a
section or (n, nx, ny) for a map.
"""
from __future__ import annotations

import numpy as np

STASIS, DEPOSITION, EROSION, VACUITY = 0, 1, -1, 2
CLASSES = {DEPOSITION: "deposition", EROSION: "erosion", VACUITY: "vacuity", STASIS: "stasis"}
FACIES = ("topset", "foreset", "deep")


def eroded(surfaces) -> np.ndarray:
    """Each surface cut by every later one (the stratigraphy)"""
    return np.minimum.accumulate(np.asarray(surfaces, float)[::-1], axis=0)[::-1]


def smooth(surfaces, res: float) -> np.ndarray:
    """Hold each elevation until it has moved by at least res"""
    z = np.asarray(surfaces, float)
    out = np.empty_like(z)
    held = z[0].copy()
    out[0] = held
    for i in range(1, len(z)):
        move = np.abs(z[i] - held) >= res
        held = np.where(move, z[i], held)
        out[i] = held
    return out


def classify(surfaces, res: float = 0.0, tol: float = 1e-9):
    """Class of every step and the Wheeler values.

    Returns (codes, wheeler), both of shape (n - 1, ...): codes are DEPOSITION
    (preserved), VACUITY (deposited, all removed later), EROSION and STASIS;
    wheeler is the preserved thickness of a deposition step, the (negative)
    change of an erosion step and 0 otherwise."""
    z = np.asarray(surfaces, float)
    d = np.diff(smooth(z, res) if res > 0 else z, axis=0)
    kept = np.diff(eroded(z), axis=0)
    codes = np.full(d.shape, STASIS, dtype=int)
    if res > 0:
        dep, ero = d > 0, d < 0
    else:
        dep, ero = d > tol, d < -tol
    codes[dep & (kept > tol)] = DEPOSITION
    codes[dep & (kept <= tol)] = VACUITY
    codes[ero] = EROSION
    wheeler = np.where(codes == DEPOSITION, kept, 0.0)
    wheeler = np.where(codes == EROSION, np.diff(z, axis=0), wheeler)
    return codes, wheeler


def fractions(codes, time=None) -> dict[str, np.ndarray | float]:
    """Share of the time in each class (over axis 0), weighted by step length"""
    codes = np.asarray(codes)
    if time is None:
        w = np.ones(len(codes))
    else:
        w = np.diff(np.asarray(time, float))
    w = w.reshape((-1,) + (1,) * (codes.ndim - 1))
    total = w.sum()
    return {name: (np.where(codes == c, w, 0).sum(axis=0) / total)
            for c, name in CLASSES.items()}


def facies(surfaces, sealevel, foreset_depth: float, topset_depth: float = 0.0) -> np.ndarray:
    """0 topset, 1 foreset, 2 deep by water depth when each surface formed.

    Topset where the water is no deeper than topset_depth (0: at or above sea
    level), foreset down to foreset_depth, deep below."""
    z = np.asarray(surfaces, float)
    sl = np.asarray(sealevel, float).reshape((-1,) + (1,) * (z.ndim - 1))
    depth = sl - z
    out = np.full(z.shape, 2, dtype=int)
    out[depth <= foreset_depth] = 1
    out[depth <= topset_depth] = 0
    return out


def erosion_surfaces(surfaces, tol: float = 1e-6) -> np.ndarray:
    """Where each horizon was cut by later erosion (it lies below where it formed)"""
    z = np.asarray(surfaces, float)
    return z - eroded(z) > tol


def section_image(horizons, values, z):
    """Fill the layers of a section with their values.

    horizons (n, m) are the preserved surfaces along the section, values (n - 1, m)
    a value per layer (layer k lies between horizons k and k + 1) and z the
    elevations of the image rows. Returns an (len(z), m) array, NaN outside the
    deposit."""
    h = np.asarray(horizons, float)
    v = np.asarray(values, float)
    z = np.asarray(z, float)
    img = np.full((z.size, h.shape[1]), np.nan)
    for c in range(h.shape[1]):
        col = h[:, c]
        if not np.isfinite(col).all():
            continue
        k = np.searchsorted(col, z, side="right")          # col[k-1] <= z < col[k]
        inside = (k >= 1) & (k <= len(col) - 1)
        lay = np.clip(k - 1, 0, len(col) - 2)
        img[inside, c] = v[lay[inside], c]
    return img


def barrell(series, time, res: float = 0.0) -> dict:
    """Barrell plot data for one elevation history.

    Returns the series, its smoothed and preserved (stratigraphic) elevations,
    the class of each step, the time fractions, and the preserved column as
    (base, top, step) rows."""
    z = np.asarray(series, float)
    t = np.asarray(time, float)
    codes, wheeler = classify(z, res)
    strat = eroded(z)
    rows = [(strat[k], strat[k + 1], k + 1) for k in range(len(z) - 1)
            if strat[k + 1] - strat[k] > 1e-9]
    return {"time": t, "elevation": z, "smoothed": smooth(z, res) if res > 0 else z,
            "strat": strat, "codes": codes, "wheeler": wheeler,
            "fractions": {k: float(v) for k, v in fractions(codes, t).items()},
            "column": rows}
