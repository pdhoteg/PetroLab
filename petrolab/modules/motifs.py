"""Gamma-ray motifs (log facies) and what they suggest about depositional
environment.

Sand bodies are runs of low gamma ray (Vsh below a cutoff) at least a minimum
thickness. Within each body the gamma-ray index (0 clean, 1 shale) is fitted
against relative position (0 at the top, 1 at the base) and the shape is
classified from the trend and the roughness about it:

* Bell: shalier upward (fining upward), the index falls with depth.
* Funnel: cleaner upward (coarsening upward), the index rises with depth.
* Cylinder: clean and flat, sharp top and base.
* Symmetrical: cleanest in the middle (coarsening then fining upward).
* Serrated: no clear trend and a rough, interbedded profile.

Suggested environments follow the classic log-shape charts (Selley 1978;
Cant 1992; Emery and Myers 1996). Gamma-ray shape alone is not diagnostic:
each shape has several possible settings, to be narrowed with core, cuttings,
regional geology and other logs.

Stacking of successive bodies (from the base up): beds that become cleaner
and thicker upward are progradational, cleaner and thinner upward
retrogradational, with no trend aggradational.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ENVIRONMENTS = {
    "Bell": "Fluvial point bar or channel fill, tidal channel, transgressive "
            "shelf sand; deep-water channel fill",
    "Funnel": "Prograding delta front or mouth bar, shoreface, crevasse splay; "
              "deep-water fan lobe",
    "Cylinder": "Braided or amalgamated fluvial channels, aeolian dune, "
                "turbidite channel, tidal sand ridge",
    "Symmetrical": "Offshore or shelf bar, transgressive-regressive "
                   "shoreface couplet, reworked sand body",
    "Serrated": "Heterolithic fill: tidal flat, distal fan or levee, "
                "floodplain with thin splays",
}
COLORS = {"Bell": "#2a6f97", "Funnel": "#c44536", "Cylinder": "#e8a33d",
          "Symmetrical": "#6b8e5a", "Serrated": "#8d6cab"}


def smooth(values, n: int):
    """Centred running mean over n samples, NaN aware."""
    v = np.asarray(values, float)
    if n <= 1:
        return v.copy()
    ok = np.isfinite(v)
    k = np.ones(n)
    num = np.convolve(np.where(ok, v, 0.0), k, "same")
    den = np.convolve(ok.astype(float), k, "same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def gr_index(gr, gr_clean: float, gr_shale: float):
    return np.clip((np.asarray(gr, float) - gr_clean) / (gr_shale - gr_clean), 0, 1)


def find_bodies(depth, igr, cutoff: float = 0.5, min_thick: float = 2.0,
                merge_gap: float = 0.0) -> list[tuple[int, int]]:
    """Index ranges [i0, i1] of runs with igr < cutoff, thicker than min_thick.

    Runs separated by less than merge_gap of shale are joined."""
    d = np.asarray(depth, float)
    sand = np.asarray(igr, float) < cutoff
    edges = np.diff(np.concatenate(([0], sand.astype(int), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    runs = list(zip(starts, ends))
    if merge_gap > 0 and runs:
        merged = [runs[0]]
        for a, b in runs[1:]:
            if d[a] - d[merged[-1][1]] <= merge_gap:
                merged[-1] = (merged[-1][0], b)
            else:
                merged.append((a, b))
        runs = merged
    return [(int(a), int(b)) for a, b in runs if d[b] - d[a] >= min_thick]


def classify(depth, igr, slope_cut: float = 0.15, rough_cut: float = 0.09,
             sym_cut: float = 0.12) -> dict:
    """Shape of one body. igr runs top to base.

    slope: change of the gamma-ray index from top to base of a straight-line
    fit (negative = shalier at the top: bell). sym: how much cleaner the middle
    third is than the ends. rough: RMS scatter about the trend.
    """
    d = np.asarray(depth, float)
    y = np.asarray(igr, float)
    ok = np.isfinite(y)
    d, y = d[ok], y[ok]
    x = (d - d[0]) / max(d[-1] - d[0], 1e-9)          # 0 at top, 1 at base
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    rough = float(np.sqrt(np.mean(resid ** 2)))
    thirds = np.array_split(y, 3)
    sym = float(0.5 * (thirds[0].mean() + thirds[2].mean()) - thirds[1].mean()) if len(y) >= 6 else 0.0
    slope = float(b)
    if sym > sym_cut and abs(slope) < sym_cut * 1.5:
        shape = "Symmetrical"
    elif slope < -slope_cut:
        shape = "Bell"
    elif slope > slope_cut:
        shape = "Funnel"
    elif rough > rough_cut:
        shape = "Serrated"
    else:
        shape = "Cylinder"
    return {"SHAPE": shape, "SLOPE": slope, "SYM": sym, "ROUGH": rough,
            "MEAN_IGR": float(np.mean(y)), "MIN_IGR": float(np.min(y))}


def analyse(depth, gr, gr_clean: float, gr_shale: float, cutoff: float = 0.5,
            min_thick: float = 2.0, smooth_n: int = 5, merge_gap: float = 0.0,
            slope_cut: float = 0.15, rough_cut: float = 0.09) -> pd.DataFrame:
    """One row per sand body: top, base, thickness, shape, environments."""
    d = np.asarray(depth, float)
    igr = gr_index(smooth(gr, smooth_n), gr_clean, gr_shale)
    rows = []
    trim = smooth_n // 2          # smoothing ramps the sharp edges; leave them out of the shape
    for i0, i1 in find_bodies(d, igr, cutoff, min_thick, merge_gap):
        j0, j1 = (i0 + trim, i1 - trim) if i1 - i0 > 4 * trim + 6 else (i0, i1)
        c = classify(d[j0:j1 + 1], igr[j0:j1 + 1], slope_cut, rough_cut)
        rows.append({"TOP": d[i0], "BASE": d[i1], "THICKNESS": d[i1] - d[i0], **c,
                     "ENVIRONMENT": ENVIRONMENTS[c["SHAPE"]]})
    return pd.DataFrame(rows, columns=["TOP", "BASE", "THICKNESS", "SHAPE", "SLOPE", "SYM",
                                       "ROUGH", "MEAN_IGR", "MIN_IGR", "ENVIRONMENT"])


def stacking(bodies: pd.DataFrame, min_bodies: int = 3) -> dict:
    """Trend of successive bodies from the base up.

    Returns slopes per body of thickness and of cleanliness (1 - mean index)
    and a verdict."""
    if len(bodies) < min_bodies:
        return {"PATTERN": "Too few bodies", "THICK_TREND": np.nan, "CLEAN_TREND": np.nan}
    b = bodies.sort_values("TOP", ascending=False).reset_index(drop=True)   # base first
    n = np.arange(len(b))
    th = np.polyfit(n, b["THICKNESS"] / b["THICKNESS"].mean(), 1)[0]
    cl = np.polyfit(n, 1 - b["MEAN_IGR"], 1)[0]
    if cl > 0.03 and th > 0.05:
        pat = "Progradational (cleaner and thicker upward)"
    elif cl < -0.03 and th < -0.05:
        pat = "Retrogradational (shalier and thinner upward)"
    elif abs(cl) <= 0.03 and abs(th) <= 0.05:
        pat = "Aggradational (no trend)"
    else:
        pat = "Mixed"
    return {"PATTERN": pat, "THICK_TREND": float(th), "CLEAN_TREND": float(cl)}


def shape_curve(depth, bodies: pd.DataFrame) -> np.ndarray:
    """Integer code per depth: 0 outside bodies, else 1 + index into COLORS."""
    names = list(COLORS)
    d = np.asarray(depth, float)
    out = np.zeros(d.shape)
    for _, r in bodies.iterrows():
        out[(d >= r["TOP"]) & (d <= r["BASE"])] = 1 + names.index(r["SHAPE"])
    return out
