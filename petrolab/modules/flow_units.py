"""Rock typing and flow units from porosity and permeability.

Winland R35 (pore-throat radius at 35 % mercury saturation, microns),
k in md and phi in percent:

    log R35 = 0.732 + 0.588 log k - 0.864 log phi

Pore-throat classes (Martin et al., 1997): megaport > 10, macroport 2-10,
mesoport 0.5-2, microport 0.1-0.5, nanoport < 0.1 microns.

Reservoir quality index and flow zone indicator (Amaefule et al., 1993):

    RQI = 0.0314 sqrt(k / phi)      phi_z = phi / (1 - phi)      FZI = RQI / phi_z

Lorenz plot: samples sorted by k/phi from highest to lowest, cumulative
flow capacity (kh) against cumulative storage (phi h). The Lorenz coefficient
is twice the area between the curve and the diagonal: 0 for a homogeneous
interval, towards 1 when a few beds carry all the flow. The stratigraphic
(modified) Lorenz plot keeps the samples in depth order instead.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PORE_CLASSES = [  # name, lower bound, upper bound (microns)
    ("Megaport", 10.0, np.inf),
    ("Macroport", 2.0, 10.0),
    ("Mesoport", 0.5, 2.0),
    ("Microport", 0.1, 0.5),
    ("Nanoport", 0.0, 0.1),
]
CLASS_NAMES = [c[0] for c in PORE_CLASSES]
CLASS_COLORS = {"Megaport": "#1b4f72", "Macroport": "#2a6f97", "Mesoport": "#3a7d44",
                "Microport": "#d08c32", "Nanoport": "#c44536"}


def winland_r35(k, phi):
    """R35 in microns from k (md) and phi (fraction)."""
    k, phi = np.asarray(k, float), np.asarray(phi, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 10 ** (0.732 + 0.588 * np.log10(k) - 0.864 * np.log10(100 * phi))


def winland_k(r35: float, phi):
    """k (md) on the line of constant R35, for drawing on a k-phi plot."""
    phi = np.asarray(phi, float)
    return 10 ** ((np.log10(r35) - 0.732 + 0.864 * np.log10(100 * phi)) / 0.588)


def pore_class(r35) -> np.ndarray:
    r35 = np.asarray(r35, float)
    out = np.full(r35.shape, "", dtype=object)
    for name, lo, hi in PORE_CLASSES:
        out[(r35 >= lo) & (r35 < hi)] = name
    return out


def rqi(k, phi):
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.0314 * np.sqrt(np.asarray(k, float) / np.asarray(phi, float))


def phi_z(phi):
    phi = np.asarray(phi, float)
    return phi / (1.0 - phi)


def fzi(k, phi):
    return rqi(k, phi) / phi_z(phi)


def thickness(depth) -> np.ndarray:
    """Thickness each sample stands for: half the distance to each neighbour."""
    depth = np.asarray(depth, float)
    if depth.size < 2:
        return np.ones_like(depth)
    return np.abs(np.gradient(depth))


def _cumulative(k, phi, h):
    kh = np.asarray(k, float) * h
    ph = np.asarray(phi, float) * h
    cum_kh = np.concatenate([[0.0], np.cumsum(kh)]) / kh.sum()
    cum_ph = np.concatenate([[0.0], np.cumsum(ph)]) / ph.sum()
    return cum_ph, cum_kh


def lorenz(k, phi, h=None) -> dict:
    """Lorenz curve (sorted by k/phi) and Lorenz coefficient."""
    k, phi = np.asarray(k, float), np.asarray(phi, float)
    h = np.ones_like(k) if h is None else np.asarray(h, float)
    ok = np.isfinite(k) & np.isfinite(phi) & (phi > 0) & (k > 0)
    k, phi, h = k[ok], phi[ok], h[ok]
    order = np.argsort(-(k / phi))
    cum_ph, cum_kh = _cumulative(k[order], phi[order], h[order])
    area = float(np.sum(np.diff(cum_ph) * (cum_kh[1:] + cum_kh[:-1]) / 2))
    return {"storage": cum_ph, "flow": cum_kh, "lc": 2.0 * (area - 0.5)}


def stratigraphic_profile(depth, k, phi, h=None) -> dict:
    """Cumulative storage and flow capacity in depth order (modified Lorenz)."""
    depth, k, phi = (np.asarray(x, float) for x in (depth, k, phi))
    h = thickness(depth) if h is None else np.asarray(h, float)
    ok = np.isfinite(k) & np.isfinite(phi) & (phi > 0) & (k > 0)
    order = np.argsort(depth[ok])
    cum_ph, cum_kh = _cumulative(k[ok][order], phi[ok][order], h[ok][order])
    d = depth[ok][order]
    return {"depth": np.concatenate([[d[0]], d]) if d.size else d,
            "storage": cum_ph, "flow": cum_kh}


def units_from_classes(depth, classes, min_samples: int = 3,
                       max_gap: float | None = None) -> np.ndarray:
    """Number contiguous runs of the same pore class, in depth order.

    A depth gap wider than max_gap (default: three times the median sample
    spacing) always starts a new unit, so sands separated by a shale or by
    uncored rock are never joined. Within a gap-free block, runs shorter
    than min_samples join the run above them, so one odd plug does not make
    a unit of its own; a whole block shorter than min_samples (a stray
    sample between blanked shales) joins the unit above.
    """
    depth = np.asarray(depth, float)
    order = np.argsort(depth)
    d = depth[order]
    cls = np.asarray(classes, dtype=object)[order]
    if max_gap is None:
        max_gap = 3.0 * float(np.median(np.diff(d))) if d.size > 1 else np.inf
    breaks = np.concatenate([[True], np.diff(d) > max_gap])

    blocks = []   # each block: list of [class, count] runs
    for c, new_block in zip(cls, breaks):
        if new_block:
            blocks.append([[c, 1]])
        elif blocks[-1][-1][0] == c:
            blocks[-1][-1][1] += 1
        else:
            blocks[-1].append([c, 1])
    merged = []
    for runs in blocks:
        block = []
        for c, n in runs:
            if block and (n < min_samples or block[-1][0] == c):
                block[-1][1] += n
            else:
                block.append([c, n])
        if len(block) > 1 and block[0][1] < min_samples:   # short run at the block top
            block[1][1] += block[0][1]
            block.pop(0)
        if merged and sum(n for _, n in block) < min_samples:
            merged[-1][1] += sum(n for _, n in block)   # isolated fragment joins the unit above
        else:
            merged.extend(block)
    labels_sorted = np.concatenate([np.full(n, i + 1) for i, (_, n) in enumerate(merged)])
    labels = np.empty_like(labels_sorted)
    labels[order] = labels_sorted
    return labels


def unit_table(depth, k, phi, labels, h=None) -> pd.DataFrame:
    """Storage and flow capacity of each flow unit.

    Speed is the share of flow capacity over the share of storage: above 1
    the unit is a speed zone, below 1 a baffle.
    """
    depth, k, phi = (np.asarray(x, float) for x in (depth, k, phi))
    h = thickness(depth) if h is None else np.asarray(h, float)
    labels = np.asarray(labels)
    kh_total = np.nansum(k * h)
    ph_total = np.nansum(phi * h)
    rows = []
    for u in sorted(set(labels.tolist()), key=lambda x: depth[labels == x].min()):
        m = labels == u
        r35 = winland_r35(k[m], phi[m])
        rows.append({
            "Unit": u,
            "Top": depth[m].min(),
            "Base": depth[m].max(),
            "Samples": int(m.sum()),
            "Class": pd.Series(pore_class(r35)).mode().iat[0],
            "Mean φ": float(np.mean(phi[m])),
            "Geo-mean k (md)": float(10 ** np.mean(np.log10(k[m]))),
            "Median R35 (µm)": float(np.median(r35)),
            "Storage %": 100 * float(np.sum(phi[m] * h[m]) / ph_total),
            "Flow capacity %": 100 * float(np.sum(k[m] * h[m]) / kh_total),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Speed"] = df["Flow capacity %"] / df["Storage %"]
    return df
