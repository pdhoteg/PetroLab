"""Shale volume from gamma ray.

IGR = (GR - GRclean) / (GRshale - GRclean), then one of the standard
non-linear transforms:

- linear:            Vsh = IGR
- Larionov tertiary: Vsh = 0.083 (2^(3.7 IGR) - 1)   (young, unconsolidated rocks)
- Larionov older:    Vsh = 0.33  (2^(2 IGR)   - 1)   (older, consolidated rocks)
- Clavier:           Vsh = 1.7 - sqrt(3.38 - (IGR + 0.7)^2)
- Stieber:           Vsh = IGR / (3 - 2 IGR)
"""
from __future__ import annotations

import numpy as np

MODELS = ("linear", "larionov_tertiary", "larionov_older", "clavier", "stieber")
LABELS = {
    "linear": "Linear",
    "larionov_tertiary": "Larionov (Tertiary)",
    "larionov_older": "Larionov (older rocks)",
    "clavier": "Clavier",
    "stieber": "Stieber",
}


def gamma_ray_index(gr, gr_clean: float, gr_shale: float) -> np.ndarray:
    if gr_shale <= gr_clean:
        raise ValueError("GR shale must be greater than GR clean")
    igr = (np.asarray(gr, float) - gr_clean) / (gr_shale - gr_clean)
    return np.clip(igr, 0.0, 1.0)


def vsh_from_igr(igr, model: str = "linear") -> np.ndarray:
    igr = np.asarray(igr, float)
    if model == "linear":
        v = igr
    elif model == "larionov_tertiary":
        v = 0.083 * (2.0 ** (3.7 * igr) - 1.0)
    elif model == "larionov_older":
        v = 0.33 * (2.0 ** (2.0 * igr) - 1.0)
    elif model == "clavier":
        v = 1.7 - np.sqrt(np.clip(3.38 - (igr + 0.7) ** 2, 0.0, None))
    elif model == "stieber":
        v = igr / (3.0 - 2.0 * igr)
    else:
        raise ValueError(f"unknown Vsh model {model!r}; use one of {MODELS}")
    return np.clip(v, 0.0, 1.0)


def vsh(gr, gr_clean: float, gr_shale: float, model: str = "linear") -> np.ndarray:
    return vsh_from_igr(gamma_ray_index(gr, gr_clean, gr_shale), model)


def pick_endpoints(gr, low_pct: float = 5.0, high_pct: float = 95.0) -> tuple[float, float]:
    """Suggest GR clean / shale from percentiles of the curve."""
    gr = np.asarray(gr, float)
    gr = gr[np.isfinite(gr)]
    return float(np.percentile(gr, low_pct)), float(np.percentile(gr, high_pct))


def net_to_gross(v, cutoff: float = 0.4) -> float:
    """Fraction of valid samples with Vsh at or below the cutoff."""
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    return float(np.mean(v[ok] <= cutoff)) if ok.any() else float("nan")


def compare_models(gr, gr_clean: float, gr_shale: float, cutoff: float = 0.4) -> dict:
    """Vsh curve and net-to-gross for every model."""
    igr = gamma_ray_index(gr, gr_clean, gr_shale)
    out = {}
    for m in MODELS:
        curve = vsh_from_igr(igr, m)
        curve = np.where(np.isfinite(np.asarray(gr, float)), curve, np.nan)
        out[m] = {"vsh": curve, "ntg": net_to_gross(curve, cutoff)}
    return out
