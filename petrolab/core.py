"""Routine core analysis: plug depth, porosity and permeability.

Core data lives on the well as a DataFrame with columns DEPTH, PHI (fraction)
and K (md), at the plug depths rather than the log depths.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

COLUMN_ALIASES = {
    "DEPTH": ["DEPTH", "DEPT", "MD", "CORE_DEPTH", "DEPTH_M", "DEPTH_FT"],
    "PHI": ["PHI", "POR", "CPOR", "PHI_CORE", "POROSITY", "HE_POR"],
    "K": ["K", "PERM", "KAIR", "KH", "K_CORE", "KLINK", "PERMEABILITY", "KMAX"],
}


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Rename columns to DEPTH, PHI, K; porosity in percent becomes a fraction."""
    upper = {str(c).strip().upper(): c for c in df.columns}
    out = {}
    for target, aliases in COLUMN_ALIASES.items():
        col = next((upper[a] for a in aliases if a in upper), None)
        if col is None:
            raise ValueError(f"core data needs a {target} column (one of {aliases})")
        out[target] = pd.to_numeric(df[col], errors="coerce")
    core = pd.DataFrame(out).dropna().sort_values("DEPTH").reset_index(drop=True)
    if core["PHI"].max() > 1.0:
        core["PHI"] = core["PHI"] / 100.0
    core = core[(core["PHI"] > 0) & (core["K"] > 0)]
    return core.reset_index(drop=True)


def read_core(source) -> pd.DataFrame:
    return normalise(pd.read_csv(source))


def at_log_depths(core_depth, log_depth, log_values, max_gap: float | None = None) -> np.ndarray:
    """Log values at core depths (linear interpolation).

    A core depth next to a NaN log sample gets NaN: the gap is not bridged,
    so a plug in a blanked shale never borrows values from the sands around
    it. Points further than max_gap from the nearest log sample are NaN.
    """
    log_depth = np.asarray(log_depth, float)
    log_values = np.asarray(log_values, float)
    core_depth = np.asarray(core_depth, float)
    out = np.interp(core_depth, log_depth, log_values, left=np.nan, right=np.nan)
    if max_gap is not None:
        nearest = np.abs(core_depth[:, None] - log_depth[None, :]).min(axis=1)
        out[nearest > max_gap] = np.nan
    return out
