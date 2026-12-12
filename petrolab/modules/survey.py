"""Well trajectory by the minimum-curvature method.

For each pair of stations (MD1, I1, A1) and (MD2, I2, A2), with angles in
radians:

    cos(beta) = cos(I2 - I1) - sin(I1) sin(I2) (1 - cos(A2 - A1))
    RF = (2 / beta) tan(beta / 2)          (RF = 1 when beta = 0)
    dN   = dMD/2 (sin I1 cos A1 + sin I2 cos A2) RF
    dE   = dMD/2 (sin I1 sin A1 + sin I2 sin A2) RF
    dTVD = dMD/2 (cos I1 + cos I2) RF
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def minimum_curvature(md, inc_deg, azi_deg, tvd0: float = 0.0) -> pd.DataFrame:
    md = np.asarray(md, float)
    inc = np.radians(np.asarray(inc_deg, float))
    azi = np.radians(np.asarray(azi_deg, float))
    n = md.size
    north = np.zeros(n)
    east = np.zeros(n)
    tvd = np.full(n, float(tvd0))
    dls = np.zeros(n)
    for i in range(1, n):
        dmd = md[i] - md[i - 1]
        i1, i2, a1, a2 = inc[i - 1], inc[i], azi[i - 1], azi[i]
        cb = np.cos(i2 - i1) - np.sin(i1) * np.sin(i2) * (1 - np.cos(a2 - a1))
        beta = np.arccos(np.clip(cb, -1.0, 1.0))
        rf = 1.0 if beta < 1e-9 else 2.0 / beta * np.tan(beta / 2.0)
        north[i] = north[i - 1] + dmd / 2 * (np.sin(i1) * np.cos(a1) + np.sin(i2) * np.cos(a2)) * rf
        east[i] = east[i - 1] + dmd / 2 * (np.sin(i1) * np.sin(a1) + np.sin(i2) * np.sin(a2)) * rf
        tvd[i] = tvd[i - 1] + dmd / 2 * (np.cos(i1) + np.cos(i2)) * rf
        dls[i] = np.degrees(beta) / dmd * 30.0 if dmd > 0 else 0.0   # deg per 30 length units
    return pd.DataFrame({"MD": md, "INC": np.degrees(inc), "AZI": np.degrees(azi),
                         "TVD": tvd, "NORTH": north, "EAST": east, "DLS": dls})


def md_to_tvd(survey: pd.DataFrame, md) -> np.ndarray:
    """Interpolate TVD at log depths from a computed survey."""
    return np.interp(np.asarray(md, float), survey["MD"], survey["TVD"],
                     left=np.nan, right=np.nan)
