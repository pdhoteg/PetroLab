"""Net reservoir and net pay summary from Vsh, porosity and Sw cutoffs."""
from __future__ import annotations

import numpy as np


def summary(depth, vsh, phi, sw, vsh_cut: float = 0.4, phi_cut: float = 0.08,
            sw_cut: float = 0.6, top: float | None = None, base: float | None = None) -> dict:
    depth = np.asarray(depth, float)
    vsh, phi, sw = (np.asarray(x, float) for x in (vsh, phi, sw))
    step = float(np.nanmedian(np.diff(depth))) if depth.size > 1 else 0.0
    zone = np.ones_like(depth, dtype=bool)
    if top is not None:
        zone &= depth >= top
    if base is not None:
        zone &= depth <= base
    valid = zone & np.isfinite(vsh) & np.isfinite(phi) & np.isfinite(sw)
    reservoir = valid & (vsh <= vsh_cut) & (phi >= phi_cut)
    pay = reservoir & (sw <= sw_cut)

    def avg(x, m):
        return float(np.mean(x[m])) if m.any() else float("nan")

    gross = zone.sum() * step
    return {
        "gross": gross,
        "net_reservoir": reservoir.sum() * step,
        "net_pay": pay.sum() * step,
        "ntg": reservoir.sum() * step / gross if gross else float("nan"),
        "phi_avg_res": avg(phi, reservoir),
        "phi_avg_pay": avg(phi, pay),
        "sw_avg_pay": float(np.sum(phi[pay] * sw[pay]) / np.sum(phi[pay])) if pay.any() else float("nan"),
        "vsh_avg_pay": avg(vsh, pay),
        "hcpt": float(np.sum(phi[pay] * (1 - sw[pay])) * step),
        "reservoir_flag": reservoir.astype(float),
        "pay_flag": pay.astype(float),
    }
