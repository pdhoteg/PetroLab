"""Total porosity from bulk density, with a first-order error budget.

    phi_D = (rho_ma - rho_b) / (rho_ma - rho_fl)

The error budget combines the uncertainty in each input in quadrature using
the partial derivatives of phi_D:

    d phi / d rho_b  = -1 / (rho_ma - rho_fl)
    d phi / d rho_ma = (rho_b - rho_fl) / (rho_ma - rho_fl)^2
    d phi / d rho_fl = (rho_ma - rho_b) / (rho_ma - rho_fl)^2
"""
from __future__ import annotations

import numpy as np

# Grain density, g/cc.
MATRIX = {"sandstone": 2.65, "limestone": 2.71, "dolomite": 2.87,
          "anhydrite": 2.98, "halite": 2.04}
# Fluid density, g/cc.
FLUID = {"fresh water": 1.00, "salt water": 1.10, "oil-based mud filtrate": 0.85}


def density_porosity(rhob, rho_ma: float = 2.65, rho_fl: float = 1.0,
                     clip: bool = True) -> np.ndarray:
    if rho_ma <= rho_fl:
        raise ValueError("matrix density must exceed fluid density")
    phi = (rho_ma - np.asarray(rhob, float)) / (rho_ma - rho_fl)
    return np.clip(phi, 0.0, 1.0) if clip else phi


def error_budget(rhob, rho_ma: float, rho_fl: float, sd_rhob: float = 0.015,
                 sd_rho_ma: float = 0.01, sd_rho_fl: float = 0.05) -> dict:
    """Standard deviation of phi_D and the share of variance from each input."""
    rhob = np.asarray(rhob, float)
    span = rho_ma - rho_fl
    terms = {
        "rhob": (-1.0 / span * sd_rhob) ** 2 * np.ones_like(rhob),
        "rho_ma": ((rhob - rho_fl) / span ** 2 * sd_rho_ma) ** 2,
        "rho_fl": ((rho_ma - rhob) / span ** 2 * sd_rho_fl) ** 2,
    }
    total = sum(terms.values())
    with np.errstate(invalid="ignore", divide="ignore"):
        shares = {k: v / total for k, v in terms.items()}
    return {"sd_phi": np.sqrt(total), "variance": terms, "share": shares}
