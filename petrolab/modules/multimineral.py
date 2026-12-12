"""Multimineral solver: volumes of minerals and fluids from several logs.

Each log is modelled as a volume-weighted sum of its component responses,

    log_i = sum_j V_j R_ij          with  sum_j V_j = 1,  V_j >= 0,

and the volumes at each depth are the non-negative least-squares fit, each
equation weighted by 1 / (its uncertainty). The unity constraint gets a very
small uncertainty so it holds almost exactly.

Two logs need care to stay linear in volume:

- PEF does not mix by volume; the volumetric cross-section U = PEF x rho
  does. The solver uses U_log = PEF_log x RHOB_log.
- Resistivity: with Archie exponents m = n, (1/Rt)^(1/n) = V_water /
  (a Rw)^(1/n), which is linear in water volume. Each component carries a
  resistivity R (blank for non-conductive minerals) and contributes
  V R^(-1/n), so a shale component with R = Rsh makes pure shale read Rsh
  and water's R is a Rw.

Porosity is the sum of the fluid volumes and Sw = V_water / porosity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import nnls

LOGS = ("GR", "RHOB", "NPHI", "DT", "PEF", "RT")
LOG_LABELS = {"GR": "Gamma ray (API)", "RHOB": "Bulk density (g/cc)",
              "NPHI": "Neutron (v/v)", "DT": "Sonic (us/ft)", "PEF": "PEF (b/e)",
              "RT": "Resistivity (ohm.m)"}
# Default 1-sigma uncertainty of each log; RT is a fraction of the reading.
SIGMA = {"GR": 6.0, "RHOB": 0.025, "NPHI": 0.025, "DT": 3.0, "PEF": 0.25, "RT": 0.15}
UNITY_SIGMA = 1e-3

# Typical responses. NPHI is in limestone units. GR and the shale/clay
# resistivity vary from basin to basin: pick them from the well.
# R is the resistivity of the pure component; NaN for non-conductive.
LIBRARY = pd.DataFrame([
    # name,        kind,      GR,   RHOB,  NPHI,  DT,    PEF,   R
    ("Quartz",     "mineral", 20.0, 2.65, -0.02, 55.5,  1.81, np.nan),
    ("Calcite",    "mineral", 10.0, 2.71,  0.00, 47.6,  5.08, np.nan),
    ("Dolomite",   "mineral", 10.0, 2.87,  0.01, 43.5,  3.14, np.nan),
    ("Anhydrite",  "mineral",  5.0, 2.98, -0.01, 50.0,  5.05, np.nan),
    ("Halite",     "mineral",  0.0, 2.04, -0.03, 67.0,  4.65, np.nan),
    ("Pyrite",     "mineral",  0.0, 4.99, -0.03, 39.2, 16.97, np.nan),
    ("Shale",      "mineral", 130., 2.65,  0.30, 90.0,  3.40, 2.0),
    ("Illite",     "mineral", 150., 2.77,  0.30, 87.0,  3.45, 2.0),
    ("Kaolinite",  "mineral",  90., 2.59,  0.37, 100.,  1.83, 2.0),
    ("Smectite",   "mineral", 100., 2.35,  0.44, 120.,  2.04, 1.0),
    ("Chlorite",   "mineral", 120., 2.88,  0.52, 100.,  6.30, 2.0),
    ("Water",      "water",    0.0, 1.00,  1.00, 189.,  0.36, 0.05),
    ("Oil",        "hydrocarbon", 0.0, 0.80, 0.95, 230., 0.12, np.nan),
    ("Gas",        "hydrocarbon", 0.0, 0.25, 0.40, 500., 0.10, np.nan),
], columns=["Component", "Kind", "GR", "RHOB", "NPHI", "DT", "PEF", "R"]).set_index("Component")


@dataclass
class Result:
    volumes: pd.DataFrame       # one column per component, one row per depth
    modelled: pd.DataFrame      # reconstructed logs (in the logs' own units)
    misfit: np.ndarray          # RMS of the normalised residuals per depth
    porosity: np.ndarray
    sw: np.ndarray
    n_equations: np.ndarray     # logs available (plus unity) at each depth


def _rows(components: pd.DataFrame, logs: list[str], n_exp: float) -> np.ndarray:
    """Response matrix: one row per log equation, one column per component."""
    rows = []
    for log in logs:
        if log == "PEF":
            rows.append(components["PEF"].to_numpy(float) * components["RHOB"].to_numpy(float))
        elif log == "RT":
            r = components["R"].to_numpy(float)
            with np.errstate(divide="ignore", invalid="ignore"):
                rows.append(np.where(np.isfinite(r) & (r > 0), r ** (-1.0 / n_exp), 0.0))
        else:
            rows.append(components[log].to_numpy(float))
    return np.array(rows)


def _measurements(data: dict[str, np.ndarray], logs: list[str], n_exp: float) -> np.ndarray:
    out = []
    for log in logs:
        v = np.asarray(data[log], float)
        if log == "PEF":
            v = v * np.asarray(data["RHOB"], float)
        elif log == "RT":
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.where(v > 0, v ** (-1.0 / n_exp), np.nan)
        out.append(v)
    return np.array(out)


def _sigmas(meas: np.ndarray, logs: list[str], sigma: dict[str, float], n_exp: float,
            data: dict[str, np.ndarray]) -> np.ndarray:
    s = np.empty_like(meas)
    for i, log in enumerate(logs):
        if log == "PEF":
            s[i] = sigma["PEF"] * np.asarray(data["RHOB"], float)
        elif log == "RT":
            # d ln C = (1/n) d ln Rt, so a fractional error in Rt maps to C.
            s[i] = np.maximum(sigma["RT"] / n_exp * np.abs(meas[i]), 0.005)
        else:
            s[i] = sigma[log]
    return s


def solve(data: dict[str, np.ndarray], components: pd.DataFrame,
          sigma: dict[str, float] | None = None, n_exp: float = 2.0,
          unity_sigma: float = UNITY_SIGMA) -> Result:
    """Solve for component volumes at every depth.

    data: log name (from LOGS) -> array; only the logs given are used, and a
    NaN reading drops that equation at that depth. PEF needs RHOB.
    components: rows from LIBRARY (or edited), in the order to report.
    """
    sigma = {**SIGMA, **(sigma or {})}
    logs = [log for log in LOGS if log in data]
    if "PEF" in logs and "RHOB" not in data:
        raise ValueError("PEF needs RHOB to form U = PEF x RHOB")
    comps = components.copy()
    if comps.index.duplicated().any():
        raise ValueError("component names must be unique")
    A = _rows(comps, logs, n_exp)
    meas = _measurements(data, logs, n_exp)
    sig = _sigmas(meas, logs, sigma, n_exp, data)
    ncomp, nd = len(comps), meas.shape[1]

    vol = np.full((nd, ncomp), np.nan)
    model = np.full((len(logs), nd), np.nan)
    misfit = np.full(nd, np.nan)
    neq = np.zeros(nd, dtype=int)
    for k in range(nd):
        ok = np.isfinite(meas[:, k]) & np.isfinite(sig[:, k]) & np.all(np.isfinite(A), axis=1)
        if not ok.any():
            continue
        Ak = np.vstack([A[ok] / sig[ok, k][:, None], np.ones(ncomp) / unity_sigma])
        bk = np.concatenate([meas[ok, k] / sig[ok, k], [1.0 / unity_sigma]])
        v, _ = nnls(Ak, bk)
        vol[k] = v
        model[:, k] = A @ v
        r = (A[ok] @ v - meas[ok, k]) / sig[ok, k]
        misfit[k] = float(np.sqrt(np.mean(r ** 2)))
        neq[k] = int(ok.sum()) + 1

    volumes = pd.DataFrame(vol, columns=comps.index)
    kinds = comps["Kind"].to_numpy()
    fluid = kinds != "mineral"
    porosity = vol[:, fluid].sum(axis=1)
    water = vol[:, kinds == "water"].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        sw = np.where(porosity > 1e-3, water / porosity, np.nan)

    # Back to the logs' own units for display.
    modelled = {}
    for i, log in enumerate(logs):
        m = model[i]
        if log == "PEF":
            with np.errstate(divide="ignore", invalid="ignore"):
                m = m / (vol @ comps["RHOB"].to_numpy(float))
        elif log == "RT":
            with np.errstate(divide="ignore", invalid="ignore"):
                m = np.where(m > 0, m ** (-n_exp), np.nan)
        modelled[log] = m
    return Result(volumes, pd.DataFrame(modelled), misfit, porosity, sw, neq)


def forward(volumes: np.ndarray, components: pd.DataFrame, logs: list[str],
            n_exp: float = 2.0) -> dict[str, np.ndarray]:
    """Logs that a set of volumes (depth x component) would read."""
    volumes = np.atleast_2d(np.asarray(volumes, float))
    A = _rows(components, logs, n_exp)
    raw = A @ volumes.T
    rhob = volumes @ components["RHOB"].to_numpy(float)
    out = {}
    for i, log in enumerate(logs):
        if log == "PEF":
            out[log] = raw[i] / rhob
        elif log == "RT":
            out[log] = raw[i] ** (-n_exp)
        else:
            out[log] = raw[i]
    return out


def synthetic_check(components: pd.DataFrame, logs: list[str], n_samples: int = 300,
                    sigma: dict[str, float] | None = None, noise: bool = True,
                    n_exp: float = 2.0, seed: int = 0) -> dict:
    """Invert logs made from known volumes, to see whether the chosen logs
    can tell the chosen components apart.

    Volumes are random: minerals share the solid, porosity 5-30 %, and the
    fluids share the pore space. Returns true and recovered volumes and the
    RMS error per component.
    """
    rng = np.random.default_rng(seed)
    sigma = {**SIGMA, **(sigma or {})}
    kinds = components["Kind"].to_numpy()
    mineral = kinds == "mineral"
    fluid = ~mineral
    phi = rng.uniform(0.05, 0.30, n_samples)
    true = np.zeros((n_samples, len(components)))
    if mineral.any():
        true[:, mineral] = rng.dirichlet(np.ones(mineral.sum()), n_samples) * (1 - phi)[:, None]
    if fluid.any():
        true[:, fluid] = rng.dirichlet(np.ones(fluid.sum()), n_samples) * phi[:, None]
    else:
        true[:, mineral] /= true[:, mineral].sum(axis=1, keepdims=True)
    data = forward(true, components, logs, n_exp)
    if noise:
        for log in logs:
            if log == "RT":
                data[log] = data[log] * np.exp(rng.normal(0, sigma["RT"], n_samples))
            else:
                data[log] = data[log] + rng.normal(0, sigma[log], n_samples)
    res = solve(data, components, sigma, n_exp)
    rec = res.volumes.to_numpy()
    rms = np.sqrt(np.nanmean((rec - true) ** 2, axis=0))
    return {"true": pd.DataFrame(true, columns=components.index), "recovered": res.volumes,
            "rms": pd.Series(rms, index=components.index), "result": res}


def pick_endpoints(gr, rt, gr_pct: tuple[float, float] = (5, 95)) -> dict:
    """Suggest clean and shale GR and shale resistivity from the well."""
    gr, rt = np.asarray(gr, float), np.asarray(rt, float)
    ok = np.isfinite(gr)
    lo, hi = np.percentile(gr[ok], gr_pct)
    shale = ok & (gr >= hi) & np.isfinite(rt)
    rsh = float(np.median(rt[shale])) if shale.any() else 2.0
    return {"gr_clean": float(lo), "gr_shale": float(hi), "rsh": rsh}
