"""Elastic properties from sonic and density logs: moduli, Vs estimates,
Gassmann fluid substitution and brittleness.

Units: slowness in us/ft, velocity in m/s, density in g/cc, moduli in GPa.

Dynamic moduli from Vp, Vs and density:
    mu = rho Vs^2,  K = rho (Vp^2 - 4/3 Vs^2),
    E  = rho Vs^2 (3 Vp^2 - 4 Vs^2) / (Vp^2 - Vs^2),
    nu = (Vp^2 - 2 Vs^2) / (2 (Vp^2 - Vs^2)).

Vs when there is no shear log (Castagna et al. 1985; Greenberg and Castagna
1992), in km/s:
    mudrock    Vs = 0.8621 Vp - 1.1724
    sandstone  Vs = 0.8042 Vp - 0.8559
    limestone  Vs = -0.05508 Vp^2 + 1.0168 Vp - 1.0305
    dolomite   Vs = 0.5832 Vp - 0.07776

Gassmann (1951): K_sat = K_dry + (1 - K_dry/K_min)^2 /
(phi/K_fl + (1 - phi)/K_min - K_dry/K_min^2); shear modulus does not change
with the fluid. Fluids mix by Wood's (Reuss) average.

Brittleness:
* Rickman et al. (2008): the mean of Young's modulus and Poisson's ratio,
  each scaled 0..1 between a ductile and a brittle end member.
* Mineral (Jarvie et al. 2007; Wang and Gale 2009 when dolomite and TOC are
  given): brittle minerals over the whole.
"""
from __future__ import annotations

import numpy as np

FT = 0.3048
US_FT_TO_MS = 1e6 * FT          # v (m/s) = 304800 / DT (us/ft)

# Bulk modulus (GPa), shear modulus (GPa), density (g/cc)
MINERALS = {
    "Quartz": (36.6, 45.0, 2.65),
    "Calcite": (70.8, 30.3, 2.71),
    "Dolomite": (94.9, 45.0, 2.87),
    "Clay": (21.0, 7.0, 2.58),
    "Kerogen": (2.9, 2.7, 1.30),
}
FLUIDS = {                      # K (GPa), rho (g/cc), typical reservoir values
    "Brine": (2.6, 1.03),
    "Oil": (1.0, 0.75),
    "Gas": (0.06, 0.20),
}
VS_MODELS = {
    "Mudrock (Castagna)": lambda vp: 0.8621 * vp - 1.1724,
    "Sandstone": lambda vp: 0.8042 * vp - 0.8559,
    "Limestone": lambda vp: -0.05508 * vp ** 2 + 1.0168 * vp - 1.0305,
    "Dolomite": lambda vp: 0.5832 * vp - 0.07776,
}


def velocity(slowness):
    """us/ft to m/s."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return US_FT_TO_MS / np.asarray(slowness, float)


def slowness(v):
    """m/s to us/ft."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return US_FT_TO_MS / np.asarray(v, float)


def moduli(vp, vs, rho) -> dict[str, np.ndarray]:
    """Dynamic moduli (GPa) and Poisson's ratio from m/s and g/cc."""
    vp, vs, rho = (np.asarray(a, float) for a in (vp, vs, rho))
    r = rho * 1e3
    with np.errstate(divide="ignore", invalid="ignore"):
        mu = r * vs ** 2 / 1e9
        k = r * (vp ** 2 - 4 / 3 * vs ** 2) / 1e9
        e = r * vs ** 2 * (3 * vp ** 2 - 4 * vs ** 2) / (vp ** 2 - vs ** 2) / 1e9
        nu = (vp ** 2 - 2 * vs ** 2) / (2 * (vp ** 2 - vs ** 2))
    return {"K": k, "MU": mu, "E": e, "NU": nu}


def velocities(k, mu, rho):
    """Vp, Vs (m/s) from moduli (GPa) and density (g/cc)."""
    r = np.asarray(rho, float) * 1e3
    vp = np.sqrt((np.asarray(k) + 4 / 3 * np.asarray(mu)) * 1e9 / r)
    vs = np.sqrt(np.asarray(mu) * 1e9 / r)
    return vp, vs


def vs_estimate(vp, model: str = "Mudrock (Castagna)", vsh=None):
    """Vs (m/s) from Vp (m/s). With vsh given, mixes the mudrock and
    sandstone lines by shale volume (a Greenberg-Castagna style average)."""
    vpk = np.asarray(vp, float) / 1e3
    if vsh is not None:
        v = np.clip(np.asarray(vsh, float), 0, 1)
        out = v * VS_MODELS["Mudrock (Castagna)"](vpk) + (1 - v) * VS_MODELS["Sandstone"](vpk)
    else:
        out = VS_MODELS[model](vpk)
    return np.clip(out, 0.05, None) * 1e3


def wood(saturations, moduli_):
    """Wood's (Reuss) average of fluid bulk moduli."""
    s = np.asarray(saturations, float)
    k = np.asarray(moduli_, float)
    return 1.0 / np.sum(s / k, axis=0)


def vrh(fractions, moduli_):
    """Voigt-Reuss-Hill average of mineral moduli."""
    f = np.asarray(fractions, float)
    f = f / f.sum(axis=0)
    m = np.asarray(moduli_, float).reshape((-1,) + (1,) * (f.ndim - 1))
    return 0.5 * (np.sum(f * m, axis=0) + 1.0 / np.sum(f / m, axis=0))


def gassmann_dry(k_sat, k_min, k_fl, phi):
    """Dry-rock bulk modulus from a saturated one (inverse Gassmann)."""
    k_sat, k_min, k_fl, phi = (np.asarray(a, float) for a in (k_sat, k_min, k_fl, phi))
    a = k_sat * (phi * k_min / k_fl + 1 - phi) - k_min
    b = phi * k_min / k_fl + k_sat / k_min - 1 - phi
    return a / b


def gassmann_sat(k_dry, k_min, k_fl, phi):
    """Saturated bulk modulus (Gassmann)."""
    k_dry, k_min, k_fl, phi = (np.asarray(a, float) for a in (k_dry, k_min, k_fl, phi))
    return k_dry + (1 - k_dry / k_min) ** 2 / (phi / k_fl + (1 - phi) / k_min - k_dry / k_min ** 2)


def fluid_substitute(vp, vs, rho, phi, k_min, fluid1: tuple, fluid2: tuple):
    """Replace pore fluid 1 by fluid 2. Fluids are (K GPa, rho g/cc).

    Returns Vp, Vs (m/s) and density (g/cc) with fluid 2.
    """
    m = moduli(vp, vs, rho)
    phi = np.clip(np.asarray(phi, float), 1e-3, 0.6)
    k_dry = gassmann_dry(m["K"], k_min, fluid1[0], phi)
    k2 = gassmann_sat(k_dry, k_min, fluid2[0], phi)
    rho2 = np.asarray(rho, float) + phi * (fluid2[1] - fluid1[1])
    vp2, vs2 = velocities(k2, m["MU"], rho2)
    return vp2, vs2, rho2


def brittleness_rickman(e, nu, e_range=None, nu_range=None):
    """Rickman et al. (2008) brittleness 0..1 from Young's modulus and
    Poisson's ratio. Ranges default to the 2nd and 98th percentiles."""
    e, nu = np.asarray(e, float), np.asarray(nu, float)
    if e_range is None:
        e_range = tuple(np.nanpercentile(e, [2, 98]))
    if nu_range is None:
        nu_range = tuple(np.nanpercentile(nu, [2, 98]))
    eb = (e - e_range[0]) / (e_range[1] - e_range[0])
    nb = (nu_range[1] - nu) / (nu_range[1] - nu_range[0])
    return np.clip(0.5 * (eb + nb), 0, 1), e_range, nu_range


def brittleness_mineral(quartz, clay, calcite=0.0, dolomite=0.0, toc_vol=0.0):
    """Brittle-mineral index: (Qz + Dol) / (Qz + Dol + Cal + Clay + TOC)."""
    qz, cl, ca, do, tc = (np.asarray(a, float) for a in (quartz, clay, calcite, dolomite, toc_vol))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.clip((qz + do) / (qz + do + ca + cl + tc), 0, 1)
