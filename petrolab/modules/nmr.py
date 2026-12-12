"""NMR T2 simulation: what a CPMG logging tool would see, from the
petrophysical answer (porosity, shale volume, water saturation, permeability).

Forward model at each depth, as amplitudes (porosity units) on log-spaced T2
bins:

* Clay-bound water: Vsh x CBW per unit shale, log-normal about a short T2
  (default 2 ms).
* Pore water: a log-normal in log10 T2. Its geometric mean follows from the
  permeability by inverting the SDR equation, k = a phi^4 T2^2 (a = 4 md/ms^2
  for sandstone, phi as a fraction), or from Vsh when there is no
  permeability.
* Hydrocarbon: in a water-wet rock it fills the largest pores first
  (drainage), so the pore-water distribution keeps its small-pore part up to
  Sw and the hydrocarbon relaxes at its own T2: oil near its bulk value
  T2 = 1.2 T / (298 eta) s (T in K, eta in cP; Vinegar 1995), gas at a short,
  diffusion-limited T2. Its signal is scaled by its hydrogen index.
* Polarisation: each component's amplitude is multiplied by
  1 - exp(-TW / T1), with T1 = T1/T2 ratio x T2, so a short wait time
  undercalls slow-relaxing fluids.

The echo train M(t) = sum A_i exp(-t / T2_i) at t = TE, 2TE, ... plus
Gaussian noise is inverted back to a T2 distribution by non-negative least
squares with Tikhonov regularisation, after compressing the echoes onto
the leading singular vectors of the kernel. The inverted distribution is
smoother than the true one: that is the tool's resolution.

Logs from a distribution:
    MPHI total, MCBW (T2 < 3 ms), MBVI (3 ms to the T2 cutoff, 33 ms in
    sandstone, about 92 ms in carbonate), MFFI (above the cutoff),
    T2LM (log mean over T2 > 3 ms),
    KTIM = (MPHIe / C)^4 (MFFI / MBVI)^2 with porosity in p.u., C = 10
    (Coates), KSDR = a MPHIe^4 T2LM^2 (fractions, ms).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import nnls


def bins(n: int = 64, t_min: float = 0.3, t_max: float = 3000.0) -> np.ndarray:
    return np.logspace(np.log10(t_min), np.log10(t_max), n)


def _lognormal(t2, centre, sigma):
    """Unit-area log-normal over the bins (in log10 T2)."""
    x = np.log10(t2)
    w = np.exp(-0.5 * ((x[None, :] - np.log10(np.asarray(centre, float))[:, None]) /
                       sigma) ** 2)
    s = w.sum(axis=1, keepdims=True)
    return np.where(s > 0, w / np.where(s > 0, s, 1), 0.0)


def oil_t2(viscosity_cp: float, temperature_c: float) -> float:
    """Bulk oil T2 (ms), Vinegar (1995)."""
    return 1.2 * (temperature_c + 273.15) / (298 * viscosity_cp) * 1000


def simulate(phi, vsh, sw=None, k=None, t2=None, cbw_per_vsh: float = 0.10,
             t2_cbw: float = 2.0, sigma: float = 0.45, a_sdr: float = 4.0,
             hc: str = "oil", t2_hc: float = 1400.0, hi_hc: float = 1.0,
             sigma_hc: float = 0.12, tw: float | None = None, t1_t2: float = 1.5,
             t1_hc: float | None = None) -> dict:
    """True T2 distributions (p.u. per bin), one row per depth."""
    t2 = bins() if t2 is None else t2
    phi = np.clip(np.nan_to_num(np.asarray(phi, float)), 0, 0.5)
    n = phi.size
    vsh = np.clip(np.nan_to_num(np.broadcast_to(vsh, (n,)).astype(float)), 0, 1)
    sw = np.ones(n) if sw is None else np.clip(np.nan_to_num(
        np.broadcast_to(sw, (n,)).astype(float), nan=1.0), 0, 1)
    if k is not None:
        kk = np.clip(np.nan_to_num(np.broadcast_to(k, (n,)).astype(float), nan=0.01), 1e-4, None)
        t2gm = np.sqrt(kk / (a_sdr * np.clip(phi, 0.01, None) ** 4))
    else:
        t2gm = 5 + 300 * (1 - vsh) ** 3
    t2gm = np.clip(t2gm, 3.0, 2000.0)
    cbw = vsh * cbw_per_vsh
    water_shape = _lognormal(t2, t2gm, sigma)
    if hc != "none":
        # Drainage: keep the smallest pores up to fraction Sw of the pore space.
        cum = np.cumsum(water_shape, axis=1)
        keep = np.clip((sw[:, None] - (cum - water_shape)) / np.where(water_shape > 0, water_shape, 1),
                       0, 1)
        water = water_shape * keep * phi[:, None]
        hc_amp = (1 - sw) * phi * hi_hc
        hcd = _lognormal(t2, np.full(n, t2_hc), sigma_hc) * hc_amp[:, None]
    else:
        water = water_shape * phi[:, None]
        hcd = np.zeros_like(water)
    clay = _lognormal(t2, np.full(n, t2_cbw), 0.15) * cbw[:, None]
    if tw is not None:
        pol = 1 - np.exp(-tw / (t1_t2 * t2))
        pol_hc = 1 - np.exp(-tw / (t1_hc if t1_hc else t1_t2 * t2_hc))
        water, clay = water * pol, clay * pol
        hcd = hcd * (pol_hc if np.isscalar(pol_hc) else pol)
    total = (water + clay + hcd) * 100
    return {"t2": t2, "dist": total, "water": (water + clay) * 100, "hc": hcd * 100,
            "t2gm": t2gm, "cbw": cbw}


def kernel(t2, te: float, n_echo: int) -> tuple[np.ndarray, np.ndarray]:
    t = te * np.arange(1, n_echo + 1)
    return t, np.exp(-t[:, None] / np.asarray(t2)[None, :])


def echoes(dist, t2, te: float = 0.2, n_echo: int = 3000, noise: float = 0.5,
           seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Echo trains (p.u.) for each row of dist, with Gaussian noise."""
    t, kmat = kernel(t2, te, n_echo)
    rng = np.random.default_rng(seed)
    m = np.atleast_2d(dist) @ kmat.T
    return t, m + rng.normal(0, noise, m.shape)


def invert(echo, t2, te: float = 0.2, alpha: float = 1.0, rank: int = 20) -> np.ndarray:
    """T2 distributions from echo trains by regularised NNLS."""
    echo = np.atleast_2d(echo)
    _, kmat = kernel(t2, te, echo.shape[1])
    u, s, vt = np.linalg.svd(kmat, full_matrices=False)
    r = min(rank, int((s > s[0] * 1e-8).sum()))
    kr = s[:r, None] * vt[:r]
    a = np.vstack([kr, np.sqrt(alpha) * np.eye(len(t2))])
    mr = echo @ u[:, :r]
    pad = np.zeros(len(t2))
    return np.array([nnls(a, np.concatenate([row, pad]))[0] for row in mr])


def logs(dist, t2, cutoff: float = 33.0, cbw_cut: float = 3.0, a_sdr: float = 4.0,
         c_timur: float = 10.0) -> dict[str, np.ndarray]:
    """Standard NMR logs from distributions (p.u. per bin)."""
    d = np.atleast_2d(dist)
    t2 = np.asarray(t2)
    cbw = d[:, t2 < cbw_cut].sum(axis=1)
    bvi = d[:, (t2 >= cbw_cut) & (t2 < cutoff)].sum(axis=1)
    ffi = d[:, t2 >= cutoff].sum(axis=1)
    eff = d[:, t2 >= cbw_cut]
    phie = bvi + ffi
    with np.errstate(divide="ignore", invalid="ignore"):
        t2lm = 10 ** ((eff * np.log10(t2[t2 >= cbw_cut])).sum(axis=1) / eff.sum(axis=1))
        ktim = (phie / c_timur) ** 4 * (ffi / bvi) ** 2
        ksdr = a_sdr * (phie / 100) ** 4 * t2lm ** 2
    return {"MPHI": phie + cbw, "MPHIE": phie, "MCBW": cbw, "MBVI": bvi, "MFFI": ffi,
            "T2LM": t2lm, "KTIM": ktim, "KSDR": ksdr}
