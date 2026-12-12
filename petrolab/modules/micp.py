"""Mercury injection capillary pressure (MICP) and saturation-height.

Lab data are air–mercury capillary pressure Pc (psi) against mercury
saturation SHg (fraction of pore volume). From them:

* closure (conformance) correction,
* Thomeer hyperbola fit, one or two pore systems:
  Bv = Bv_inf * exp(-G / log10(Pc / Pd)) for Pc > Pd, Bv in fraction of bulk,
* pore-throat radius (Washburn) and its distribution, R35,
* permeability from the curve: Thomeer (1983), Swanson (1981) and Purcell
  (1949) with a lithology factor that can be calibrated to core,
* pore systems as a sum of generalised extreme value (GEV) curves in log Pc,
* relative permeability from the curve: Purcell, Burdine, and Brooks–Corey
  fitted to the curve with Burdine's equations,
* Leverett J-function and a power-law fit Sw = a J^b,
* the Lambda model Sw = a Pc^-lambda (+ b) fitted to each sample at reservoir
  conditions, with a and lambda tied to RQI = 0.0314 sqrt(k / phi),
* conversion to reservoir conditions and height above the free-water level,
* saturation-height on a log: Sw from height, k and phi, and a search for the
  free-water level that best matches log Sw.

Units: Pc in psi, interfacial tension in dyn/cm, angles in degrees, density
in g/cc, height in metres, permeability in md.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

PSI_PER_M_PER_GCC = 1.4223        # hydrostatic gradient of 1 g/cc, psi per metre
SYSTEMS = {                        # (interfacial tension dyn/cm, contact angle deg)
    "Air–mercury (lab)": (485.0, 140.0),
    "Air–brine (lab)": (72.0, 0.0),
    "Oil–water (reservoir)": (30.0, 30.0),
    "Gas–water (reservoir)": (50.0, 0.0),
}
HG = SYSTEMS["Air–mercury (lab)"]


def sigma_cos(sigma: float, theta: float) -> float:
    return float(sigma * abs(np.cos(np.radians(theta))))


def to_reservoir(pc_lab, lab=HG, res=SYSTEMS["Oil–water (reservoir)"]):
    """Scale lab Pc to reservoir conditions by the ratio of sigma*cos(theta)."""
    return np.asarray(pc_lab, float) * sigma_cos(*res) / sigma_cos(*lab)


def to_lab(pc_res, lab=HG, res=SYSTEMS["Oil–water (reservoir)"]):
    return np.asarray(pc_res, float) * sigma_cos(*lab) / sigma_cos(*res)


def height(pc_res, drho: float):
    """Height above the free-water level (m) that holds a reservoir Pc (psi)."""
    return np.asarray(pc_res, float) / (PSI_PER_M_PER_GCC * drho)


def pc_at_height(h, drho: float):
    return np.asarray(h, float) * PSI_PER_M_PER_GCC * drho


def throat_radius(pc, sigma: float = HG[0], theta: float = HG[1]):
    """Washburn pore-throat radius in microns: r = 2 sigma |cos theta| / Pc."""
    pc = np.asarray(pc, float)
    with np.errstate(divide="ignore"):
        return 2.0 * sigma_cos(sigma, theta) * 0.145038 / pc


# ----- lab data ------------------------------------------------------------------
def closure_correct(pc, shg, pc_closure: float):
    """Remove the apparent intrusion below the closure pressure (mercury filling
    surface roughness, not pores). Points below closure are dropped."""
    pc, shg = np.asarray(pc, float), np.asarray(shg, float)
    order = np.argsort(pc)
    pc, shg = pc[order], shg[order]
    s0 = np.interp(pc_closure, pc, shg)
    keep = pc >= pc_closure
    return pc[keep], np.clip(shg[keep] - s0, 0, None)


def pick_closure(pc, shg, frac: float = 0.02) -> float:
    """A first guess at closure: the knee where the curve starts climbing, taken as
    the last pressure before SHg first rises by more than `frac` per decade."""
    pc, shg = np.asarray(pc, float), np.asarray(shg, float)
    order = np.argsort(pc)
    pc, shg = pc[order], shg[order]
    slope = np.diff(shg) / np.diff(np.log10(pc))
    big = np.flatnonzero(slope > max(frac * 10, 0.1))
    return float(pc[big[0]]) if big.size else float(pc[0])


# ----- Thomeer --------------------------------------------------------------------
def thomeer(pc, pd_: float, g: float, bv_inf: float):
    pc = np.asarray(pc, float)
    out = np.zeros_like(pc)
    m = pc > pd_
    out[m] = bv_inf * np.exp(-g / np.log10(pc[m] / pd_))
    return out


def thomeer_multi(pc, params):
    """Sum of Thomeer pore systems; params is a list of (Pd, G, Bv_inf)."""
    return sum(thomeer(pc, *p) for p in params)


def fit_thomeer(pc, bv, n_systems: int = 1) -> dict:
    """Least-squares Thomeer fit to bulk-volume mercury saturation.

    Returns {'systems': [(Pd, G, Bv_inf), ...] in rising Pd, 'rms', 'bv_total'}.
    """
    pc, bv = np.asarray(pc, float), np.asarray(bv, float)
    ok = np.isfinite(pc) & np.isfinite(bv) & (pc > 0)
    pc, bv = pc[ok], bv[ok]
    order = np.argsort(pc)
    pc, bv = pc[order], bv[order]
    top = float(bv.max())
    rising = pc[bv > 0.02 * top]
    pd0 = float(rising[0]) * 0.9 if rising.size else float(pc[0])

    def model(x, *theta):
        ps = [(10 ** theta[3 * i], theta[3 * i + 1], theta[3 * i + 2]) for i in range(n_systems)]
        return thomeer_multi(x, ps)

    if n_systems == 1:
        p0 = [np.log10(pd0), 0.3, top * 1.05]
    else:
        pd_hi = float(np.sqrt(pd0 * pc.max()))
        p0 = [np.log10(pd0), 0.3, top * 0.6, np.log10(pd_hi), 0.3, top * 0.45]
    lo = [np.log10(pc.min() * 0.2), 0.01, 1e-4] * n_systems
    hi = [np.log10(pc.max()), 5.0, 1.0] * n_systems
    theta, _ = curve_fit(model, pc, bv, p0=p0, bounds=(lo, hi), maxfev=20000)
    systems = sorted([(10 ** theta[3 * i], theta[3 * i + 1], theta[3 * i + 2])
                      for i in range(n_systems)])
    resid = model(pc, *theta) - bv
    return {"systems": systems, "rms": float(np.sqrt(np.mean(resid ** 2))),
            "bv_total": float(sum(s[2] for s in systems))}


def thomeer_k(pd_: float, g: float, bv_inf: float) -> float:
    """Thomeer (1983) air permeability, md: 3.8068 G^-1.3334 (Bv_inf% / Pd)^2."""
    return float(3.8068 * g ** -1.3334 * (100 * bv_inf / pd_) ** 2)


def thomeer_pd(k: float, g: float, bv_inf: float) -> float:
    """The Pd that gives permeability k under the Thomeer relation."""
    return float(100 * bv_inf / np.sqrt(k / (3.8068 * g ** -1.3334)))


def swanson_k(pc, bv) -> float:
    """Swanson (1981) air permeability, md: 339 (Sb/Pc)_max^1.691, Sb in % bulk."""
    pc, bv = np.asarray(pc, float), np.asarray(bv, float)
    ok = (pc > 0) & np.isfinite(bv)
    return float(339.0 * np.max(100 * bv[ok] / pc[ok]) ** 1.691)


def r_at_saturation(pc, shg, s: float = 0.35, sigma=HG[0], theta=HG[1]) -> float:
    """Throat radius (microns) at a mercury saturation, e.g. R35 at 0.35 of pore volume."""
    pc, shg = np.asarray(pc, float), np.asarray(shg, float)
    order = np.argsort(pc)
    pc, shg = pc[order], np.maximum.accumulate(shg[order])
    if shg.max() < s:
        return float("nan")
    lp = np.interp(s, shg, np.log10(pc))
    return float(throat_radius(10 ** lp, sigma, theta))


def throat_distribution(pc, shg, sigma=HG[0], theta=HG[1]) -> pd.DataFrame:
    """Pore volume entered per log-radius step: dSHg / dlog10(r), on the data points."""
    pc, shg = np.asarray(pc, float), np.asarray(shg, float)
    order = np.argsort(pc)
    pc, shg = pc[order], shg[order]
    lr = np.log10(throat_radius(pc, sigma, theta))
    d = -np.diff(shg) / np.diff(lr)
    return pd.DataFrame({"R": 10 ** ((lr[1:] + lr[:-1]) / 2), "DSDLOGR": d})


# ----- Purcell permeability ---------------------------------------------------------
def _sorted_curve(pc, shg):
    pc, shg = np.asarray(pc, float), np.asarray(shg, float)
    ok = np.isfinite(pc) & np.isfinite(shg) & (pc > 0)
    order = np.argsort(pc[ok])
    return pc[ok][order], np.maximum.accumulate(np.clip(shg[ok][order], 0, 1))


def purcell_integral(pc, shg) -> float:
    """Integral of dS / Pc^2 over the curve (S as a fraction of pore volume, Pc psi)."""
    pc, shg = _sorted_curve(pc, shg)
    inv = 1.0 / pc ** 2
    return float(np.sum(0.5 * (inv[1:] + inv[:-1]) * np.diff(shg)))


def purcell_k(pc, shg, phi: float, lam: float = 0.216, sigma=HG[0], theta=HG[1]) -> float:
    """Purcell (1949) permeability, md: phi * lam * (sigma cos theta)^2 / 2 * integral
    of dS / Pc^2, from bundles of capillary tubes. lam is the lithology factor
    (0.216 in Purcell's data); calibrate it to core where possible."""
    sc = sigma_cos(sigma, theta) * 1e-3                    # N/m
    const = sc ** 2 / 2 / 6894.757 ** 2 / 9.869233e-16     # md per (1/psi^2)
    return float(const * phi * lam * purcell_integral(pc, shg))


def fit_purcell_lambda(summary: pd.DataFrame) -> float:
    """Lithology factor that makes Purcell k match core k (geometric mean ratio)."""
    d = summary.dropna(subset=["K", "K_PURCELL"])
    d = d[(d["K"] > 0) & (d["K_PURCELL"] > 0)]
    if not len(d):
        return float("nan")
    return float(0.216 * 10 ** np.mean(np.log10(d["K"] / d["K_PURCELL"])))


# ----- GEV pore systems -------------------------------------------------------------
def gev_cdf(x, mu: float, sigma: float, xi: float):
    """Generalised extreme value distribution function."""
    z = (np.asarray(x, float) - mu) / sigma
    if abs(xi) < 1e-10:
        return np.exp(-np.exp(-z))
    t = 1 + xi * z
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        f = np.exp(-np.power(np.clip(t, 1e-300, None), -1 / xi))
    return np.where(t > 0, f, 0.0 if xi > 0 else 1.0)


def gev_pdf(x, mu: float, sigma: float, xi: float):
    z = (np.asarray(x, float) - mu) / sigma
    if abs(xi) < 1e-10:
        return np.exp(-z - np.exp(-z)) / sigma
    t = 1 + xi * z
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        tt = np.clip(t, 1e-300, None)
        f = tt ** (-1 / xi - 1) * np.exp(-tt ** (-1 / xi)) / sigma
    return np.where(t > 0, f, 0.0)


def gev_mode(mu: float, sigma: float, xi: float) -> float:
    if abs(xi) < 1e-10:
        return mu
    return mu + sigma * ((1 + xi) ** (-xi) - 1) / xi


def gev_curve(pc, comps):
    """Mercury saturation from GEV pore systems; comps is a list of (w, mu, sigma, xi)
    with mu and sigma in log10 psi."""
    x = np.log10(np.asarray(pc, float))
    return sum(w * gev_cdf(x, m, s, k) for w, m, s, k in comps)


def fit_gev(pc, shg, n: int = 1) -> dict:
    """Fit mercury saturation against log10 Pc with n GEV pore systems.

    A GEV with xi = 1 is Thomeer's hyperbola: G = sigma, log10 Pd = mu - sigma.

    Returns {'components': DataFrame (W, MU, SIGMA, XI, MODE_PC, MODE_R) in rising
    pressure, 'rms'}.
    """
    pc, shg = _sorted_curve(pc, shg)
    x = np.log10(pc)
    top = float(shg.max())

    def model(xx, *th):
        return sum(th[4 * i] * gev_cdf(xx, th[4 * i + 1], th[4 * i + 2], th[4 * i + 3])
                   for i in range(n))

    p0, lo, hi = [], [], []
    for i in range(n):
        q = (i + 0.5) / n * top
        mu0 = float(np.interp(q, shg, x))
        p0 += [top / n, mu0, 0.25, 0.5]
        lo += [0.0, x.min() - 1, 0.01, -0.9]
        hi += [1.2, x.max() + 1, 3.0, 2.0]
    th, _ = curve_fit(model, x, shg, p0=p0, bounds=(lo, hi), maxfev=40000)
    comps = sorted([tuple(th[4 * i:4 * i + 4]) for i in range(n)], key=lambda c: c[1])
    rows = []
    for w, m, s_, k in comps:
        mode = gev_mode(m, s_, k)
        rows.append({"W": w, "MU": m, "SIGMA": s_, "XI": k, "MODE_PC": 10 ** mode,
                     "MODE_R": float(throat_radius(10 ** mode))})
    resid = model(x, *th) - shg
    return {"components": pd.DataFrame(rows), "rms": float(np.sqrt(np.mean(resid ** 2))),
            "params": comps}


# ----- relative permeability from the curve -----------------------------------------
def _wetting_integrals(pc, shg):
    """Wetting saturation (ascending) and the running integral of dS / Pc^2 from the
    lowest wetting saturation the curve reaches."""
    pc, shg = _sorted_curve(pc, shg)
    sw = (1 - shg)[::-1]                 # ascending wetting saturation
    inv = (1.0 / pc ** 2)[::-1]
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (inv[1:] + inv[:-1]) * np.diff(sw))])
    return sw, cum


def kr_purcell(pc, shg, sw_grid=None) -> pd.DataFrame:
    """Purcell: krw = I(Sw) / I(1), krnw = 1 - krw, I = integral of dS / Pc^2."""
    sw, cum = _wetting_integrals(pc, shg)
    grid = np.linspace(0, 1, 101) if sw_grid is None else np.asarray(sw_grid, float)
    i = np.interp(grid, sw, cum, left=0.0, right=cum[-1]) / cum[-1]
    return pd.DataFrame({"SW": grid, "KRW": i, "KRNW": 1 - i})


def kr_burdine(pc, shg, swi: float | None = None, sw_grid=None) -> pd.DataFrame:
    """Burdine: krw = Swe^2 I(Sw)/I(1), krnw = (1 - Swe)^2 (1 - I(Sw)/I(1)),
    Swe = (Sw - Swi) / (1 - Swi)."""
    sw, cum = _wetting_integrals(pc, shg)
    swi = float(sw.min()) if swi is None else float(swi)
    grid = np.linspace(0, 1, 101) if sw_grid is None else np.asarray(sw_grid, float)
    i = np.interp(grid, sw, cum, left=0.0, right=cum[-1]) / cum[-1]
    swe = np.clip((grid - swi) / (1 - swi), 0, 1)
    return pd.DataFrame({"SW": grid, "KRW": swe ** 2 * i, "KRNW": (1 - swe) ** 2 * (1 - i)})


def fit_brooks_corey(pc, shg, swi: float, s_max: float = 0.95) -> dict:
    """Fit Pc = Pe Swe^(-1/lambda) by a straight line in log Pc against log Swe,
    using points with 0.02 < Swe < s_max."""
    pc, shg = _sorted_curve(pc, shg)
    swe = ((1 - shg) - swi) / (1 - swi)
    ok = (swe > 0.02) & (swe < s_max)
    if ok.sum() < 3:
        return {"pe": float("nan"), "lam": float("nan"), "r2": float("nan")}
    slope, lpe = np.polyfit(np.log10(swe[ok]), np.log10(pc[ok]), 1)
    y = np.log10(pc[ok])
    pred = lpe + slope * np.log10(swe[ok])
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return {"pe": float(10 ** lpe), "lam": float(-1 / slope), "r2": float(r2)}


def kr_brooks_corey(swi: float, lam: float, sw_grid=None) -> pd.DataFrame:
    """Burdine's equations with a Brooks–Corey curve: krw = Swe^((2+3 lam)/lam),
    krnw = (1 - Swe)^2 (1 - Swe^((2+lam)/lam))."""
    grid = np.linspace(0, 1, 101) if sw_grid is None else np.asarray(sw_grid, float)
    swe = np.clip((grid - swi) / (1 - swi), 0, 1)
    return pd.DataFrame({"SW": grid, "KRW": swe ** ((2 + 3 * lam) / lam),
                         "KRNW": (1 - swe) ** 2 * (1 - swe ** ((2 + lam) / lam))})


# ----- Leverett J and saturation-height -------------------------------------------
def leverett_j(pc, sc: float, k, phi):
    """J = 0.2166 Pc / (sigma cos theta) * sqrt(k / phi); Pc psi, k md, phi fraction."""
    return 0.2166 * np.asarray(pc, float) / sc * np.sqrt(np.asarray(k, float) / np.asarray(phi, float))


def fit_power(x, sw, sw_max: float = 0.98) -> dict:
    """Fit Sw = a x^b in log-log space, using 0 < Sw < sw_max."""
    x, sw = np.asarray(x, float), np.asarray(sw, float)
    ok = np.isfinite(x) & np.isfinite(sw) & (x > 0) & (sw > 0) & (sw < sw_max)
    if ok.sum() < 3:
        return {"a": float("nan"), "b": float("nan"), "r2": float("nan"), "n": int(ok.sum())}
    b, la = np.polyfit(np.log10(x[ok]), np.log10(sw[ok]), 1)
    pred = la + b * np.log10(x[ok])
    y = np.log10(sw[ok])
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return {"a": float(10 ** la), "b": float(b), "r2": float(r2), "n": int(ok.sum())}


def sw_from_j(j, a: float, b: float):
    j = np.asarray(j, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        sw = np.where(j > 0, a * j ** b, 1.0)
    return np.clip(sw, 0.0, 1.0)


def sw_height_j(tvd, fwl: float, k, phi, a: float, b: float, drho: float, sc_res: float):
    """Sw on a log from a J-function: height above FWL (TVD, m), k (md), phi."""
    h = fwl - np.asarray(tvd, float)
    pc = pc_at_height(np.clip(h, 0, None), drho)
    sw = sw_from_j(leverett_j(pc, sc_res, k, phi), a, b)
    return np.where(h > 0, sw, 1.0)


def sw_height_thomeer(h, pd_lab: float, g: float, drho: float, lab=HG,
                      res=SYSTEMS["Oil–water (reservoir)"]):
    """Sw against height for one Thomeer pore system with Bv_inf = phi."""
    pc_lab = to_lab(pc_at_height(np.clip(np.asarray(h, float), 0, None), drho), lab, res)
    return 1.0 - thomeer(pc_lab, pd_lab, g, 1.0)


def fit_thomeer_trend(summary: pd.DataFrame) -> dict:
    """Relate fitted Thomeer parameters to rock quality x = sqrt(k / phi):
    log10 Pd = p0 + p1 log10 x and G = g0 + g1 log10 x."""
    d = summary.dropna(subset=["PD", "G", "K", "PHI"])
    d = d[(d["K"] > 0) & (d["PHI"] > 0)]
    if len(d) < 3:
        raise ValueError("need at least three fitted samples with k and phi")
    lx = np.log10(np.sqrt(d["K"] / d["PHI"]))
    p1, p0 = np.polyfit(lx, np.log10(d["PD"]), 1)
    g1, g0 = np.polyfit(lx, d["G"], 1)
    pred = p0 + p1 * lx
    y = np.log10(d["PD"])
    r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return {"p0": float(p0), "p1": float(p1), "g0": float(g0), "g1": float(g1),
            "r2_pd": float(r2), "n": int(len(d))}


def thomeer_from_trend(k, phi, trend: dict):
    """Pd (lab psi) and G at log depths from a fit_thomeer_trend result."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lx = np.log10(np.sqrt(np.asarray(k, float) / np.asarray(phi, float)))
    pd_ = 10 ** (trend["p0"] + trend["p1"] * lx)
    g = np.clip(trend["g0"] + trend["g1"] * lx, 0.02, 5.0)
    return pd_, g


def sw_height_trend(tvd, fwl: float, k, phi, trend: dict, drho: float, lab=HG,
                    res=SYSTEMS["Oil–water (reservoir)"]):
    """Sw on a log from Thomeer parameters predicted by k and phi (Bv_inf = phi)."""
    h = fwl - np.asarray(tvd, float)
    pc_lab = to_lab(pc_at_height(np.clip(h, 0, None), drho), lab, res)
    pd_, g = thomeer_from_trend(k, phi, trend)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        shg = np.where(pc_lab > pd_, np.exp(-g / np.log10(pc_lab / pd_)), 0.0)
    sw = np.clip(1 - np.nan_to_num(shg), 0.0, 1.0)
    return np.where(np.isfinite(pd_) & np.isfinite(g), sw, np.nan)


# ----- Lambda model: Sw = a Pc^-lambda (+ b) ----------------------------------------
def rqi(k, phi):
    """Reservoir quality index (um) = 0.0314 sqrt(k / phi), k in md, phi fraction"""
    with np.errstate(divide="ignore", invalid="ignore"):
        return 0.0314 * np.sqrt(np.asarray(k, float) / np.asarray(phi, float))


def sw_lambda(pc_res, a: float, lam: float, b: float = 0.0):
    """Sw = a Pc^-lambda + b at reservoir Pc (psi), held between 0 and 1"""
    pc = np.asarray(pc_res, float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sw = np.where(pc > 0, a * pc ** (-np.asarray(lam, float)) + b, 1.0)
    return np.clip(sw, 0.0, 1.0)


def fit_lambda(pc_res, sw, fit_b: bool = False, sw_max: float = 0.98,
               pc_max: float | None = None) -> dict:
    """Fit Sw = a Pc^-lambda (+ b) to one sample's reservoir Pc (psi) and Sw.

    Without b it is a straight line in log-log; with b (an irreducible-like
    floor, 0 <= b < min Sw) it is a least-squares fit started from that line.
    Points at Sw >= sw_max (before entry) are left out, and above pc_max
    (reservoir psi) when given, to fit only the heights of the reservoir."""
    pc, sw = np.asarray(pc_res, float), np.asarray(sw, float)
    ok = np.isfinite(pc) & np.isfinite(sw) & (pc > 0) & (sw > 0) & (sw < sw_max)
    if pc_max is not None:
        ok &= pc <= pc_max
    out = {"a": np.nan, "lambda": np.nan, "b": 0.0, "rmse": np.nan, "n": int(ok.sum())}
    if ok.sum() < 3:
        return out
    x, y = pc[ok], sw[ok]
    slope, la = np.polyfit(np.log10(x), np.log10(y), 1)
    a, lam, b = 10 ** la, -slope, 0.0
    if fit_b and ok.sum() >= 4:
        try:
            (a, lam, b), _ = curve_fit(lambda p, a_, l_, b_: a_ * p ** (-l_) + b_, x, y,
                                       p0=[a, lam, 0.0],
                                       bounds=([0, 0, 0], [np.inf, 10, max(y.min() * 0.999, 1e-6)]),
                                       maxfev=20000)
        except (RuntimeError, ValueError):
            pass
    res = y - (a * x ** (-lam) + b)
    out.update(a=float(a), b=float(b), rmse=float(np.sqrt(np.mean(res ** 2))))
    out["lambda"] = float(lam)
    return out


def fit_lambda_trend(table: pd.DataFrame, use_a=None, use_lam=None) -> dict:
    """Tie a and lambda to rock quality: a = a0 + a1 log10 RQI and
    lambda = l0 + l1 log10 RQI, over samples with RQI, a and lambda.

    use_a and use_lam are optional boolean masks to leave samples out of one
    fit or the other. Returns the coefficients, R² of each fit, the mean b
    and the numbers of samples."""
    d = table.copy()
    ok = np.isfinite(d["RQI"]) & (d["RQI"] > 0) & np.isfinite(d["A"]) & np.isfinite(d["LAMBDA"])
    out = {}
    for col, key, use in (("A", "a", use_a), ("LAMBDA", "l", use_lam)):
        m = ok & (np.ones(len(d), bool) if use is None else np.asarray(use, bool))
        lx = np.log10(d["RQI"][m].to_numpy(float))
        y = d[col][m].to_numpy(float)
        if m.sum() < 2 or np.ptp(lx) == 0:
            raise ValueError("need at least two fitted samples with different RQI")
        c1, c0 = np.polyfit(lx, y, 1)
        pred = c0 + c1 * lx
        ss = np.sum((y - y.mean()) ** 2)
        out.update({f"{key}0": float(c0), f"{key}1": float(c1),
                    f"r2_{key}": float(1 - np.sum((y - pred) ** 2) / ss) if ss > 0 else 1.0,
                    f"n_{key}": int(m.sum())})
    out["b"] = float(np.nanmean(table.loc[ok, "B"])) if "B" in table else 0.0
    return out


def lambda_from_trend(k, phi, trend: dict):
    """a and lambda at log depths from a fit_lambda_trend result"""
    with np.errstate(divide="ignore", invalid="ignore"):
        lx = np.log10(rqi(k, phi))
    a = np.clip(trend["a0"] + trend["a1"] * lx, 1e-6, None)
    lam = np.clip(trend["l0"] + trend["l1"] * lx, 1e-4, None)
    return a, lam


def sw_height_lambda(tvd, fwl: float, k, phi, trend: dict, drho: float):
    """Sw on a log from the Lambda model: reservoir Pc from height above FWL"""
    h = fwl - np.asarray(tvd, float)
    pc = pc_at_height(np.clip(h, 0, None), drho)
    a, lam = lambda_from_trend(k, phi, trend)
    sw = sw_lambda(pc, a, lam, trend.get("b", 0.0))
    sw = np.where(h > 0, sw, 1.0)
    return np.where(np.isfinite(a) & np.isfinite(lam), sw, np.nan)


def lambda_table(samples: pd.DataFrame, closure: dict | None = None, res=SYSTEMS["Oil–water (reservoir)"],
                 lab=HG, fit_b: bool = False, pc_max: float | None = None,
                 sw_max: float = 0.98) -> pd.DataFrame:
    """Lambda fit of every sample of a normalised MICP table (lab Pc, SHg),
    after closure correction and conversion to reservoir Pc"""
    rows = []
    for name, g in samples.groupby("SAMPLE", sort=False):
        pc, shg = g["PC"].to_numpy(float), g["SHG"].to_numpy(float)
        if closure and name in closure:
            pc, shg = closure_correct(pc, shg, closure[name])
        f = fit_lambda(to_reservoir(pc, lab, res), 1 - np.asarray(shg), fit_b, sw_max, pc_max)
        k = float(g["K"].iloc[0]) if "K" in g else np.nan
        phi = float(g["PHI"].iloc[0]) if "PHI" in g else np.nan
        rows.append({"SAMPLE": name, "DEPTH": float(g["DEPTH"].iloc[0]) if "DEPTH" in g else np.nan,
                     "K": k, "PHI": phi, "RQI": float(rqi(k, phi)), "A": f["a"],
                     "LAMBDA": f["lambda"], "B": f["b"], "RMSE": f["rmse"], "N": f["n"]})
    return pd.DataFrame(rows)


def fit_fwl(tvd, sw_log, model, lo: float, hi: float, step: float = 0.1) -> dict:
    """Scan free-water levels between lo and hi (TVD) for the one whose modelled
    Sw best matches log Sw. `model(tvd, fwl)` returns Sw at those TVDs."""
    tvd, sw_log = np.asarray(tvd, float), np.asarray(sw_log, float)
    ok = np.isfinite(tvd) & np.isfinite(sw_log)
    levels = np.arange(lo, hi + step / 2, step)
    rms = np.array([np.sqrt(np.nanmean((model(tvd[ok], f) - sw_log[ok]) ** 2)) for f in levels])
    i = int(np.nanargmin(rms))
    return {"fwl": float(levels[i]), "rms": float(rms[i]), "levels": levels, "curve": rms}


# ----- a table of samples ---------------------------------------------------------
def normalise(df: pd.DataFrame) -> pd.DataFrame:
    """Map common column names to SAMPLE, DEPTH, PHI, K, PC, SHG (fraction of pores)."""
    names = {"SAMPLE": ["SAMPLE", "PLUG", "ID", "SAMPLE_ID"],
             "DEPTH": ["DEPTH", "DEPT", "MD"],
             "PHI": ["PHI", "POR", "POROSITY", "PHI_CORE"],
             "K": ["K", "PERM", "KAIR", "K_AIR", "PERMEABILITY"],
             "PC": ["PC", "PRESSURE", "PC_PSI", "P"],
             "SHG": ["SHG", "SNW", "HG_SAT", "SHG_FRAC", "SAT"]}
    cols = {c.upper().strip(): c for c in df.columns}
    out = {}
    for key, al in names.items():
        for a in al:
            if a in cols:
                out[key] = df[cols[a]]
                break
    missing = {"SAMPLE", "PC", "SHG"} - set(out)
    if missing:
        raise ValueError(f"MICP table needs columns for {sorted(missing)}")
    res = pd.DataFrame(out)
    if res["SHG"].max() > 1.5:
        res["SHG"] = res["SHG"] / 100
    if "PHI" in res and res["PHI"].max() > 1.5:
        res["PHI"] = res["PHI"] / 100
    res["SAMPLE"] = res["SAMPLE"].astype(str)
    return res


def summarise(samples: pd.DataFrame, n_systems: int = 1, closure: dict | None = None,
              purcell_lambda: float = 0.216) -> pd.DataFrame:
    """Fit each sample; one row per sample with Thomeer parameters, R35 and k estimates."""
    rows = []
    for name, g in samples.groupby("SAMPLE", sort=False):
        phi = float(g["PHI"].iloc[0]) if "PHI" in g else np.nan
        pc, shg = g["PC"].to_numpy(float), g["SHG"].to_numpy(float)
        pcl = (closure or {}).get(name)
        if pcl:
            pc, shg = closure_correct(pc, shg, pcl)
        bv = shg * (phi if np.isfinite(phi) else 1.0)
        try:
            f = fit_thomeer(pc, bv, n_systems)
        except (RuntimeError, ValueError):
            f = None
        row = {"SAMPLE": name, "DEPTH": float(g["DEPTH"].iloc[0]) if "DEPTH" in g else np.nan,
               "PHI": phi, "K": float(g["K"].iloc[0]) if "K" in g else np.nan,
               "R35": r_at_saturation(pc, shg), "K_SWANSON": swanson_k(pc, bv),
               "K_PURCELL": purcell_k(pc, shg, phi if np.isfinite(phi) else 1.0, purcell_lambda)}
        if f:
            pd1, g1, b1 = f["systems"][0]
            row.update(PD=pd1, G=g1, BV_INF=f["bv_total"], FIT_RMS=f["rms"],
                       K_THOMEER=thomeer_k(pd1, g1, b1) if n_systems == 1 else
                       sum(thomeer_k(*s) for s in f["systems"]))
            if n_systems == 2:
                row.update(PD2=f["systems"][1][0], G2=f["systems"][1][1])
        rows.append(row)
    return pd.DataFrame(rows)
