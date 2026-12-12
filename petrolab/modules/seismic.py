"""Synthetic seismograms and AVO.

Time-depth: two-way time from the integrated sonic, starting at t0 = 2 z0 / V
for the unlogged section above the log (z0 its top depth, V an average
velocity), shifted by an optional bulk time shift (for a check-shot or a
well tie).

The logs are averaged over each time sample (sample rate dt), acoustic
impedance Z = rho Vp gives normal-incidence reflectivity r = (Z2 - Z1) /
(Z2 + Z1), and the trace is r convolved with a wavelet (Ricker or Ormsby).

Reflection coefficient against angle:

* Zoeppritz (exact P-P, Aki and Richards 1980, scattering matrix).
* Aki-Richards (1980) linearised:
  R = 1/2 (1 - 4 p^2 Vs^2) drho/rho + dVp / (2 Vp cos^2 th) - 4 p^2 Vs^2 dVs/Vs,
  p = sin th / Vp.
* Shuey (1985): R = A + B sin^2 th + C (tan^2 th - sin^2 th), with
  A = 1/2 (dVp/Vp + drho/rho), B = 1/2 dVp/Vp - 2 (Vs/Vp)^2 (drho/rho + 2 dVs/Vs),
  C = 1/2 dVp/Vp. Two-term Shuey drops C.

AVO classes of a sand top (Rutherford and Williams 1989; Castagna et al.
1998), from intercept A and gradient B: I (A > 0.02), II (|A| <= 0.02; IIp when
A > 0 and B < 0, a polarity reversal), III (A < -0.02, B < 0), IV (A < -0.02,
B > 0).
"""
from __future__ import annotations

import numpy as np

S_PER_M_PER_US_FT = 1e-6 / 0.3048


# ----- time-depth and resampling ---------------------------------------------------
def twt(depth, dt_log, v_above: float = 2000.0, z_datum: float = 0.0, shift: float = 0.0):
    """Two-way time (s) at each log depth (m). NaN slowness is filled."""
    z = np.asarray(depth, float)
    s = np.asarray(dt_log, float).copy()
    ok = np.isfinite(s)
    s[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), s[ok])
    s = s * S_PER_M_PER_US_FT
    t = 2 * np.concatenate(([0.0], np.cumsum(0.5 * (s[1:] + s[:-1]) * np.diff(z))))
    return 2 * (z[0] - z_datum) / v_above + t + shift


def to_time(t_log, values, dt: float = 0.001):
    """Average a log over regular time samples. Returns (t, values_t)."""
    t_log = np.asarray(t_log, float)
    v = np.asarray(values, float).copy()
    ok = np.isfinite(v)
    v[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), v[ok])
    edges = np.arange(np.ceil(t_log[0] / dt) * dt, t_log[-1], dt)
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(t_log))))
    c = np.interp(edges, t_log, cum)
    return 0.5 * (edges[1:] + edges[:-1]), np.diff(c) / dt


# ----- wavelets and convolution ----------------------------------------------------
def ricker(f: float, dt: float = 0.001, length: float = 0.128):
    t = np.arange(-length / 2, length / 2 + dt / 2, dt)
    a = (np.pi * f * t) ** 2
    return t, (1 - 2 * a) * np.exp(-a)


def ormsby(f1: float, f2: float, f3: float, f4: float, dt: float = 0.001,
           length: float = 0.128):
    t = np.arange(-length / 2, length / 2 + dt / 2, dt)

    def term(f):
        return (np.pi * f) ** 2 * np.sinc(f * t) ** 2

    w = (term(f4) - term(f3)) / (np.pi * f4 - np.pi * f3) - \
        (term(f2) - term(f1)) / (np.pi * f2 - np.pi * f1)
    return t, w / np.max(np.abs(w))


def reflectivity(z):
    z = np.asarray(z, float)
    return (z[1:] - z[:-1]) / (z[1:] + z[:-1])


def synthetic(rc, wavelet):
    """rc convolved with a zero-phase wavelet, same length and alignment as rc."""
    full = np.convolve(rc, wavelet)
    start = (len(wavelet) - 1) // 2
    return full[start:start + len(rc)]


# ----- angle-dependent reflectivity --------------------------------------------------
def zoeppritz(vp1, vs1, rho1, vp2, vs2, rho2, theta):
    """Exact P-P reflection coefficient (real part) at incidence angles (deg)."""
    th = np.radians(np.atleast_1d(np.asarray(theta, float)))
    out = np.empty(th.shape)
    for i, t1 in enumerate(th):
        p = np.sin(t1) / vp1
        s_t1, c_t1 = np.sin(t1), np.cos(t1)
        s_t2 = p * vp2
        c_t2 = np.sqrt(1 - s_t2 ** 2 + 0j)
        s_p1, s_p2 = p * vs1, p * vs2
        c_p1, c_p2 = np.sqrt(1 - s_p1 ** 2 + 0j), np.sqrt(1 - s_p2 ** 2 + 0j)
        m = np.array([
            [-s_t1, -c_p1, s_t2, c_p2],
            [c_t1, -s_p1, c_t2, -s_p2],
            [2 * rho1 * vs1 * s_p1 * c_t1, rho1 * vs1 * (1 - 2 * s_p1 ** 2),
             2 * rho2 * vs2 * s_p2 * c_t2, rho2 * vs2 * (1 - 2 * s_p2 ** 2)],
            [-rho1 * vp1 * (1 - 2 * s_p1 ** 2), rho1 * vs1 * 2 * s_p1 * c_p1,
             rho2 * vp2 * (1 - 2 * s_p2 ** 2), -rho2 * vs2 * 2 * s_p2 * c_p2]], dtype=complex)
        n = np.array([
            [s_t1, c_p1, -s_t2, -c_p2],
            [c_t1, -s_p1, c_t2, -s_p2],
            [2 * rho1 * vs1 * s_p1 * c_t1, rho1 * vs1 * (1 - 2 * s_p1 ** 2),
             2 * rho2 * vs2 * s_p2 * c_t2, rho2 * vs2 * (1 - 2 * s_p2 ** 2)],
            [rho1 * vp1 * (1 - 2 * s_p1 ** 2), -rho1 * vs1 * 2 * s_p1 * c_p1,
             -rho2 * vp2 * (1 - 2 * s_p2 ** 2), rho2 * vs2 * 2 * s_p2 * c_p2]], dtype=complex)
        out[i] = np.linalg.solve(m, n)[0, 0].real
    return out


def _contrasts(vp1, vs1, rho1, vp2, vs2, rho2):
    vp, vs, rho = 0.5 * (vp1 + vp2), 0.5 * (vs1 + vs2), 0.5 * (rho1 + rho2)
    return vp, vs, rho, vp2 - vp1, vs2 - vs1, rho2 - rho1


def aki_richards(vp1, vs1, rho1, vp2, vs2, rho2, theta):
    """Linearised P-P reflection coefficient. Arrays of interfaces broadcast
    against angles (deg) when theta has one more axis."""
    vp, vs, rho, dvp, dvs, drho = _contrasts(*(np.asarray(a, float) for a in
                                               (vp1, vs1, rho1, vp2, vs2, rho2)))
    th = np.radians(np.asarray(theta, float))
    p2vs2 = (np.sin(th) / vp) ** 2 * vs ** 2
    return (0.5 * (1 - 4 * p2vs2) * drho / rho + dvp / (2 * vp * np.cos(th) ** 2)
            - 4 * p2vs2 * dvs / vs)


def shuey_terms(vp1, vs1, rho1, vp2, vs2, rho2):
    """Intercept A, gradient B and curvature C."""
    vp, vs, rho, dvp, dvs, drho = _contrasts(*(np.asarray(a, float) for a in
                                               (vp1, vs1, rho1, vp2, vs2, rho2)))
    a = 0.5 * (dvp / vp + drho / rho)
    b = 0.5 * dvp / vp - 2 * (vs / vp) ** 2 * (drho / rho + 2 * dvs / vs)
    c = 0.5 * dvp / vp
    return a, b, c


def shuey(vp1, vs1, rho1, vp2, vs2, rho2, theta, terms: int = 3):
    a, b, c = shuey_terms(vp1, vs1, rho1, vp2, vs2, rho2)
    th = np.radians(np.asarray(theta, float))
    r = a + b * np.sin(th) ** 2
    if terms == 3:
        r = r + c * (np.tan(th) ** 2 - np.sin(th) ** 2)
    return r


def avo_class(a: float, b: float, tol: float = 0.02) -> str:
    if a > tol:
        return "I"
    if a >= -tol:
        return "IIp" if (a > 0 and b < 0) else "II"
    return "IV" if b > 0 else "III"


def interface(depth, vp, vs, rho, at: float, window: float = 5.0):
    """Mean properties in window m above and below a depth: (upper, lower)."""
    d = np.asarray(depth, float)
    up = (d >= at - window) & (d < at)
    lo = (d >= at) & (d < at + window)
    f = lambda arr, m: float(np.nanmean(np.asarray(arr, float)[m]))   # noqa: E731
    return (f(vp, up), f(vs, up), f(rho, up)), (f(vp, lo), f(vs, lo), f(rho, lo))


def angle_gather(vp_t, vs_t, rho_t, angles, wavelet, method: str = "Aki-Richards"):
    """Synthetic angle gather from time-sampled logs: (n_angles, n_samples - 1)."""
    vp_t, vs_t, rho_t = (np.asarray(a, float) for a in (vp_t, vs_t, rho_t))
    args = (vp_t[:-1], vs_t[:-1], rho_t[:-1], vp_t[1:], vs_t[1:], rho_t[1:])
    out = []
    for th in angles:
        if method == "Shuey":
            rc = shuey(*args, th)
        else:
            rc = aki_richards(*args, th)
        out.append(synthetic(rc, wavelet))
    return np.array(out)
