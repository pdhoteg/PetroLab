"""Build a synthetic sand-shale well with a known answer.

Writes synthetic_well.las and synthetic_survey.csv next to this script.
The sands above about 1745 m MD hold oil; below is water. synthetic_core.csv
holds core plugs (porosity, permeability) over two cored intervals and
synthetic_micp.csv mercury injection curves for some of them. Rw = 0.05 ohm.m,
a = 1, m = n = 2, sandstone matrix 2.65 g/cc, fluid 1.0 g/cc.

Water saturation follows capillary pressure: every depth is a Thomeer rock
with Bv_inf = phi, G = 0.25 + 0.4 Vsh and Pd set by its permeability
(Thomeer's k relation), held at its height above a free-water level FWL_TVD,
oil-water, delta rho 0.25 g/cc, sigma 30 dyn/cm, theta 30 deg.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from petrolab import Well
from petrolab.modules import micp, survey as survey_mod

HERE = Path(__file__).parent
RW, OWC = 0.05, 1745.0          # OWC: MD where clean sand reaches Sw = 1, near enough
FWL_MD, DRHO = 1746.5, 0.25
RES = micp.SYSTEMS["Oil–water (reservoir)"]


def survey_table() -> pd.DataFrame:
    md = np.arange(0.0, 1850.0, 50.0)
    inc = np.clip((md - 800) / 400 * 25, 0, 25)            # build to 25 deg
    return pd.DataFrame({"MD": md, "INC": inc, "AZI": np.full_like(md, 45.0)})


def _tvd(md):
    s = survey_table()
    return survey_mod.md_to_tvd(survey_mod.minimum_curvature(s["MD"], s["INC"], s["AZI"]), md)


FWL_TVD = round(float(_tvd([FWL_MD])[0]), 1)


def thomeer_g(vsh):
    return 0.25 + 0.4 * np.asarray(vsh, float)


def thomeer_pd(vsh, phi):
    """Lab (air-mercury) displacement pressure, psi, from the true permeability."""
    k = true_permeability(vsh, phi)
    g = thomeer_g(vsh)
    return 100 * np.asarray(phi) / np.sqrt(k / (3.8068 * g ** -1.3334))


def sw_capillary(tvd, vsh, phi):
    h = FWL_TVD - np.asarray(tvd, float)
    pc_lab = micp.to_lab(micp.pc_at_height(np.clip(h, 0, None), DRHO), res=RES)
    pd_, g = thomeer_pd(vsh, phi), thomeer_g(vsh)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        shg = np.where(pc_lab > pd_, np.exp(-g / np.log10(pc_lab / pd_)), 0.0)
    return np.clip(1 - shg, 0.0, 1.0)


def build(seed: int = 7, with_truth: bool = False):
    """Return (well, survey), plus the true vsh/phi/sw if with_truth."""
    rng = np.random.default_rng(seed)
    depth = np.round(np.arange(1600.0, 1800.0 + 1e-9, 0.15), 2)
    # (top, base, kind): sand bodies with different GR shapes.
    sands = [(1620, 1638, "funnel"), (1652, 1668, "cylinder"), (1685, 1697, "bell"),
             (1712, 1735, "cylinder"), (1742, 1760, "funnel"), (1775, 1788, "cylinder")]
    vsh = np.full_like(depth, 0.85)
    for top, base, kind in sands:
        m = (depth >= top) & (depth <= base)
        x = (depth[m] - top) / (base - top)          # 0 at top, 1 at base
        if kind == "funnel":                          # cleaning upward
            vsh[m] = 0.05 + 0.5 * x
        elif kind == "bell":                          # fining upward
            vsh[m] = 0.05 + 0.5 * (1 - x)
        else:
            vsh[m] = 0.08
    vsh = np.clip(vsh + rng.normal(0, 0.03, depth.size), 0, 1)

    phi = np.clip(0.30 - 0.25 * vsh + rng.normal(0, 0.01, depth.size), 0.02, 0.35)
    phi = np.where(vsh > 0.6, 0.06 + rng.normal(0, 0.005, depth.size), phi)
    sw = sw_capillary(_tvd(depth), vsh, phi)

    gr = 25 + 110 * vsh + rng.normal(0, 3, depth.size)
    rho_bulk_solid = 2.65 * (1 - vsh) + 2.70 * vsh
    rhob = rho_bulk_solid * (1 - phi) + 1.0 * phi + rng.normal(0, 0.01, depth.size)
    nphi = phi + 0.25 * vsh - np.where(sw < 1, 0.04 * (1 - sw), 0) + rng.normal(0, 0.01, depth.size)
    dt = 55 + 130 * phi + 25 * vsh + rng.normal(0, 1.0, depth.size)
    rt = RW / (phi ** 2 * sw ** 2)
    rt = np.where(vsh > 0.6, 2.0 + rng.normal(0, 0.2, depth.size), rt)
    rt = rt * np.exp(rng.normal(0, 0.05, depth.size))
    cali = 8.5 + np.where(vsh > 0.6, 0.6, 0.0) + rng.normal(0, 0.05, depth.size)

    well = Well("SYNTH-1", depth, "m")
    well.add_curve("GR", gr, "gAPI", "Gamma ray")
    well.add_curve("RHOB", rhob, "g/cc", "Bulk density")
    well.add_curve("NPHI", nphi, "v/v", "Neutron porosity (sandstone)")
    well.add_curve("DT", dt, "us/ft", "Compressional slowness")
    well.add_curve("RT", rt, "ohm.m", "Deep resistivity")
    well.add_curve("CALI", cali, "in", "Caliper")

    survey = survey_table()
    if with_truth:
        return well, survey, {"depth": depth, "vsh": vsh, "phi": phi, "sw": sw}
    return well, survey


def true_permeability(vsh, phi):
    """Permeability (md) from a Winland R35 that falls as the rock gets shalier.

    R35 = 0.15 + 12 (1 - Vsh)^4 microns, then Winland solved for k:
    log k = (log R35 - 0.732 + 0.864 log phi%) / 0.588
    """
    r35 = 0.15 + 12.0 * (1.0 - np.asarray(vsh)) ** 4
    return 10 ** ((np.log10(r35) - 0.732 + 0.864 * np.log10(100 * np.asarray(phi))) / 0.588)


CORES = [(1650.0, 1700.0), (1708.0, 1740.0)]


def build_core(seed: int = 7) -> pd.DataFrame:
    """Core plugs every 0.3 m over two cored intervals, with measurement noise."""
    _, _, t = build(seed, with_truth=True)
    rng = np.random.default_rng(seed + 100)
    mask = np.zeros_like(t["depth"], dtype=bool)
    for top, base in CORES:
        mask |= (t["depth"] >= top) & (t["depth"] <= base)
    idx = np.flatnonzero(mask)[::2]
    phi = np.clip(t["phi"][idx] + rng.normal(0, 0.005, idx.size), 0.01, 0.4)
    k = true_permeability(t["vsh"][idx], t["phi"][idx]) * 10 ** rng.normal(0, 0.12, idx.size)
    return pd.DataFrame({"DEPTH": t["depth"][idx], "PHI": np.round(phi, 4),
                         "K": np.round(k, 4)})


PC_STEPS = np.round(np.logspace(np.log10(0.5), np.log10(60000), 48), 3)


def build_micp(seed: int = 7, n_plugs: int = 12, with_truth: bool = False):
    """Air-mercury curves for core plugs spread across the cored sands.

    Each has a conformance effect (apparent intrusion below about 3 psi) and
    reading noise. SHG is a fraction of pore volume.
    """
    _, _, t = build(seed, with_truth=True)
    core = build_core(seed)
    rng = np.random.default_rng(seed + 200)
    vsh_at = np.interp(core["DEPTH"], t["depth"], t["vsh"])
    sand = core[vsh_at < 0.55].reset_index(drop=True)
    v_sand = vsh_at[vsh_at < 0.55]
    # Spread the plugs across rock quality: the plug nearest each of n_plugs
    # evenly spaced Vsh values.
    targets = np.linspace(v_sand.min(), v_sand.max(), n_plugs)
    pick = np.sort(np.unique([int(np.argmin(np.abs(v_sand - x))) for x in targets]))
    rows, truth = [], []
    for i, j in enumerate(pick):
        d = float(sand["DEPTH"][j])
        v = float(np.interp(d, t["depth"], t["vsh"]))
        ph = float(np.interp(d, t["depth"], t["phi"]))
        pd_, g = float(thomeer_pd(v, ph)), float(thomeer_g(v))
        conf = rng.uniform(0.02, 0.05) * (1 - np.exp(-PC_STEPS / 1.0))
        shg = micp.thomeer(PC_STEPS, pd_, g, 1.0) + conf + rng.normal(0, 0.004, PC_STEPS.size)
        shg = np.clip(np.maximum.accumulate(np.clip(shg, 0, None)), 0, 1)
        name = f"P{i + 1:02d}"
        truth.append({"SAMPLE": name, "PD": pd_, "G": g, "PHI": ph, "VSH": v})
        for pc, s_ in zip(PC_STEPS, shg):
            rows.append({"SAMPLE": name, "DEPTH": d, "PHI": float(sand["PHI"][j]),
                         "K": float(sand["K"][j]), "PC": float(pc), "SHG": round(float(s_), 4)})
    df = pd.DataFrame(rows)
    return (df, pd.DataFrame(truth)) if with_truth else df


# ----- SYNTH-2: a deep vertical well with a source rock, a gas sand and overpressure --
DEEP_TOP, DEEP_BASE, DEEP_STEP = 1000.0, 3600.0, 0.5
Z_OP = 2850.0                   # top of overpressure (undercompaction)
SR_TOP, SR_BASE, SR_LOM = 2300.0, 2380.0, 10.0
GAS_SAND = (2050.0, 2080.0)
RW_DEEP = 0.05
BOWERS_A, BOWERS_B, BOWERS_V0 = 12.0, 0.75, 5000.0
DEEP_SANDS = [(1150, 1180, "cylinder"), (1420, 1450, "funnel"), (1700, 1735, "bell"),
              (GAS_SAND[0], GAS_SAND[1], "cylinder"), (2560, 2590, "funnel"),
              (3300, 3330, "cylinder")]


def deep_truth(seed: int = 11) -> dict:
    """True rock and pressure on a 0.5 m grid from surface to TD."""
    from petrolab.modules import elastic, pressure, toc as tocm
    rng = np.random.default_rng(seed)
    z = np.round(np.arange(0.0, DEEP_BASE + 1e-9, DEEP_STEP), 2)
    vsh = np.full_like(z, 0.8)
    for top, base, kind in DEEP_SANDS:
        m = (z >= top) & (z <= base)
        x = (z[m] - top) / (base - top)
        vsh[m] = {"funnel": 0.08 + 0.45 * x, "bell": 0.08 + 0.45 * (1 - x)}.get(kind, 0.10)
    sr = (z >= SR_TOP) & (z <= SR_BASE)
    gas = (z >= GAS_SAND[0]) & (z <= GAS_SAND[1])
    vsh[sr] = 0.55
    vsh = np.clip(vsh + rng.normal(0, 0.025, z.size), 0, 1)
    toc_true = np.zeros_like(z)
    xs = (z[sr] - SR_TOP) / (SR_BASE - SR_TOP)
    toc_true[sr] = np.clip(2.0 + 3.0 * np.sin(np.pi * xs) + rng.normal(0, 0.3, xs.size), 0.5, None)

    ph = pressure.hydrostatic(z)
    sv = 2.3 * pressure.G * z
    for _ in range(6):                            # density depends on stress; iterate
        sig_n = sv - ph
        s_op = np.interp(Z_OP, z, sig_n)
        sig = np.where(z < Z_OP, sig_n, s_op + 0.15 * (sig_n - s_op))
        phi_sh = 0.55 * np.exp(-0.034 * sig)
        phi_sd = 0.38 * np.exp(-0.02 * sig)
        phi_sd = np.where(gas, 1.25 * phi_sd, phi_sd)      # the gas sand is the best rock
        phi = vsh * phi_sh + (1 - vsh) * phi_sd
        rho_g = 2.65 * (1 - vsh) + 2.72 * vsh
        rho = rho_g * (1 - phi) + 1.03 * phi
        vk = tocm.kerogen_volume(toc_true, rho)
        rho = rho - vk * (rho - 1.25)
        sv = np.concatenate(([0.0], np.cumsum(pressure.G * 0.5 * (rho[1:] + rho[:-1]) * np.diff(z))))
    pp = sv - sig
    return dict(z=z, vsh=vsh, toc=toc_true, sig=sig, phi=phi, phi_sh=phi_sh, phi_sd=phi_sd,
                rho=rho, sv=sv, ph=ph, pp=pp, rng=rng)


def build_deep(seed: int = 11, with_truth: bool = False):
    """SYNTH-2: 1000-3600 m vertical well. Overpressure from undercompaction
    below Z_OP (shale porosity frozen), a source rock with TOC 2-5 wt % and
    maturity LOM 10 at SR_TOP-SR_BASE, a gas sand at GAS_SAND, shales whose
    velocity follows Bowers' virgin curve exactly."""
    from petrolab.modules import elastic
    t = deep_truth(seed)
    rng = t["rng"]
    z, vsh, sig, toc_true = t["z"], t["vsh"], t["sig"], t["toc"]
    # Shale: Bowers velocity; sand: Han (1986) brine-sand lines, 5 % clay.
    v_sh = (BOWERS_V0 + BOWERS_A * (sig * 145.0377) ** BOWERS_B) * 0.3048
    vs_sh = elastic.vs_estimate(v_sh, "Mudrock (Castagna)")
    v_sd = (5.59 - 6.93 * t["phi_sd"] - 2.18 * 0.05) * 1e3
    vs_sd = (3.52 - 4.91 * t["phi_sd"] - 1.89 * 0.05) * 1e3
    dt = vsh * elastic.slowness(v_sh) + (1 - vsh) * elastic.slowness(v_sd)
    dts = vsh * elastic.slowness(vs_sh) + (1 - vsh) * elastic.slowness(vs_sd)
    rho, phi = t["rho"].copy(), t["phi"].copy()
    nphi = phi + 0.25 * vsh
    rt = 1.0 / (vsh / (0.12 / t["phi_sh"] ** 1.8) + (1 - vsh) * t["phi_sd"] ** 2 / RW_DEEP)
    gr = 30 + 110 * vsh
    # Source rock: Passey's delta log R split 40 % sonic, 60 % resistivity;
    # stiffer, quartz-rich frame (sandstone Vs line).
    sr = toc_true > 0
    dlogr = toc_true / 10 ** (2.297 - 0.1688 * SR_LOM)
    dt = dt + np.where(sr, 0.4 * dlogr / 0.02, 0.0)
    rt = rt * 10 ** np.where(sr, 0.6 * dlogr, 0.0)
    dts = np.where(sr, elastic.slowness(elastic.vs_estimate(elastic.velocity(dt), "Sandstone")), dts)
    gr = gr + 12.0 * toc_true
    # Gas sand: Gassmann from brine to 85 % gas.
    gas = (z >= GAS_SAND[0]) & (z <= GAS_SAND[1])
    sw_g = 0.15
    kfl = elastic.wood([sw_g, 1 - sw_g], [elastic.FLUIDS["Brine"][0], elastic.FLUIDS["Gas"][0]])
    rfl = sw_g * 1.03 + (1 - sw_g) * elastic.FLUIDS["Gas"][1]
    vp2, vs2, rho2 = elastic.fluid_substitute(
        elastic.velocity(dt[gas]), elastic.velocity(dts[gas]), rho[gas], phi[gas],
        elastic.MINERALS["Quartz"][0], (elastic.FLUIDS["Brine"][0], 1.03), (kfl, rfl))
    dt[gas], dts[gas], rho[gas] = elastic.slowness(vp2), elastic.slowness(vs2), rho2
    nphi[gas] = phi[gas] * (sw_g + 0.4 * (1 - sw_g)) + 0.25 * vsh[gas]
    rt[gas] = RW_DEEP / (t["phi_sd"][gas] ** 2 * sw_g ** 2)
    pef = 1.81 * (1 - vsh) + 3.4 * vsh

    log = (z >= DEEP_TOP) & (z <= DEEP_BASE)
    n = int(log.sum())
    noise = lambda s: rng.normal(0, s, n)      # noqa: E731
    well = Well("SYNTH-2", z[log], "m")
    well.add_curve("GR", gr[log] + noise(3), "gAPI", "Gamma ray")
    well.add_curve("RHOB", rho[log] + noise(0.01), "g/cc", "Bulk density")
    well.add_curve("NPHI", nphi[log] + noise(0.01), "v/v", "Neutron porosity (sandstone)")
    well.add_curve("DT", dt[log] + noise(0.8), "us/ft", "Compressional slowness")
    well.add_curve("DTS", dts[log] + noise(1.5), "us/ft", "Shear slowness")
    well.add_curve("PEF", pef[log] + noise(0.1), "b/e", "Photoelectric factor")
    well.add_curve("RT", rt[log] * np.exp(noise(0.05)), "ohm.m", "Deep resistivity")
    if with_truth:
        tr = {k: v[log] for k, v in t.items() if isinstance(v, np.ndarray)}
        return well, tr
    return well


def build_pressure(seed: int = 11) -> pd.DataFrame:
    """Formation pressure tests in the sands and leak-off tests at casing
    shoes (Eaton fracture pressure, Poisson's ratio 0.3 in shale)."""
    from petrolab.modules import pressure
    t = deep_truth(seed)
    rng = np.random.default_rng(seed + 300)
    rows = []
    for top, base, _ in DEEP_SANDS:
        for d in np.linspace(top + 3, base - 3, 3):
            p = float(np.interp(d, t["z"], t["pp"])) + rng.normal(0, 0.05)
            rows.append({"DEPTH": round(float(d), 1), "KIND": "RFT", "PRESSURE": round(p, 2)})
    for d in (1300.0, 2000.0, 2840.0, 3200.0):
        pp, sv = (float(np.interp(d, t["z"], t[k])) for k in ("pp", "sv"))
        lot = pressure.frac_eaton(pp, sv, 0.3) + rng.normal(0, 0.3)
        rows.append({"DEPTH": d, "KIND": "LOT", "PRESSURE": round(float(lot), 2)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    well, survey = build()
    well.to_las(HERE / "synthetic_well.las")
    survey.to_csv(HERE / "synthetic_survey.csv", index=False)
    build_core().to_csv(HERE / "synthetic_core.csv", index=False)
    build_micp().to_csv(HERE / "synthetic_micp.csv", index=False)
    build_deep().to_las(HERE / "synthetic_deep.las")
    build_pressure().to_csv(HERE / "synthetic_pressure.csv", index=False)
    print("wrote synthetic_well.las, synthetic_survey.csv, synthetic_core.csv, "
          "synthetic_micp.csv, synthetic_deep.las and synthetic_pressure.csv in", HERE)
