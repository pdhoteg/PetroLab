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


if __name__ == "__main__":
    well, survey = build()
    well.to_las(HERE / "synthetic_well.las")
    survey.to_csv(HERE / "synthetic_survey.csv", index=False)
    build_core().to_csv(HERE / "synthetic_core.csv", index=False)
    build_micp().to_csv(HERE / "synthetic_micp.csv", index=False)
    print("wrote synthetic_well.las, synthetic_survey.csv, synthetic_core.csv and "
          "synthetic_micp.csv in", HERE)
