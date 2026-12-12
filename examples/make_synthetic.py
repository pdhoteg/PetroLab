"""Build a synthetic sand-shale well with a known answer.

Writes synthetic_well.las and synthetic_survey.csv next to this script.
The sands above 1745 m hold oil; below is water. synthetic_core.csv holds
core plugs (porosity, permeability) over two cored intervals. Rw = 0.05 ohm.m,
a = 1, m = n = 2, sandstone matrix 2.65 g/cc, fluid 1.0 g/cc.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from petrolab import Well

HERE = Path(__file__).parent
RW, OWC = 0.05, 1745.0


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
    sw = np.where(depth < OWC, 0.15 + 0.6 * vsh, 1.0)
    sw = np.clip(sw, 0.1, 1.0)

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

    md = np.arange(0.0, 1850.0, 50.0)
    inc = np.clip((md - 800) / 400 * 25, 0, 25)            # build to 25 deg
    azi = np.full_like(md, 45.0)
    survey = pd.DataFrame({"MD": md, "INC": inc, "AZI": azi})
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


if __name__ == "__main__":
    well, survey = build()
    well.to_las(HERE / "synthetic_well.las")
    survey.to_csv(HERE / "synthetic_survey.csv", index=False)
    build_core().to_csv(HERE / "synthetic_core.csv", index=False)
    print("wrote synthetic_well.las, synthetic_survey.csv and synthetic_core.csv in", HERE)
