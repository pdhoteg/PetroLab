"""End to end on the synthetic well: the chain Vsh -> phi -> Sw -> pay
should recover the oil-water contact the well was built with."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from make_synthetic import OWC, RW, build  # noqa: E402

from petrolab.modules import archie, pay, porosity, vsh  # noqa: E402


def test_chain_finds_pay_above_owc_only():
    well, _ = build()
    gr_clean, gr_shale = vsh.pick_endpoints(well["GR"])
    v = vsh.vsh(well["GR"], gr_clean, gr_shale, "linear")
    phi = porosity.density_porosity(well["RHOB"], 2.65, 1.0)
    sw = archie.sw_archie(well["RT"], phi, RW)
    s = pay.summary(well.depth, v, phi, sw, vsh_cut=0.3, phi_cut=0.1, sw_cut=0.5)
    pay_depths = well.depth[s["pay_flag"] > 0]
    assert pay_depths.size > 100
    assert pay_depths.max() < OWC + 1.0
    clean_water = (well.depth > OWC + 2) & (v < 0.2)
    assert np.nanmedian(sw[clean_water]) > 0.8
