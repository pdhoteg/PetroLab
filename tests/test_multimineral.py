import sys
from pathlib import Path

import numpy as np
import pytest

from petrolab.modules import multimineral as mm

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from make_synthetic import OWC, build  # noqa: E402

LOGS5 = ["GR", "RHOB", "NPHI", "DT", "RT"]


def four():
    return mm.LIBRARY.loc[["Quartz", "Shale", "Water", "Oil"]].copy()


def test_noise_free_round_trip_is_exact():
    comps = four()
    true = np.array([[0.6, 0.15, 0.05, 0.20],
                     [0.3, 0.60, 0.10, 0.00],
                     [0.75, 0.0, 0.25, 0.0]])
    data = mm.forward(true, comps, LOGS5 + ["PEF"])
    res = mm.solve(data, comps)
    assert np.allclose(res.volumes.to_numpy(), true, atol=1e-3)
    assert np.allclose(res.volumes.sum(axis=1), 1.0, atol=1e-3)
    assert np.allclose(res.porosity, [0.25, 0.10, 0.25], atol=1e-3)
    assert np.allclose(res.sw, [0.2, 1.0, 1.0], atol=1e-2)
    assert np.all(res.misfit < 1e-3)


def test_archie_linearisation_matches_ro():
    comps = mm.LIBRARY.loc[["Quartz", "Water"]].copy()
    comps.loc["Water", "R"] = 0.05
    rt = mm.forward([[0.8, 0.2]], comps, ["RT"])["RT"][0]
    assert rt == pytest.approx(0.05 / 0.2 ** 2)       # Ro with a = 1, m = 2


def test_pef_mixes_through_u():
    comps = mm.LIBRARY.loc[["Quartz", "Calcite"]].copy()
    pef = mm.forward([[0.5, 0.5]], comps, ["RHOB", "PEF"])["PEF"][0]
    u = 0.5 * 1.81 * 2.65 + 0.5 * 5.08 * 2.71
    assert pef == pytest.approx(u / (0.5 * 2.65 + 0.5 * 2.71))


def test_volumes_non_negative_and_nan_drops_equation():
    comps = four()
    data = mm.forward([[0.6, 0.15, 0.05, 0.2]] * 3, comps, LOGS5)
    data["DT"] = np.array([np.nan, data["DT"][1], data["DT"][2]])
    data["GR"] = data["GR"] + np.array([40.0, 0, 0])   # inconsistent reading
    res = mm.solve(data, comps)
    assert (res.volumes.to_numpy() >= 0).all()
    assert res.n_equations.tolist() == [5, 6, 6]
    assert res.misfit[0] > res.misfit[1]


def test_pef_without_rhob_is_refused():
    with pytest.raises(ValueError):
        mm.solve({"PEF": np.array([2.0])}, four())


def test_synthetic_check_resolves_a_sand_shale_model():
    c = mm.synthetic_check(four(), LOGS5, 300, seed=1)
    assert c["rms"].max() < 0.06
    assert c["rms"]["Water"] < 0.03


def test_synthetic_check_flags_carbonate_ambiguity():
    comps = mm.LIBRARY.loc[["Quartz", "Calcite", "Dolomite", "Shale", "Water", "Oil"]]
    c = mm.synthetic_check(comps, LOGS5 + ["PEF"], 300, seed=1)
    # Three carbonates and quartz from these logs are far less certain than fluids.
    assert c["rms"][["Quartz", "Calcite", "Dolomite"]].min() > 2 * c["rms"]["Water"]


def test_sample_well_finds_oil_above_contact():
    well, _, truth = build(with_truth=True)
    comps = four()
    e = mm.pick_endpoints(well["GR"], well["RT"])
    comps.loc["Quartz", ["GR", "NPHI"]] = [e["gr_clean"], 0.0]
    comps.loc["Shale", ["GR", "R", "NPHI", "RHOB", "DT"]] = [e["gr_shale"], e["rsh"], 0.25, 2.70, 80]
    comps.loc["Water", "R"] = 0.05
    res = mm.solve({k: well[k] for k in LOGS5}, comps)
    sand = truth["vsh"] < 0.3
    oil = well.depth < OWC
    assert np.median(np.abs(res.porosity - truth["phi"])[sand]) < 0.05
    assert np.nanmedian(res.sw[sand & oil]) < 0.35
    assert np.nanmedian(res.sw[sand & ~oil]) > 0.8
