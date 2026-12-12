import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from petrolab.modules import micp

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import make_synthetic as ms  # noqa: E402

OW = micp.SYSTEMS["Oil–water (reservoir)"]


def test_washburn_radius():
    # 2 * 485 * |cos 140| * 0.145038 / Pc  ->  about 107.8 / Pc microns
    assert micp.throat_radius(1.0) == pytest.approx(107.8, rel=2e-3)
    assert micp.throat_radius(100.0) == pytest.approx(1.078, rel=2e-3)


def test_lab_to_reservoir_and_height_round_trip():
    pc_res = micp.to_reservoir(100.0)
    assert pc_res == pytest.approx(100 * 25.98 / 371.5, rel=1e-3)
    assert micp.to_lab(pc_res) == pytest.approx(100.0)
    h = micp.height(pc_res, 0.25)
    assert micp.pc_at_height(h, 0.25) == pytest.approx(pc_res)
    assert micp.height(1.4223, 1.0) == pytest.approx(1.0)       # 1 g/cc, 1 m


def test_thomeer_shape():
    pc = np.array([5.0, 10.0, 100.0, 1e6])
    bv = micp.thomeer(pc, 10.0, 0.3, 0.2)
    assert bv[0] == 0 and bv[1] == 0                          # at or below Pd
    assert bv[2] == pytest.approx(0.2 * np.exp(-0.3))         # one decade above Pd
    assert bv[3] == pytest.approx(0.2 * np.exp(-0.3 / 5))  # five decades above


@pytest.mark.parametrize("pd_, g, bvi", [(5.0, 0.2, 0.25), (40.0, 0.6, 0.12)])
def test_thomeer_fit_recovers_parameters(pd_, g, bvi):
    pc = np.logspace(0, 4.5, 40)
    bv = micp.thomeer(pc, pd_, g, bvi) + np.random.default_rng(1).normal(0, 0.001, pc.size)
    f = micp.fit_thomeer(pc, bv)
    (pd_f, g_f, b_f), = f["systems"]
    assert pd_f == pytest.approx(pd_, rel=0.03)
    assert g_f == pytest.approx(g, abs=0.02)
    assert b_f == pytest.approx(bvi, rel=0.02)


def test_two_pore_systems():
    pc = np.logspace(0, 4.7, 60)
    true = [(3.0, 0.15, 0.12), (400.0, 0.3, 0.06)]
    bv = micp.thomeer_multi(pc, true)
    f = micp.fit_thomeer(pc, bv, n_systems=2)
    assert f["systems"][0][0] == pytest.approx(3.0, rel=0.05)
    assert f["systems"][1][0] == pytest.approx(400.0, rel=0.1)
    assert f["bv_total"] == pytest.approx(0.18, rel=0.03)


def test_thomeer_k_and_its_inverse():
    k = micp.thomeer_k(8.0, 0.3, 0.25)
    assert micp.thomeer_pd(k, 0.3, 0.25) == pytest.approx(8.0)


def test_closure_correction_removes_conformance():
    pc = np.logspace(-0.3, 4, 40)
    shg = micp.thomeer(pc, 10.0, 0.3, 1.0) + 0.04 * (1 - np.exp(-pc))
    closure = micp.pick_closure(pc, shg)
    assert 2 < closure <= 12.0          # at or just past Pd, where Thomeer is still ~0
    assert micp.thomeer([closure], 10.0, 0.3, 1.0)[0] < 1e-3
    pcc, sc = micp.closure_correct(pc, shg, closure)
    assert pcc.min() >= closure
    assert np.allclose(sc, micp.thomeer(pcc, 10.0, 0.3, 1.0), atol=0.005)


def test_r35_matches_thomeer_inverse():
    pc = np.logspace(0, 4.5, 400)
    shg = micp.thomeer(pc, 10.0, 0.3, 1.0)
    pc35 = 10.0 * 10 ** (-0.3 / np.log(0.35))             # Thomeer solved for SHg = 0.35
    assert micp.r_at_saturation(pc, shg) == pytest.approx(micp.throat_radius(pc35), rel=0.01)


def test_leverett_j_and_power_fit():
    j = micp.leverett_j(10.0, 26.0, 100.0, 0.25)
    assert j == pytest.approx(0.2166 * 10 / 26 * 20)
    x = np.logspace(-1, 1, 30)
    f = micp.fit_power(x, 0.3 * x ** -0.5)
    assert f["a"] == pytest.approx(0.3) and f["b"] == pytest.approx(-0.5)
    assert micp.sw_from_j([1e-6, 1.0], 0.3, -0.5).tolist() == [1.0, 0.3]


def test_normalise_percent_columns():
    df = pd.DataFrame({"Plug": ["a", "a"], "Pressure": [10, 100], "SHg": [10.0, 60.0],
                       "Porosity": [22.0, 22.0]})
    n = micp.normalise(df)
    assert n["SHG"].tolist() == [0.1, 0.6] and n["PHI"].iloc[0] == pytest.approx(0.22)
    with pytest.raises(ValueError):
        micp.normalise(pd.DataFrame({"PC": [1.0]}))


# ----- synthetic: a known answer --------------------------------------------------
@pytest.fixture(scope="module")
def synth():
    df, truth = ms.build_micp(with_truth=True)
    closure = {n: micp.pick_closure(g["PC"], g["SHG"]) for n, g in df.groupby("SAMPLE")}
    return df, truth, micp.summarise(df, 1, closure)


def test_synthetic_plugs_recovered(synth):
    _, truth, sm = synth
    assert (sm["PD"] / truth["PD"] - 1).abs().max() < 0.05
    assert (sm["G"] - truth["G"]).abs().max() < 0.02
    assert (sm["BV_INF"] / sm["PHI"]).between(0.95, 1.05).all()


def test_closure_matters(synth):
    df, truth, sm = synth
    raw = micp.summarise(df, 1)
    assert (raw["PD"] / truth["PD"] - 1).abs().median() > (sm["PD"] / truth["PD"] - 1).abs().median()


def test_thomeer_trend_finds_free_water_level(synth):
    _, _, sm = synth
    trend = micp.fit_thomeer_trend(sm)
    assert trend["r2_pd"] > 0.95 and trend["p1"] < 0
    _, _, t = ms.build(with_truth=True)
    k = ms.true_permeability(t["vsh"], t["phi"])
    tvd = ms._tvd(t["depth"])
    m = t["vsh"] < 0.4
    f = micp.fit_fwl(tvd[m], t["sw"][m],
                     lambda z, fwl: micp.sw_height_trend(z, fwl, k[m], t["phi"][m], trend, ms.DRHO),
                     ms.FWL_TVD - 15, ms.FWL_TVD + 15)
    assert f["fwl"] == pytest.approx(ms.FWL_TVD, abs=0.5)
    assert f["rms"] < 0.02


def test_sample_well_sw_rises_toward_contact():
    _, _, t = ms.build(with_truth=True)
    clean = t["vsh"] < 0.15
    high = clean & (t["depth"] < 1640)
    low = clean & (t["depth"] > 1740) & (t["depth"] < ms.OWC)
    assert np.median(t["sw"][high]) < 0.2 < np.median(t["sw"][low])
    assert (t["sw"][t["depth"] > ms.FWL_MD] == 1).all()
