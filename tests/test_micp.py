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


# ----- GEV, Purcell, relative permeability ------------------------------------------
def test_gev_with_xi_one_is_thomeer():
    pc = np.logspace(0, 4.5, 80)
    pd_, g = 8.0, 0.3
    gev = micp.gev_cdf(np.log10(pc), np.log10(pd_) + g, g, 1.0)
    assert np.allclose(gev, micp.thomeer(pc, pd_, g, 1.0), atol=1e-12)


def test_gev_gumbel_limit_and_pdf():
    x = np.linspace(-2, 4, 400)
    assert np.allclose(micp.gev_cdf(x, 0.5, 0.7, 1e-12), micp.gev_cdf(x, 0.5, 0.7, 1e-4), atol=1e-3)
    area = np.sum(micp.gev_pdf(x, 0.5, 0.7, 0.2)) * (x[1] - x[0])
    assert area == pytest.approx(micp.gev_cdf(4, 0.5, 0.7, 0.2) - micp.gev_cdf(-2, 0.5, 0.7, 0.2), abs=0.01)
    xs = np.linspace(-1, 3, 20001)
    assert micp.gev_mode(0.5, 0.7, 0.2) == pytest.approx(xs[np.argmax(micp.gev_pdf(xs, 0.5, 0.7, 0.2))], abs=1e-3)


def test_gev_fit_recovers_two_systems():
    pc = np.logspace(-0.3, 4.7, 90)
    true = [(0.6, 1.0, 0.25, 0.1), (0.35, 2.8, 0.3, -0.1)]
    f = micp.fit_gev(pc, micp.gev_curve(pc, true), 2)
    c = f["components"]
    assert f["rms"] < 1e-3
    assert c["W"].tolist() == pytest.approx([0.6, 0.35], abs=0.02)
    assert c["MU"].tolist() == pytest.approx([1.0, 2.8], abs=0.03)


def test_gev_on_synthetic_plug_matches_thomeer(synth):
    df, truth, _ = synth
    g = df[df["SAMPLE"] == "P01"]
    pc, sh = micp.closure_correct(g["PC"], g["SHG"], micp.pick_closure(g["PC"], g["SHG"]))
    c = micp.fit_gev(pc, sh, 1)["components"].iloc[0]
    t = truth.set_index("SAMPLE").loc["P01"]
    assert c["XI"] == pytest.approx(1.0, abs=0.15)
    assert c["SIGMA"] == pytest.approx(t["G"], abs=0.03)
    assert 10 ** (c["MU"] - c["SIGMA"]) == pytest.approx(t["PD"], rel=0.05)


def test_purcell_k_for_a_single_tube_size():
    # Every pore entered at one pressure: integral dS / Pc^2 = 1 / Pc^2.
    pc = np.array([9.999, 10.0, 10.001, 1e5])
    shg = np.array([0.0, 0.5, 1.0, 1.0])
    assert micp.purcell_integral(pc, shg) == pytest.approx(0.01, rel=1e-3)
    # Tubes of radius r: k = phi * lam * r^2 / 8, in m^2.
    r = micp.throat_radius(10.0) * 1e-6
    k = micp.purcell_k(pc, shg, 0.2, 1.0)
    assert k == pytest.approx(0.2 * r ** 2 / 8 / 9.869233e-16, rel=2e-3)


def test_purcell_lambda_calibrates_to_core(synth):
    df, _, sm = synth
    lam = micp.fit_purcell_lambda(sm)
    sm2 = micp.summarise(df, 1, {n: micp.pick_closure(g["PC"], g["SHG"])
                                 for n, g in df.groupby("SAMPLE")}, lam)
    assert np.mean(np.log10(sm2["K_PURCELL"] / sm2["K"])) == pytest.approx(0.0, abs=1e-6)


def test_burdine_with_brooks_corey_curve_is_analytic():
    swi, lam, pe = 0.15, 1.5, 5.0
    swe = np.linspace(1e-4, 1, 4000)
    sw = swi + (1 - swi) * swe
    pc = pe * swe ** (-1 / lam)
    num = micp.kr_burdine(pc, 1 - sw, swi=swi, sw_grid=[0.3, 0.5, 0.8])
    ana = micp.kr_brooks_corey(swi, lam, [0.3, 0.5, 0.8])
    assert np.allclose(num["KRW"], ana["KRW"], atol=2e-3)
    assert np.allclose(num["KRNW"], ana["KRNW"], atol=2e-3)
    bc = micp.fit_brooks_corey(pc, 1 - sw, swi)
    assert bc["lam"] == pytest.approx(lam, rel=1e-3) and bc["pe"] == pytest.approx(pe, rel=1e-3)


def test_kr_end_points_and_monotonic(synth):
    df, _, _ = synth
    g = df[df["SAMPLE"] == "P06"]
    pc, sh = micp.closure_correct(g["PC"], g["SHG"], micp.pick_closure(g["PC"], g["SHG"]))
    for kr in (micp.kr_purcell(pc, sh), micp.kr_burdine(pc, sh)):
        assert kr["KRW"].iloc[-1] == pytest.approx(1.0) and kr["KRW"].iloc[0] == 0
        assert kr["KRNW"].iloc[-1] == pytest.approx(0.0)
        assert (np.diff(kr["KRW"]) >= -1e-12).all() and (np.diff(kr["KRNW"]) <= 1e-12).all()
        assert (kr["KRW"] + kr["KRNW"] <= 1 + 1e-9).all()


# ----- Lambda model -----------------------------------------------------------------
def test_lambda_fit_recovers_parameters():
    pc = np.geomspace(2, 400, 25)
    sw = 0.8 * pc ** -0.45
    f = micp.fit_lambda(pc, sw)
    assert f["a"] == pytest.approx(0.8, rel=1e-6) and f["lambda"] == pytest.approx(0.45, rel=1e-6)
    f = micp.fit_lambda(pc, 0.6 * pc ** -0.7 + 0.12, fit_b=True)
    assert (f["a"], f["lambda"], f["b"]) == pytest.approx((0.6, 0.7, 0.12), rel=1e-3)
    lo = micp.sw_lambda([0, 1e9, 1e-6], 0.8, 0.45)
    assert lo[0] == 1.0 and 0 < lo[1] < 1e-3 and lo[2] == 1.0


def test_lambda_trend_and_log():
    k = np.array([1, 10, 100, 1000.0])
    phi = np.array([0.1, 0.15, 0.2, 0.25])
    lx = np.log10(micp.rqi(k, phi))
    t = pd.DataFrame({"RQI": micp.rqi(k, phi), "A": 0.5 - 0.1 * lx, "LAMBDA": 0.3 + 0.2 * lx,
                      "B": 0.0})
    tr = micp.fit_lambda_trend(t)
    assert (tr["a0"], tr["a1"], tr["l0"], tr["l1"]) == pytest.approx((0.5, -0.1, 0.3, 0.2))
    with pytest.raises(ValueError):
        micp.fit_lambda_trend(t, use_a=[True, False, False, False])
    tvd = np.array([1990.0, 2000.0, 2010.0])
    sw = micp.sw_height_lambda(tvd, 2005.0, np.full(3, 100.0), np.full(3, 0.2), tr, 0.3)
    a, lam = micp.lambda_from_trend(100.0, 0.2, tr)
    pc = micp.pc_at_height(15.0, 0.3)
    assert sw[0] == pytest.approx(a * pc ** -lam) and sw[2] == 1.0 and sw[0] < sw[1] < 1
    # better rock holds less water at the same height
    assert micp.sw_height_lambda(tvd[:1], 2005, np.array([1000.0]), np.array([0.25]), tr, 0.3)[0] \
        < micp.sw_height_lambda(tvd[:1], 2005, np.array([1.0]), np.array([0.1]), tr, 0.3)[0]


def test_lambda_on_the_sample_micp():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    from make_synthetic import build_micp
    d = micp.normalise(build_micp())
    closure = {n: micp.pick_closure(g.PC, g.SHG) for n, g in d.groupby("SAMPLE")}
    loose = micp.lambda_table(d, closure, res=OW, sw_max=0.95)
    tab = micp.lambda_table(d, closure, res=OW, fit_b=True, pc_max=200, sw_max=0.95)
    assert len(tab) == d["SAMPLE"].nunique()
    assert (tab["RMSE"] < 0.03).all() and tab["RMSE"].mean() < loose["RMSE"].mean() / 3
    tr = micp.fit_lambda_trend(tab)
    # better rock: less water at entry (a falls) and a faster fall with Pc (λ rises)
    assert tr["a1"] < 0 < tr["l1"] and tr["r2_a"] > 0.9 and tr["n_a"] == len(tab)
