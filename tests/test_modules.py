import numpy as np
import pytest

from petrolab.modules import archie, pay, porosity, survey, vsh, water


# ----- Vsh ------------------------------------------------------------------
def test_igr_clips_and_scales():
    assert np.allclose(vsh.gamma_ray_index([10, 20, 70, 120, 200], 20, 120),
                       [0, 0, 0.5, 1, 1])


@pytest.mark.parametrize("model,expected", [
    ("linear", 0.5),
    ("larionov_tertiary", 0.083 * (2 ** 1.85 - 1)),
    ("larionov_older", 0.33),
    ("clavier", 1.7 - np.sqrt(1.94)),
    ("stieber", 0.25),
])
def test_vsh_models_at_half(model, expected):
    assert vsh.vsh_from_igr(0.5, model) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("model", vsh.MODELS)
def test_vsh_models_endpoints_and_order(model):
    assert vsh.vsh_from_igr(0.0, model) == pytest.approx(0, abs=1e-12)
    assert vsh.vsh_from_igr(1.0, model) == pytest.approx(1, abs=0.011)
    # Non-linear models never exceed linear.
    igr = np.linspace(0, 1, 21)
    assert np.all(vsh.vsh_from_igr(igr, model) <= igr + 1e-9)


def test_net_to_gross():
    assert vsh.net_to_gross([0.1, 0.2, 0.5, 0.9, np.nan], 0.4) == 0.5


# ----- Porosity -------------------------------------------------------------
def test_density_porosity():
    assert porosity.density_porosity(2.3, 2.65, 1.0) == pytest.approx(0.35 / 1.65)


def test_error_budget_matches_numerical_derivative():
    rhob, rma, rfl = 2.3, 2.65, 1.0
    sd = porosity.error_budget(rhob, rma, rfl, sd_rhob=0.02, sd_rho_ma=0, sd_rho_fl=0)
    assert sd["sd_phi"] == pytest.approx(0.02 / 1.65)
    shares = porosity.error_budget(rhob, rma, rfl)["share"]
    assert sum(float(v) for v in shares.values()) == pytest.approx(1.0)


# ----- Water ----------------------------------------------------------------
def test_rw75_from_salinity_chart_value():
    # 100 000 ppm NaCl at 75 degF is about 0.07 ohm.m on the Arps chart.
    assert water.rw75_from_salinity(100_000) == pytest.approx(0.0735, abs=0.001)


def test_water_solve_round_trips():
    full = water.solve(ppm=50_000, t_f=180)
    assert water.solve(rw=full["rw"], t_f=180)["ppm"] == pytest.approx(50_000, rel=1e-9)
    assert water.solve(rw=full["rw"], ppm=50_000)["t_f"] == pytest.approx(180, rel=1e-9)
    assert full["rw"] < water.rw75_from_salinity(50_000)   # hotter is less resistive


def test_temperature_units():
    assert water.c_to_f(100) == pytest.approx(212)
    assert water.f_to_c(water.c_to_f(37.5)) == pytest.approx(37.5)


# ----- Archie ---------------------------------------------------------------
def test_sw_archie():
    assert archie.sw_archie(20, 0.2, 0.05) == pytest.approx(0.25)


def test_pickett_line_recovers_sw():
    lines = archie.pickett_lines(0.05, 1, 2, 2, sw_values=(0.3,))
    phi, rt = lines[0.3]
    assert np.allclose(archie.sw_archie(rt, phi, 0.05), 0.3)


def test_tornado_and_monte_carlo():
    base = {"a": 1, "m": 2, "n": 2, "rw": 0.05, "rt": 20, "phi": 0.2}
    low = {**base, "m": 1.8, "rw": 0.04, "phi": 0.18}
    high = {**base, "m": 2.2, "rw": 0.06, "phi": 0.22}
    rows = archie.tornado(base, low, high)
    assert rows[0]["swing"] >= rows[-1]["swing"]
    assert rows[0]["base"] == pytest.approx(0.25)
    mc = archie.monte_carlo(low, base, high, 5000, seed=1)
    p = mc["sw_pct"]
    assert p["P10"] < p["P50"] < p["P90"]
    assert p["P50"] == pytest.approx(0.25, abs=0.02)


# ----- Pay ------------------------------------------------------------------
def test_pay_summary():
    depth = np.arange(0, 10, 1.0)
    v = np.array([0.1] * 5 + [0.8] * 5)
    phi = np.array([0.2] * 10)
    sw = np.array([0.3, 0.3, 0.9, 0.9, 0.3] + [1.0] * 5)
    s = pay.summary(depth, v, phi, sw)
    assert s["net_reservoir"] == 5
    assert s["net_pay"] == 3
    assert s["hcpt"] == pytest.approx(3 * 0.2 * 0.7)


# ----- Survey ---------------------------------------------------------------
def test_vertical_well_tvd_equals_md():
    s = survey.minimum_curvature([0, 100, 200], [0, 0, 0], [0, 0, 0])
    assert np.allclose(s["TVD"], [0, 100, 200])
    assert np.allclose(s["NORTH"], 0)


def test_straight_slant_well():
    s = survey.minimum_curvature([0, 100], [30, 30], [90, 90])
    assert s["TVD"].iloc[1] == pytest.approx(100 * np.cos(np.radians(30)))
    assert s["EAST"].iloc[1] == pytest.approx(50)


def test_constant_build_arc():
    # 0 -> 90 deg over a quarter circle of radius R: TVD = horizontal = R.
    r = 100.0
    md = np.pi / 2 * r
    s = survey.minimum_curvature([0, md], [0, 90], [0, 0])
    assert s["TVD"].iloc[1] == pytest.approx(r)
    assert s["NORTH"].iloc[1] == pytest.approx(r)
