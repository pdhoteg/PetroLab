import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from petrolab import core
from petrolab.modules import flow_units as fu
from petrolab.modules import permeability as perm

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
from make_synthetic import build, build_core, true_permeability  # noqa: E402


# ----- permeability equations ----------------------------------------------------
def test_timur_fraction_form_matches_percent_form():
    phi, swi = 0.2, 0.25
    percent = 0.136 * (100 * phi) ** 4.4 / (100 * swi) ** 2
    assert perm.timur(phi, swi) == pytest.approx(percent, rel=1e-3)


def test_tixier_and_coates_values():
    assert perm.tixier(0.2, 0.2) == pytest.approx(100.0)
    assert perm.coates(0.2, 0.2) == pytest.approx(256.0)


@pytest.mark.parametrize("model", perm.MODELS)
def test_k_rises_with_phi_and_falls_with_swi(model):
    assert perm.permeability(0.25, 0.2, model) > perm.permeability(0.15, 0.2, model)
    assert perm.permeability(0.2, 0.15, model) > perm.permeability(0.2, 0.4, model)


def test_buckles_and_swi():
    phi = np.array([0.1, 0.2, 0.25])
    sw = 0.05 / phi
    assert perm.buckles_number(phi, sw) == pytest.approx(0.05)
    assert np.allclose(perm.swi_from_buckles(phi, 0.05), [0.5, 0.25, 0.2])


def test_cutoffs_blank_shale():
    k = perm.apply_cutoffs([10, 10, 10], vsh=[0.1, 0.6, 0.1], phi=[0.2, 0.2, 0.03],
                           vsh_cut=0.4, phi_cut=0.05)
    assert k[0] == 10 and np.isnan(k[1]) and np.isnan(k[2])


def test_calibration_recovers_multiplier_and_power():
    k_log = np.logspace(-1, 3, 30)
    cal = perm.calibrate(k_log, 3.0 * k_log)
    assert cal["b"] == pytest.approx(1.0)
    assert 10 ** cal["a"] == pytest.approx(3.0)
    assert cal["rms_after"] == pytest.approx(0.0, abs=1e-12)
    cal = perm.calibrate(k_log, 2.0 * k_log ** 0.8)
    assert cal["b"] == pytest.approx(0.8)
    assert np.allclose(perm.apply_calibration(k_log, cal), 2.0 * k_log ** 0.8)
    shift = perm.calibrate(k_log, 3.0 * k_log ** 0.8, fit_slope=False)
    assert shift["b"] == 1.0


# ----- core data -----------------------------------------------------------------
def test_core_normalise_percent_and_aliases():
    df = pd.DataFrame({"Depth": [2, 1], "CPOR": [20.0, 10.0], "KAIR": [100, 1]})
    c = core.normalise(df)
    assert list(c.columns) == ["DEPTH", "PHI", "K"]
    assert c["DEPTH"].tolist() == [1, 2]
    assert c["PHI"].tolist() == [0.1, 0.2]


def test_core_at_log_depths():
    v = core.at_log_depths([1.5, 10.0], [1, 2, 3], [10, 20, 30])
    assert v[0] == pytest.approx(15) and np.isnan(v[1])


def test_core_at_log_depths_does_not_bridge_blanked_samples():
    # A plug in a blanked (NaN) shale must not borrow the sands' values.
    v = core.at_log_depths([2.0, 2.4], [1, 2, 3], [100, np.nan, 100])
    assert np.isnan(v).all()


# ----- flow units ----------------------------------------------------------------
def test_winland_round_trip():
    phi = np.array([0.1, 0.2, 0.3])
    k = fu.winland_k(2.0, phi)
    assert np.allclose(fu.winland_r35(k, phi), 2.0)


def test_pore_classes():
    assert fu.pore_class([20, 5, 1, 0.2, 0.05]).tolist() == fu.CLASS_NAMES


def test_rqi_fzi():
    assert fu.rqi(100, 0.25) == pytest.approx(0.0314 * 20)
    assert fu.fzi(100, 0.25) == pytest.approx(0.0314 * 20 / (0.25 / 0.75))


def test_lorenz_coefficient_limits():
    assert fu.lorenz([10, 10, 10, 10], [0.2] * 4)["lc"] == pytest.approx(0.0, abs=1e-12)
    lc = fu.lorenz([1e4] + [1e-3] * 99, [0.2] * 100)["lc"]
    assert lc > 0.95


def test_stratigraphic_profile_ends_at_one():
    p = fu.stratigraphic_profile([3, 1, 2], [1, 10, 100], [0.1, 0.2, 0.3])
    assert p["storage"][0] == 0 and p["flow"][-1] == pytest.approx(1)
    assert p["depth"][1] == 1      # depth order


def test_units_merge_short_runs():
    cls = ["Macroport"] * 4 + ["Mesoport"] + ["Macroport"] * 3 + ["Microport"] * 4
    labels = fu.units_from_classes(np.arange(len(cls)), cls, min_samples=3)
    assert labels.tolist() == [1] * 8 + [2] * 4


def test_units_break_at_depth_gaps():
    # Two sands of the same class separated by a blanked shale stay apart.
    depth = np.concatenate([np.arange(0, 5.0), np.arange(20, 25.0)])
    labels = fu.units_from_classes(depth, ["Macroport"] * 10, min_samples=3)
    assert labels.tolist() == [1] * 5 + [2] * 5
    # A lone sample between gaps joins the unit above instead of standing alone.
    labels = fu.units_from_classes(np.append(depth, 40.0), ["Macroport"] * 11, min_samples=3)
    assert labels.tolist() == [1] * 5 + [2] * 6


def test_unit_table_shares_add_up():
    depth = np.arange(10.0)
    k = np.array([100] * 5 + [1] * 5, float)
    phi = np.array([0.25] * 5 + [0.15] * 5)
    t = fu.unit_table(depth, k, phi, [1] * 5 + [2] * 5)
    assert t["Storage %"].sum() == pytest.approx(100)
    assert t["Flow capacity %"].sum() == pytest.approx(100)
    assert t.loc[0, "Speed"] > 1 > t.loc[1, "Speed"]


# ----- the synthetic well end to end ---------------------------------------------
def test_synthetic_core_follows_its_winland_model():
    c = build_core()
    assert len(c) > 100
    _, _, t = build(with_truth=True)
    # Calibrated Timur should track core k far better than raw Timur.
    swi = perm.swi_from_sw(np.interp(c["DEPTH"], t["depth"], t["sw"]))
    k_timur = perm.permeability(c["PHI"], swi, "timur")
    cal = perm.calibrate(k_timur, c["K"])
    assert cal["rms_after"] < cal["rms_before"]
    assert cal["r2"] > 0.7


def test_true_permeability_is_winland():
    phi = np.array([0.2, 0.25])
    vsh = np.array([0.1, 0.3])
    r35 = fu.winland_r35(true_permeability(vsh, phi), phi)
    assert np.allclose(r35, 0.15 + 12 * (1 - vsh) ** 4)
