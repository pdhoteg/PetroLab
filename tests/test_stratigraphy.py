"""Stratigraphy in space and time: Barrell plot, Wheeler diagram, sections."""
from pathlib import Path

import numpy as np
import pytest

from petrolab.modules import stratigraphy as sg

EXAMPLES = Path(__file__).parents[1] / "examples"
D, E, V, S = sg.DEPOSITION, sg.EROSION, sg.VACUITY, sg.STASIS


def test_smooth_holds_small_moves():
    z = [0.0, 0.2, 0.4, 1.0, 1.1, 0.3]
    assert sg.smooth(z, 0.5).tolist() == [0.0, 0.0, 0.0, 1.0, 1.0, 0.3]


def test_classes_and_preserved_column():
    # rise, rise, hold, cut half a unit, rise again
    b = sg.barrell([0.0, 1.0, 2.0, 2.0, 1.5, 3.0], np.arange(6.0))
    assert b["codes"].tolist() == [D, D, S, E, D]
    assert b["strat"].tolist() == [0.0, 1.0, 1.5, 1.5, 1.5, 3.0]
    assert b["fractions"] == pytest.approx(
        {"deposition": 0.6, "erosion": 0.2, "vacuity": 0.0, "stasis": 0.2})
    assert [r[2] for r in b["column"]] == [1, 2, 5]           # step 2 kept only in part
    assert b["wheeler"].tolist() == [1.0, 0.5, 0.0, -0.5, 1.5]


def test_vacuity_is_deposition_removed_later():
    codes, wheeler = sg.classify([0.0, 1.0, 2.0, 0.5, 0.5, 1.0])
    assert codes.tolist() == [D, V, E, S, D]
    assert wheeler.tolist() == [0.5, 0.0, -1.5, 0.0, 0.5]
    f = sg.fractions(codes, [0, 1, 2, 3, 4, 10.0])              # the last step is long
    assert f["deposition"] == pytest.approx(0.7) and f["vacuity"] == pytest.approx(0.1)


def test_resolution_turns_noise_into_stasis():
    z = [0.0, 0.05, 0.0, 0.05, 1.0]
    assert sg.classify(z, 0.0)[0].tolist() == [V, E, D, D]
    assert sg.classify(z, 0.2)[0].tolist() == [S, S, S, D]


def test_facies_by_water_depth():
    z = np.array([[5.0, -10.0, -150.0]])
    assert sg.facies(z, [0.0], 100.0).tolist() == [[0, 1, 2]]
    assert sg.facies(z, [0.0], 100.0, topset_depth=20.0).tolist() == [[0, 0, 2]]


def test_section_image_and_erosion_surfaces():
    # two columns, three surfaces; the third cuts into the second in column 1
    s = np.array([[0.0, 0.0], [2.0, 2.0], [3.0, 1.0]])
    h = sg.eroded(s)
    assert h[:, 1].tolist() == [0.0, 1.0, 1.0]
    img = sg.section_image(h, np.array([[10.0, 10.0], [20.0, 20.0]]), np.array([-0.5, 0.5, 1.5, 2.5, 3.5]))
    assert np.isnan(img[[0, 4], :]).all()
    assert img[1:4, 0].tolist() == [10.0, 10.0, 20.0]
    assert img[1, 1] == 10.0 and np.isnan(img[2:, 1]).all()      # layer 2 eroded away
    cut = sg.erosion_surfaces(s)
    assert cut.tolist() == [[False, False], [False, True], [False, False]]


def test_sedarch_models_add_up():
    from petrolab.modules import sedarch as sa
    for name in ("sedarch_dispersion.gridb", "sedarch_source_rock_rockprops.gridb"):
        r = sa.read_result(EXAMPLES / name)
        s = r.surfaces()
        assert sa.eroded(s) == pytest.approx(r.horizons())
        f = sg.fractions(sg.classify(s, 0.01)[0], r.time)
        assert sum(f.values()) == pytest.approx(np.ones((r.nx, r.ny)))
        # at full resolution preserved deposition adds up to the preserved thickness
        wheeler = sg.classify(s)[1]
        assert np.where(wheeler > 0, wheeler, 0).sum(axis=0) == pytest.approx(r.thickness(), abs=1e-3)
    fa = sg.facies(r.surface, r.sealevel, 100.0)               # source rock: no topset, deep basin
    assert (fa[1:] != 0).all() and (fa[1:] == 2).mean() > 0.5
