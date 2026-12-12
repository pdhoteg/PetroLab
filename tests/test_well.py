import io

import numpy as np
import pytest

from petrolab import Well
from petrolab.las import read_las

WRAPPED = """~VERSION INFORMATION
 VERS.   2.0 :
 WRAP.   YES :
~WELL INFORMATION
 NULL.   -999.25 : NULL
 WELL.   TEST-1 : WELL NAME
~CURVE INFORMATION
 DEPT.M     : Depth
 GR  .GAPI  : Gamma ray
 RHOB.G/CC  : Density
~A
 1000.0
   50.0  2.40
 1000.5
 -999.25 2.45
"""


def test_read_wrapped_las_with_nulls():
    las = read_las(WRAPPED)
    assert [c[0] for c in las["curves"]] == ["DEPT", "GR", "RHOB"]
    assert las["data"].shape == (2, 3)
    assert np.isnan(las["data"][1, 1])
    well = Well.from_las(io.StringIO(WRAPPED))
    assert well.name == "TEST-1"
    assert well.find("gr") == "GR"
    assert well.find("rhob") == "RHOB"
    assert well.find("rt") is None


def test_las_round_trip(tmp_path):
    depth = np.arange(100.0, 101.0, 0.25)
    w = Well("RT", depth)
    w.add_curve("GR", [10, 20, np.nan, 40], "gAPI")
    w.add_curve("VSH", [0, 0.1, 0.2, 0.3], "v/v", source="vsh")
    path = tmp_path / "rt.las"
    w.to_las(path)
    back = Well.from_las(path)
    assert back.name == "RT"
    assert np.allclose(back.depth, depth)
    assert np.isnan(back["GR"][2])
    assert np.allclose(back["VSH"], w["VSH"])


def test_csv_round_trip(tmp_path):
    w = Well("C", np.array([1.0, 2.0]))
    w.add_curve("GR", [5, 6])
    p = tmp_path / "w.csv"
    w.to_csv(p)
    back = Well.from_csv(p)
    assert np.allclose(back.depth, [1, 2])
    assert np.allclose(back["GR"], [5, 6])


def test_add_curve_checks_length():
    w = Well("X", np.arange(3.0))
    with pytest.raises(ValueError):
        w.add_curve("GR", [1, 2])
