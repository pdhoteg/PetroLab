"""Machine learning on logs: samples across wells, splits, classes and curves."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from petrolab import Well
from petrolab.modules import ml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))


def _wells(n=4, seed=0):
    """Wells whose class follows GR and whose log10 k follows porosity"""
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        z = np.arange(1000.0, 1100.0, 0.5)
        gr = 60 + 50 * np.sin(z / (7 + k)) + rng.normal(0, 4, z.size)
        phi = 0.3 - 0.002 * gr + rng.normal(0, 0.005, z.size)
        w = Well(f"W{k + 1}", z)
        w.add_curve("GR", gr)
        w.add_curve("RHOZ" if k == 1 else "RHOB", 2.65 - 1.65 * phi)   # alias in one well
        w.add_curve("NPHI", phi + 0.002 * gr)
        w.add_curve("LITH", ml.to_classes(gr, [45, 80]))
        w.add_curve("K", 10 ** (25 * phi - 3))
        out.append(w)
    return out


def test_matching_samples_and_classes():
    wells = _wells()
    assert ml.kind_of("TNPH") == "nphi" and ml.match(wells[1], "RHOB") == "RHOZ"
    assert ml.common_curves(wells)[:3] == ["GR", "RHOB", "NPHI"]
    df = ml.samples(wells, ["GR", "RHOB", "NPHI"], "LITH",
                    intervals={"W1": (1010, 1020)})
    assert set(df["WELL"]) == {"W1", "W2", "W3", "W4"}
    assert df.loc[df.WELL == "W1", "DEPTH"].between(1010, 1020).all()
    assert list(ml.to_classes([10, 45, 46, 90, np.nan], [45, 80])[:4]) == [1, 1, 2, 3]


def test_splits_hold_out_what_they_say():
    df = ml.samples(_wells(), ["GR"], "LITH")
    (tr, te), = ml.split(df, "blind wells", blind=["W2"])
    assert set(df.WELL.iloc[te]) == {"W2"} and "W2" not in set(df.WELL.iloc[tr])
    (tr, te), = ml.split(df, "depth block", test_size=0.25)
    for w, g in df.iloc[te].groupby("WELL"):
        assert g.DEPTH.min() > df.iloc[tr].query("WELL == @w").DEPTH.max()
    assert len(ml.split(df, "leave one well out")) == 4


def test_classifier_validates_and_applies():
    wells = _wells()
    feats = ["GR", "RHOB", "NPHI"]
    df = ml.samples(wells, feats, "LITH")
    res = ml.validate(df, feats, "classify", "leave one well out", n_estimators=60)
    assert res["scores"]["accuracy"] > 0.9 and set(res["per_well"]) == {"W1", "W2", "W3", "W4"}
    assert res["confusion"].sum() == len(df)
    res = ml.validate(df, feats, "classify", "random", n_estimators=60)
    assert res["importance"].loc["GR", "permutation"] > 0
    model = ml.fit(df, feats, "classify", n_estimators=60)
    blind = _wells(1, seed=7)[0]
    pred, conf = model.apply(blind, top=1020)
    assert np.isnan(pred[blind.depth < 1020]).all()
    ok = np.isfinite(pred)
    assert np.mean(pred[ok] == blind["LITH"][ok]) > 0.9 and np.nanmin(conf) > 0.3


def test_regressors_on_log_permeability():
    wells = _wells()
    feats = ["GR", "RHOB", "NPHI"]
    df = ml.samples(wells, feats, "K")
    assert ml.wants_log(df.TARGET) and not ml.wants_log(df.GR)
    for alg in ml.REGRESSORS:
        res = ml.validate(df, feats, "regress", "blind wells", blind=["W3"], algorithm=alg,
                          log_target=True, permutation=False, ensemble=2)
        assert res["scores"]["R² (log10)"] > 0.8, alg
        pred, conf = res["model"].apply(wells[2])
        assert conf is None and np.nanmin(pred) > 0


def test_core_targets_and_tuning():
    from make_synthetic import build, build_core
    w, _ = build()
    w.core = build_core()
    feats = ["GR", "RHOB", "NPHI", "DT"]
    df = ml.samples([w], feats, None, core_column="K")
    assert len(df) > 100 and df.DEPTH.isin(w.core.DEPTH).all()
    res = ml.validate(df, feats, "regress", "random", algorithm="gradient boosting",
                      log_target=True)
    assert res["scores"]["R² (log10)"] > 0.8
    t = ml.tune(df, feats, "regress", {"max_depth": [2, 3], "n_estimators": [100]},
                algorithm="gradient boosting", log_target=True)
    assert len(t) == 2 and t.score.iloc[0] >= t.score.iloc[1]


def test_redundant_logs_and_mode_filter():
    rng = np.random.default_rng(1)
    a = rng.normal(size=200)
    df = pd.DataFrame({"A": a, "B": a + rng.normal(0, 0.01, 200), "C": rng.normal(size=200),
                       "TARGET": a + 0.5 * rng.normal(size=200)})
    assert ml.redundant(df, ["A", "B", "C"]) in (["A"], ["B"])
    c = np.array([1, 1, 2, 1, 1, np.nan, 3, 3, 3])
    f = ml.mode_filter(c, 3)
    assert f[2] == 1 and np.isnan(f[5]) and (f[6:] == 3).all()
