"""TOC and brittleness, GR motifs, seismic and AVO, pore pressure, NMR and
wells from SedArch models."""
import sys
from pathlib import Path

import numpy as np
import pytest

from petrolab.modules import elastic, motifs, nmr, pressure, seismic, toc

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import make_synthetic as ms  # noqa: E402

EXAMPLES = Path(__file__).parents[1] / "examples"


@pytest.fixture(scope="module")
def deep():
    return ms.build_deep(with_truth=True)


# ----- elastic --------------------------------------------------------------------
def test_moduli_round_trip_and_poisson():
    vp, vs, rho = 3000.0, 1500.0, 2.3
    m = elastic.moduli(vp, vs, rho)
    vp2, vs2 = elastic.velocities(m["K"], m["MU"], rho)
    assert (vp2, vs2) == pytest.approx((vp, vs))
    assert m["NU"] == pytest.approx(1 / 3)                  # Vp/Vs = 2
    assert m["E"] == pytest.approx(2 * m["MU"] * (1 + m["NU"]))


def test_gassmann_round_trip_and_gas_effect():
    vp, vs, rho, phi = 3500.0, 2000.0, 2.30, 0.25
    k_min = elastic.MINERALS["Quartz"][0]
    brine, gas = (2.6, 1.03), (0.06, 0.2)
    vp_g, vs_g, rho_g = elastic.fluid_substitute(vp, vs, rho, phi, k_min, brine, gas)
    assert vp_g < vp and rho_g == pytest.approx(rho + phi * (0.2 - 1.03))
    assert vs_g > vs                                         # lighter rock, same shear modulus
    back = elastic.fluid_substitute(vp_g, vs_g, rho_g, phi, k_min, gas, brine)
    assert back == pytest.approx((vp, vs, rho), rel=1e-9)


def test_brittleness_bounds():
    b, _, _ = elastic.brittleness_rickman([10, 40], [0.35, 0.15], (10, 40), (0.15, 0.35))
    assert b == pytest.approx([0, 1])
    assert elastic.brittleness_mineral(0.6, 0.4) == pytest.approx(0.6)


# ----- TOC ------------------------------------------------------------------------
def test_passey_inverts_its_forward_model():
    lom, toc_true = 10.0, np.array([1.0, 3.0, 6.0])
    dlogr = toc_true / 10 ** (2.297 - 0.1688 * lom)
    rt = 2.0 * 10 ** (0.5 * dlogr)
    dt = 90 + 0.5 * dlogr * toc.DT_PER_DECADE
    d = toc.delta_log_r(rt, dt, 2.0, 90.0)
    assert d == pytest.approx(dlogr)
    assert toc.toc_passey(d, lom) == pytest.approx(toc_true)
    assert toc.lom_from_toc(d, toc_true) == pytest.approx(lom)


def test_density_toc_inverts_kerogen_volume():
    rho_base, tocs = 2.45, np.array([1.0, 4.0, 8.0])
    # forward: solve V from TOC (see make_synthetic)
    v = tocs * 1.2 * rho_base / (100 * 1.25 + tocs * 1.2 * (rho_base - 1.25))
    rho = rho_base - v * (rho_base - 1.25)
    assert toc.toc_density(rho, rho_base) == pytest.approx(tocs)


def test_toc_on_synth2(deep):
    w, t = deep
    z = w.depth
    sr = (z >= ms.SR_TOP) & (z <= ms.SR_BASE)
    shale = (w["GR"] > 100) & (z > 2200) & (z < 2290)
    bl = toc.baselines(w["RT"], w["DT"], w["RHOB"], shale)
    est = toc.toc_passey(toc.delta_log_r(w["RT"], w["DT"], bl["rt"], bl["dt"]), ms.SR_LOM)
    assert np.mean(est[sr]) == pytest.approx(np.mean(t["toc"][sr]), abs=0.8)
    assert np.mean(est[shale]) == pytest.approx(0, abs=0.2)
    dens = toc.toc_density(w["RHOB"], bl["rhob"])
    assert np.mean(dens[sr]) == pytest.approx(np.mean(t["toc"][sr]), abs=0.6)


# ----- GR motifs -----------------------------------------------------------------
@pytest.mark.parametrize("which", ["SYNTH-1", "SYNTH-2"])
def test_motifs_recover_the_built_shapes(which):
    if which == "SYNTH-1":
        w, _ = ms.build()
        sands, n = [(a, b, k) for a, b, k in [(1620, 1638, "funnel"), (1652, 1668, "cylinder"),
                    (1685, 1697, "bell"), (1712, 1735, "cylinder"), (1742, 1760, "funnel"),
                    (1775, 1788, "cylinder")]], 7
    else:
        w = ms.build_deep()
        sands, n = ms.DEEP_SANDS, 5
    gr = w["GR"]
    b = motifs.analyse(w.depth, gr, np.percentile(gr, 3), np.percentile(gr, 90), 0.5, 4.0, n)
    assert len(b) == len(sands)
    assert [s.capitalize() for _, _, s in sands] == list(b["SHAPE"])
    for (top, base, _), (_, r) in zip(sands, b.iterrows()):
        # the shaly end of a bell or funnel can fall above the sand cutoff
        assert top - 3 <= r["TOP"] <= top + 0.25 * (base - top)
        assert base - 0.25 * (base - top) <= r["BASE"] <= base + 3


def test_stacking_patterns():
    import pandas as pd
    base_up = pd.DataFrame({"TOP": [100, 80, 60, 40], "THICKNESS": [4, 6, 8, 10],
                            "MEAN_IGR": [0.4, 0.3, 0.2, 0.1]})       # top 40 is youngest
    assert motifs.stacking(base_up)["PATTERN"].startswith("Progradational")
    rev = base_up.assign(THICKNESS=[10, 8, 6, 4], MEAN_IGR=[0.1, 0.2, 0.3, 0.4])
    assert motifs.stacking(rev)["PATTERN"].startswith("Retrogradational")


# ----- seismic and AVO -----------------------------------------------------------
def test_zoeppritz_normal_incidence_and_small_contrast():
    u, l_ = (2400.0, 1100.0, 2.30), (2200.0, 1300.0, 2.05)
    z1, z2 = u[0] * u[2], l_[0] * l_[2]
    assert seismic.zoeppritz(*u, *l_, 0)[0] == pytest.approx((z2 - z1) / (z2 + z1), abs=1e-9)
    th = np.array([5, 15, 25])
    weak = (2400.0, 1100.0, 2.30), (2450.0, 1130.0, 2.32)
    assert seismic.zoeppritz(*weak[0], *weak[1], th) == \
        pytest.approx(seismic.aki_richards(*weak[0], *weak[1], th), abs=1e-3)
    assert seismic.shuey(*u, *l_, th, 3) == pytest.approx(seismic.aki_richards(*u, *l_, th),
                                                            abs=2e-3)


def test_wavelets_and_convolution():
    t, w = seismic.ricker(30, 0.001)
    assert w[np.argmin(np.abs(t))] == pytest.approx(1.0)
    _, o = seismic.ormsby(5, 10, 40, 60)
    assert np.max(o) == pytest.approx(1.0)
    rc = np.zeros(101)
    rc[50] = 0.1
    s = seismic.synthetic(rc, w)
    assert np.argmax(s) == 50 and s[50] == pytest.approx(0.1)


def test_time_depth_and_resampling():
    z = np.arange(1000.0, 2000.0, 0.5)
    dt = np.full_like(z, 100.0)                  # 3048 m/s
    t = seismic.twt(z, dt, v_above=2000.0)
    assert t[0] == pytest.approx(1.0)
    assert t[-1] - t[0] == pytest.approx(2 * (z[-1] - z[0]) / 3048.0)
    tt, v = seismic.to_time(t, np.full_like(z, 7.0), 0.002)
    assert np.allclose(v, 7.0) and np.allclose(np.diff(tt), 0.002)


def test_gas_sand_is_class_three(deep):
    w, _ = deep
    vp, vs = elastic.velocity(w["DT"]), elastic.velocity(w["DTS"])
    up, lo = seismic.interface(w.depth, vp, vs, w["RHOB"], ms.GAS_SAND[0], 8)
    a, b, _ = seismic.shuey_terms(*up, *lo)
    assert seismic.avo_class(a, b) == "III"
    assert [seismic.avo_class(*x) for x in [(0.05, -0.1), (0.01, -0.1), (-0.01, -0.1),
                                            (-0.05, -0.1), (-0.05, 0.05)]] == \
        ["I", "IIp", "II", "III", "IV"]


# ----- pore pressure -------------------------------------------------------------
def test_pressure_units():
    assert pressure.emw(pressure.hydrostatic(2000.0), 2000.0) == pytest.approx(1.03)
    assert pressure.from_emw(1.5, 1000.0) == pytest.approx(14.71, abs=0.01)
    assert pressure.frac_eaton(10.0, 20.0, 0.25) == pytest.approx(10 + 10 / 3)


def test_bowers_round_trip():
    sig = np.array([5.0, 20.0, 40.0])
    dt = pressure.bowers_velocity(sig, 12.0, 0.75)
    assert pressure.bowers_stress(dt, 12.0, 0.75) == pytest.approx(sig)
    a, b = pressure.fit_bowers(sig, dt)
    assert (a, b) == pytest.approx((12.0, 0.75))
    # unloading: lower stress than the virgin curve for the same velocity
    s_u = pressure.bowers_stress(dt, 12.0, 0.75, u=3.0, dt_max=dt[2] * 0.95)
    assert np.all(s_u <= pressure.bowers_stress(dt, 12.0, 0.75) + 1e-9)


def test_pore_pressure_on_synth2(deep):
    w, t = deep
    z = w.depth
    sv = pressure.overburden(z, w["RHOB"], rho_mudline=1.8)
    assert np.max(np.abs(sv / t["sv"] - 1)) < 0.02
    ph = pressure.hydrostatic(z)
    shale = (w["GR"] > 100) & ~((z >= ms.SR_TOP - 5) & (z <= ms.SR_BASE + 5))
    dts = pressure.shale_points(w["DT"], z, shale, 10)
    normal = np.isfinite(dts) & (z < 2800)
    a, b = pressure.fit_bowers((sv - ph)[normal], dts[normal])
    pb = pressure.bowers(sv, dts, a, b)
    dt0, c = pressure.fit_sonic_nct(z[normal], dts[normal])
    pe = pressure.eaton_sonic(sv, ph, dts, pressure.sonic_nct(z, dt0, c))
    deep_shale = np.isfinite(dts) & (z > 3000)
    assert np.mean(np.abs(pb - t["pp"])[deep_shale]) < 1.0
    assert np.mean(np.abs(pe - t["pp"])[deep_shale]) < 1.5
    assert np.mean(pressure.emw(t["pp"], z)[deep_shale]) > 1.15        # really overpressured


# ----- NMR -----------------------------------------------------------------------
def test_nmr_porosity_and_sdr_in_water_zone():
    phi, vsh, k = np.array([0.25, 0.20]), np.array([0.05, 0.2]), np.array([300.0, 20.0])
    sim = nmr.simulate(phi, vsh, None, k, hc="none")
    lg = nmr.logs(sim["dist"], sim["t2"])
    assert lg["MPHIE"] == pytest.approx(100 * phi, rel=0.02)
    assert lg["MPHI"] == pytest.approx(100 * (phi + 0.10 * vsh), rel=0.02)
    assert lg["MCBW"] == pytest.approx(100 * vsh * 0.10, rel=0.2)   # a tail spills past 3 ms
    assert lg["KSDR"] == pytest.approx(k, rel=0.1)


def test_nmr_hydrocarbon_and_wait_time():
    sim = nmr.simulate([0.25], [0.0], [0.3], [300.0], hc="oil", t2_hc=1400.0, hi_hc=1.0)
    assert sim["hc"].sum() == pytest.approx(0.7 * 25, rel=1e-6)
    assert sim["water"].sum() == pytest.approx(0.3 * 25, rel=1e-6)
    short = nmr.simulate([0.25], [0.0], [0.3], [300.0], hc="oil", t2_hc=1400.0, tw=1000.0)
    assert short["hc"].sum() < 0.6 * sim["hc"].sum()


def test_nmr_inversion_recovers_logs():
    sim = nmr.simulate(np.array([0.25, 0.08]), np.array([0.05, 0.8]), None,
                       np.array([300.0, 0.05]), hc="none")
    _, e = nmr.echoes(sim["dist"], sim["t2"], noise=0.3, seed=1)
    inv = nmr.invert(e, sim["t2"])
    a, b = nmr.logs(sim["dist"], sim["t2"]), nmr.logs(inv, sim["t2"])
    assert b["MPHI"] == pytest.approx(a["MPHI"], abs=1.5)
    assert b["MBVI"][1] > b["MFFI"][1]                       # shale: mostly bound
    assert b["T2LM"][0] == pytest.approx(a["T2LM"][0], rel=0.3)


# ----- SedArch_v1 results and SedArchPostPro_v1 wells ----------------------------------
def _tiny_result(sa):
    """3 x 2 nodes, 4 steps, 2 sediment types; erosion in step 3 at node (0, 0),
    tectonics, compaction shift and rockprops-style POR and TOC"""
    n, nx, ny = 4, 3, 2
    base = np.full((nx, ny), -100.0)
    surf = np.stack([base, base + 10, base + 25, base + 30])
    surf[3, 0, 0] = -80.0                                    # cuts into the step-2 layer
    sed1 = np.stack([np.full((nx, ny), v) for v in (0.5, 1.0, 0.2, 0.6)])
    tect = np.zeros((n, nx, ny))
    tect[-1] = -500.0                                        # subsided 500 m by the end
    shift = np.zeros((n, nx, ny))
    shift[1] = 2.0                                           # the step-1 surface sank 2 m
    maps = {"SED1": sed1, "SED2": 1 - sed1, "TECTONICS": tect,
            "POR": np.stack([np.full((nx, ny), v) for v in (0.0, 0.30, 0.20, 0.35)]),
            "TOC_MAP": np.stack([np.full((nx, ny), v) for v in (0.0, 0.0, 5.0, 0.0)])}
    return sa.Result(np.array([0.0, 10, 20, 30]), np.array([0.0, 0, -5, 0]), surf, maps,
                     "tiny", np.array([0.5, 0.01]), 100.0, 1000.0, 2000.0, 0.0,
                     {"HORIZON_SHIFT": shift})


def test_sedarch_gridb_and_grid_round_trip(tmp_path):
    from petrolab.modules import sedarch as sa
    r = _tiny_result(sa)
    sa.write_gridb(r, tmp_path / "t.gridb")
    b = sa.read_result(tmp_path / "t.gridb")
    assert (b.nsteps, b.nx, b.ny, b.sed_names) == (4, 3, 2, ["SED1", "SED2"])
    assert (b.cellside, b.x0, b.y0, b.title) == (100.0, 1000.0, 2000.0, "tiny")
    assert b.diameters == pytest.approx([0.5, 0.01])
    assert b.surface == pytest.approx(r.surface) and b.maps["POR"] == pytest.approx(r.maps["POR"])
    # the same model as a text result (ny rows of nx values, south row first)
    lines = ['TITLE = "tiny"', "SED_DIAMETERS = 0.5 0.01", "CELLSIDE = 100",
             "XORIGIN = 1000", "YORIGIN = 2000", "ROTATION = 0"]
    for k in range(4):
        lines += ["", f"TIME = {r.time[k]:g}", f"SEALEVEL = {r.sealevel[k]:g}",
                  "BATHYMETRY =" if k == 0 else f"SURFACE_P{r.time[k]:g} ="]
        lines += [" ".join(f"{v:g}" for v in row) for row in r.surface[k].T]
        for m in ("SED1", "SED2", "TECTONICS", "POR", "TOC_MAP"):
            lines += [f"{m} ="] + [" ".join(f"{v:g}" for v in row) for row in r.maps[m][k].T]
    lines += ["HORIZON_SHIFT ="]
    for k in range(4):
        lines += [" ".join(f"{v:g}" for v in row) for row in r.volumes["HORIZON_SHIFT"][k].T] + [""]
    (tmp_path / "t.grid").write_text("\n".join(lines))
    t = sa.read_result(tmp_path / "t.grid")
    assert t.surface == pytest.approx(r.surface) and t.maps["SED1"] == pytest.approx(r.maps["SED1"])
    assert t.volumes["HORIZON_SHIFT"] == pytest.approx(r.volumes["HORIZON_SHIFT"])
    assert t.horizons() == pytest.approx(b.horizons())


def test_sedarch_horizons_erosion_tectonics_and_shift():
    from petrolab.modules import sedarch as sa
    r = _tiny_result(sa)
    h = r.horizons()
    assert h[:, 1, 1] == pytest.approx([-600, -592, -575, -570])     # +tectonics, step 1 -2 m
    assert h[:, 0, 0] == pytest.approx([-600, -592, -580, -580])     # cut by the eroded top
    lay = sa.layers_at_node(r, 0, 0)
    assert lay.table()["THICKNESS"].tolist() == pytest.approx([12.0, 8.0])   # step 3 left none
    x, y = r.to_world(1.5, 0.5)                                       # between four nodes
    assert sa.layers_at(r, float(x), float(y)).thickness == pytest.approx(30.0)
    with pytest.raises(sa.SedArchError):
        sa.layers_at(r, 0.0, 0.0)


def test_sedarch_well_uses_rockprops_porosity_and_toc():
    from petrolab.modules import sedarch as sa
    r = _tiny_result(sa)
    lith = sa.default_lithologies(r.sed_names, r.diameters)
    assert lith == {"SED1": "Quartz", "SED2": "Shale"}
    w = sa.make_well(sa.layers_at_node(r, 1, 1), lith, 0.5, burial=0.0, noise=False, basement=0)
    d = w.depth
    top, mid, low = d < 5, (d > 5.5) & (d < 21.5), d > 22.5         # steps 3, 2, 1: 5, 17, 8 m
    assert np.nanmean(w["PHIT_TRUE"][top]) == pytest.approx(0.35, abs=0.01)
    assert np.nanmean(w["PHIT_TRUE"][mid]) == pytest.approx(0.20, abs=0.01)
    assert np.nanmean(w["F_SED1"][mid]) == pytest.approx(0.2, abs=0.01)
    assert np.nanmean(w["TOC_TRUE"][mid]) == pytest.approx(5.0, abs=0.01)
    assert np.nanmean(w["VKER_TRUE"][mid]) > 0.05                   # kerogen in the solids
    r.maps["TOC_MAP"][:] = 0.0
    w0 = sa.make_well(sa.layers_at_node(r, 1, 1), lith, 0.5, burial=0.0, noise=False, basement=0)
    assert np.nanmean(w["RHOB"][mid]) < np.nanmean(w0["RHOB"][mid]) - 0.05   # organic: lighter
    assert np.nanmean(w["GR"][mid]) > np.nanmean(w0["GR"][mid]) + 20         # and hotter
    assert np.nanmean(w["PHIT_TRUE"][low]) == pytest.approx(0.30, abs=0.01)
    assert np.all(np.isnan(w["TOC_TRUE"][top]) | (w["TOC_TRUE"][top] == 0))


def test_sedarch_example_and_postpro_wells():
    from petrolab.modules import sedarch as sa
    r = sa.read_result(EXAMPLES / "sedarch_dispersion.gridb")
    assert (r.nsteps, r.nx, r.ny, r.sed_names) == (101, 61, 41, ["SED1", "SED2", "SED3", "SED4"])
    lith = sa.default_lithologies(r.sed_names, r.diameters)
    assert lith["SED4"] == "Shale" and lith["SED1"] == "Quartz"
    wells = sa.read_wells_xyz(EXAMPLES / "sedarch_dispersion_wells.xyz")
    assert sorted(wells) == [1, 2]
    for w in wells.values():                       # PostPro's wells tool samples the same way
        lay = sa.layers_at(r, w["x"], w["y"])
        for s in r.sed_names:
            assert lay.maps[s] == pytest.approx(w["maps"][s][:r.nsteps], abs=1e-5)
    lay = sa.layers_at(r, wells[2]["x"], wells[2]["y"])
    col = sa.column(lay, 0.1, basement=0)
    f = col[[f"F_{s}" for s in r.sed_names]].to_numpy()
    tab = lay.table()                              # sediment volumes are kept by the sampling
    want = (tab[r.sed_names].to_numpy() * tab["THICKNESS"].to_numpy()[:, None]).sum(axis=0)
    assert (np.nan_to_num(f) * 0.1).sum(axis=0) == pytest.approx(want, rel=0.02, abs=0.05)
    w0 = sa.make_well(lay, lith, 0.25, burial=0.0, noise=False, compaction=False)
    w1 = sa.make_well(lay, lith, 0.25, burial=2500.0, noise=False)
    assert w1.depth[0] > 2500 and w1.depth.size < w0.depth.size       # buried and compacted
    assert np.nanmean(w1["PHIT_TRUE"]) < np.nanmean(w0["PHIT_TRUE"])
    vsh = w1["VSH_TRUE"]
    assert np.nanmean(w1["GR"][vsh > 0.7]) > np.nanmean(w1["GR"][vsh < 0.2]) + 50
    xw = sa.make_well(sa.layers_from_xyz(wells[1]), lith, 0.25, 1000.0)
    assert xw.find("gr") == "GR" and "F_SED1" in xw


def test_sedarch_source_rock_rockprops_example():
    from petrolab.modules import sedarch as sa
    r = sa.read_result(EXAMPLES / "sedarch_source_rock_rockprops.gridb")
    assert (r.nsteps, r.nx, r.ny) == (51, 140, 11)
    assert {"POR", "PERMH", "PERMV", "TOC_MAP", "OXYGEN_MAP"} <= set(r.maps)
    lith = sa.default_lithologies(r.sed_names, r.diameters)
    toc = {}
    for name, x in (("shelf", 4000.0), ("basin", 9000.0), ("open", 14800.0)):
        lay = sa.layers_at(r, x, 5000.0)
        w0 = sa.make_well(lay, lith, 0.25, burial=0.0, noise=False, compaction=False)
        ok = np.isfinite(w0["AGE"])
        # uncompacted, the well's porosity is rockprops' POR (thickness-weighted)
        tab = lay.table()
        por = (tab["POR"] * tab["THICKNESS"]).sum() / tab["THICKNESS"].sum()
        assert np.mean(w0["PHIT_TRUE"][ok]) == pytest.approx(por, abs=0.01)
        w = sa.make_well(lay, lith, 0.25, burial=2500.0, noise=False)
        ok = np.isfinite(w["AGE"])
        assert np.isfinite(w["F_SED1"][ok]).all()          # no gap at the compacted base
        toc[name] = np.mean(w["TOC_TRUE"][ok])
    assert toc["basin"] > 5 > toc["shelf"] > 1 > toc["open"]    # anoxic basin is the source rock
