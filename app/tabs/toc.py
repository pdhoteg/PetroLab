"""TOC (Passey delta log R, density) and brittleness tab."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from petrolab.modules import elastic, toc
from ui import curve_select, layout, picked, save_curve


def render(well, zmask, top, base, set_well):
    st.subheader("Total organic carbon and brittleness")
    left, right = st.columns([1, 2.8])
    d = well.depth
    with left:
        rt_n = curve_select(well, "Resistivity", "rt", "toc_rt")
        dt_n = curve_select(well, "Sonic (us/ft)", "dt", "toc_dt")
        rho_n = picked(curve_select(well, "Density", "rhob", "toc_rho", optional=True))
        gr_n = picked(curve_select(well, "Gamma ray (to flag shale)", "gr", "toc_gr", optional=True))
        if rt_n is None or dt_n is None:
            return
        gr = well[gr_n] if gr_n else None
        gr_cut = st.number_input("Shale: GR above", value=float(np.nanpercentile(gr[zmask], 55))
                                 if gr is not None else 0.0, key="toc_grcut") if gr_n else None
        shale = (gr > gr_cut) if gr_n else np.ones(d.shape, bool)
        mode = st.radio("Baseline", ["Shale trend", "Interval"], horizontal=True, key="toc_mode",
                        help="Passey's curves are aligned in organic-lean shale. A trend follows "
                             "compaction down the zone; an interval uses the medians over a "
                             "shale you choose.")
        if mode == "Interval":
            c1, c2 = st.columns(2)
            zt = c1.number_input("Baseline top", value=float(d[zmask][0]), key="toc_bt")
            zb = c2.number_input("Baseline base", value=float(d[zmask][0] + 20), key="toc_bb")
            bm = shale & (d >= zt) & (d <= zb)
            if bm.sum() < 3:
                st.warning("Too few shale samples in the baseline interval.")
                return
            b = toc.baselines(well[rt_n], well[dt_n], well[rho_n] if rho_n else None, bm)
            rt_b, dt_b = np.full(d.shape, b["rt"]), np.full(d.shape, b["dt"])
            rho_b = np.full(d.shape, b["rhob"]) if rho_n else None
        else:
            out = toc.trend_baselines(d, well[rt_n], well[dt_n], well[rho_n] if rho_n else None,
                                      shale & zmask)
            rt_b, dt_b = out[0], out[1]
            rho_b = out[2] if rho_n else None
        lom = st.slider("Maturity LOM", 6.0, 14.0, 10.0, 0.1, key="toc_lom",
                        help="Level of organic maturity: about 7 at the onset of oil "
                             "generation, about 12 at its end.")
        bg = st.number_input("Background TOC (wt %)", 0.0, 3.0, 0.0, 0.1, key="toc_bg")
        if rho_n:
            c1, c2 = st.columns(2)
            rho_k = c1.number_input("Kerogen density", 0.9, 1.8, 1.25, 0.05, key="toc_rk")
            kfac = c2.number_input("Kerogen / TOC", 1.0, 1.6, 1.2, 0.05, key="toc_kf")
    dlogr = toc.delta_log_r(well[rt_n], well[dt_n], rt_b, dt_b)
    t_p = np.clip(toc.toc_passey(dlogr, lom, bg), 0, None)
    t_d = toc.toc_density(well[rho_n], rho_b, rho_k, kfac) if rho_n else None
    # ----- brittleness
    with left:
        st.markdown("**Brittleness**")
        dts_n = picked(curve_select(well, "Shear sonic", "dts", "toc_dts", optional=True))
        vsh_n = picked(curve_select(well, "Shale volume (for a Vs estimate)", "vsh", "toc_vsh",
                                    optional=True))
    vp = elastic.velocity(well[dt_n])
    if dts_n:
        vs, vs_src = elastic.velocity(well[dts_n]), dts_n
    else:
        vs = elastic.vs_estimate(vp, vsh=well[vsh_n] if vsh_n else None)
        vs_src = "Greenberg–Castagna (by Vsh)" if vsh_n else "Castagna mudrock line"
    rho = well[rho_n] if rho_n else np.full(d.shape, 2.4)
    mod = elastic.moduli(vp, vs, rho)
    with left:
        e_rng = tuple(np.nanpercentile(mod["E"][zmask], [2, 98]))
        n_rng = tuple(np.nanpercentile(mod["NU"][zmask], [2, 98]))
        c1, c2 = st.columns(2)
        e_lo = c1.number_input("E ductile (GPa)", value=round(float(e_rng[0]), 1), key="toc_elo")
        e_hi = c2.number_input("E brittle (GPa)", value=round(float(e_rng[1]), 1), key="toc_ehi")
        n_hi = c1.number_input("ν ductile", value=round(float(n_rng[1]), 3), key="toc_nhi")
        n_lo = c2.number_input("ν brittle", value=round(float(n_rng[0]), 3), key="toc_nlo")
        st.caption(f"Vs from {vs_src}. Moduli are dynamic (from sonic).")
        minerals = [n for n in well.names if n.startswith("V_")]
        mb = None
        if minerals:
            with st.expander("Mineral brittleness (from multimineral volumes)"):
                pick = {k: st.selectbox(k, ["(none)"] + minerals, key=f"toc_m_{k}",
                                        index=1 + minerals.index(f"V_{k.upper()}")
                                        if f"V_{k.upper()}" in minerals else 0)
                        for k in ("Quartz", "Calcite", "Dolomite", "Shale")}
                if picked(pick["Quartz"]) and picked(pick["Shale"]):
                    g = lambda k: well[pick[k]] if picked(pick[k]) else 0.0   # noqa: E731
                    mb = elastic.brittleness_mineral(g("Quartz"), g("Shale"), g("Calcite"),
                                                     g("Dolomite"))
    brit, _, _ = elastic.brittleness_rickman(mod["E"], mod["NU"], (e_lo, e_hi), (n_lo, n_hi))
    m = zmask
    with right:
        fig = make_subplots(rows=1, cols=5, shared_yaxes=True, horizontal_spacing=0.015,
                            subplot_titles=["GR", "Passey overlay", "ΔlogR", "TOC (wt %)",
                                            "Brittleness"])
        if gr_n:
            fig.add_trace(go.Scatter(x=gr[m], y=d[m], name=gr_n, line=dict(color="#3a7d44",
                                                                             width=1)), 1, 1)
            fig.add_vline(x=gr_cut, line_dash="dot", row=1, col=1)
        dt_on_r = toc.dt_as_resistivity(well[dt_n], rt_b, dt_b)
        fig.add_trace(go.Scatter(x=well[rt_n][m], y=d[m], name=rt_n,
                                   line=dict(color="#c44536", width=1)), 1, 2)
        fig.add_trace(go.Scatter(x=dt_on_r[m], y=d[m], name=f"{dt_n} (on R scale)",
                                   line=dict(color="#2a6f97", width=1)), 1, 2)
        fig.add_trace(go.Scatter(x=rt_b[m], y=d[m], name="R baseline",
                                   line=dict(color="#888", width=1, dash="dash")), 1, 2)
        fig.update_xaxes(type="log", row=1, col=2)
        fig.add_trace(go.Scatter(x=dlogr[m], y=d[m], name="ΔlogR", fill="tozerox",
                                   line=dict(color="#6b4f2a", width=1)), 1, 3)
        fig.add_trace(go.Scatter(x=t_p[m], y=d[m], name="TOC Passey",
                                   line=dict(color="#222", width=1)), 1, 4)
        if t_d is not None:
            fig.add_trace(go.Scatter(x=t_d[m], y=d[m], name="TOC density",
                                       line=dict(color="#e8a33d", width=1)), 1, 4)
        fig.add_trace(go.Scatter(x=brit[m], y=d[m], name="Rickman", fill="tozerox",
                                   line=dict(color="#8d6cab", width=1)), 1, 5)
        if mb is not None:
            fig.add_trace(go.Scatter(x=mb[m], y=d[m], name="Mineral",
                                       line=dict(color="#222", width=1, dash="dot")), 1, 5)
        fig.update_xaxes(range=[0, 1], row=1, col=5)
        fig.update_yaxes(autorange="reversed", title_text=f"Depth ({well.depth_unit})", row=1, col=1)
        layout(fig, 760, legend=dict(orientation="h", y=-0.07))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("In the overlay the sonic is drawn on the resistivity scale (50 us/ft per "
                   "decade); where the two separate, with sonic to the right of the "
                   "resistivity baseline and resistivity above it, the shale is organic-rich. "
                   "Undercompacted (overpressured) shale is also slow and can look organic-rich: "
                   "check against the Pore pressure tab, or set the zone to the interval you "
                   "are assessing.")
        c1, c2 = st.columns(2)
        sc = go.Figure(go.Scatter(x=mod["NU"][m], y=mod["E"][m], mode="markers",
                                    marker=dict(size=4, color=brit[m], colorscale="RdYlBu_r",
                                                cmin=0, cmax=1, colorbar=dict(title="BI"))))
        sc.update_xaxes(title="Poisson's ratio")
        sc.update_yaxes(title="Young's modulus (GPa)")
        c1.plotly_chart(layout(sc, 340, title="Brittle: high E, low ν"), use_container_width=True)
        ok = m & np.isfinite(t_p)
        hist = go.Figure(go.Histogram(x=t_p[ok & (t_p > 0.5)], nbinsx=40, marker_color="#6b4f2a",
                                      name="Passey"))
        if t_d is not None:
            hist.add_trace(go.Histogram(x=t_d[ok & (t_d > 0.5)], nbinsx=40, marker_color="#e8a33d",
                                        opacity=0.6, name="Density"))
        hist.update_xaxes(title="TOC (wt %), samples above 0.5")
        c2.plotly_chart(layout(hist, 340, title="TOC distribution", barmode="overlay"),
                        use_container_width=True)
    with left:
        rich = m & (t_p > 2)
        q = st.columns(2)
        q[0].metric("Thickness TOC > 2 %", f"{rich.sum() * well.step:.1f} {well.depth_unit}")
        q[1].metric("Mean TOC there", f"{np.nanmean(t_p[rich]):.2f} %" if rich.any() else "–")
        if st.button("Save TOC and brittleness to well", type="primary", key="toc_save"):
            if t_d is not None:
                well.add_curve("TOC_DENS", t_d, "wt%", "TOC from density", "toc")
            well.add_curve("DLOGR", dlogr, "", "Passey delta log R", "toc")
            well.add_curve("YME", mod["E"], "GPa", "Dynamic Young's modulus", "toc")
            well.add_curve("PR", mod["NU"], "", "Dynamic Poisson's ratio", "toc")
            well.add_curve("BRIT", brit, "", "Rickman brittleness", "toc")
            save_curve(well, "TOC_PASSEY", t_p, "wt%", "TOC from Passey delta log R", "toc",
                       dict(rt=rt_n, dt=dt_n, rhob=rho_n, lom=lom, baseline=mode))
