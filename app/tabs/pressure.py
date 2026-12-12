"""Pore pressure and fracture gradient tab."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from petrolab.modules import elastic, pressure as pp
from ui import curve_select, layout, picked, save_curve, tvd

UNITS = {"EMW (g/cc)": 1, "EMW (ppg)": 8.345, "Pressure (MPa)": None, "Pressure (psi)": None}
METHOD_COLORS = {"Eaton sonic": "#c44536", "Eaton resistivity": "#2a6f97", "Bowers": "#6b8e5a"}


def _read_pressure(up) -> pd.DataFrame:
    df = pd.read_csv(up)
    df.columns = [c.strip().upper() for c in df.columns]
    if "DEPTH" not in df:
        raise ValueError("The file needs a DEPTH column (TVD).")
    if "PRESSURE" not in df and "EMW" not in df:
        raise ValueError("The file needs PRESSURE (MPa) or EMW (g/cc).")
    if "PRESSURE" not in df:
        df["PRESSURE"] = pp.from_emw(df["EMW"], df["DEPTH"])
    if "KIND" not in df:
        df["KIND"] = "Data"
    return df[["DEPTH", "KIND", "PRESSURE"]]


def render(well, zmask, top, base, set_well):
    st.subheader("Pore pressure and fracture gradient")
    z, z_src = tvd(well)
    left, right = st.columns([1, 2.8])
    with left:
        st.caption(f"Depth: {z_src}.")
        rho_n = curve_select(well, "Density", "rhob", "pp_rho")
        dt_n = picked(curve_select(well, "Sonic (us/ft)", "dt", "pp_dt", optional=True))
        rt_n = picked(curve_select(well, "Resistivity", "rt", "pp_rt", optional=True))
        if rho_n is None or (dt_n is None and rt_n is None):
            st.warning("Needs density and a sonic or a resistivity log.")
            return
        sh_how = st.radio("Shale from", ["GR", "Vsh"], horizontal=True, key="pp_shhow")
        if sh_how == "GR":
            gr_n = curve_select(well, "Gamma ray", "gr", "pp_gr")
            g = well[gr_n]
            cut = st.number_input("Shale: GR above", value=round(float(np.nanpercentile(g, 60)), 1),
                                  key="pp_grcut")
            shale = g > cut
        else:
            v_n = curve_select(well, "Shale volume", "vsh", "pp_vsh")
            cut = st.slider("Shale: Vsh above", 0.3, 0.9, 0.6, 0.05, key="pp_vcut")
            shale = well[v_n] > cut if v_n else np.zeros(z.shape, bool)
        if "TOC_PASSEY" in well:
            if st.checkbox("Leave out organic-rich shale (TOC > 1 %)", True, key="pp_toc"):
                shale &= ~(np.nan_to_num(well["TOC_PASSEY"]) > 1)
        win = st.number_input("Shale smoothing window (m)", 1.0, 100.0, 10.0, 1.0, key="pp_win")
        with st.expander("Overburden and hydrostatic", expanded=False):
            wd = st.number_input("Water depth (m, 0 onshore)", 0.0, 4000.0, 0.0, 10.0, key="pp_wd")
            rho_ml = st.number_input("Mudline density (g/cc)", 1.3, 2.4, 1.8, 0.05, key="pp_rml")
            rho_w = st.number_input("Pore-water density (g/cc)", 1.0, 1.2, 1.03, 0.01, key="pp_rw")
        zl = z[zmask]
        c1, c2 = st.columns(2)
        n_top = c1.number_input("Normal trend from", value=float(round(zl[0], 1)), key="pp_nt")
        n_base = c2.number_input("to", value=float(round(zl[0] + 0.6 * (zl[-1] - zl[0]), 1)),
                                 key="pp_nb", help="A depth range where pressure is hydrostatic.")
        methods = st.multiselect("Methods", list(METHOD_COLORS),
                                 [m for m in METHOD_COLORS if (dt_n or "resistivity" in m)
                                  and (rt_n or "resistivity" not in m)], key="pp_methods")
        with st.expander("Method settings"):
            n_dt = st.number_input("Eaton sonic exponent", 1.0, 5.0, 3.0, 0.1, key="pp_ndt")
            n_rt = st.number_input("Eaton resistivity exponent", 0.5, 3.0, 1.2, 0.1, key="pp_nrt")
            dt_ma = st.number_input("Sonic NCT: matrix DT (us/ft)", 40.0, 80.0, 55.0, 1.0,
                                    key="pp_dtma")
            v0 = st.number_input("Bowers V0 (ft/s)", 4500.0, 6000.0, 5000.0, 50.0, key="pp_v0")
            unl = st.checkbox("Bowers unloading", False, key="pp_unl",
                              help="For overpressure from fluid expansion (e.g. gas generation): "
                                   "the shale is unloaded from a maximum stress.")
            if unl:
                u = st.number_input("Unloading U", 1.0, 8.0, 3.13, 0.1, key="pp_u")
                z_unl = st.number_input("Unloading starts at (m)", value=float(round(zl[-1] * 0.85)),
                                        key="pp_zu")
        st.markdown("**Fracture pressure**")
        fm = st.radio("Method", ["Eaton", "Matthews–Kelly"], horizontal=True, key="pp_fm")
        dts_n = "DTS" if "DTS" in well else None
        if fm == "Eaton":
            nu_src = st.radio("Poisson's ratio", ["From DT and DTS", "Constant"] if dts_n and dt_n
                              else ["Constant"], horizontal=True, key="pp_nusrc")
            nu_c = st.number_input("ν", 0.1, 0.49, 0.30, 0.01, key="pp_nu") \
                if nu_src == "Constant" else None
        else:
            k0 = st.number_input("Matrix stress coefficient K0", 0.3, 1.0, 0.7, 0.05, key="pp_k0")
        unit = st.selectbox("Show as", list(UNITS), key="pp_unit")
        up = st.file_uploader("Pressure data CSV (DEPTH, KIND, PRESSURE MPa or EMW)", type=["csv"],
                              key="pp_up")
        if up is not None and st.session_state.get("pp_upname") != up.name:
            try:
                well.pressure = _read_pressure(up)
                st.session_state["pp_upname"] = up.name
            except ValueError as e:
                st.error(str(e))

    sv = pp.overburden(z, well[rho_n], wd, rho_ml)
    ph = pp.hydrostatic(z, rho_w)
    normal = zmask & (z >= n_top) & (z <= n_base)
    res, trends = {}, {}
    if dt_n:
        dts = pp.shale_points(well[dt_n], z, shale & zmask, win)
        nm = normal & np.isfinite(dts)
        if nm.sum() > 5:
            dt0, c = pp.fit_sonic_nct(z[nm], dts[nm], dt_ma)
            dt_n_tr = pp.sonic_nct(z, dt0, c, dt_ma)
            trends["dt"] = (dts, dt_n_tr)
            if "Eaton sonic" in methods:
                res["Eaton sonic"] = pp.eaton_sonic(sv, ph, dts, dt_n_tr, n_dt)
            a_b, b_b = pp.fit_bowers((sv - ph)[nm], dts[nm], v0)
            trends["bowers"] = (a_b, b_b, nm, dts)
            if "Bowers" in methods:
                kw = {}
                if unl:
                    kw = dict(u=u, dt_max=float(np.interp(z_unl, z[np.isfinite(dts)],
                                                          dts[np.isfinite(dts)])))
                res["Bowers"] = pp.bowers(sv, dts, a_b, b_b, v0, **kw)
    if rt_n:
        rts = pp.shale_points(well[rt_n], z, shale & zmask, win)
        nm = normal & np.isfinite(rts)
        if nm.sum() > 5:
            a_r, b_r = pp.fit_res_nct(z[nm], rts[nm])
            rt_n_tr = pp.res_nct(z, a_r, b_r)
            trends["rt"] = (rts, rt_n_tr)
            if "Eaton resistivity" in methods:
                res["Eaton resistivity"] = pp.eaton_res(sv, ph, rts, rt_n_tr, n_rt)
    if not res:
        right.warning("Too few shale points in the normal-trend interval.")
        return
    main = st.session_state.get("pp_main") if st.session_state.get("pp_main") in res \
        else next(iter(res))
    pp_main = res[main]
    ok = np.isfinite(pp_main)
    pp_fill = np.interp(z, z[ok], pp_main[ok]) if ok.sum() > 1 else pp_main
    if fm == "Eaton":
        nu = (elastic.moduli(elastic.velocity(well[dt_n]), elastic.velocity(well[dts_n]),
                             well[rho_n])["NU"] if nu_c is None else np.full(z.shape, nu_c))
        nu = pp.shale_points(np.clip(nu, 0.05, 0.49), z, zmask, win) if nu_c is None else nu
        nu = np.interp(z, z[np.isfinite(nu)], nu[np.isfinite(nu)]) if np.isfinite(nu).any() else nu
        fg = pp.frac_eaton(pp_fill, sv, nu)
    else:
        fg = pp.frac_matthews_kelly(pp_fill, sv, k0)

    def conv(p):
        return conv_at(p, z)

    def conv_at(p, depth):
        if unit.startswith("EMW"):
            return pp.emw(p, depth) * UNITS[unit]
        return p * (pp.PSI_PER_MPA if "psi" in unit else 1)

    m = zmask
    with right:
        ncols = 1 + ("dt" in trends) + ("rt" in trends)
        fig = make_subplots(rows=1, cols=ncols + 1, shared_yaxes=True, horizontal_spacing=0.02,
                            column_widths=[0.2] * ncols + [1 - 0.2 * ncols],
                            subplot_titles=(["Shale sonic"] if "dt" in trends else []) +
                            (["Shale resistivity"] if "rt" in trends else []) + ["Shale flag",
                                                                                 unit])
        col = 1
        if "dt" in trends:
            fig.add_trace(go.Scatter(x=well[dt_n][m], y=z[m], name=dt_n, opacity=0.35,
                                       line=dict(color="#bbb", width=1)), 1, col)
            fig.add_trace(go.Scatter(x=trends["dt"][0][m], y=z[m], mode="markers",
                                       name="Shale DT", marker=dict(size=2, color="#c44536")),
                          1, col)
            fig.add_trace(go.Scatter(x=trends["dt"][1][m], y=z[m], name="Sonic NCT",
                                       line=dict(color="#222", dash="dash")), 1, col)
            fig.update_xaxes(type="log", row=1, col=col)
            col += 1
        if "rt" in trends:
            fig.add_trace(go.Scatter(x=trends["rt"][0][m], y=z[m], mode="markers",
                                       name="Shale RT", marker=dict(size=2, color="#2a6f97")),
                          1, col)
            fig.add_trace(go.Scatter(x=trends["rt"][1][m], y=z[m], name="Resistivity NCT",
                                       line=dict(color="#222", dash="dot")), 1, col)
            fig.update_xaxes(type="log", row=1, col=col)
            col += 1
        fig.add_trace(go.Scatter(x=shale[m].astype(float), y=z[m], name="Shale",
                                   fill="tozerox", line=dict(color="#8c8c8c", width=0.5)), 1, col)
        fig.update_xaxes(range=[0, 1], showticklabels=False, row=1, col=col)
        col += 1
        for name, p, style in (("Hydrostatic", ph, dict(color="#2a6f97", dash="dash")),
                               ("Overburden", sv, dict(color="#6b4f2a"))):
            fig.add_trace(go.Scatter(x=conv(p)[m], y=z[m], name=name, line=style), 1, col)
        for name, p in res.items():
            fig.add_trace(go.Scatter(x=conv(p)[m], y=z[m], name=f"Pp {name}", mode="lines",
                                       line=dict(color=METHOD_COLORS[name], width=1.5)), 1, col)
        fig.add_trace(go.Scatter(x=conv(fg)[m], y=z[m], name=f"Fracture ({fm})",
                                   line=dict(color="#e8a33d", width=2)), 1, col)
        if well.pressure is not None:
            for kind, sym in (("RFT", "circle"), ("LOT", "diamond")):
                dfk = well.pressure[well.pressure["KIND"].str.upper() == kind]
                if not dfk.empty:
                    fig.add_trace(go.Scatter(x=conv_at(dfk["PRESSURE"].to_numpy(),
                                                       dfk["DEPTH"].to_numpy()),
                                             y=dfk["DEPTH"], mode="markers", name=kind,
                                             marker=dict(symbol=sym, size=9, color="#222",
                                                         line=dict(color="white", width=1))),
                                  1, col)
            other = well.pressure[~well.pressure["KIND"].str.upper().isin(["RFT", "LOT"])]
            if not other.empty:
                fig.add_trace(go.Scatter(x=conv_at(other["PRESSURE"].to_numpy(),
                                                   other["DEPTH"].to_numpy()),
                                         y=other["DEPTH"], mode="markers", name="Data",
                                         marker=dict(size=8, color="#8d6cab")), 1, col)
        fig.add_hrect(y0=n_top, y1=n_base, fillcolor="#3a7d44", opacity=0.06, line_width=0)
        if unit.startswith("EMW"):
            lo_ = 0.9 * UNITS[unit]
            fig.update_xaxes(range=[lo_, float(np.nanmax(conv(sv)[m])) * 1.05], row=1, col=col)
        fig.update_yaxes(autorange="reversed", title_text="TVD (m)", row=1, col=1)
        layout(fig, 780, legend=dict(orientation="h", y=-0.07))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Pore pressure comes from shale only and is shown at shale points; the green "
                   "band is the interval taken as normally pressured. Sands are assumed to be in "
                   "pressure equilibrium with the shale around them.")
        if "bowers" in trends:
            a_b, b_b, nm, dts = trends["bowers"]
            c1, c2 = st.columns(2)
            sig_v = sv - ph
            bx = go.Figure()
            pts = m & np.isfinite(dts)
            sig_est = sv - res.get("Bowers", res[main])
            bx.add_trace(go.Scatter(x=sig_est[pts], y=1e6 / dts[pts], mode="markers",
                                      name="All shale (σ from Pp)",
                                      marker=dict(size=3, color=z[pts], colorscale="Viridis",
                                                  colorbar=dict(title="TVD"))))
            bx.add_trace(go.Scatter(x=sig_v[nm], y=1e6 / dts[nm], mode="markers",
                                      name="Normal-trend shale", marker=dict(size=3, color="#c44536")))
            sg = np.linspace(0.1, np.nanmax(sig_v[m]) * 1.1, 100)
            bx.add_trace(go.Scatter(x=sg, y=1e6 / pp.bowers_velocity(sg, a_b, b_b, v0),
                                    name=f"Virgin: V = {v0:.0f} + {a_b:.1f} σ^{b_b:.3f}",
                                    line=dict(color="#222")))
            bx.update_xaxes(title="Effective stress (MPa)")
            bx.update_yaxes(title="Velocity (ft/s)")
            c1.plotly_chart(layout(bx, 360, title="Bowers: velocity against effective stress",
                                   legend=dict(orientation="h", y=-0.25)),
                            use_container_width=True)
            if well.pressure is not None:
                rft = well.pressure[well.pressure["KIND"].str.upper() == "RFT"]
                if not rft.empty:
                    rows = []
                    for name, p in res.items():
                        okp = np.isfinite(p)
                        est = np.interp(rft["DEPTH"], z[okp], p[okp])
                        rows.append({"Method": name,
                                     "Mean error (MPa)": float(np.mean(est - rft["PRESSURE"])),
                                     "RMS (MPa)": float(np.sqrt(np.mean((est - rft["PRESSURE"]) ** 2)))})
                    c2.markdown("**Against the formation pressure tests**")
                    c2.dataframe(pd.DataFrame(rows).style.format(precision=2), hide_index=True,
                                 use_container_width=True)
    with left:
        st.radio("Pore pressure to save", list(res), key="pp_main", horizontal=True)
        deep_ = m & np.isfinite(pp_main)
        if deep_.any():
            i = np.flatnonzero(deep_)[-1]
            st.metric(f"Pp at {z[i]:.0f} m ({main})",
                      f"{pp.emw(pp_main[i], z[i]):.2f} g/cc",
                      f"{pp.emw(pp_main[i], z[i]) - rho_w:+.2f} over hydrostatic")
        if st.button("Save PP, FG, SV to well", type="primary", key="pp_save"):
            well.add_curve("SV", sv, "MPa", "Overburden stress", "pressure")
            well.add_curve("FG", fg, "MPa", f"Fracture pressure ({fm})", "pressure")
            well.add_curve("PP_EMW", pp.emw(pp_fill, z), "g/cc", "Pore pressure EMW", "pressure")
            save_curve(well, "PP", pp_fill, "MPa", f"Pore pressure ({main})", "pressure",
                       dict(method=main, rhob=rho_n, dt=dt_n, rt=rt_n, normal=(n_top, n_base)))
