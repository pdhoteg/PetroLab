"""Synthetic seismogram and AVO tab."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from petrolab.modules import elastic, seismic as sm
from ui import curve_select, layout, picked, tvd

CLASS_COLORS = {"I": "#2a6f97", "II": "#6b8e5a", "IIp": "#9bbf85", "III": "#c44536",
                "IV": "#e8a33d"}


def _wiggles(fig, t, traces, x0, gain, row, col, color="#222"):
    for k, tr in enumerate(traces):
        base = x0 + k
        fig.add_trace(go.Scatter(x=np.full_like(t, base), y=t, mode="lines",
                                 line=dict(width=0), showlegend=False, hoverinfo="skip"), row, col)
        fig.add_trace(go.Scatter(x=base + np.clip(tr, 0, None) * gain, y=t, mode="lines",
                                 fill="tonextx", fillcolor="rgba(30,30,30,0.85)",
                                 line=dict(width=0), showlegend=False, hoverinfo="skip"), row, col)
        fig.add_trace(go.Scatter(x=base + tr * gain, y=t, mode="lines", showlegend=False,
                                 line=dict(color=color, width=0.8), hoverinfo="skip"), row, col)


def render(well, zmask, top, base, set_well):
    st.subheader("Synthetic seismogram and AVO")
    z, z_src = tvd(well)
    left, right = st.columns([1, 2.8])
    with left:
        dt_n = curve_select(well, "Sonic (us/ft)", "dt", "sy_dt")
        rho_n = curve_select(well, "Density", "rhob", "sy_rho")
        dts_n = picked(curve_select(well, "Shear sonic", "dts", "sy_dts", optional=True))
        vsh_n = picked(curve_select(well, "Shale volume (for a Vs estimate)", "vsh", "sy_vsh",
                                    optional=True)) if dts_n is None else None
        if dt_n is None or rho_n is None:
            return
        c1, c2 = st.columns(2)
        v_above = c1.number_input("V above log (m/s)", 1450.0, 5000.0, 2000.0, 50.0, key="sy_va",
                                  help="Average velocity from the datum to the top of the log; "
                                       "sets the time of the first sample.")
        shift = c2.number_input("Time shift (ms)", -500.0, 500.0, 0.0, 1.0, key="sy_sh")
        rate = st.select_slider("Sample rate (ms)", [0.5, 1.0, 2.0, 4.0], 1.0, key="sy_rate")
        wav = st.radio("Wavelet", ["Ricker", "Ormsby"], horizontal=True, key="sy_wav")
        dts = rate / 1000
        if wav == "Ricker":
            f = st.slider("Peak frequency (Hz)", 5, 120, 30, key="sy_f")
            tw, w = sm.ricker(f, dts)
        else:
            fs = st.text_input("Corner frequencies f1-f2-f3-f4 (Hz)", "5-10-50-70", key="sy_orm")
            try:
                f1, f2, f3, f4 = (float(x) for x in fs.split("-"))
                tw, w = sm.ormsby(f1, f2, f3, f4, dts)
            except ValueError:
                st.error("Give four frequencies like 5-10-50-70.")
                return
        polarity = st.radio("Polarity", ["Normal (impedance increase = peak)", "Reverse"],
                            key="sy_pol")
        sign = 1 if polarity.startswith("Normal") else -1
        gain = st.slider("Display gain", 1.0, 20.0, 5.0, key="sy_gain")
    m = zmask & np.isfinite(well[dt_n]) & np.isfinite(well[rho_n])
    if m.sum() < 20:
        left.warning("Too few samples with sonic and density in the zone.")
        return
    d = z[m]
    vp = elastic.velocity(well[dt_n][m])
    if dts_n:
        vs = elastic.velocity(well[dts_n][m])
        vs_src = dts_n
    else:
        vs = elastic.vs_estimate(vp, vsh=well[vsh_n][m] if vsh_n else None)
        vs_src = "Greenberg–Castagna by Vsh" if vsh_n else "Castagna mudrock line"
    rho = well[rho_n][m]
    t = sm.twt(d, well[dt_n][m], v_above, shift=shift / 1000)
    tt, vp_t = sm.to_time(t, vp, dts)
    _, vs_t = sm.to_time(t, vs, dts)
    _, rho_t = sm.to_time(t, rho, dts)
    ai = vp_t * rho_t
    rc = sm.reflectivity(ai)
    trace = sign * sm.synthetic(rc, w)
    ti = 0.5 * (tt[1:] + tt[:-1])
    angles = np.arange(0, 41, 5)
    gather = sign * sm.angle_gather(vp_t, vs_t, rho_t, angles, w)
    norm = np.nanmax(np.abs(gather)) or 1
    with right:
        fig = make_subplots(rows=1, cols=6, shared_yaxes=True, horizontal_spacing=0.012,
                            column_widths=[0.11, 0.11, 0.11, 0.1, 0.2, 0.37],
                            subplot_titles=["Vp (m/s)", "ρ (g/cc)", "AI", "RC", "Synthetic",
                                            "Angle gather 0–40°"])
        for col, (x, c) in enumerate(((vp_t, "#c44536"), (rho_t, "#2a6f97"),
                                      (ai / 1e3, "#222")), start=1):
            fig.add_trace(go.Scatter(x=x, y=tt, mode="lines", showlegend=False,
                                     line=dict(color=c, width=1)), 1, col)
        fig.add_trace(go.Bar(x=rc, y=ti, orientation="h", marker_color=np.where(rc > 0, "#2a6f97",
                                                                                 "#c44536"),
                             showlegend=False), 1, 4)
        _wiggles(fig, ti, [trace / np.nanmax(np.abs(trace))] * 5, 0, gain / 10, 1, 5)
        _wiggles(fig, ti, gather / norm, 0, gain / 10, 1, 6)
        fig.update_xaxes(tickvals=list(range(len(angles))), ticktext=[str(a) for a in angles],
                         row=1, col=6)
        fig.update_xaxes(showticklabels=False, row=1, col=5)
        fig.update_yaxes(autorange="reversed", title_text="Two-way time (s)", row=1, col=1)
        # depth ticks on the right for orientation
        layout(fig, 780, bargap=0)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Depth: {z_src}. Vs from {vs_src}. The angle gather uses Aki–Richards "
                   "reflectivity at each time sample, scaled to its largest amplitude.")
    # ----- AVO at one interface ----------------------------------------------------------
    st.markdown("#### AVO at an interface")
    i_neg = int(np.argmin(rc))
    default_z = float(np.interp(ti[i_neg], t, d))
    a1, a2 = st.columns([1, 2.8])
    with a1:
        at = st.number_input("Interface depth (TVD m)", float(d[0]), float(d[-1]),
                             round(default_z, 1), 0.5, key=f"sy_at_{well.name}",
                             help="Defaults to the strongest impedance drop in the zone.")
        win = st.number_input("Averaging window above and below (m)", 1.0, 30.0, 6.0, 1.0,
                              key="sy_win")
        up, lo = sm.interface(d, vp, vs, rho, at, win)
        st.dataframe(pd.DataFrame([up, lo], index=["Above", "Below"],
                                  columns=["Vp (m/s)", "Vs (m/s)", "ρ (g/cc)"])
                     .style.format(precision=2), use_container_width=True)
        st.markdown("**What if the lower layer held another fluid?** (Gassmann)")
        sub = st.selectbox("Replace its fluid with", ["(no substitution)", "Brine", "Oil", "Gas"],
                           key="sy_sub")
        if sub != "(no substitution)":
            c1, c2 = st.columns(2)
            phi_l = c1.number_input("Porosity", 0.02, 0.45, 0.25, 0.01, key="sy_phi")
            now = c2.selectbox("Fluid now", ["Brine", "Oil", "Gas"], key="sy_now")
            sw_new = st.slider("Water saturation after", 0.0, 1.0, 0.2 if sub != "Brine" else 1.0,
                               0.05, key="sy_swn")
            sw_now = st.slider("Water saturation now", 0.0, 1.0, 1.0 if now == "Brine" else 0.2,
                               0.05, key="sy_swo")
            kmin = st.number_input("Mineral bulk modulus (GPa)", 10.0, 100.0,
                                   elastic.MINERALS["Quartz"][0], key="sy_kmin")

            def mix(f, s_):
                kb, rb = elastic.FLUIDS["Brine"]
                kf, rf = elastic.FLUIDS[f]
                return float(elastic.wood([s_, 1 - s_], [kb, kf])), s_ * rb + (1 - s_) * rf

            vp2, vs2, rho2 = elastic.fluid_substitute(lo[0], lo[1], lo[2], phi_l, kmin,
                                                      mix(now, sw_now), mix(sub, sw_new))
            lo_sub = (float(vp2), float(vs2), float(rho2))
            st.caption(f"Lower layer after: Vp {lo_sub[0]:.0f} m/s, Vs {lo_sub[1]:.0f} m/s, "
                       f"ρ {lo_sub[2]:.3f} g/cc.")
        else:
            lo_sub = None
    th = np.arange(0, 51)
    a, b, c = sm.shuey_terms(*up, *lo)
    cls = sm.avo_class(a, b)
    with a2:
        c1, c2 = st.columns(2)
        av = go.Figure()
        for name, r, style in (("Zoeppritz", sm.zoeppritz(*up, *lo, th), dict(color="#222", width=2.5)),
                               ("Aki–Richards", sm.aki_richards(*up, *lo, th),
                                dict(color="#c44536", dash="dash")),
                               ("Shuey 3-term", sm.shuey(*up, *lo, th, 3), dict(color="#2a6f97",
                                                                                 dash="dot")),
                               ("Shuey 2-term", sm.shuey(*up, *lo, th, 2), dict(color="#6b8e5a",
                                                                                 dash="dashdot"))):
            av.add_trace(go.Scatter(x=th, y=sign * r, name=name, line=style))
        if lo_sub is not None:
            av.add_trace(go.Scatter(x=th, y=sign * sm.zoeppritz(*up, *lo_sub, th),
                                    name=f"Zoeppritz, {sub.lower()} below",
                                    line=dict(color="#e8a33d", width=2.5)))
        if lo[0] > up[0]:
            crit = np.degrees(np.arcsin(up[0] / lo[0]))
            if crit < 50:
                av.add_vline(x=crit, line_dash="dot", annotation_text="critical")
        av.add_hline(y=0, line_color="#888")
        av.update_xaxes(title="Incidence angle (°)")
        av.update_yaxes(title="Rpp" + (" (reversed)" if sign < 0 else ""))
        c1.plotly_chart(layout(av, 380, title=f"Class {cls}: A = {a:+.3f}, B = {b:+.3f}",
                               legend=dict(orientation="h", y=-0.3)), use_container_width=True)
        # intercept-gradient crossplot over the zone
        A, B, _ = sm.shuey_terms(vp_t[:-1], vs_t[:-1], rho_t[:-1], vp_t[1:], vs_t[1:], rho_t[1:])
        big = np.abs(A) + np.abs(B) > np.nanpercentile(np.abs(A) + np.abs(B), 60)
        ig = go.Figure()
        lim = float(np.nanpercentile(np.abs(np.concatenate([A, B])), 99.5)) * 1.2 or 0.3
        for name, (x0, x1, y0, y1) in {"I": (0.02, lim, -lim, lim), "II": (-0.02, 0.02, -lim, lim),
                                       "III": (-lim, -0.02, -lim, 0),
                                       "IV": (-lim, -0.02, 0, lim)}.items():
            ig.add_shape(type="rect", x0=x0, x1=x1, y0=y0, y1=y1, line_width=0,
                         fillcolor=CLASS_COLORS[name], opacity=0.08)
            ig.add_annotation(x=(x0 + x1) / 2, y=y1 * 0.9 if y1 > 0 else y0 * 0.9, text=name,
                              showarrow=False, font=dict(color=CLASS_COLORS[name], size=14))
        ig.add_trace(go.Scatter(x=A[big], y=B[big], mode="markers", name="Interfaces",
                                  marker=dict(size=4, color=ti[big], colorscale="Viridis",
                                              colorbar=dict(title="TWT (s)"))))
        ig.add_trace(go.Scatter(x=[a], y=[b], mode="markers", name="Chosen interface",
                                marker=dict(size=14, symbol="star", color="#c44536",
                                            line=dict(color="white", width=1))))
        ig.update_xaxes(title="Intercept A", range=[-lim, lim], zeroline=True)
        ig.update_yaxes(title="Gradient B", range=[-lim, lim], zeroline=True)
        c2.plotly_chart(layout(ig, 380, title="Intercept–gradient (Shuey), strongest 40 %",
                               legend=dict(orientation="h", y=-0.3)), use_container_width=True)
