"""Stratigraphy in space and time: map, section, Barrell plot, Wheeler diagram."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from petrolab.modules import stratigraphy as sg
from ui import layout

from .sedarch import MODEL, SOURCE_ROCK, _model

SOURCES = ("Example: deltaic dispersion model", "Example: source rock, rockprops (POR, TOC)",
           "Upload a model (.gridb, .grid)")
FACIES_COLORS = ("#fff3b0", "#d9a05b", "#8c4a2f")          # topset, foreset, deep
CLASS_COLORS = {sg.DEPOSITION: "#2b6cb0", sg.EROSION: "#c53030", sg.VACUITY: "#a0aec0",
                sg.STASIS: "#f6e05e"}


def _facies_scale():
    n = len(FACIES_COLORS)
    out = []
    for k, c in enumerate(FACIES_COLORS):
        out += [[k / n, c], [(k + 1) / n, c]]
    return out


def _section(r, t, axis, pos):
    """Surfaces up to step t along a row (axis "x") or a column ("y")"""
    s = r.surfaces()[: t + 1]
    raw = r.surface[: t + 1]
    if axis == "x":
        sec, paleo = s[:, :, pos], raw[:, :, pos]
        nodes = (np.arange(r.nx), np.full(r.nx, pos))
    else:
        sec, paleo = s[:, pos, :], raw[:, pos, :]
        nodes = (np.full(r.ny, pos), np.arange(r.ny))
    dist = np.arange(sec.shape[1]) * r.cellside
    return sec, paleo, dist, nodes


def _joined(x, rows):
    """One line trace through many rows (NaN between them)"""
    xs, ys = [], []
    for row in rows:
        xs += list(x) + [None]
        ys += list(row) + [None]
    return xs, ys


def render(well, zmask, top, base, set_well):
    st.subheader("Stratigraphy in space and time")
    st.caption("The views of Sylvester, Straub & Covault (2024, Earth-Science Reviews 250, "
               "104706) for a SedArch model. One time step drives everything: the map shows "
               "the surface then, the section the layers preserved up to it, the Barrell "
               "plot the elevation history at the probe (rising is deposition, falling "
               "erosion, flat stasis; deposition removed later is vacuity) and the Wheeler "
               "diagram the same along the section (blue: deposition that survives, red: "
               "erosion, white: stasis or vacuity).")
    left, right = st.columns([1, 3.2])
    with left:
        src = st.selectbox("Model", SOURCES, key="sg_src")
        try:
            if src == SOURCES[0]:
                data = MODEL.read_bytes()
            elif src == SOURCES[1]:
                data = SOURCE_ROCK.read_bytes()
            else:
                up = st.file_uploader("SedArch_v1 result or PostPro model",
                                      type=["gridb", "grid"], key="sg_up")
                if up is None:
                    st.info("Upload a result.gridb / .grid from SedArch_v1 or a model "
                            "written by a SedArchPostPro_v1 tool.")
                    return
                data = up.getvalue()
            r = _model(data)
        except (ValueError, KeyError, IndexError) as e:
            st.error(f"Cannot read this file: {e}")
            return
        if r.nsteps < 2:
            st.error("The model needs at least two time steps.")
            return
        sk = SOURCES.index(src)
        t = st.slider("Time step", 1, r.nsteps - 1, r.nsteps - 1, key=f"sg_t{sk}")
        st.caption(f"t = {r.time[t]:g} ka (step {t} of {r.nsteps - 1}), "
                   f"sea level {r.sealevel[t]:g} m.")
        axis_lab = st.radio("Section", ["along x", "along y"], horizontal=True,
                            key=f"sg_ax{sk}")
        axis = "x" if axis_lab == "along x" else "y"
        # defaults: the middle row or column, the probe in its middle
        if axis == "x":
            pos = st.slider("Row (y node)", 0, r.ny - 1, r.ny // 2, key=f"sg_row{sk}")
            m = r.nx
        else:
            pos = st.slider("Column (x node)", 0, r.nx - 1, r.nx // 2, key=f"sg_col{sk}")
            m = r.ny
        p0 = m // 2
        probe = st.slider("Probe (node along the section)", 0, m - 1, p0,
                          key=f"sg_p{sk}_{axis}_{pos}")
        color = st.radio("Colour the layers by", ["age", "facies"], horizontal=True,
                         key=f"sg_cm{sk}")
        c1, c2 = st.columns(2)
        top_d = c1.number_input("Topset: water up to (m)", 0.0, 1000.0, 0.0, 5.0,
                                key=f"sg_td{sk}",
                                help="0: topset is what formed at or above sea level")
        fore_d = c2.number_input("Foreset: down to (m)", 1.0, 5000.0, 100.0, 10.0,
                                 key=f"sg_fd{sk}", help="Deeper water is the deep facies")
        res = st.number_input("Resolution (m)", 0.0, 10.0, 0.01, 0.01, format="%.3f",
                              key=f"sg_res{sk}",
                              help="Elevation changes smaller than this are stasis, not "
                                   "deposition or erosion")
        c1, c2 = st.columns(2)
        show_ero = c1.checkbox("Erosion surfaces", True, key=f"sg_ero{sk}")
        flat = c2.checkbox("Flatten on the base", False, key=f"sg_flat{sk}",
                           help="Heights above the first surface, so thin deposits on a steep "
                                "floor can be seen")

    sec, paleo, dist, nodes = _section(r, t, axis, pos)
    h = sg.eroded(sec)
    times = r.time[1: t + 1]
    if color == "age":
        vals = np.broadcast_to(times[:, None], (t, sec.shape[1]))
    else:
        vals = sg.facies(paleo[1:], r.sealevel[1: t + 1], fore_d, top_d).astype(float)
    ref = h[0] if flat else np.zeros(h.shape[1])
    hh = h - ref
    lo, hi = float(np.nanmin(hh[0])), float(np.nanmax(hh[-1]))
    pad = 0.05 * (hi - lo or 1.0)
    z = np.linspace(lo - pad, hi + pad, 500)
    img = sg.section_image(hh, vals, z)
    if color == "age":
        img_kw = dict(colorscale="Viridis", zmin=float(r.time[0]), zmax=float(r.time[-1]),
                      colorbar=dict(title="ka", len=0.8))
    else:
        img_kw = dict(colorscale=_facies_scale(), zmin=-0.5, zmax=2.5,
                      colorbar=dict(title="facies", tickvals=[0, 1, 2], ticktext=list(sg.FACIES),
                                    len=0.8))
    pi, pj = int(nodes[0][probe]), int(nodes[1][probe])
    px, py = r.to_world(pi, pj)

    with right:
        top_row = st.columns([1, 1.5])
        # ---- map
        with top_row[0]:
            field = st.radio("Map", ["topography", "thickness"], horizontal=True,
                             key=f"sg_map{sk}", label_visibility="collapsed")
            surf = r.surfaces()[t]
            hz = sg.eroded(r.surfaces()[: t + 1])
            grid = surf if field == "topography" else hz[-1] - hz[0]
            gx, gy = r.to_world(*np.meshgrid(np.arange(r.nx), np.arange(r.ny), indexing="ij"))
            mp = go.Figure()
            if r.rotation == 0:
                mp.add_trace(go.Heatmap(x=gx[:, 0], y=gy[0], z=grid.T,
                                        colorscale="Earth" if field == "topography" else "YlOrBr",
                                        colorbar=dict(title="m", len=0.8)))
                if field == "topography":
                    mp.add_trace(go.Contour(x=gx[:, 0], y=gy[0], z=grid.T, showscale=False,
                                            contours=dict(start=r.sealevel[t], end=r.sealevel[t],
                                                          size=1, coloring="none"),
                                            line=dict(color="#1a365d", width=2),
                                            name="shoreline", hoverinfo="skip"))
                ext = (np.ptp(gx) + r.cellside) / (np.ptp(gy) + r.cellside)
                if 0.25 <= ext <= 4:
                    mp.update_yaxes(scaleanchor="x", constrain="domain")
                    mp.update_xaxes(constrain="domain")
            else:
                mp.add_trace(go.Scatter(x=gx.ravel(), y=gy.ravel(), mode="markers",
                                        marker=dict(color=grid.ravel(), size=5,
                                                    colorscale="Earth", colorbar=dict(title="m"))))
            lx, ly = r.to_world(*nodes)
            mp.add_trace(go.Scatter(x=lx, y=ly, mode="lines", line=dict(color="#c05621", width=3),
                                    name="section", showlegend=False))
            mp.add_trace(go.Scatter(x=[px], y=[py], mode="markers", showlegend=False,
                                    marker=dict(size=11, color="#c05621",
                                                line=dict(color="white", width=1.5))))
            layout(mp, 330, title=f"{field.capitalize()} at step {t}",
                   xaxis_title="x (m)", yaxis_title="y (m)").update_layout(margin=dict(t=40, b=40, l=55, r=10))
            st.plotly_chart(mp, use_container_width=True)

        # ---- cross section
        with top_row[1]:
            xs = go.Figure()
            base_line = hh[0]
            xs.add_trace(go.Scatter(x=dist, y=np.full_like(dist, lo - pad), mode="lines",
                                    line=dict(width=0), showlegend=False, hoverinfo="skip"))
            xs.add_trace(go.Scatter(x=dist, y=base_line, mode="lines", fill="tonexty",
                                    fillcolor="#cbd5e0", line=dict(color="#4a5568", width=1),
                                    name="basement", showlegend=False))
            xs.add_trace(go.Heatmap(x=dist, y=z, z=img, hoverongaps=False, **img_kw,
                                    hovertemplate="distance %{x:.0f} m<br>z %{y:.2f} m<br>"
                                                  "%{z:.3g}<extra></extra>"))
            every = max(1, t // 25)
            gxs, gys = _joined(dist, hh[1:-1:every])
            xs.add_trace(go.Scatter(x=gxs, y=gys, mode="lines", hoverinfo="skip",
                                    line=dict(color="rgba(0,0,0,0.35)", width=0.6),
                                    showlegend=False))
            if show_ero:
                cut = sg.erosion_surfaces(sec)
                rows = [np.where(cut[k], hh[k], np.nan) for k in range(len(hh) - 1)]
                exs, eys = _joined(dist, rows)
                xs.add_trace(go.Scatter(x=exs, y=eys, mode="lines", name="erosion surface",
                                        line=dict(color="#e53e3e", width=1.2), hoverinfo="skip",
                                        showlegend=False, connectgaps=False))
            xs.add_trace(go.Scatter(x=dist, y=hh[-1], mode="lines", showlegend=False,
                                    line=dict(color="#1a202c", width=1.5), name="surface"))
            if not flat and not r.moved:
                xs.add_hline(y=float(r.sealevel[t]), line=dict(color="#3182ce", dash="dash",
                                                               width=1))
            xs.add_vline(x=float(dist[probe]), line=dict(color="#c05621", dash="dot"))
            layout(xs, 360, title=f"Section {axis_lab}, {'row' if axis == 'x' else 'column'} "
                                  f"{pos}: layers by {color}",
                   xaxis_title="distance along the section (m)",
                   yaxis_title="height above the base (m)" if flat else "elevation (m)"
                   ).update_layout(margin=dict(t=40, b=40, l=60, r=10))
            st.plotly_chart(xs, use_container_width=True)

        bottom = st.columns([1, 1.5])
        # ---- Barrell plot
        with bottom[0]:
            b = sg.barrell(sec[:, probe], r.time[: t + 1], res)
            f = b["fractions"]
            bp = make_subplots(rows=2, cols=2, row_heights=[0.08, 0.92],
                               column_widths=[0.86, 0.14], shared_yaxes=False,
                               horizontal_spacing=0.02, vertical_spacing=0.03,
                               specs=[[{}, None], [{}, {}]])
            tt = b["time"]
            for code, col in CLASS_COLORS.items():
                k = np.where(b["codes"] == code)[0]
                if len(k):
                    bp.add_trace(go.Bar(x=0.5 * (tt[k] + tt[k + 1]), y=np.ones(len(k)),
                                        width=np.diff(tt)[k], marker_color=col,
                                        marker_line_width=0, name=sg.CLASSES[code],
                                        hovertemplate="%{x:.0f} ka<extra>" + sg.CLASSES[code]
                                                      + "</extra>"), row=1, col=1)
            bp.add_trace(go.Scatter(x=tt, y=b["elevation"], mode="lines",
                                    line=dict(color="#2b6cb0", width=1.6), name="surface"),
                         row=2, col=1)
            bp.add_trace(go.Scatter(x=tt, y=b["strat"], mode="lines", line_shape="hv",
                                    line=dict(color="#1a202c", width=1), name="preserved"),
                         row=2, col=1)
            if b["column"]:
                cb = np.array([c[0] for c in b["column"]])
                ct = np.array([c[1] for c in b["column"]])
                ck = np.array([c[2] for c in b["column"]])
                if color == "age":
                    cc = dict(color=r.time[ck], colorscale="Viridis",
                              cmin=float(r.time[0]), cmax=float(r.time[-1]))
                else:
                    fc = sg.facies(paleo[ck, probe], r.sealevel[ck], fore_d, top_d)
                    cc = dict(color=[FACIES_COLORS[c] for c in fc])
                bp.add_trace(go.Bar(x=["column"] * len(cb), y=ct - cb, base=cb, marker=cc,
                                    marker_line_width=0, width=0.9, showlegend=False,
                                    customdata=r.time[ck],
                                    hovertemplate="%{customdata:g} ka<extra></extra>"),
                             row=2, col=2)
            bp.update_layout(barmode="overlay", bargap=0)
            bp.update_yaxes(visible=False, row=1, col=1)
            bp.update_xaxes(visible=False, row=1, col=1, matches="x2")
            bp.update_yaxes(matches="y2", showticklabels=False, row=2, col=2)
            bp.update_xaxes(title_text="time (ka)", row=2, col=1)
            bp.update_xaxes(showticklabels=False, row=2, col=2)
            layout(bp, 360, showlegend=False,
                   title=dict(text=f"Barrell plot at x {px:.0f}, y {py:.0f} m<br><sup>"
                                   f"deposition {f['deposition']:.0%} · erosion "
                                   f"{f['erosion']:.0%} · vacuity {f['vacuity']:.0%} · "
                                   f"stasis {f['stasis']:.0%}</sup>")).update_layout(margin=dict(t=55, b=40, l=60, r=10))
            bp.update_yaxes(title_text="elevation (m)", row=2, col=1)
            st.plotly_chart(bp, use_container_width=True)

        # ---- Wheeler diagram
        with bottom[1]:
            codes, wh = sg.classify(sec, res)
            lim = float(np.nanpercentile(np.abs(wh[wh != 0]), 98)) if np.any(wh != 0) else 1.0
            fr = sg.fractions(codes, r.time[: t + 1])
            wd = go.Figure(go.Heatmap(
                x=dist, y=times, z=wh, colorscale="RdBu", zmid=0, zmin=-lim, zmax=lim,
                colorbar=dict(title="m", len=0.8),
                hovertemplate="distance %{x:.0f} m<br>%{y:g} ka<br>%{z:.3g} m<extra></extra>"))
            wd.add_vline(x=float(dist[probe]), line=dict(color="#c05621", dash="dot"))
            wd.add_hline(y=float(r.time[t]), line=dict(color="#4a5568", width=0.8))
            mean = {k: float(np.mean(v)) for k, v in fr.items()}
            layout(wd, 360, xaxis_title="distance along the section (m)",
                   yaxis_title="time (ka)",
                   title=dict(text="Chronostratigraphic (Wheeler) diagram<br><sup>along the "
                                   f"section: deposition {mean['deposition']:.0%} · erosion "
                                   f"{mean['erosion']:.0%} · vacuity {mean['vacuity']:.0%} · "
                                   f"stasis {mean['stasis']:.0%}</sup>")).update_layout(margin=dict(t=55, b=40, l=60, r=10))
            wd.update_xaxes(range=[float(dist[0]), float(dist[-1])])
            wd.update_yaxes(range=[float(r.time[0]), float(r.time[-1])])
            st.plotly_chart(wd, use_container_width=True)
        st.caption(f"The probe is at node ({pi}, {pj}), x {px:.0f} m, y {py:.0f} m: drill it "
                   "in the SedArch wells tab to see its logs.")
