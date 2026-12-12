"""Synthetic wells from SedArch_v1 results and SedArchPostPro_v1 output tab."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from petrolab.modules import sedarch as sa
from ui import layout

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
MODEL = EXAMPLES / "sedarch_dispersion.gridb"
WELLS = EXAMPLES / "sedarch_dispersion_wells.xyz"
SOURCE_ROCK = EXAMPLES / "sedarch_source_rock_rockprops.gridb"
SED_COLORS = ["#e8c547", "#d08c3a", "#8fb05a", "#4f6d3a", "#5fa8d3", "#8d6cab", "#c44536"]
SOURCES = ("Example: deltaic dispersion model", "Example: source rock, rockprops (POR, TOC)",
           "Example: PostPro well table (dispersion)", "Upload a model (.gridb, .grid)",
           "Upload a PostPro well table (.xyz)")
# default wells (world x, y) for the source-rock example: oxic shelf, anoxic basin, open water
SOURCE_ROCK_WELLS = [(4000.0, 5000.0), (9000.0, 5000.0), (14800.0, 5000.0)]


@st.cache_data(show_spinner="Reading the SedArch model…", max_entries=3)
def _model(data: bytes) -> sa.Result:
    return sa.read_result(data)


@st.cache_data(max_entries=3)
def _xyz(data: bytes) -> dict:
    return sa.read_wells_xyz(data)


@st.cache_data(max_entries=6)
def _section(data: bytes, row: float, fine: tuple[str, ...], spacing: float):
    """Fine-grained fraction along the row of the model through y-node row"""
    r = _model(data)
    h = r.horizons()
    j = int(round(row))
    zs = np.arange(h[0, :, j].min() - spacing, h[-1, :, j].max() + spacing, spacing)
    img = np.full((zs.size, r.nx), np.nan)
    for i in range(r.nx):
        lay = sa.layers_at_node(r, i, j)
        if lay.thickness <= 0.01:
            continue
        col = sa.column(lay, spacing, basement=0)
        f = sum(col[f"F_{s}"].fillna(0).to_numpy() for s in fine) if fine else \
            np.zeros(len(col))
        el = col["ELEV"].to_numpy()
        img[:, i] = np.interp(zs, el[::-1], np.asarray(f)[::-1], left=np.nan, right=np.nan)
    x, _ = r.to_world(np.arange(r.nx), np.full(r.nx, j))
    return x, zs, img, h[-1, :, j], h[0, :, j]


def _las(well) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".las", delete=False) as f:
        path = Path(f.name)
    well.to_las(path)
    out = path.read_bytes()
    path.unlink(missing_ok=True)
    return out


def render(well, zmask, top, base, set_well):
    st.subheader("Synthetic wells from SedArch models")
    st.caption("Drill wells into a SedArch_v1 result, or into the output of SedArchPostPro_v1 "
               "(rockprops, crop, fitdepth models, or its wells table). Each step of the model "
               "is a layer: surfaces with the last step's tectonics and the compaction shift, "
               "cut by every later surface, as PostPro takes them. Every sediment type gets a "
               "lithology and the logs follow from the multimineral responses, with kerogen "
               "where the model carries TOC_MAP and rockprops porosity where it carries POR.")
    left, right = st.columns([1, 2.8])
    with left:
        src = st.selectbox("Source", SOURCES, key="sa_src")
        sk = SOURCES.index(src)  # widgets per source: each has its own sediments and coordinates
        model, table, data = None, None, b""
        try:
            if src == SOURCES[0]:
                data = MODEL.read_bytes()
                model = _model(data)
            elif src == SOURCES[1]:
                data = SOURCE_ROCK.read_bytes()
                model = _model(data)
            elif src == SOURCES[2]:
                table = _xyz(WELLS.read_bytes())
            elif src == SOURCES[3]:
                up = st.file_uploader("SedArch_v1 result or PostPro model", type=["gridb", "grid"],
                                      key="sa_upm")
                if up is None:
                    st.info("Upload a result.gridb / .grid from SedArch_v1, or a model written "
                            "by a SedArchPostPro_v1 tool (rockprops adds porosity and "
                            "permeability).")
                    return
                data = up.getvalue()
                model = _model(data)
            else:
                up = st.file_uploader("Well table from PostPro's wells tool", type=["xyz", "txt"],
                                      key="sa_upx")
                if up is None:
                    st.info("Upload the .xyz table written by: python -m sedarchpostpro wells "
                            "model.gridb wells.toml wells.xyz")
                    return
                table = _xyz(up.getvalue())
        except (sa.SedArchError, ValueError, KeyError, IndexError) as e:
            st.error(f"Cannot read this file: {e}")
            return
        if model is not None:
            names, diam = model.sed_names, model.diameters
            st.caption(f"**{model.title or 'Model'}**: {model.nx} × {model.ny} nodes, "
                       f"{model.cellside:g} m apart, {model.nsteps} steps "
                       f"({model.time[0]:g}–{model.time[-1]:g} ka), up to "
                       f"{np.nanmax(model.thickness()):.1f} m of deposit. Maps: "
                       f"{', '.join(k for k in model.maps if k not in names) or 'none'} besides "
                       f"{', '.join(names)}.")
        else:
            first = next(iter(table.values()))
            names = sorted([k for k in first["maps"] if sa._SED.match(k)],
                           key=lambda k: int(k[3:]))
            diam = None
            st.caption(f"{len(table)} wells, {len(first['time'])} steps, maps: "
                       f"{', '.join(first['maps'])}.")
        if not names:
            st.error("This file has no sediment fractions (SED1, SED2, ...).")
            return
        st.markdown("**Lithology of each sediment type**")
        dflt = sa.default_lithologies(names, diam)
        lith = {}
        for k, s in enumerate(names):
            lab = f"{s} ({diam[k]:g} mm)" if diam is not None and len(diam) == len(names) else s
            lith[s] = st.selectbox(lab, sa.LITHOLOGIES, index=sa.LITHOLOGIES.index(dflt[s]),
                                   key=f"sa_l_{s}_{sk}")
        c1, c2 = st.columns(2)
        burial = c1.number_input("Burial of the model top (m)", 0.0, 6000.0, 2000.0, 50.0,
                                 key="sa_bur")
        spacing = c2.number_input("Log spacing (m)", 0.05, 2.0, 0.25, 0.05, key="sa_sp")
        compaction = st.checkbox("Compact by the burial (Athy)", True, key="sa_comp",
                                 help="Each interval keeps its solids and takes Athy's porosity "
                                      "at its buried depth where that is lower, so it thins.")
        c1, c2, c3 = st.columns(3)
        rw = c1.number_input("Rw (ohm.m)", 0.01, 2.0, 0.05, 0.01, key="sa_rw")
        bsm = c2.number_input("Basement (m)", 0.0, 50.0, 5.0, 1.0, key="sa_bsm")
        noise = c3.checkbox("Noise", True, key="sa_noise")

        picks = []
        if model is not None:
            st.markdown("**Wells (world x, y in m)**")
            defaults = []
            if src == SOURCES[0]:
                defaults = [(w["x"], w["y"]) for w in _xyz(WELLS.read_bytes()).values()]
            elif src == SOURCES[1]:
                defaults = list(SOURCE_ROCK_WELLS)
            th = model.thickness()
            i0, j0 = np.unravel_index(np.nanargmax(th), th.shape)
            mid = (model.nx // 2, model.ny // 2)
            for ij in ((i0, j0), mid):
                defaults.append(tuple(float(v) for v in model.to_world(*ij)))
            for k, (dx, dy) in enumerate(defaults[:3]):
                c1, c2, c3 = st.columns([0.6, 1, 1])
                on = c1.checkbox(f"W{k + 1}", k < 2 or src == SOURCES[1], key=f"sa_on{k}_{sk}")
                x = c2.number_input("x", value=float(dx), step=model.cellside, key=f"sa_x{k}_{sk}",
                                    label_visibility="collapsed")
                y = c3.number_input("y", value=float(dy), step=model.cellside, key=f"sa_y{k}_{sk}",
                                    label_visibility="collapsed")
                if on:
                    picks.append((f"W{k + 1}", x, y))
        else:
            sel = st.multiselect("Wells", [f"Well {n}" for n in table],
                                 [f"Well {n}" for n in table][:3], key="sa_xw")
            picks = [(s.replace("Well ", "W"), table[int(s.split()[1])]) for s in sel]

    wells, lays = [], []
    for k, p in enumerate(picks):
        try:
            if model is not None:
                lay = sa.layers_at(model, p[1], p[2])
            else:
                lay = sa.layers_from_xyz(p[1], "PostPro wells table")
        except sa.SedArchError as e:
            left.warning(f"{p[0]}: {e}")
            continue
        if lay.thickness <= 0.01:
            left.warning(f"{p[0]} has no deposit.")
            continue
        lays.append((p[0], lay))
        wells.append(sa.make_well(lay, lith, spacing, burial, rw, f"SEDARCH-{p[0]}", noise, k,
                                  compaction, bsm))

    with right:
        if model is not None:
            c1, c2 = st.columns([1, 1.3])
            th = model.thickness()
            gx, gy = model.to_world(*np.meshgrid(np.arange(model.nx), np.arange(model.ny),
                                                 indexing="ij"))
            if model.rotation == 0:
                mp = go.Figure(go.Heatmap(x=gx[:, 0], y=gy[0], z=th.T, colorscale="YlOrBr",
                                          colorbar=dict(title="m")))
                ext = (np.ptp(gx) + model.cellside) / (np.ptp(gy) + model.cellside)
                if 0.25 <= ext <= 4:  # true aspect, unless a long strip would become a line
                    mp.update_yaxes(scaleanchor="x", constrain="domain")
                    mp.update_xaxes(constrain="domain")
            else:
                mp = go.Figure(go.Scatter(x=gx.ravel(), y=gy.ravel(), mode="markers",
                                          marker=dict(color=th.ravel(), colorscale="YlOrBr",
                                                      size=5, colorbar=dict(title="m"))))
            for name, lay in lays:
                mp.add_trace(go.Scatter(x=[lay.x], y=[lay.y], mode="markers+text", text=[name],
                                        textposition="top center", showlegend=False,
                                        marker=dict(size=11, color="#222", symbol="circle-open",
                                                    line=dict(width=2))))
            mp.update_xaxes(title="x (m)")
            mp.update_yaxes(title="y (m)")
            c1.plotly_chart(layout(mp, 380, title="Preserved deposit thickness and wells"),
                            use_container_width=True)
            row = model.to_node(lays[0][1].x, lays[0][1].y)[1] if lays else model.ny / 2
            fine = tuple(s for s in names if lith[s] in sa.SHALES)
            x, zs, img, top_e, base_e = _section(data, float(row), fine,
                                                 max(0.1, round(float(np.nanmax(th)) / 150, 2)))
            xs = go.Figure(go.Heatmap(x=x, y=zs, z=img, zmin=0, zmax=1,
                                      colorscale=[[0, "#e8c547"], [1, "#4f6d3a"]],
                                      colorbar=dict(title="Shale<br>fraction")))
            xs.add_trace(go.Scatter(x=x, y=top_e, mode="lines", showlegend=False,
                                    line=dict(color="#222", width=1)))
            xs.add_trace(go.Scatter(x=x, y=base_e, mode="lines", showlegend=False,
                                    line=dict(color="#6b4f2a", width=1, dash="dot")))
            for name, lay in lays:
                if abs(model.to_node(lay.x, lay.y)[1] - row) < 0.5:
                    xs.add_vline(x=lay.x, line_color="#c44536", annotation_text=name)
            xs.update_xaxes(title="x (m)")
            xs.update_yaxes(title="Elevation (m, end of the run)")
            c2.plotly_chart(layout(xs, 380, title=f"Section through node row "
                                                  f"{int(round(row))}"),
                            use_container_width=True)
        if not wells:
            st.info("Switch on a well inside the grid.")
            return
        tracks = [("GR", "#3a7d44", None), ("RHOB", "#c44536", None), ("NPHI", "#2a6f97", None),
                  ("DT", "#222", None), ("RT", "#8d6cab", "log")]
        extra = [c for c in ("TOC_TRUE", "PERM_TRUE", "FACIES") if all(c in w for w in wells)]
        cols = [t[0] for t in tracks] + extra[:1] + ["Sediment"]
        nt = len(cols)
        fig = make_subplots(rows=1, cols=nt * len(wells), horizontal_spacing=0.006,
                            subplot_titles=[f"{w.name.split('-')[-1]} {c}" if q == 0 else c
                                            for w in wells for q, c in enumerate(cols)])
        for wi, w in enumerate(wells):
            for q, (name, color, scale) in enumerate(tracks):
                c = wi * nt + q + 1
                fig.add_trace(go.Scatter(x=w[name], y=w.depth, mode="lines", showlegend=False,
                                           line=dict(color=color, width=1)), 1, c)
                if scale:
                    fig.update_xaxes(type="log", row=1, col=c)
            if extra:
                c = wi * nt + len(tracks) + 1
                fig.add_trace(go.Scatter(x=w[extra[0]], y=w.depth, mode="lines",
                                           showlegend=False, line=dict(color="#6b4f2a", width=1)),
                              1, c)
                if extra[0] == "PERM_TRUE":
                    fig.update_xaxes(type="log", row=1, col=c)
            c = wi * nt + nt
            cum = np.zeros(w.depth.shape)
            for g, s in enumerate(names):
                f = np.nan_to_num(w[f"F_{s}"])
                fig.add_trace(go.Scatter(x=cum + f, y=w.depth, mode="lines",
                                         fill="tonextx" if g else "tozerox",
                                         fillcolor=SED_COLORS[g % 7], name=f"{s} ({lith[s]})",
                                         showlegend=wi == 0, hoverinfo="skip",
                                         line=dict(color=SED_COLORS[g % 7], width=0.5)), 1, c)
                cum = cum + f
            fig.update_xaxes(range=[0, 1], row=1, col=c)
        fig.update_yaxes(autorange="reversed", showticklabels=False)
        for wi, w in enumerate(wells):
            c = wi * nt + 1
            fig.update_yaxes(showticklabels=True, row=1, col=c,
                             ticklabelposition="outside" if wi == 0 else "inside")
            for q in range(1, nt):
                fig.update_yaxes(matches=f"y{c if c > 1 else ''}", row=1, col=c + q)
        fig.update_annotations(font_size=10)
        st.plotly_chart(layout(fig, 640, legend=dict(orientation="h", y=-0.08)),
                        use_container_width=True)
        name0, lay0 = lays[0]
        with st.expander(f"Layers at {name0} ({len(lay0.table())} preserved)"):
            st.dataframe(lay0.table().round(4), use_container_width=True, height=260)
    with left:
        pick = st.selectbox("Well to use", [w.name for w in wells], key="sa_pick")
        w = next(w for w in wells if w.name == pick)
        st.download_button(f"Download {pick} (LAS)", _las(w), f"{pick}.las",
                           use_container_width=True)
        if st.button(f"Make {pick} the current well", type="primary", key="sa_use"):
            set_well(w)
            st.session_state["_saved"] = f"Loaded {pick} from the SedArch model"
