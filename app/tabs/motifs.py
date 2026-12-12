"""Gamma-ray motifs and depositional environment tab."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from petrolab.modules import motifs
from ui import curve_select, layout, save_curve


def render(well, zmask, top, base, set_well):
    st.subheader("Gamma-ray motifs and depositional environment")
    left, right = st.columns([1, 2.8])
    with left:
        gr_n = curve_select(well, "Gamma ray", "gr", "mot_gr")
        if gr_n is None:
            return
        gr = well[gr_n]
        c1, c2 = st.columns(2)
        g_lo = c1.number_input("GR clean", value=round(float(np.nanpercentile(gr[zmask], 3)), 1),
                               key="mot_lo")
        g_hi = c2.number_input("GR shale", value=round(float(np.nanpercentile(gr[zmask], 90)), 1),
                               key="mot_hi")
        cut = st.slider("Sand: GR index below", 0.2, 0.8, 0.5, 0.05, key="mot_cut")
        min_t = st.number_input(f"Minimum thickness ({well.depth_unit})", 0.5, 50.0, 3.0, 0.5,
                                key="mot_min")
        sm = st.number_input(f"Smoothing ({well.depth_unit})", 0.0, 10.0, 1.0, 0.25, key="mot_sm")
        gap = st.number_input(f"Join sands split by shale thinner than ({well.depth_unit})", 0.0,
                              10.0, 0.0, 0.5, key="mot_gap")
        with st.expander("Shape thresholds"):
            sl = st.slider("Trend: index change top to base", 0.05, 0.5, 0.15, 0.01, key="mot_sl")
            rg = st.slider("Serrated: roughness above", 0.02, 0.3, 0.09, 0.01, key="mot_rg")
    if g_hi <= g_lo:
        left.error("GR shale must be above GR clean.")
        return
    m = zmask & np.isfinite(gr)
    d = well.depth[m]
    n_sm = max(1, int(round(sm / max(well.step, 1e-6))))
    bodies = motifs.analyse(d, gr[m], g_lo, g_hi, cut, min_t, n_sm, gap, sl, rg)
    stack = motifs.stacking(bodies)
    names = list(motifs.COLORS)
    with right:
        c_log, c_tab = st.columns([1, 1.9])
        fig = make_subplots(rows=1, cols=2, shared_yaxes=True, column_widths=[0.75, 0.25],
                            horizontal_spacing=0.02)
        fig.add_trace(go.Scatter(x=gr[m], y=d, name=gr_n, line=dict(color="#3a7d44", width=1)),
                      1, 1)
        sgr = motifs.smooth(gr[m], n_sm)
        fig.add_trace(go.Scatter(x=sgr, y=d, name="Smoothed", line=dict(color="#222", width=1)),
                      1, 1)
        fig.add_vline(x=g_lo + cut * (g_hi - g_lo), line_dash="dot", row=1, col=1)
        for _, r in bodies.iterrows():
            col = motifs.COLORS[r["SHAPE"]]
            fig.add_shape(type="rect", x0=0, x1=1, y0=r["TOP"], y1=r["BASE"], xref="x2 domain",
                          yref="y", fillcolor=col, line=dict(width=0), opacity=0.85)
            fig.add_annotation(x=0.5, y=(r["TOP"] + r["BASE"]) / 2, xref="x2 domain", yref="y",
                               text=r["SHAPE"][0], showarrow=False, font=dict(color="white"))
        for nm in names:                               # legend entries
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=nm,
                                     marker=dict(symbol="square", size=12,
                                                 color=motifs.COLORS[nm])), 1, 2)
        fig.update_xaxes(title_text=gr_n, row=1, col=1)
        fig.update_xaxes(showticklabels=False, title_text="Motif", row=1, col=2)
        fig.update_yaxes(autorange="reversed", title_text=f"Depth ({well.depth_unit})", row=1, col=1)
        c_log.plotly_chart(layout(fig, 780, legend=dict(orientation="h", y=-0.06)),
                           use_container_width=True)
        with c_tab:
            st.metric("Stacking, base to top", stack["PATTERN"])
            if bodies.empty:
                st.info("No sand bodies with these settings.")
            else:
                show = bodies[["TOP", "BASE", "THICKNESS", "SHAPE", "SLOPE", "ROUGH",
                               "ENVIRONMENT"]].rename(columns={
                    "THICKNESS": "Thick", "SLOPE": "Trend", "ROUGH": "Rough",
                    "ENVIRONMENT": "Possible environments"})
                st.dataframe(show.style.format({"TOP": "{:.1f}", "BASE": "{:.1f}",
                                                "Thick": "{:.1f}", "Trend": "{:+.2f}",
                                                "Rough": "{:.3f}"}),
                             hide_index=True, use_container_width=True, height=330)
                cnt = bodies.groupby("SHAPE")["THICKNESS"].sum().reindex(names).fillna(0)
                bar = go.Figure(go.Bar(x=cnt.index, y=cnt.values,
                                       marker_color=[motifs.COLORS[n] for n in cnt.index]))
                bar.update_yaxes(title=f"Total thickness ({well.depth_unit})")
                st.plotly_chart(layout(bar, 240, title="Thickness by motif"),
                                use_container_width=True)
            st.markdown("\n".join(f"- **{k}**: {v}." for k, v in motifs.ENVIRONMENTS.items()))
            st.caption("Trend is the change in the GR index from top to base of a straight-line "
                       "fit: negative is shalier upward (bell), positive cleaner upward "
                       "(funnel). Shape alone is not diagnostic: confirm with core, cuttings "
                       "and the regional setting.")
    with left:
        st.download_button("Download the sand bodies (CSV)", bodies.to_csv(index=False),
                           f"{well.name}_motifs.csv", use_container_width=True)
        if st.button("Save MOTIF curve to well", type="primary", key="mot_save"):
            code = np.zeros(well.depth.shape)
            code[m] = motifs.shape_curve(d, bodies)
            save_curve(well, "MOTIF", code, "",
                       "GR motif: 0 none, " + ", ".join(f"{i + 1} {n}" for i, n in
                                                        enumerate(names)), "motifs",
                       dict(gr=gr_n, gr_clean=g_lo, gr_shale=g_hi, cutoff=cut, min=min_t))
