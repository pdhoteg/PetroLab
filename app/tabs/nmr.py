"""NMR T2 simulation tab."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from petrolab.modules import nmr
from ui import curve_select, layout, picked, save_curve


@st.cache_data(show_spinner="Simulating and inverting echo trains…", max_entries=8)
def _run(phi, vsh, sw, k, hc, t2_hc, hi_hc, cbw, sigma, te, n_echo, tw, noise, alpha, seed):
    t2 = nmr.bins()
    sim = nmr.simulate(phi, vsh, sw, k, t2, cbw_per_vsh=cbw, sigma=sigma, hc=hc, t2_hc=t2_hc,
                       hi_hc=hi_hc, tw=tw)
    t, e = nmr.echoes(sim["dist"], t2, te, n_echo, noise, seed)
    inv = nmr.invert(e, t2, te, alpha)
    return t2, sim["dist"], inv, t, e


def render(well, zmask, top, base, set_well):
    st.subheader("NMR T2 simulation")
    st.caption("What a CPMG NMR tool would read in this rock, built from the porosity, shale "
               "volume, water saturation and permeability already on the well. The simulated "
               "echo trains are inverted back to T2 distributions, as a tool's processing does, "
               "so you can see what it resolves.")
    left, right = st.columns([1, 2.8])
    with left:
        derived = []
        if well.find("phi") is None and well.find("rhob"):
            st.caption("No porosity curve yet: using density porosity (matrix 2.65, fluid "
                       "1.0 g/cc). Save PHID or PHIE in their tabs for your own.")
            rho = well[well.find("rhob")]
            phi_tmp = np.clip((2.65 - rho) / (2.65 - 1.0), 0, 0.45)
            derived.append("φ")
        if well.find("vsh") is None and well.find("gr"):
            g = well[well.find("gr")]
            lo_, hi_ = np.nanpercentile(g[zmask], [3, 90])
            vsh_tmp = np.clip((g - lo_) / (hi_ - lo_), 0, 1)
            derived.append("Vsh")
        phi_n = "(density porosity)" if "φ" in derived else \
            curve_select(well, "Porosity", "phi", "nmr_phi")
        vsh_n = "(GR index)" if "Vsh" in derived else \
            picked(curve_select(well, "Shale volume", "vsh", "nmr_vsh", optional=True))
        sw_n = picked(curve_select(well, "Water saturation", "sw", "nmr_sw", optional=True))
        k_n = picked(curve_select(well, "Permeability (md)", "perm", "nmr_k", optional=True))
        if phi_n is None:
            return
        hc = st.radio("Hydrocarbon", ["Oil", "Gas", "None"], horizontal=True, key="nmr_hc",
                      help="Hydrocarbon takes the largest pores (water-wet rock) and relaxes "
                           "at its own T2.")
        if hc == "Oil":
            c1, c2 = st.columns(2)
            visc = c1.number_input("Viscosity (cP)", 0.1, 10000.0, 1.0, key="nmr_visc")
            temp = c2.number_input("Temperature (°C)", 10.0, 250.0, 80.0, key="nmr_temp")
            t2_hc, hi_hc = nmr.oil_t2(visc, temp), 1.0
            st.caption(f"Bulk oil T2 ≈ {t2_hc:.0f} ms (Vinegar).")
        elif hc == "Gas":
            c1, c2 = st.columns(2)
            t2_hc = c1.number_input("Gas T2 (ms)", 5.0, 500.0, 40.0, key="nmr_t2g",
                                    help="Short, set by diffusion in the tool's gradient.")
            hi_hc = c2.number_input("Hydrogen index", 0.05, 1.0, 0.4, key="nmr_hig")
        else:
            t2_hc, hi_hc = 1000.0, 1.0
        with st.expander("Rock and acquisition", expanded=False):
            cbw = st.number_input("Clay-bound water per unit Vsh", 0.0, 0.4, 0.10, 0.01,
                                  key="nmr_cbw")
            sigma = st.number_input("Pore-size spread (log10 T2)", 0.1, 1.0, 0.45, 0.05,
                                    key="nmr_sig")
            te = st.number_input("Echo spacing TE (ms)", 0.1, 2.0, 0.2, 0.1, key="nmr_te")
            n_echo = st.number_input("Echoes", 200, 6000, 3000, 100, key="nmr_ne")
            tw = st.number_input("Wait time TW (s)", 0.5, 20.0, 12.0, 0.5, key="nmr_tw")
            noise = st.number_input("Noise per echo (p.u.)", 0.0, 5.0, 0.5, 0.1, key="nmr_noise")
            alpha = st.select_slider("Regularisation", [0.01, 0.1, 1.0, 10.0, 100.0], 1.0,
                                     key="nmr_alpha")
        cutoff = st.selectbox("T2 cutoff", ["33 ms (sandstone)", "92 ms (carbonate)"],
                              key="nmr_cut")
        cut = 33.0 if cutoff.startswith("33") else 92.0
    phi_all = phi_tmp if "φ" in derived else well[phi_n]
    vsh_all = vsh_tmp if "Vsh" in derived else (well[vsh_n] if vsh_n else None)
    m = zmask & np.isfinite(phi_all)
    if m.sum() == 0:
        left.warning("No porosity in the zone.")
        return
    vsh_v = np.nan_to_num(vsh_all[m], nan=0.0) if vsh_all is not None else np.zeros(m.sum())
    sw_v = None if sw_n is None else np.nan_to_num(well[sw_n][m], nan=1.0)
    k_v = None if k_n is None else np.nan_to_num(well[k_n][m], nan=0.01)
    t2, true, inv, t_e, e = _run(phi_all[m], vsh_v, sw_v, k_v,
                                 hc.lower() if hc != "None" else "none", t2_hc, hi_hc, cbw,
                                 sigma, te, int(n_echo), tw * 1000, noise, alpha, 0)
    lt, li = nmr.logs(true, t2, cut), nmr.logs(inv, t2, cut)
    d = well.depth[m]
    with right:
        fig = make_subplots(rows=1, cols=5, shared_yaxes=True, horizontal_spacing=0.02,
                            column_widths=[0.22, 0.22, 0.18, 0.18, 0.2],
                            subplot_titles=["True T2", "Inverted T2", "Porosity (p.u.)",
                                            "Bound / free (p.u.)", "Permeability (md)"])
        zmax = float(np.nanpercentile(true, 99.5))
        for col, dist in ((1, true), (2, inv)):
            fig.add_trace(go.Heatmap(x=np.log10(t2), y=d, z=dist, colorscale="Viridis",
                                     zmin=0, zmax=zmax, showscale=col == 2,
                                     colorbar=dict(title="p.u.", len=0.5, x=1.02)), 1, col)
            fig.add_vline(x=np.log10(cut), line=dict(color="white", dash="dash"), row=1, col=col)
            fig.update_xaxes(tickvals=[0, 1, 2, 3], ticktext=["1", "10", "100", "1000"],
                             title_text="T2 (ms)", row=1, col=col)
        fig.add_trace(go.Scatter(x=100 * phi_all[m] + (cbw * vsh_v * 100), y=d,
                                   name="Input φ + CBW", line=dict(color="#888", width=1)), 1, 3)
        fig.add_trace(go.Scatter(x=li["MPHI"], y=d, name="MPHI", line=dict(color="#222",
                                                                              width=1)), 1, 3)
        for name, color in (("MCBW", "#8d6cab"), ("MBVI", "#2a6f97"), ("MFFI", "#e8a33d")):
            fig.add_trace(go.Scatter(x=li[name], y=d, name=name, line=dict(color=color,
                                                                             width=1)), 1, 4)
        fig.add_trace(go.Scatter(x=li["KSDR"], y=d, name="KSDR", line=dict(color="#c44536",
                                                                             width=1)), 1, 5)
        fig.add_trace(go.Scatter(x=li["KTIM"], y=d, name="KTIM (Coates)",
                                   line=dict(color="#6b8e5a", width=1)), 1, 5)
        if k_n:
            fig.add_trace(go.Scatter(x=well[k_n][m], y=d, name=f"{k_n} (input)",
                                       line=dict(color="#888", width=1, dash="dot")), 1, 5)
        fig.update_xaxes(type="log", range=[-2, 4.5], row=1, col=5)
        fig.update_yaxes(autorange="reversed", title_text=f"Depth ({well.depth_unit})", row=1, col=1)
        layout(fig, 720, legend=dict(orientation="h", y=-0.08))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Light oil sits at long T2, so it inflates T2LM, the free fluid and the "
                   "SDR and Coates permeabilities: a known NMR effect in oil zones. Coates' "
                   "constant C (here 10) is normally calibrated to core.")
        c1, c2 = st.columns(2)
        pick = c1.select_slider("Depth to inspect", options=list(np.round(d, 2)),
                                value=float(np.round(d[len(d) // 2], 2)), key="nmr_depth")
        i = int(np.argmin(np.abs(d - pick)))
        one = go.Figure()
        one.add_trace(go.Scatter(x=t2, y=true[i], name="True", line=dict(color="#888")))
        one.add_trace(go.Scatter(x=t2, y=inv[i], name="Inverted", line=dict(color="#c44536")))
        one.add_vline(x=cut, line_dash="dash", annotation_text="cutoff")
        one.add_vline(x=3, line_dash="dot", annotation_text="CBW")
        one.update_xaxes(type="log", title="T2 (ms)")
        one.update_yaxes(title="p.u. per bin")
        c1.plotly_chart(layout(one, 320, title=f"T2 distribution at {pick}"),
                        use_container_width=True)
        ex = go.Figure(go.Scatter(x=t_e, y=e[i], mode="lines", line=dict(width=1,
                                                                              color="#2a6f97")))
        ex.update_xaxes(title="Time (ms)")
        ex.update_yaxes(title="Amplitude (p.u.)")
        c2.plotly_chart(layout(ex, 320, title="Echo train with noise"), use_container_width=True)
    with left:
        q = st.columns(2)
        q[0].metric("Mean MPHI", f"{np.nanmean(li['MPHI']):.1f} p.u.")
        q[1].metric("Mean T2LM", f"{np.nanmean(li['T2LM']):.0f} ms")
        if st.button("Save NMR logs to well", type="primary", key="nmr_save"):
            for name, unit in (("MPHI", "p.u."), ("MBVI", "p.u."), ("MFFI", "p.u."),
                               ("MCBW", "p.u."), ("T2LM", "ms"), ("KSDR", "md"), ("KTIM", "md")):
                full = np.full(well.depth.shape, np.nan)
                full[m] = li[name]
                well.add_curve(name, full, unit, f"Simulated NMR {name}", "nmr")
            save_curve(well, "MPHI", well["MPHI"],
                       "p.u.", "Simulated NMR total porosity", "nmr",
                       dict(phi=phi_n, vsh=vsh_n, sw=sw_n, k=k_n, hc=hc, te=te, tw=tw,
                            noise=noise, cutoff=cut))
        st.caption("Logs are simulated over the zone of interest and saved there only.")
