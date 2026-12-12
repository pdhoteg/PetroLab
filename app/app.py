"""PetroLab app: one shared well, many petrophysics modules.

Run with:  streamlit run app/app.py
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from petrolab import Well  # noqa: E402
from petrolab import core as corelib  # noqa: E402
from petrolab.modules import archie, pay, porosity, survey, vsh, water  # noqa: E402
from petrolab.modules import flow_units as fu  # noqa: E402
from petrolab.modules import micp  # noqa: E402
from petrolab.modules import multimineral as mm  # noqa: E402
from petrolab.modules import permeability as perm  # noqa: E402
from petrolab.plots import crossplot, log_plot  # noqa: E402

sys.path.insert(0, str(ROOT / "app"))
from ui import curve_select, save_curve, zmean  # noqa: E402
import tabs as extra  # noqa: E402

st.set_page_config(page_title="PetroLab", layout="wide")
if "_flash" in st.session_state:          # message from a save in the previous run
    st.toast(st.session_state.pop("_flash"))


# ----- well state --------------------------------------------------------------
SAMPLES = {"SYNTH-1: sand-shale oil reservoir": "1",
           "SYNTH-2: deep well, source rock, gas sand, overpressure": "2"}


def load_sample(which: str = "1") -> tuple[Well, pd.DataFrame | None]:
    from make_synthetic import build, build_core, build_deep, build_micp, build_pressure
    if which == "2":
        well = build_deep()
        well.pressure = build_pressure()
        return well, None
    well, srv = build()
    well.core = build_core()
    well.micp = build_micp()
    return well, srv


def get_well() -> Well | None:
    return st.session_state.get("well")


def set_well(well: Well, srv: pd.DataFrame | None = None) -> None:
    st.session_state["well"] = well
    st.session_state["survey_raw"] = srv
    st.session_state.pop("zone", None)


def well_bytes(well: Well, suffix: str) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        path = Path(f.name)
    well.save(path)
    data = path.read_bytes()
    path.unlink(missing_ok=True)
    return data


# ----- sidebar: load, zone, inventory, export -------------------------------------
with st.sidebar:
    st.title("PetroLab")
    st.caption("One well, shared by every module.")
    source = st.radio("Load a well", ["Sample well", "LAS file", "CSV file"], horizontal=True)
    if source == "Sample well":
        which = st.selectbox("Sample", list(SAMPLES), label_visibility="collapsed")
        if st.button("Load sample well", use_container_width=True):
            set_well(*load_sample(SAMPLES[which]))
    elif source == "LAS file":
        up = st.file_uploader("LAS 2.0 file", type=["las", "LAS"])
        if up is not None and st.button("Load LAS", use_container_width=True):
            try:
                set_well(Well.from_las(up, name=None))
            except Exception as e:      # show parse problems to the user
                st.error(f"Could not read LAS: {e}")
    else:
        up = st.file_uploader("CSV with a depth column", type=["csv"])
        unit = st.selectbox("Depth unit", ["m", "ft"])
        if up is not None and st.button("Load CSV", use_container_width=True):
            try:
                set_well(Well.from_csv(up, name=Path(up.name).stem, depth_unit=unit))
            except Exception as e:
                st.error(f"Could not read CSV: {e}")

    well = get_well()
    if well is None and "auto_loaded" not in st.session_state:
        st.session_state["auto_loaded"] = True
        set_well(*load_sample())
        well = get_well()

    if well is not None:
        st.divider()
        st.subheader(well.name)
        lo, hi = float(np.nanmin(well.depth)), float(np.nanmax(well.depth))
        st.caption(f"{lo:.1f}–{hi:.1f} {well.depth_unit}, step {well.step:.3f}, "
                   f"{len(well.depth)} samples")
        zone = st.slider("Zone of interest", lo, hi, (lo, hi), key="zone")
        core_up = st.file_uploader("Core data CSV (depth, porosity, permeability)",
                                   type=["csv"], key="core_up")
        if core_up is not None and st.session_state.get("core_name") != core_up.name:
            try:
                well.core = corelib.read_core(core_up)
                st.session_state["core_name"] = core_up.name
            except ValueError as e:
                st.error(str(e))
        if well.core is not None:
            st.caption(f"Core: {len(well.core)} plugs, "
                       f"{well.core['DEPTH'].min():.1f}–{well.core['DEPTH'].max():.1f} {well.depth_unit}")
        micp_up = st.file_uploader("MICP CSV (sample, Pc psi, SHg; depth, φ, k)",
                                   type=["csv"], key="micp_up")
        if micp_up is not None and st.session_state.get("micp_name") != micp_up.name:
            try:
                well.micp = micp.normalise(pd.read_csv(micp_up))
                st.session_state["micp_name"] = micp_up.name
                st.session_state.pop("micp_closure", None)
            except ValueError as e:
                st.error(str(e))
        if well.micp is not None:
            st.caption(f"MICP: {well.micp['SAMPLE'].nunique()} samples")
        st.markdown("**Curves**")
        inv = pd.DataFrame([{"Curve": c.mnemonic, "Unit": c.unit, "From": c.source}
                            for c in well.curves.values()])
        st.dataframe(inv, hide_index=True, use_container_width=True, height=260)
        c1, c2 = st.columns(2)
        c1.download_button("LAS", well_bytes(well, ".las"), f"{well.name}.las",
                           use_container_width=True)
        c2.download_button("CSV", well_bytes(well, ".csv"), f"{well.name}.csv",
                           use_container_width=True)

if well is None:
    st.info("Load a well from the sidebar to begin.")
    st.stop()

top, base = st.session_state.get("zone", (None, None))
zmask = well.interval(top, base)

tabs = st.tabs(["Logs", "Shale volume", "Density porosity", "Formation water",
                "Archie Sw", "Multimineral", "Permeability", "Flow units", "MICP & Sw-height",
                "Pay summary", "Trajectory", "NMR", "TOC & brittleness", "GR motifs",
                "Pore pressure", "Seismic & AVO", "SedArch wells", "Stratigraphy",
                "Machine learning"])

# ----- Logs ----------------------------------------------------------------------
with tabs[0]:
    st.plotly_chart(log_plot(well, top=top, base=base, height=850), use_container_width=True)

# ----- Vsh -----------------------------------------------------------------------
with tabs[1]:
    st.subheader("Shale volume from gamma ray")
    left, right = st.columns([1, 2.4])
    with left:
        gr_name = curve_select(well, "Gamma ray curve", "gr", "vsh_gr")
        if gr_name:
            gr = well[gr_name]
            p_lo, p_hi = vsh.pick_endpoints(gr[zmask])
            gr_clean = st.number_input("GR clean (sand line)", value=round(p_lo, 1), key="vsh_clean")
            gr_shale = st.number_input("GR shale (shale line)", value=round(p_hi, 1), key="vsh_shale")
            model = st.selectbox("Model to save", vsh.MODELS, format_func=vsh.LABELS.get,
                                 key="vsh_model")
            cutoff = st.slider("Vsh cutoff for net-to-gross", 0.0, 1.0, 0.4, 0.05, key="vsh_cut")
    if gr_name and gr_shale > gr_clean:
        results = vsh.compare_models(gr, gr_clean, gr_shale, cutoff)
        ntg = {vsh.LABELS[m]: vsh.net_to_gross(r["vsh"][zmask], cutoff) for m, r in results.items()}
        with left:
            st.dataframe(pd.DataFrame({"Model": ntg.keys(), "Net-to-gross": ntg.values()})
                         .style.format({"Net-to-gross": "{:.2f}"}), hide_index=True,
                         use_container_width=True)
            if st.button(f"Save VSH ({vsh.LABELS[model]}) to well", type="primary"):
                save_curve(well, "VSH", results[model]["vsh"], "v/v",
                           f"Vsh {vsh.LABELS[model]}", "vsh",
                           dict(gr=gr_name, gr_clean=gr_clean, gr_shale=gr_shale, model=model))
        with right:
            igr = np.linspace(0, 1, 101)
            fig = go.Figure([go.Scatter(x=igr, y=vsh.vsh_from_igr(igr, m), name=vsh.LABELS[m])
                             for m in vsh.MODELS])
            fig.update_layout(height=300, xaxis_title="Gamma-ray index", yaxis_title="Vsh",
                              margin=dict(t=20, b=40), plot_bgcolor="white")
            c1, c2 = st.columns(2)
            c1.plotly_chart(fig, use_container_width=True)
            hist = go.Figure(go.Histogram(x=gr[zmask], nbinsx=60, marker_color="#3a7d44"))
            for v, label in ((gr_clean, "clean"), (gr_shale, "shale")):
                hist.add_vline(x=v, line_dash="dash", annotation_text=label)
            hist.update_layout(height=300, xaxis_title=gr_name, margin=dict(t=20, b=40),
                               plot_bgcolor="white")
            c2.plotly_chart(hist, use_container_width=True)
            m = zmask
            prof = go.Figure([go.Scatter(x=results[k]["vsh"][m], y=well.depth[m], name=vsh.LABELS[k],
                                           mode="lines", line=dict(width=1)) for k in vsh.MODELS])
            prof.add_vline(x=cutoff, line_dash="dot")
            prof.update_yaxes(autorange="reversed", title=f"Depth ({well.depth_unit})")
            prof.update_layout(height=520, xaxis_title="Vsh", xaxis_range=[0, 1],
                               margin=dict(t=20), plot_bgcolor="white")
            st.plotly_chart(prof, use_container_width=True)
    elif gr_name:
        left.error("GR shale must be greater than GR clean.")

# ----- Density porosity ----------------------------------------------------------
with tabs[2]:
    st.subheader("Density porosity with error budget")
    left, right = st.columns([1, 2.4])
    with left:
        rhob_name = curve_select(well, "Bulk density curve", "rhob", "phi_rhob")
        lith = st.selectbox("Matrix", list(porosity.MATRIX) + ["custom"], key="phi_lith")
        rho_ma = st.number_input("Matrix density (g/cc)",
                                 value=porosity.MATRIX.get(lith, 2.65), step=0.01,
                                 disabled=lith != "custom", key=f"phi_rma_{lith}")
        fl = st.selectbox("Fluid", list(porosity.FLUID) + ["custom"], key="phi_fl")
        rho_fl = st.number_input("Fluid density (g/cc)", value=porosity.FLUID.get(fl, 1.0),
                                 step=0.01, disabled=fl != "custom", key=f"phi_rfl_{fl}")
        st.markdown("**Uncertainty (1 standard deviation)**")
        sd_b = st.number_input("Bulk density (g/cc)", value=0.015, step=0.005, format="%.3f")
        sd_ma = st.number_input("Matrix density (g/cc)", value=0.010, step=0.005, format="%.3f")
        sd_fl = st.number_input("Fluid density (g/cc)", value=0.050, step=0.01, format="%.3f")
    if rhob_name and rho_ma > rho_fl:
        rhob = well[rhob_name]
        phid = porosity.density_porosity(rhob, rho_ma, rho_fl)
        phid = np.where(np.isfinite(rhob), phid, np.nan)
        eb = porosity.error_budget(rhob, rho_ma, rho_fl, sd_b, sd_ma, sd_fl)
        with left:
            st.metric("Mean φD in zone", f"{zmean(phid, zmask):.3f}",
                      f"± {zmean(eb['sd_phi'], zmask):.3f} (1σ)", delta_color="off")
            if st.button("Save PHID and PHID_SD to well", type="primary"):
                save_curve(well, "PHID", phid, "v/v", "Density porosity", "porosity",
                           dict(rhob=rhob_name, rho_ma=rho_ma, rho_fl=rho_fl))
                well.add_curve("PHID_SD", eb["sd_phi"], "v/v", "1σ of PHID", "porosity")
        with right:
            m = zmask
            d = well.depth[m]
            fig = go.Figure([
                go.Scatter(x=(phid - eb["sd_phi"])[m], y=d, line=dict(width=0), showlegend=False),
                go.Scatter(x=(phid + eb["sd_phi"])[m], y=d, fill="tonextx", line=dict(width=0),
                           fillcolor="rgba(42,111,151,0.25)", name="±1σ"),
                go.Scatter(x=phid[m], y=d, line=dict(color="#2a6f97", width=1), name="φD")])
            fig.update_yaxes(autorange="reversed", title=f"Depth ({well.depth_unit})")
            fig.update_layout(height=600, xaxis_title="Porosity (v/v)", plot_bgcolor="white",
                              margin=dict(t=20))
            c1, c2 = st.columns([2, 1])
            c1.plotly_chart(fig, use_container_width=True)
            share = {k: zmean(v, m) for k, v in eb["share"].items()}
            bar = go.Figure(go.Bar(x=["Bulk density", "Matrix density", "Fluid density"],
                                   y=list(share.values()), marker_color="#c44536"))
            bar.update_layout(height=300, yaxis_title="Share of variance", yaxis_tickformat=".0%",
                              margin=dict(t=30), title="Where the uncertainty comes from",
                              plot_bgcolor="white")
            c2.plotly_chart(bar, use_container_width=True)
            nphi_name = well.find("nphi")
            if nphi_name:
                c2.plotly_chart(crossplot(well[nphi_name][m], rhob[m], color=well.depth[m],
                                          xlabel=nphi_name, ylabel=rhob_name,
                                          color_label="Depth", height=300)
                                .update_yaxes(autorange="reversed"),
                                use_container_width=True)

# ----- Formation water -----------------------------------------------------------
with tabs[3]:
    st.subheader("Rw · salinity · temperature")
    st.caption("Give any two; the third is computed (Arps temperature correction, "
               "Bateman & Konen fit for NaCl).")
    left, right = st.columns([1, 2])
    with left:
        unknown = st.radio("Solve for", ["Rw", "Salinity", "Temperature"], horizontal=True)
        t_unit = st.radio("Temperature unit", ["°C", "°F"], horizontal=True)
        rw_in = st.number_input("Rw (ohm.m)", value=0.05, min_value=0.005, step=0.005,
                                format="%.4f", disabled=unknown == "Rw")
        ppm_in = st.number_input("NaCl salinity (ppm)", value=50000.0, min_value=100.0,
                                 step=1000.0, disabled=unknown == "Salinity")
        t_in = st.number_input(f"Temperature ({t_unit})", value=80.0 if t_unit == "°C" else 176.0,
                               disabled=unknown == "Temperature")
        t_f = float(water.c_to_f(t_in)) if t_unit == "°C" else t_in
        try:
            res = water.solve(rw=None if unknown == "Rw" else rw_in,
                              ppm=None if unknown == "Salinity" else ppm_in,
                              t_f=None if unknown == "Temperature" else t_f)
            st.metric("Rw", f"{res['rw']:.4f} ohm.m")
            st.metric("Salinity", f"{res['ppm']:,.0f} ppm NaCl")
            st.metric("Temperature", f"{res['t_c']:.1f} °C  /  {res['t_f']:.1f} °F")
            if st.button("Use this Rw for the well", type="primary"):
                well.params["water"] = res
                st.toast(f"Rw = {res['rw']:.4f} ohm.m stored on the well")
        except ValueError as e:
            st.error(str(e))
            res = None
    with right:
        ppm = np.logspace(3, 5.5, 80)
        fig = go.Figure()
        for tc in (25, 50, 75, 100, 150):
            fig.add_trace(go.Scatter(x=ppm, y=water.rw_from_salinity(ppm, water.c_to_f(tc)),
                                     name=f"{tc} °C", mode="lines"))
        if res:
            fig.add_trace(go.Scatter(x=[res["ppm"]], y=[res["rw"]], mode="markers",
                                     marker=dict(size=12, color="black", symbol="x"),
                                     name="Answer"))
        fig.update_layout(height=520, xaxis_type="log", yaxis_type="log",
                          xaxis_title="NaCl salinity (ppm)", yaxis_title="Rw (ohm.m)",
                          plot_bgcolor="white", margin=dict(t=20))
        st.plotly_chart(fig, use_container_width=True)

# ----- Archie ----------------------------------------------------------------------
with tabs[4]:
    st.subheader("Archie water saturation")
    left, right = st.columns([1, 2.4])
    with left:
        phi_name = curve_select(well, "Porosity curve", "phi", "ar_phi", prefer="PHID")
        rt_name = curve_select(well, "Deep resistivity curve", "rt", "ar_rt")
        rw_default = well.params.get("water", {}).get("rw", 0.05)
        rw_a = st.number_input("Rw (ohm.m)", value=float(round(rw_default, 4)), step=0.005,
                               format="%.4f", key=f"ar_rw_{rw_default:.5f}")
        c1, c2, c3 = st.columns(3)
        a = c1.number_input("a", value=1.0, step=0.05)
        m_exp = c2.number_input("m", value=2.0, step=0.05)
        n_exp = c3.number_input("n", value=2.0, step=0.05)
    if phi_name and rt_name:
        phi_c, rt_c = well[phi_name], well[rt_name]
        sw = archie.sw_archie(rt_c, phi_c, rw_a, a, m_exp, n_exp)
        sw = np.where(np.isfinite(phi_c) & np.isfinite(rt_c) & (phi_c > 0), sw, np.nan)
        with left:
            if st.button("Save SW and BVW to well", type="primary"):
                save_curve(well, "SW", sw, "v/v", "Archie Sw", "archie",
                           dict(phi=phi_name, rt=rt_name, rw=rw_a, a=a, m=m_exp, n=n_exp))
                well.add_curve("BVW", phi_c * sw, "v/v", "Bulk volume water", "archie")
        with right:
            mz = zmask & np.isfinite(sw)
            c1, c2 = st.columns(2)
            vsh_col = well["VSH"][mz] if "VSH" in well else None
            pk = crossplot(phi_c[mz], rt_c[mz], color=vsh_col, xlabel=f"{phi_name} (v/v)",
                           ylabel=f"{rt_name} (ohm.m)", log_x=True, log_y=True,
                           color_label="VSH", height=460)
            for s, (pp, rr) in archie.pickett_lines(rw_a, a, m_exp, n_exp).items():
                pk.add_trace(go.Scatter(x=pp, y=rr, mode="lines", name=f"Sw {s:.0%}",
                                        line=dict(dash="dash" if s < 1 else "solid", width=1)))
            pk.update_layout(title="Pickett plot", showlegend=True,
                             legend=dict(orientation="h", y=-0.2),
                             xaxis_range=[np.log10(0.01), np.log10(0.5)],
                             yaxis_range=[np.log10(0.1), np.log10(1000)])
            c1.plotly_chart(pk, use_container_width=True)
            prof = go.Figure([go.Scatter(x=sw[zmask], y=well.depth[zmask], name="Sw",
                                           line=dict(color="#2a6f97", width=1))])
            prof.update_yaxes(autorange="reversed", title=f"Depth ({well.depth_unit})")
            prof.update_layout(height=460, xaxis_title="Sw (v/v)", xaxis_range=[0, 1],
                               plot_bgcolor="white", margin=dict(t=30), title="Sw profile")
            c2.plotly_chart(prof, use_container_width=True)

        st.markdown("#### Sensitivity in the zone")
        res_mask = zmask & np.isfinite(sw) & (sw < 0.99)
        if "VSH" in well:
            res_mask &= well["VSH"] <= 0.4
        if not res_mask.any():
            st.info("No reservoir samples in the zone to analyse.")
        else:
            base_p = {"a": a, "m": m_exp, "n": n_exp, "rw": rw_a,
                      "rt": float(np.nanmedian(rt_c[res_mask])),
                      "phi": float(np.nanmedian(phi_c[res_mask]))}
            st.caption(f"Base case uses the zone medians of reservoir samples "
                       f"(Vsh ≤ 0.4 where VSH exists): φ = {base_p['phi']:.3f}, "
                       f"Rt = {base_p['rt']:.2f} ohm.m.")
            spread = st.slider("Range around base (±%)", 1, 50, 10)
            rows = []
            for k, v in base_p.items():
                rows.append({"Parameter": k, "Low": v * (1 - spread / 100), "Base": v,
                             "High": v * (1 + spread / 100)})
            table = st.data_editor(pd.DataFrame(rows), hide_index=True, disabled=["Parameter", "Base"],
                                   key=f"ar_table_{spread}_{rw_a}_{a}_{m_exp}_{n_exp}")
            low = dict(zip(table["Parameter"], table["Low"]))
            high = dict(zip(table["Parameter"], table["High"]))
            mode = dict(zip(table["Parameter"], table["Base"]))
            c1, c2 = st.columns(2)
            torn = archie.tornado(base_p, low, high)
            base_sw = torn[0]["base"]
            tf = go.Figure()
            labels = [r["param"] for r in torn][::-1]
            tf.add_trace(go.Bar(y=labels, x=[r["sw_low"] - base_sw for r in torn][::-1],
                                base=base_sw, orientation="h", name="Low value",
                                marker_color="#2a6f97"))
            tf.add_trace(go.Bar(y=labels, x=[r["sw_high"] - base_sw for r in torn][::-1],
                                base=base_sw, orientation="h", name="High value",
                                marker_color="#c44536"))
            tf.add_vline(x=base_sw, line_color="black")
            tf.update_layout(barmode="overlay", height=360, xaxis_title="Sw",
                             title=f"Tornado (base Sw = {base_sw:.3f})", plot_bgcolor="white",
                             margin=dict(t=40))
            c1.plotly_chart(tf, use_container_width=True)
            mc = archie.monte_carlo(low, mode, high, 20000, seed=0)
            p = mc["sw_pct"]
            hf = go.Figure(go.Histogram(x=mc["sw"], nbinsx=60, marker_color="#3a7d44"))
            for name, val in p.items():
                hf.add_vline(x=val, line_dash="dash", annotation_text=f"{name} {val:.3f}")
            hf.update_layout(height=360, xaxis_title="Sw", plot_bgcolor="white",
                             title="Monte Carlo, triangular inputs (20 000 draws)",
                             margin=dict(t=40))
            c2.plotly_chart(hf, use_container_width=True)

# ----- Multimineral ----------------------------------------------------------------
MM_KINDS = {"GR": "gr", "RHOB": "rhob", "NPHI": "nphi", "DT": "dt", "PEF": "pef", "RT": "rt"}
MM_COLORS = {"Quartz": "#f2d16b", "Calcite": "#8fc1e3", "Dolomite": "#b08fd8",
             "Anhydrite": "#d9d9d9", "Halite": "#f5f5f5", "Pyrite": "#c9a227",
             "Shale": "#6b8e5a", "Illite": "#4f7f4f", "Kaolinite": "#a7c4a0",
             "Smectite": "#89a86b", "Chlorite": "#3f6b4a", "Water": "#2a6f97",
             "Oil": "#c44536", "Gas": "#e8a33d"}

with tabs[5]:
    st.subheader("Multimineral solver")
    st.caption("Volumes of minerals and fluids from several logs at once: non-negative "
               "least squares, each log weighted by its uncertainty, volumes summing to one. "
               "Resistivity enters through (1/Rt)^(1/n), which assumes m = n.")
    left, right = st.columns([1, 2.4])
    with left:
        chosen = st.multiselect("Components", list(mm.LIBRARY.index),
                                default=["Quartz", "Shale", "Water", "Oil"], key="mm_comps")
        st.markdown("**Logs**")
        mapping = {}
        for log, kind in MM_KINDS.items():
            opts = ["(not used)"] + well.candidates(kind)
            found = well.find(kind)
            idx = opts.index(found) if found in opts else 0
            pick = st.selectbox(mm.LOG_LABELS[log], opts, index=idx, key=f"mm_log_{log}")
            if pick != "(not used)":
                mapping[log] = pick
        if "PEF" in mapping and "RHOB" not in mapping:
            st.warning("PEF needs a density log; PEF is left out.")
            mapping.pop("PEF")
        rw_mm = float(well.params.get("water", {}).get("rw", 0.05))
        c1, c2 = st.columns(2)
        n_mm = c1.number_input("m = n", value=2.0, step=0.1, key="mm_n")
        a_mm = c2.number_input("a", value=1.0, step=0.05, key="mm_a")
        rw_mm = st.number_input("Rw (ohm.m)", value=rw_mm, step=0.005, format="%.4f",
                                key=f"mm_rw_{rw_mm:.5f}")
        with st.expander("Log uncertainties (1σ)"):
            sig = {}
            for log in mm.LOGS:
                label = f"{log} (fraction of reading)" if log == "RT" else log
                sig[log] = st.number_input(label, value=float(mm.SIGMA[log]),
                                           format="%.3f", key=f"mm_sig_{log}")
    if len(chosen) < 2:
        right.info("Choose at least two components.")
    elif not mapping:
        right.info("Choose at least one log.")
    else:
        # Starting responses: library, with GR and shale resistivity from the well.
        resp = mm.LIBRARY.loc[chosen].copy()
        if "GR" in mapping:
            ep = mm.pick_endpoints(well[mapping["GR"]][zmask],
                                   well[mapping["RT"]][zmask] if "RT" in mapping else
                                   np.full(zmask.sum(), np.nan))
            clays = [c for c in chosen if mm.LIBRARY.loc[c, "R"] == mm.LIBRARY.loc[c, "R"]
                     and mm.LIBRARY.loc[c, "Kind"] == "mineral"]
            for c in clays:
                resp.loc[c, "GR"] = round(ep["gr_shale"], 1)
                if "RT" in mapping:
                    resp.loc[c, "R"] = round(ep["rsh"], 2)
            for c in chosen:
                if c not in clays and mm.LIBRARY.loc[c, "Kind"] == "mineral":
                    resp.loc[c, "GR"] = round(ep["gr_clean"], 1)
        if "Water" in resp.index:
            resp.loc["Water", "R"] = a_mm * rw_mm
        with right:
            st.markdown("**Component responses** (edit to suit the well; NPHI in the "
                        "neutron log's own units; R blank = non-conductive)")
            table = st.data_editor(
                resp.reset_index(), hide_index=True, use_container_width=True,
                disabled=["Component", "Kind"],
                key=f"mm_tab_{'_'.join(chosen)}_{a_mm}_{rw_mm}_{'_'.join(mapping)}")
            comps = table.set_index("Component")
            n_eq = len(mapping) + 1
            if n_eq < len(chosen):
                st.warning(f"{len(chosen)} components but only {n_eq} equations "
                           f"({len(mapping)} logs + sum to one): the answer is not unique. "
                           "Add logs or drop components.")
            data = {log: well[name] for log, name in mapping.items()}
            res = mm.solve(data, comps, sig, n_mm)

            vols = res.volumes
            m_ = zmask
            dep = well.depth[m_]
            c1, c2, c3 = st.columns([1.3, 1.6, 0.6])
            vt = go.Figure()
            cum = np.zeros(m_.sum())
            for i, comp in enumerate(vols.columns):
                v = np.nan_to_num(vols[comp].to_numpy()[m_])
                cum = cum + v
                vt.add_trace(go.Scatter(x=cum.copy(), y=dep, mode="lines", name=comp,
                                        line=dict(width=0.5, color=MM_COLORS.get(comp, "#888")),
                                        fill="tozerox" if i == 0 else "tonextx",
                                        fillcolor=MM_COLORS.get(comp, "#888")))
            vt.update_xaxes(range=[0, 1], title="Bulk volume")
            vt.update_yaxes(autorange="reversed", title=f"Depth ({well.depth_unit})")
            vt.update_layout(height=640, plot_bgcolor="white", margin=dict(t=30),
                             title="Volumes", legend=dict(orientation="h", y=-0.08))
            c1.plotly_chart(vt, use_container_width=True)

            logs_used = list(res.modelled.columns)
            rec = make_subplots(rows=1, cols=len(logs_used), shared_yaxes=True,
                                horizontal_spacing=0.02, subplot_titles=logs_used)
            for j, log in enumerate(logs_used, start=1):
                rec.add_trace(go.Scatter(x=data[log][m_], y=dep, mode="lines", name="Measured",
                                           line=dict(color="#444", width=1), showlegend=j == 1),
                              row=1, col=j)
                rec.add_trace(go.Scatter(x=res.modelled[log].to_numpy()[m_], y=dep,
                                           mode="lines", name="Modelled",
                                           line=dict(color="#c44536", width=1),
                                           showlegend=j == 1), row=1, col=j)
                if log == "RT":
                    rec.update_xaxes(type="log", row=1, col=j)
                if log == "NPHI":
                    rec.update_xaxes(autorange="reversed", row=1, col=j)
            rec.update_yaxes(autorange="reversed")
            rec.update_layout(height=640, plot_bgcolor="white", margin=dict(t=40),
                              legend=dict(orientation="h", y=-0.08))
            c2.plotly_chart(rec, use_container_width=True)
            mf = go.Figure(go.Scatter(x=res.misfit[m_], y=dep, mode="lines",
                                        line=dict(color="#8a5a9e", width=1)))
            mf.add_vline(x=1, line_dash="dash")
            mf.update_yaxes(autorange="reversed", showticklabels=False)
            mf.update_layout(height=640, plot_bgcolor="white", margin=dict(t=30),
                             title="Misfit (σ)")
            c3.plotly_chart(mf, use_container_width=True)
            st.caption("Misfit is the RMS of the residuals in units of each log's σ: about 1 "
                       "means the model explains the logs within their uncertainty; well above "
                       "1 means a component or response is missing or wrong.")
        with left:
            q = st.columns(2)
            q[0].metric("Median misfit (σ)", f"{np.nanmedian(res.misfit[zmask]):.2f}")
            q[1].metric("Mean porosity", f"{np.nanmean(res.porosity[zmask]):.3f}")
            if st.button("Save volumes, PHI_MM, SW_MM to well", type="primary"):
                for comp in vols.columns:
                    well.add_curve(f"V_{comp.upper()}", vols[comp].to_numpy(), "v/v",
                                   f"{comp} bulk volume", "multimineral")
                well.add_curve("SW_MM", res.sw, "v/v", "Sw from multimineral", "multimineral")
                well.add_curve("MM_MISFIT", res.misfit, "", "Multimineral misfit (σ)",
                               "multimineral")
                save_curve(well, "PHI_MM", res.porosity, "v/v", "Porosity from multimineral",
                           "multimineral",
                           dict(components=comps.reset_index().to_dict("records"),
                                logs=mapping, sigma=sig, n=n_mm))
        with st.expander("Synthetic check: can these logs resolve these components?"):
            st.caption("Logs are made from 300 random but known mixtures of the components "
                       "above, noise at the stated σ is added, and the solver inverts them. "
                       "A large error means the logs cannot tell those components apart.")
            chk = mm.synthetic_check(comps, list(mapping), 300, sig, n_exp=n_mm, seed=0)
            c1, c2 = st.columns([1, 2])
            bar = go.Figure(go.Bar(x=chk["rms"].index, y=chk["rms"].values,
                                   marker_color=[MM_COLORS.get(c, "#888") for c in chk["rms"].index],
                                   marker_line=dict(color="#444", width=0.5)))
            bar.update_layout(height=340, yaxis_title="RMS volume error", plot_bgcolor="white",
                              margin=dict(t=30), title="Error per component")
            c1.plotly_chart(bar, use_container_width=True)
            sc = go.Figure()
            for comp in chk["true"].columns:
                sc.add_trace(go.Scatter(x=chk["true"][comp], y=chk["recovered"][comp],
                                          mode="markers", name=comp, marker=dict(
                                              size=4, color=MM_COLORS.get(comp, "#888"),
                                              line=dict(color="#444", width=0.3))))
            sc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", showlegend=False,
                                    line=dict(dash="dash", color="#888")))
            sc.update_layout(height=340, xaxis_title="True volume", yaxis_title="Recovered",
                             plot_bgcolor="white", margin=dict(t=30), title="True against recovered")
            c2.plotly_chart(sc, use_container_width=True)

# ----- Permeability ----------------------------------------------------------------
with tabs[6]:
    st.subheader("Permeability from logs")
    st.caption("Timur, Tixier and Coates from porosity and irreducible water saturation; "
               "for sandstones. Optionally calibrated to core.")
    left, right = st.columns([1, 2.4])
    with left:
        kphi_name = curve_select(well, "Porosity curve", "phi", "k_phi", prefer="PHID")
        sw_name = well.find("sw") or ("SW" if "SW" in well else None)
        swi_options = (["Sw curve", "Buckles number"] if sw_name else ["Buckles number"])
        swi_src = st.radio("Irreducible water saturation from", swi_options, key="k_swi_src")
    if kphi_name:
        kphi = well[kphi_name]
        with left:
            if swi_src == "Sw curve":
                st.caption("Only valid at irreducible saturation: below a contact Sw is not "
                           "Swi and k comes out far too low. Use the Buckles number there.")
                sw_curve = st.selectbox("Sw curve", well.candidates("sw"), key="k_sw")
                swi = perm.swi_from_sw(well[sw_curve])
                buckles_c = None
            else:
                default_c = 0.04
                if sw_name:
                    bm = zmask & (well[sw_name] < 0.95)
                    if "VSH" in well:
                        bm &= well["VSH"] <= 0.4
                    est = perm.buckles_number(kphi, well[sw_name], bm)
                    if np.isfinite(est):
                        default_c = round(est, 4)
                buckles_c = st.number_input("Buckles number (φ·Swi)", value=float(default_c),
                                            min_value=0.005, max_value=0.2, step=0.005,
                                            format="%.4f", key=f"k_c_{default_c}")
                swi = perm.swi_from_buckles(kphi, buckles_c)
            vsh_cut = None
            if "VSH" in well:
                vsh_cut = st.slider("Blank k where Vsh >", 0.0, 1.0, 0.5, 0.05, key="k_vcut")
            phi_cut = st.slider("Blank k where φ <", 0.0, 0.2, 0.03, 0.01, key="k_pcut")
            model = st.selectbox("Model to save", perm.MODELS, format_func=perm.LABELS.get,
                                 key="k_model")
        ks = {m: perm.apply_cutoffs(perm.permeability(kphi, swi, m),
                                    well["VSH"] if "VSH" in well else None, kphi,
                                    vsh_cut, phi_cut)
              for m in perm.MODELS}
        core = well.core
        cals = {}
        if core is not None and len(core):
            in_log = (core["DEPTH"] >= well.depth.min()) & (core["DEPTH"] <= well.depth.max())
            cdepth = core["DEPTH"][in_log].to_numpy()
            ck = core["K"][in_log].to_numpy()
            with left:
                calibrate = st.checkbox("Calibrate to core", value=True, key="k_cal")
                fit_slope = st.checkbox("Fit slope as well as multiplier", value=True,
                                        key="k_slope", disabled=not calibrate)
            for m in perm.MODELS:
                at_core = corelib.at_log_depths(cdepth, well.depth, ks[m], max_gap=2 * well.step)
                cals[m] = (at_core, perm.calibrate(at_core, ck, fit_slope))
        else:
            calibrate = False
            with left:
                st.caption("Load core data in the sidebar to calibrate.")
        k_save = ks[model]
        if calibrate and model in cals:
            k_save = np.where(np.isfinite(ks[model]), perm.apply_calibration(ks[model],
                                                                              cals[model][1]),
                              np.nan)
        with left:
            label = f"Save PERM ({perm.LABELS[model]}{', calibrated' if calibrate else ''})"
            if st.button(label, type="primary"):
                p = dict(phi=kphi_name, swi=swi_src, buckles=buckles_c, model=model,
                         vsh_cut=vsh_cut, phi_cut=phi_cut)
                if calibrate:
                    p["calibration"] = {k: v for k, v in cals[model][1].items()}
                save_curve(well, "PERM", k_save, "md",
                           f"k {perm.LABELS[model]}{' core-calibrated' if calibrate else ''}",
                           "permeability", p)
                well.add_curve("SWI", swi, "v/v", "Irreducible Sw used for k", "permeability")
        with right:
            if cals:
                rows = [{"Model": perm.LABELS[m], "Pairs": c["n"],
                         "RMS log error, raw": c["rms_before"],
                         "RMS log error, calibrated": c["rms_after"], "R²": c["r2"],
                         "Multiplier 10^a": 10 ** c["a"], "Slope b": c["b"]}
                        for m, (_, c) in cals.items()]
                st.dataframe(pd.DataFrame(rows).style.format(
                    {c: "{:.2f}" for c in rows[0] if c not in ("Model", "Pairs")}),
                    hide_index=True, use_container_width=True)
            c1, c2 = st.columns([1, 1.2])
            m_ = zmask
            prof = go.Figure()
            for i, mm in enumerate(perm.MODELS):
                prof.add_trace(go.Scatter(x=ks[mm][m_], y=well.depth[m_], mode="lines",
                                            name=perm.LABELS[mm], line=dict(width=1)))
            if calibrate:
                prof.add_trace(go.Scatter(x=k_save[m_], y=well.depth[m_], mode="lines",
                                            name=f"{perm.LABELS[model]} calibrated",
                                            line=dict(width=2, color="black")))
            if core is not None:
                cm = (core["DEPTH"] >= (top or -np.inf)) & (core["DEPTH"] <= (base or np.inf))
                prof.add_trace(go.Scatter(x=core["K"][cm], y=core["DEPTH"][cm], mode="markers",
                                          name="Core", marker=dict(size=5, color="#c44536")))
            prof.update_xaxes(type="log", range=[-3, 4], title="k (md)")
            prof.update_yaxes(autorange="reversed", title=f"Depth ({well.depth_unit})")
            prof.update_layout(height=620, plot_bgcolor="white", margin=dict(t=20),
                               legend=dict(orientation="h", y=-0.1))
            c1.plotly_chart(prof, use_container_width=True)
            if cals:
                xp = go.Figure()
                for mm, (at_core, _) in cals.items():
                    xp.add_trace(go.Scatter(x=at_core, y=ck, mode="markers", name=perm.LABELS[mm],
                                            marker=dict(size=5)))
                if calibrate:
                    at_core, cal = cals[model]
                    xs = np.logspace(-3, 5, 20)
                    xp.add_trace(go.Scatter(x=xs, y=perm.apply_calibration(xs, cal), mode="lines",
                                            name="Calibration", line=dict(color="black")))
                xp.add_trace(go.Scatter(x=[1e-3, 1e5], y=[1e-3, 1e5], mode="lines", name="1:1",
                                        line=dict(dash="dash", color="#888")))
                xp.update_xaxes(type="log", title="Log k (md)", range=[-3, 4.5])
                xp.update_yaxes(type="log", title="Core k (md)", range=[-3, 4.5])
                xp.update_layout(height=320, plot_bgcolor="white", margin=dict(t=30),
                                 title="Core against log k")
                c2.plotly_chart(xp, use_container_width=True)
            if sw_name:
                bk = crossplot(kphi[m_], well[sw_name][m_],
                               color=well["VSH"][m_] if "VSH" in well else None,
                               xlabel=f"{kphi_name} (v/v)", ylabel=f"{sw_name} (v/v)",
                               color_label="VSH", height=300)
                ph = np.linspace(0.03, 0.4, 60)
                for c in (0.02, 0.04, 0.06, 0.08) + ((buckles_c,) if buckles_c else ()):
                    bk.add_trace(go.Scatter(x=ph, y=np.clip(c / ph, 0, 1), mode="lines",
                                            line=dict(dash="dot", width=1,
                                                      color="black" if c == buckles_c else "#888"),
                                            name=f"BVW {c:.3f}", showlegend=False))
                bk.update_layout(title="Buckles plot (lines of constant φ·Sw)",
                                 xaxis_range=[0, 0.4], yaxis_range=[0, 1.05], margin=dict(t=30))
                c2.plotly_chart(bk, use_container_width=True)

# ----- Flow units ------------------------------------------------------------------
with tabs[7]:
    st.subheader("Flow units and rock types")
    sources = []
    if well.core is not None and len(well.core):
        sources.append("Core plugs")
    if "PERM" in well:
        sources.append("Log curves")
    if not sources:
        st.info("Load core data in the sidebar, or save a PERM curve in the Permeability tab.")
    else:
        left, right = st.columns([1, 2.6])
        with left:
            src = st.radio("Data", sources, key="fu_src")
            if src == "Core plugs":
                c = well.core
                cm = (c["DEPTH"] >= (top or -np.inf)) & (c["DEPTH"] <= (base or np.inf))
                d, k_, p_ = (c[col][cm].to_numpy(float) for col in ("DEPTH", "K", "PHI"))
            else:
                fphi = curve_select(well, "Porosity curve", "phi", "fu_phi", prefer="PHID")
                ok = zmask & np.isfinite(well["PERM"]) & np.isfinite(well[fphi]) & (well[fphi] > 0)
                d, k_, p_ = well.depth[ok], well["PERM"][ok], well[fphi][ok]
            min_n = st.slider("Smallest unit (samples)", 1, 20, 4, key="fu_min")
        if d.size < 2:
            right.info("Not enough samples in the zone.")
        else:
            r35 = fu.winland_r35(k_, p_)
            cls = fu.pore_class(r35)
            labels = fu.units_from_classes(d, cls, min_n)
            table = fu.unit_table(d, k_, p_, labels)
            lor = fu.lorenz(k_, p_, fu.thickness(d))
            smlp = fu.stratigraphic_profile(d, k_, p_)
            with left:
                st.metric("Lorenz coefficient", f"{lor['lc']:.2f}",
                          "0 = uniform, 1 = all flow in one bed", delta_color="off")
                st.metric("Flow units", f"{len(table)}")
                if src == "Log curves" and st.button("Save R35, FZI, FLOW_UNIT to well",
                                                     type="primary"):
                    r35_full = np.full_like(well.depth, np.nan)
                    fzi_full = np.full_like(well.depth, np.nan)
                    fu_full = np.full_like(well.depth, np.nan)
                    r35_full[ok] = r35
                    fzi_full[ok] = fu.fzi(k_, p_)
                    fu_full[ok] = labels
                    save_curve(well, "R35", r35_full, "um", "Winland R35", "flow_units",
                               dict(source=src, min_samples=min_n))
                    well.add_curve("FZI", fzi_full, "um", "Flow zone indicator", "flow_units")
                    well.add_curve("FLOW_UNIT", fu_full, "", "Flow unit number", "flow_units")
            with right:
                c1, c2, c3 = st.columns(3)
                kp = go.Figure()
                for name in fu.CLASS_NAMES:
                    sel = cls == name
                    if sel.any():
                        kp.add_trace(go.Scatter(x=p_[sel], y=k_[sel], mode="markers", name=name,
                                                marker=dict(size=5, color=fu.CLASS_COLORS[name])))
                ph = np.linspace(0.02, 0.4, 50)
                for r in (0.1, 0.5, 2, 10):
                    kp.add_trace(go.Scatter(x=ph, y=fu.winland_k(r, ph), mode="lines",
                                            line=dict(dash="dot", color="#666", width=1),
                                            name=f"R35 {r} µm", showlegend=False))
                    kp.add_annotation(x=0.4, y=np.log10(fu.winland_k(r, 0.4)), text=f"{r} µm",
                                      showarrow=False, xanchor="left", font_size=10)
                kp.update_xaxes(range=[0, 0.42], title="Porosity (v/v)")
                kp.update_yaxes(type="log", range=[-3, 4], title="k (md)")
                kp.update_layout(height=380, plot_bgcolor="white", margin=dict(t=30, r=40),
                                 title="Winland k–φ", legend=dict(orientation="h", y=-0.25))
                c1.plotly_chart(kp, use_container_width=True)
                lp = go.Figure([go.Scatter(x=lor["storage"], y=lor["flow"], mode="lines",
                                           name="Lorenz", line=dict(color="#2a6f97")),
                                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Uniform",
                                           line=dict(dash="dash", color="#888"))])
                lp.update_layout(height=380, plot_bgcolor="white", margin=dict(t=30),
                                 title=f"Lorenz plot (Lc = {lor['lc']:.2f})",
                                 xaxis_title="Cumulative storage φh", showlegend=False,
                                 yaxis_title="Cumulative flow capacity kh")
                c2.plotly_chart(lp, use_container_width=True)
                sp = go.Figure(go.Scatter(x=smlp["storage"], y=smlp["flow"], mode="lines+markers",
                                          marker=dict(size=3), line=dict(color="#3a7d44")))
                sp.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                        line=dict(dash="dash", color="#888")))
                sp.update_layout(height=380, plot_bgcolor="white", margin=dict(t=30),
                                 title="Stratigraphic flow profile", showlegend=False,
                                 xaxis_title="Cumulative storage (depth order)",
                                 yaxis_title="Cumulative flow capacity")
                c3.plotly_chart(sp, use_container_width=True)
                c1, c2 = st.columns([1, 2.2])
                tr = go.Figure()
                for name in fu.CLASS_NAMES:
                    sel = cls == name
                    if sel.any():
                        tr.add_trace(go.Bar(x=r35[sel], y=d[sel], orientation="h", name=name,
                                            marker_color=fu.CLASS_COLORS[name],
                                            width=max(np.median(np.diff(d)), 0.1),
                                            showlegend=False))
                for _, row in table.iterrows():
                    tr.add_hline(y=row["Top"], line=dict(color="#333", width=1, dash="dot"))
                tr.update_xaxes(type="log", title="R35 (µm)")
                tr.update_yaxes(autorange="reversed", title=f"Depth ({well.depth_unit})")
                tr.update_layout(height=460, plot_bgcolor="white", margin=dict(t=20),
                                 barmode="overlay")
                c1.plotly_chart(tr, use_container_width=True)
                c2.dataframe(table.style.format({
                    "Top": "{:.2f}", "Base": "{:.2f}", "Mean φ": "{:.3f}",
                    "Geo-mean k (md)": "{:.2f}", "Median R35 (µm)": "{:.2f}",
                    "Storage %": "{:.1f}", "Flow capacity %": "{:.1f}", "Speed": "{:.2f}"}),
                    hide_index=True, use_container_width=True, height=460)

# ----- MICP and saturation-height --------------------------------------------------
LAM = "Lambda (Sw = a·Pc^−λ + b from RQI)"
with tabs[8]:
    st.subheader("MICP and saturation-height")
    mdat = well.micp
    if mdat is None or not len(mdat):
        st.info("Load an MICP table in the sidebar (columns SAMPLE, PC in psi air–mercury, "
                "SHG as fraction or % of pore volume; DEPTH, PHI and K for saturation-height). "
                "The sample well comes with one.")
    else:
        names = list(dict.fromkeys(mdat["SAMPLE"]))
        auto = {n: micp.pick_closure(g["PC"], g["SHG"]) for n, g in mdat.groupby("SAMPLE")}
        closures = st.session_state.setdefault("micp_closure", {})
        closures = {n: closures.get(n, auto[n]) for n in names}
        has_kphi = {"K", "PHI"} <= set(mdat.columns)

        left, right = st.columns([1, 2.6])
        with left:
            st.markdown("**Lab curves**")
            sel = st.selectbox("Sample", names, key="micp_sel")
            n_sys = st.radio("Pore systems", [1, 2], horizontal=True, key="micp_nsys")
            closures[sel] = st.number_input(
                "Closure pressure for this sample (psi)", value=float(closures[sel]),
                min_value=0.0, format="%.2f", key=f"micp_cl_{sel}",
                help="Intrusion below this pressure fills surface roughness, not pores, and is "
                     "removed. The default is picked where the curve starts to climb.")
            st.session_state["micp_closure"][sel] = closures[sel]
            st.markdown("**Reservoir conditions**")
            sysname = st.selectbox("Fluid system", ["Oil–water (reservoir)", "Gas–water (reservoir)"],
                                   key="micp_sys")
            c1, c2 = st.columns(2)
            ift = c1.number_input("σ (dyn/cm)", value=micp.SYSTEMS[sysname][0], key=f"micp_ift_{sysname}")
            ang = c2.number_input("θ (deg)", value=micp.SYSTEMS[sysname][1], key=f"micp_ang_{sysname}")
            rho_w = c1.number_input("Water (g/cc)", value=1.05, step=0.01, key="micp_rw")
            rho_h = c2.number_input("Oil (g/cc)" if sysname.startswith("Oil") else "Gas (g/cc)",
                                    value=0.80 if sysname.startswith("Oil") else 0.20, step=0.01,
                                    key=f"micp_rh_{sysname}")
            drho = rho_w - rho_h
            res_sys = (ift, ang)
            sc_res = micp.sigma_cos(ift, ang)
            sc_lab = micp.sigma_cos(*micp.HG)
            if drho <= 0:
                st.error("Water must be denser than the hydrocarbon; using Δρ = 0.01.")
                drho = 0.01
            st.caption(f"Δρ = {drho:.2f} g/cc. Lab Pc × {sc_res / sc_lab:.4f} = reservoir Pc; "
                       f"1 psi reservoir Pc = {micp.height(1.0, drho):.2f} m above the free-water level.")

        summ = micp.summarise(mdat, n_sys, closures)
        purcell_lam = micp.fit_purcell_lambda(summ) if has_kphi else float("nan")
        if np.isfinite(purcell_lam):          # lithology factor calibrated to core k
            summ["K_PURCELL"] = summ["K_PURCELL"] * purcell_lam / 0.216
        g = mdat[mdat["SAMPLE"] == sel]
        pcc, shc = micp.closure_correct(g["PC"], g["SHG"], closures[sel])
        row = summ.set_index("SAMPLE").loc[sel]
        with right:
            c1, c2 = st.columns([1.3, 1])
            fig = go.Figure()
            for n in names:
                if n == sel:
                    continue
                gg = mdat[mdat["SAMPLE"] == n]
                p_, s_ = micp.closure_correct(gg["PC"], gg["SHG"], closures[n])
                fig.add_trace(go.Scatter(x=s_, y=p_, mode="lines", line=dict(color="#c8c8c8", width=1),
                                         showlegend=False, hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=g["SHG"], y=g["PC"], mode="markers", name="Raw",
                                     marker=dict(size=5, color="white", line=dict(color="#888", width=1))))
            fig.add_trace(go.Scatter(x=shc, y=pcc, mode="markers", name="Closure corrected",
                                     marker=dict(size=6, color="#2a6f97")))
            phi_s = float(row["PHI"]) if np.isfinite(row.get("PHI", np.nan)) else 1.0
            if np.isfinite(row.get("PD", np.nan)):
                grid = np.logspace(np.log10(max(pcc.min(), 1e-3)), np.log10(pcc.max()), 200)
                params = micp.fit_thomeer(pcc, shc * phi_s, n_sys)["systems"]
                fig.add_trace(go.Scatter(x=micp.thomeer_multi(grid, params) / phi_s, y=grid,
                                         mode="lines", name="Thomeer fit",
                                         line=dict(color="#c44536", width=2)))
                for i, (pdv, _, _) in enumerate(params):
                    fig.add_hline(y=pdv, line_dash="dot", line_color="#c44536",
                                  annotation_text=f"Pd{i + 1 if n_sys > 1 else ''} {pdv:.1f} psi",
                                  annotation_position="bottom right")
            fig.add_hline(y=closures[sel], line_dash="dash", line_color="#888",
                          annotation_text="closure", annotation_position="top left")
            ylo, yhi = float(np.log10(g["PC"].min())), float(np.log10(g["PC"].max()))
            fig.update_yaxes(type="log", title="Pc air–mercury (psi)", range=[ylo, yhi], dtick=1)
            # Right axis: the same pressures as height above the free-water level.
            fac = (sc_res / sc_lab) / (micp.PSI_PER_M_PER_GCC * drho)
            fig.update_layout(yaxis2=dict(type="log", overlaying="y", side="right",
                                          range=[ylo + np.log10(fac), yhi + np.log10(fac)],
                                          title="Height above FWL (m)", showgrid=False,
                                          dtick=1))
            fig.add_trace(go.Scatter(x=[None], y=[None], yaxis="y2", showlegend=False))
            fig.update_xaxes(range=[0, 1], title="Mercury saturation (fraction of pore volume)")
            fig.update_layout(height=460, plot_bgcolor="white", margin=dict(t=30),
                              title=f"{sel}: capillary pressure", legend=dict(x=0.02, y=0.98))
            c1.plotly_chart(fig, use_container_width=True)

            dist = micp.throat_distribution(pcc, shc)
            fd = go.Figure()
            fd.add_trace(go.Bar(x=dist["R"], y=dist["DSDLOGR"].clip(lower=0),
                                marker_color="#2a6f97", width=dist["R"] * 0.2, name="dS/dlog r"))
            if np.isfinite(row["R35"]):
                fd.add_vline(x=row["R35"], line_dash="dash",
                             annotation_text=f"R35 {row['R35']:.2f} µm")
            fd.update_xaxes(type="log", title="Pore-throat radius (µm)", dtick=1)
            fd.update_yaxes(title="dSHg / dlog r")
            fd.update_layout(height=460, plot_bgcolor="white", margin=dict(t=30),
                             title="Pore-throat sizes", showlegend=False)
            c2.plotly_chart(fd, use_container_width=True)

            cols = [c for c in ["SAMPLE", "DEPTH", "PHI", "K", "PD", "G", "PD2", "G2", "BV_INF",
                                "R35", "K_THOMEER", "K_SWANSON", "K_PURCELL", "FIT_RMS"] if c in summ]
            st.dataframe(summ[cols].style.format(precision=3), hide_index=True,
                         use_container_width=True, height=220)
            st.caption("PD in psi (air–mercury), BV_INF as a fraction of bulk volume, R35 in µm, "
                       "K in md. K_THOMEER, K_SWANSON and K_PURCELL are permeability estimated "
                       "from the curve" + (f"; Purcell's lithology factor λ = {purcell_lam:.3f} is "
                                           "calibrated to core k (Purcell's own value 0.216)."
                                           if np.isfinite(purcell_lam) else
                                           " (Purcell with λ = 0.216)."))
            if has_kphi:
                c1, c2 = st.columns(2)
                kx = go.Figure()
                for col, nm, colr in [("K_THOMEER", "Thomeer", "#c44536"), ("K_SWANSON", "Swanson", "#2a6f97"),
                                      ("K_PURCELL", "Purcell", "#e8a33d")]:
                    if col in summ:
                        kx.add_trace(go.Scatter(x=summ["K"], y=summ[col], mode="markers", name=nm,
                                                text=summ["SAMPLE"],
                                                marker=dict(size=8, color=colr, line=dict(color="#333", width=0.5))))
                lim = [np.log10(max(summ["K"].min() / 3, 1e-3)), np.log10(summ["K"].max() * 3)]
                kx.add_trace(go.Scatter(x=10 ** np.array(lim), y=10 ** np.array(lim), mode="lines",
                                        line=dict(dash="dash", color="#888"), showlegend=False))
                kx.update_xaxes(type="log", title="Core k (md)", dtick=1)
                kx.update_yaxes(type="log", title="k from MICP (md)", dtick=1)
                kx.update_layout(height=330, plot_bgcolor="white", margin=dict(t=30),
                                 title="Permeability from the curve")
                c1.plotly_chart(kx, use_container_width=True)
                wr = fu.winland_r35(summ["K"], summ["PHI"])
                rx = go.Figure(go.Scatter(x=wr, y=summ["R35"], mode="markers", text=summ["SAMPLE"],
                                          marker=dict(size=8, color="#6b8e5a", line=dict(color="#333", width=0.5))))
                lim = [np.log10(np.nanmin([wr.min(), summ["R35"].min()]) / 2),
                       np.log10(np.nanmax([wr.max(), summ["R35"].max()]) * 2)]
                rx.add_trace(go.Scatter(x=10 ** np.array(lim), y=10 ** np.array(lim), mode="lines",
                                        line=dict(dash="dash", color="#888"), showlegend=False))
                rx.update_xaxes(type="log", title="Winland R35 from core k, φ (µm)")
                rx.update_yaxes(type="log", title="R35 from MICP (µm)")
                rx.update_layout(height=330, plot_bgcolor="white", margin=dict(t=30),
                                 title="R35: MICP against Winland", showlegend=False)
                c2.plotly_chart(rx, use_container_width=True)

        # ----- pore systems (GEV) and relative permeability for the selected sample ------
        st.divider()
        st.markdown(f"### {sel}: pore systems and relative permeability")
        left, right = st.columns([1, 2.6])
        with left:
            n_gev = st.radio("GEV pore systems", [1, 2, 3], horizontal=True, key="gev_n",
                             help="Mercury saturation against log Pc as a sum of generalised extreme "
                                  "value curves. With shape ξ = 1 a GEV is exactly Thomeer's "
                                  "hyperbola (G = σ, log Pd = μ − σ).")
            kr_method = st.radio("Relative permeability", ["Burdine", "Purcell", "Brooks–Corey (Burdine)"],
                                 key="kr_method")
            swi_default = float(np.clip(1 - shc.max(), 0.0, 0.9))
            swi_kr = st.number_input("Swi", value=round(swi_default, 3), min_value=0.0, max_value=0.95,
                                     step=0.01, format="%.3f", key=f"kr_swi_{sel}",
                                     help="Defaults to the water saturation at the highest lab pressure.")
        try:
            gfit = micp.fit_gev(pcc, shc, n_gev)
        except (RuntimeError, ValueError):
            gfit = None
        bc = micp.fit_brooks_corey(pcc, shc, swi_kr)
        if kr_method == "Burdine":
            kr = micp.kr_burdine(pcc, shc, swi_kr)
        elif kr_method == "Purcell":
            kr = micp.kr_purcell(pcc, shc)
        else:
            kr = micp.kr_brooks_corey(swi_kr, bc["lam"]) if np.isfinite(bc["lam"]) else None
        with left:
            if gfit is not None:
                comp = gfit["components"].rename(columns={
                    "W": "Fraction", "MU": "μ (log psi)", "SIGMA": "σ", "XI": "ξ",
                    "MODE_PC": "Mode Pc (psi)", "MODE_R": "Mode r (µm)"})
                st.dataframe(comp.style.format(precision=3), hide_index=True, use_container_width=True)
                st.caption(f"GEV fit RMS {gfit['rms']:.4f} in saturation.")
            if np.isfinite(bc["lam"]):
                st.caption(f"Brooks–Corey: Pe = {bc['pe']:.2f} psi, λ = {bc['lam']:.2f} "
                           f"(R² {bc['r2']:.3f} in log–log).")
        with right:
            c1, c2, c3 = st.columns(3)
            gx = go.Figure()
            gx.add_trace(go.Scatter(x=pcc, y=shc, mode="markers", name="Data",
                                    marker=dict(size=5, color="#2a6f97")))
            palette = ["#c44536", "#e8a33d", "#6b8e5a"]
            if gfit is not None:
                grid = np.logspace(np.log10(pcc.min()), np.log10(pcc.max()), 300)
                gx.add_trace(go.Scatter(x=grid, y=micp.gev_curve(grid, gfit["params"]), mode="lines",
                                        name="GEV sum", line=dict(color="#222", width=2)))
                if n_gev > 1:
                    for i, prm in enumerate(gfit["params"]):
                        gx.add_trace(go.Scatter(x=grid, y=micp.gev_curve(grid, [prm]), mode="lines",
                                                name=f"System {i + 1}",
                                                line=dict(color=palette[i], dash="dot")))
            gx.update_xaxes(type="log", title="Pc air–mercury (psi)", dtick=1)
            gx.update_yaxes(title="SHg (fraction of pore volume)", range=[0, 1])
            gx.update_layout(height=380, plot_bgcolor="white", margin=dict(t=30),
                             title="GEV fit", legend=dict(orientation="h", y=-0.25))
            c1.plotly_chart(gx, use_container_width=True)

            dx = go.Figure()
            lp = np.log10(pcc)
            dens = np.diff(shc) / np.diff(lp)
            dx.add_trace(go.Bar(x=10 ** ((lp[1:] + lp[:-1]) / 2), y=np.clip(dens, 0, None),
                                marker_color="#bcd2e0", name="Data", width=None))
            if gfit is not None:
                xg = np.linspace(lp.min(), lp.max(), 300)
                tot = np.zeros_like(xg)
                for i, (w, m, s_, k_) in enumerate(gfit["params"]):
                    f_ = w * micp.gev_pdf(xg, m, s_, k_)
                    tot += f_
                    if n_gev > 1:
                        dx.add_trace(go.Scatter(x=10 ** xg, y=f_, mode="lines", name=f"System {i + 1}",
                                                line=dict(color=palette[i], dash="dot")))
                dx.add_trace(go.Scatter(x=10 ** xg, y=tot, mode="lines", name="GEV sum",
                                        line=dict(color="#222", width=2)))
            dx.update_xaxes(type="log", title="Pc air–mercury (psi)", dtick=1)
            dx.update_yaxes(title="dSHg / dlog Pc")
            dx.update_layout(height=380, plot_bgcolor="white", margin=dict(t=30),
                             title="Pore-system density", legend=dict(orientation="h", y=-0.25))
            c2.plotly_chart(dx, use_container_width=True)

            kx2 = go.Figure()
            if kr is not None:
                kx2.add_trace(go.Scatter(x=kr["SW"], y=kr["KRW"], mode="lines", name="krw (water)",
                                         line=dict(color="#2a6f97", width=2)))
                kx2.add_trace(go.Scatter(x=kr["SW"], y=kr["KRNW"], mode="lines",
                                         name="krnw (hydrocarbon)", line=dict(color="#c44536", width=2)))
            kx2.add_vline(x=swi_kr, line_dash="dot", line_color="#888", annotation_text="Swi")
            kx2.update_xaxes(range=[0, 1], title="Sw")
            kx2.update_yaxes(range=[0, 1], title="kr")
            kx2.update_layout(height=380, plot_bgcolor="white", margin=dict(t=30),
                              title="Drainage kr", legend=dict(orientation="h", y=-0.25))
            c3.plotly_chart(kx2, use_container_width=True)
            st.caption("Drainage curves for hydrocarbon displacing water, from the pore-throat sizes "
                       "the mercury curve implies (capillary-tube models). Use them as a first estimate "
                       "where there are no special core analysis measurements.")

        # ----- saturation-height ----------------------------------------------------
        st.divider()
        st.markdown("### Saturation-height on the log")
        if not has_kphi:
            st.info("The MICP table needs PHI and K for each sample to build a saturation-height model.")
        else:
            left, right = st.columns([1, 2.6])
            with left:
                model = st.radio("Model", ["Thomeer (Pd, G from √(k/φ))", "Leverett J (power law)",
                                           LAM], key="shf_model",
                                 help="Lambda: Sw = a·Pc^−λ (+ b) fitted to each sample at reservoir "
                                      "Pc, with a and λ tied to RQI = 0.0314 √(k/φ).")
                ltrend, ltab = None, None
                if model == LAM:
                    l1, l2 = st.columns(2)
                    lam_b = l1.checkbox("Fit b too", value=True, key="lam_b",
                                        help="Sw = a·Pc^−λ + b: b is a floor (irreducible-like) "
                                             "water. On the log b is the mean of the samples.")
                    lam_pmax = l2.number_input("Fit up to Pc (res. psi)", 5.0, 5000.0, 200.0, 25.0,
                                               key="lam_pmax",
                                               help="Leave out higher pressures than the "
                                                    "reservoir reaches above the FWL.")
                    st.caption(f"{lam_pmax:.0f} psi is {micp.height(lam_pmax, drho):.0f} m "
                               "above the FWL.")
                    ltab = micp.lambda_table(mdat, closures, res=res_sys, fit_b=lam_b,
                                             pc_max=lam_pmax, sw_max=0.95)
                    use = st.session_state.get("lam_use")
                    use_a = use_l = None
                    if use is not None and len(use) == len(ltab):
                        use_a, use_l = use["Use in a"].to_numpy(), use["Use in λ"].to_numpy()
                    try:
                        ltrend = micp.fit_lambda_trend(ltab, use_a, use_l)
                    except ValueError as e:
                        st.warning(str(e))
                try:
                    trend = micp.fit_thomeer_trend(summ)
                except ValueError as e:
                    trend = None
                    st.warning(str(e))
                js, sws = [], []
                for n, gg in mdat.groupby("SAMPLE"):
                    p_, s_ = micp.closure_correct(gg["PC"], gg["SHG"], closures[n])
                    js.append(micp.leverett_j(p_, sc_lab, gg["K"].iloc[0], gg["PHI"].iloc[0]))
                    sws.append(1 - s_)
                jfit = micp.fit_power(np.concatenate(js), np.concatenate(sws))
                if model == LAM:
                    if ltrend:
                        st.caption(f"a = {ltrend['a0']:.3f} {ltrend['a1']:+.3f} log RQI "
                                   f"(R² {ltrend['r2_a']:.2f}); λ = {ltrend['l0']:.3f} "
                                   f"{ltrend['l1']:+.3f} log RQI (R² {ltrend['r2_l']:.2f}); "
                                   f"b = {ltrend['b']:.3f}. RQI in µm, Pc in reservoir psi.")
                elif model.startswith("Thomeer") and trend:
                    st.caption(f"log Pd = {trend['p0']:.3f} {trend['p1']:+.3f} log √(k/φ)  "
                               f"(R² {trend['r2_pd']:.2f}); G = {trend['g0']:.3f} "
                               f"{trend['g1']:+.3f} log √(k/φ); {trend['n']} samples.")
                else:
                    st.caption(f"Sw = {jfit['a']:.3f} J^{jfit['b']:.3f}  (R² {jfit['r2']:.2f} in log–log, "
                               f"{jfit['n']} points). J uses the lab σ cos θ; on the log it uses the "
                               "reservoir one.")
                k_opts = well.candidates("perm")
                k_name = st.selectbox("Permeability curve", k_opts,
                                      index=0, key="shf_k") if well.find("perm") else None
                if k_name is None:
                    st.warning("Save a PERM curve in the Permeability tab first.")
                phi_name = curve_select(well, "Porosity curve", "phi", "shf_phi", prefer="PHID")
                sw_opts = ["(none)"] + well.candidates("sw")
                sw_name = st.selectbox("Log Sw to compare", sw_opts,
                                       index=1 if well.find("sw") else 0, key="shf_sw")
                # TVD for heights: a TVD curve, else the survey, else MD.
                if "TVD" in well:
                    tvd_all, tvd_src = well["TVD"], "TVD curve"
                elif st.session_state.get("survey_raw") is not None:
                    raw = st.session_state["survey_raw"]
                    cu = {c.upper().strip(): c for c in raw.columns}
                    srv = survey.minimum_curvature(raw[cu["MD"]], raw[cu["INC"]], raw[cu["AZI"]])
                    tvd_all, tvd_src = survey.md_to_tvd(srv, well.depth), "survey"
                else:
                    tvd_all, tvd_src = well.depth.astype(float), "MD (no survey: treated as vertical)"
                st.caption(f"Heights use TVD from the {tvd_src}.")
                tvd_z = tvd_all[zmask]
                lo_t, hi_t = float(np.nanmin(tvd_z)), float(np.nanmax(tvd_z))
                fwl_key = "shf_fwl"
                if fwl_key not in st.session_state:
                    st.session_state[fwl_key] = round(hi_t, 1)
                vcut = st.slider("Fit only where Vsh <", 0.0, 1.0, 0.4, 0.05, key="shf_vcut") \
                    if well.find("vsh") else None
                fit_btn = st.button("Find FWL from log Sw", disabled=(k_name is None or sw_name == "(none)"))

            if k_name is not None and phi_name is not None:
                k_all = well[k_name]
                phi_all = well[phi_name]
                if model == LAM and ltrend:
                    def model_fn(z, fwl, k=None, p=None):
                        return micp.sw_height_lambda(z, fwl, k_all if k is None else k,
                                                     phi_all if p is None else p, ltrend, drho)
                elif model.startswith("Thomeer") and trend:
                    def model_fn(z, fwl, k=None, p=None):
                        return micp.sw_height_trend(z, fwl, k_all if k is None else k,
                                                    phi_all if p is None else p, trend, drho,
                                                    res=res_sys)
                else:
                    def model_fn(z, fwl, k=None, p=None):
                        return micp.sw_height_j(z, fwl, k_all if k is None else k,
                                                phi_all if p is None else p,
                                                jfit["a"], jfit["b"], drho, sc_res)
                fitmask = zmask & np.isfinite(tvd_all) & np.isfinite(k_all) & np.isfinite(phi_all) \
                    & (k_all > 0) & (phi_all > 0.03)
                if vcut is not None:
                    fitmask &= np.nan_to_num(well[well.find("vsh")], nan=1.0) < vcut
                if fit_btn and sw_name != "(none)":
                    fitmask &= np.isfinite(well[sw_name])
                    span = max(30.0, hi_t - lo_t)
                    ff = micp.fit_fwl(tvd_all[fitmask], well[sw_name][fitmask],
                                      lambda z, f: model_fn(z, f, k_all[fitmask], phi_all[fitmask]),
                                      lo_t - 0.2 * span, hi_t + 0.5 * span, 0.1)
                    st.session_state[fwl_key] = round(ff["fwl"], 1)
                    st.session_state["shf_fit"] = (model, ff)
                with left:
                    fwl = st.number_input("Free-water level (TVD)", step=0.5, format="%.1f", key=fwl_key)
                stored = st.session_state.get("shf_fit")
                ff = stored[1] if isinstance(stored, tuple) and stored[0] == model else None
                sw_mod = model_fn(tvd_all, fwl)
                sw_mod = np.where(np.isfinite(k_all) & np.isfinite(phi_all) & (phi_all > 0), sw_mod, np.nan)
                hafwl = fwl - tvd_all
                with right:
                    c1, c2, c3 = st.columns([0.9, 1.3, 0.8])
                    dz = well.depth[zmask]
                    tr = go.Figure()
                    if sw_name != "(none)":
                        tr.add_trace(go.Scatter(x=well[sw_name][zmask], y=dz, mode="lines", name=f"Log {sw_name}",
                                                  line=dict(color="#444", width=1)))
                    tr.add_trace(go.Scatter(x=sw_mod[zmask], y=dz, mode="lines", name="Saturation-height",
                                              line=dict(color="#c44536", width=1.5)))
                    fin = np.isfinite(tvd_all)
                    if fin.any() and np.nanmin(tvd_all) <= fwl <= np.nanmax(tvd_all):
                        fwl_md = float(np.interp(fwl, tvd_all[np.isfinite(tvd_all)],
                                                 well.depth[np.isfinite(tvd_all)]))
                        tr.add_hline(y=fwl_md, line_color="#2a6f97", line_dash="dash",
                                     annotation_text=f"FWL {fwl:.1f} TVD")
                    tr.update_xaxes(range=[0, 1], title="Sw")
                    tr.update_yaxes(autorange="reversed", title=f"MD ({well.depth_unit})")
                    tr.update_layout(height=620, plot_bgcolor="white", margin=dict(t=30),
                                     title="Sw on the log", legend=dict(orientation="h", y=-0.08))
                    c1.plotly_chart(tr, use_container_width=True)

                    hx = go.Figure()
                    show = zmask & np.isfinite(hafwl) & (hafwl > -5)
                    if vcut is not None:
                        show &= np.nan_to_num(well[well.find("vsh")], nan=1.0) < vcut
                    if sw_name != "(none)":
                        hx.add_trace(go.Scatter(
                            x=well[sw_name][show], y=hafwl[show], mode="markers", name="Log Sw",
                            marker=dict(size=4, color=np.log10(np.clip(k_all[show], 1e-3, None)),
                                        colorscale="Viridis", colorbar=dict(title="log k", x=1.02),
                                        line=dict(width=0))))
                    hh = np.linspace(0, max(1.0, float(np.nanmax(hafwl[show])) if show.any() else 50), 200)
                    for kk in [1, 10, 100, 1000]:
                        php = float(np.nanmedian(phi_all[show])) if show.any() else 0.2
                        hx.add_trace(go.Scatter(x=model_fn(fwl - hh, fwl, np.full_like(hh, kk), np.full_like(hh, php)),
                                                y=hh, mode="lines", name=f"{kk} md",
                                                line=dict(color="#c44536", width=1, dash="dot")))
                    hx.update_xaxes(range=[0, 1], title="Sw")
                    hx.update_yaxes(title=f"Height above FWL ({well.depth_unit} TVD)")
                    hx.update_layout(height=620, plot_bgcolor="white", margin=dict(t=30),
                                     title="Sw against height",
                                     legend=dict(orientation="h", y=-0.08))
                    c2.plotly_chart(hx, use_container_width=True)
                    c2.caption("Dotted lines: the model at 1, 10, 100 and 1000 md and the median φ.")

                    if ff is not None:
                        mf = go.Figure(go.Scatter(x=ff["curve"], y=ff["levels"], mode="lines",
                                                  line=dict(color="#8a5a9e")))
                        mf.add_hline(y=ff["fwl"], line_dash="dash",
                                     annotation_text=f"best {ff['fwl']:.1f}")
                        mf.update_yaxes(autorange="reversed", title="Trial FWL (TVD)")
                        mf.update_xaxes(title="RMS Sw misfit")
                        mf.update_layout(height=620, plot_bgcolor="white", margin=dict(t=30),
                                         title="FWL search")
                        c3.plotly_chart(mf, use_container_width=True)
                    else:
                        c3.info("Press “Find FWL from log Sw” to search for the level that best "
                                "matches the log.")
                    ok = zmask & np.isfinite(sw_mod)
                    if sw_name != "(none)":
                        both = fitmask & np.isfinite(well[sw_name]) & np.isfinite(sw_mod) & (hafwl > 0)
                        if both.any():
                            st.caption(f"RMS difference from log {sw_name} where fitted, above the FWL: "
                                       f"{np.sqrt(np.mean((sw_mod[both] - well[sw_name][both]) ** 2)):.3f}")
                    if st.button("Save SW_SHF and HAFWL to well", type="primary", disabled=not ok.any()):
                        well.add_curve("HAFWL", hafwl, well.depth_unit, "Height above free-water level (TVD)",
                                       "micp")
                        save_curve(well, "SW_SHF", sw_mod, "v/v", "Sw from saturation-height", "micp",
                                   dict(model=model, fwl=fwl, drho=drho, system=sysname, sigma=ift,
                                        theta=ang, k=k_name, phi=phi_name,
                                        trend=trend if model.startswith("Thomeer") else None,
                                        lambda_trend=ltrend if model == LAM else None,
                                        j=None if model != "Leverett J (power law)" else
                                        {k_: jfit[k_] for k_ in ("a", "b")}))

            if model == LAM and ltab is not None:
                with st.expander("Lambda model: fit of each sample and the RQI trends", expanded=True):
                    e1, e2, e3 = st.columns([1.6, 1, 1])
                    edit = ltab.assign(**{"Use in a": True, "Use in λ": True})
                    prev = st.session_state.get("lam_use")
                    if prev is not None and len(prev) == len(edit):
                        edit["Use in a"] = prev["Use in a"].to_numpy()
                        edit["Use in λ"] = prev["Use in λ"].to_numpy()
                    shown = e1.data_editor(
                        edit[["SAMPLE", "DEPTH", "K", "PHI", "RQI", "A", "LAMBDA", "B", "RMSE",
                              "Use in a", "Use in λ"]].rename(columns={"LAMBDA": "λ", "A": "a",
                                                                       "B": "b"}),
                        hide_index=True, use_container_width=True, key="lam_editor",
                        disabled=["SAMPLE", "DEPTH", "K", "PHI", "RQI", "a", "λ", "b", "RMSE"],
                        column_config={c: st.column_config.NumberColumn(format="%.3f")
                                       for c in ("RQI", "a", "λ", "b", "RMSE", "PHI")})
                    new_use = shown[["Use in a", "Use in λ"]].reset_index(drop=True)
                    if prev is None or not new_use.equals(prev.reset_index(drop=True)):
                        st.session_state["lam_use"] = new_use
                        if prev is not None:
                            st.rerun()
                    e1.caption("Untick a sample to leave it out of the a or λ trend. Fits use "
                               "closure-corrected curves at reservoir Pc, Sw below 0.95.")
                    for col, key, box in (("A", "a", e2), ("LAMBDA", "l", e3)):
                        used = new_use["Use in a" if key == "a" else "Use in λ"].to_numpy(bool)
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(x=ltab["RQI"][used], y=ltab[col][used],
                                                 mode="markers", name="used",
                                                 marker=dict(color="#2a6f97", size=8)))
                        if (~used).any():
                            fig.add_trace(go.Scatter(x=ltab["RQI"][~used], y=ltab[col][~used],
                                                     mode="markers", name="left out",
                                                     marker=dict(color="#bbb", size=8,
                                                                 symbol="x")))
                        if ltrend:
                            xr = np.geomspace(np.nanmin(ltab["RQI"]), np.nanmax(ltab["RQI"]), 50)
                            fig.add_trace(go.Scatter(
                                x=xr, y=ltrend[f"{key}0"] + ltrend[f"{key}1"] * np.log10(xr),
                                mode="lines", name=f"R² {ltrend[f'r2_{key}']:.2f}",
                                line=dict(color="#c44536")))
                        fig.update_xaxes(type="log", title="RQI (µm)")
                        fig.update_yaxes(title="a" if key == "a" else "λ")
                        fig.update_layout(height=330, plot_bgcolor="white", margin=dict(t=30),
                                          title=f"RQI vs {'a' if key == 'a' else 'λ'}",
                                          legend=dict(orientation="h", y=-0.3))
                        box.plotly_chart(fig, use_container_width=True)
                    pick = e1.selectbox("Sample to show", list(ltab["SAMPLE"]), key="lam_pick")
                    g = mdat[mdat["SAMPLE"] == pick]
                    p_, s_ = micp.closure_correct(g["PC"], g["SHG"], closures[pick])
                    pr = micp.to_reservoir(p_, micp.HG, res_sys)
                    row = ltab[ltab["SAMPLE"] == pick].iloc[0]
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=1 - s_, y=pr, mode="markers", name="MICP",
                                             marker=dict(color="#444", size=5)))
                    pp = np.geomspace(max(pr[pr > 0].min(), 0.1), pr.max(), 100)
                    fig.add_trace(go.Scatter(x=micp.sw_lambda(pp, row["A"], row["LAMBDA"], row["B"]),
                                             y=pp, mode="lines", name="fit",
                                             line=dict(color="#c44536")))
                    fig.add_hline(y=lam_pmax, line_dash="dot", line_color="#888",
                                  annotation_text="fit limit")
                    fig.update_xaxes(range=[0, 1], title="Sw")
                    fig.update_yaxes(type="log", title="Reservoir Pc (psi)")
                    fig.update_layout(height=330, plot_bgcolor="white", margin=dict(t=30),
                                      title=f"{pick}: a {row['A']:.3f}, λ {row['LAMBDA']:.3f}, "
                                            f"b {row['B']:.3f}")
                    e1.plotly_chart(fig, use_container_width=True)
                    e1.download_button("Coefficients (CSV)", ltab.to_csv(index=False).encode(),
                                       "lambda_coefficients.csv", "text/csv", key="lam_dl")

# ----- Pay summary -----------------------------------------------------------------
with tabs[9]:
    st.subheader("Net reservoir and net pay")
    needed = {"VSH": "Shale volume", "SW": "Archie Sw"}
    missing = [f"{k} ({v} tab)" for k, v in needed.items() if k not in well]
    left, right = st.columns([1, 2.4])
    with left:
        v_name = curve_select(well, "Vsh curve", "vsh", "pay_v", prefer="VSH")
        p_name = curve_select(well, "Porosity curve", "phi", "pay_p", prefer="PHID")
        s_name = curve_select(well, "Sw curve", "sw", "pay_s", prefer="SW")
        vc = st.slider("Vsh ≤", 0.0, 1.0, 0.4, 0.05)
        pc = st.slider("φ ≥", 0.0, 0.4, 0.08, 0.01)
        sc = st.slider("Sw ≤", 0.0, 1.0, 0.6, 0.05)
    if missing:
        right.info("Save these first for a full chain: " + ", ".join(missing))
    if v_name and p_name and s_name:
        s = pay.summary(well.depth, well[v_name], well[p_name], well[s_name], vc, pc, sc, top, base)
        u = well.depth_unit
        with right:
            c = st.columns(4)
            c[0].metric("Gross", f"{s['gross']:.1f} {u}")
            c[1].metric("Net reservoir", f"{s['net_reservoir']:.1f} {u}", f"N/G {s['ntg']:.2f}",
                        delta_color="off")
            c[2].metric("Net pay", f"{s['net_pay']:.1f} {u}")
            c[3].metric("HC pore thickness", f"{s['hcpt']:.2f} {u}")
            c = st.columns(3)
            c[0].metric("Mean φ in pay", f"{s['phi_avg_pay']:.3f}")
            c[1].metric("φ-weighted Sw in pay", f"{s['sw_avg_pay']:.3f}")
            c[2].metric("Mean Vsh in pay", f"{s['vsh_avg_pay']:.3f}")
        with left:
            if st.button("Save RES_FLAG and PAY_FLAG to well", type="primary"):
                save_curve(well, "RES_FLAG", s["reservoir_flag"], "", "Net reservoir flag", "pay",
                           dict(vsh=v_name, phi=p_name, sw=s_name, vsh_cut=vc, phi_cut=pc, sw_cut=sc))
                well.add_curve("PAY_FLAG", s["pay_flag"], "", "Net pay flag", "pay")
        right.plotly_chart(log_plot(well, top=top, base=base, height=650), use_container_width=True)

# ----- Trajectory -------------------------------------------------------------------
with tabs[10]:
    st.subheader("Well trajectory (minimum curvature)")
    up = st.file_uploader("Survey CSV with MD, INC, AZI columns", type=["csv"], key="srv_up")
    if up is not None:
        st.session_state["survey_raw"] = pd.read_csv(up)
    raw = st.session_state.get("survey_raw")
    if raw is None:
        st.info("Upload a survey to compute TVD. The sample well comes with one.")
    else:
        cols = {c.upper().strip(): c for c in raw.columns}
        try:
            srv = survey.minimum_curvature(raw[cols["MD"]], raw[cols["INC"]], raw[cols["AZI"]])
        except KeyError:
            st.error("Survey needs MD, INC and AZI columns.")
            st.stop()
        well.survey = srv
        c1, c2 = st.columns([1.4, 1])
        az = np.arctan2(srv["EAST"].iloc[-1], srv["NORTH"].iloc[-1])   # overall azimuth
        f3 = go.Figure(go.Scatter3d(x=srv["EAST"], y=srv["NORTH"], z=srv["TVD"], mode="lines",
                                    line=dict(width=6, color=srv["TVD"], colorscale="Viridis")))
        log_md = well.depth
        tvd_logged = survey.md_to_tvd(srv, log_md)
        ok = np.isfinite(tvd_logged)
        if ok.any():
            e = np.interp(log_md[ok], srv["MD"], srv["EAST"])
            n_ = np.interp(log_md[ok], srv["MD"], srv["NORTH"])
            f3.add_trace(go.Scatter3d(x=e, y=n_, z=tvd_logged[ok], mode="lines",
                                      line=dict(width=10, color="#c44536"), name="Logged interval"))
        f3.update_layout(height=600, showlegend=False, margin=dict(l=0, r=0, t=0, b=0),
                         scene=dict(zaxis=dict(autorange="reversed", title="TVD"),
                                    xaxis_title="East", yaxis_title="North",
                                    aspectmode="manual",
                                    aspectratio=dict(x=1, y=1, z=1.3),
                                    # Look from the side, across the well's azimuth.
                                    camera=dict(eye=dict(x=2.5 * np.cos(az), y=-2.5 * np.sin(az),
                                                         z=0.6))))
        c1.plotly_chart(f3, use_container_width=True)
        c2.dataframe(srv.style.format("{:.2f}"), hide_index=True, height=480,
                     use_container_width=True)
        if c2.button("Add TVD curve to well", type="primary"):
            save_curve(well, "TVD", tvd_logged, well.depth_unit, "TVD by minimum curvature",
                       "survey", {"stations": len(srv)})

# ----- the later modules, one file each in app/tabs ---------------------------------
for tab, render in zip(tabs[11:], (extra.nmr.render, extra.toc.render, extra.motifs.render,
                                   extra.pressure.render, extra.seismic.render,
                                   extra.sedarch.render, extra.stratigraphy.render,
                                   extra.ml.render)):
    with tab:
        render(well, zmask, top, base, set_well)

# ----- after a save: rerun so every tab and the sidebar show the new curves ---------
if "_saved" in st.session_state:
    st.session_state["_flash"] = st.session_state.pop("_saved")
    st.rerun()
