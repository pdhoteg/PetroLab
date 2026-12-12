"""Machine learning tab: classify a discrete log or predict a curve from logs."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.colors import qualitative
from plotly.subplots import make_subplots

from petrolab import Well
from petrolab.modules import ml
from petrolab.modules import sedarch as sa
from ui import layout, save_curve

from .sedarch import MODEL

EXAMPLE_NODES = [(30, 10), (40, 20), (45, 30), (50, 10), (55, 25), (35, 35), (42, 14), (52, 36)]
PREFERRED = ("gr", "rhob", "nphi", "pef", "dt", "rt")
COLORS = qualitative.Set2 + qualitative.Pastel1


@st.cache_data(max_entries=1)
def _example_wells() -> list[Well]:
    """Wells through the deltaic dispersion model. LITH: 1 coarse sand (SED1 and SED2,
    20 and 10 mm, outweigh SED3), 2 fine sand (SED3, 5 mm, outweighs them), 3 shale
    (half or more SED4)"""
    r = sa.read_result(MODEL.read_bytes())
    lith = sa.default_lithologies(r.sed_names, r.diameters)
    out = []
    for k, (i, j) in enumerate(EXAMPLE_NODES):
        w = sa.make_well(sa.layers_at_node(r, i, j), lith, 0.25, 2000.0, name=f"DELTA-{k + 1}",
                         seed=k)
        f1, f2, f3, f4 = (w[f"F_{s}"] for s in r.sed_names)
        c = np.where(f4 >= 0.5, 3.0, np.where(f1 + f2 >= f3, 1.0, 2.0))
        w.add_curve("LITH", np.where(np.isfinite(f1 + f2 + f3 + f4), c, np.nan), "",
                    "1 coarse sand, 2 fine sand, 3 shale")
        out.append(w)
    return out


@st.cache_data(max_entries=8)
def _read(name: str, data: bytes) -> Well:
    import io
    if name.lower().endswith(".csv"):
        return Well.from_csv(io.BytesIO(data), name=name.rsplit(".", 1)[0])
    return Well.from_las(io.BytesIO(data))


def _class_color(c, classes):
    return COLORS[list(classes).index(c) % len(COLORS)] if c in classes else "#999"


def _tracks(df_w: pd.DataFrame, task: str, classes, title: str, log_target: bool = False):
    """Measured and predicted target along one well"""
    if task == "classify":
        fig = make_subplots(1, 2, shared_yaxes=True, subplot_titles=("Measured", "Predicted"),
                            horizontal_spacing=0.03)
        for col, name in ((1, "TARGET"), (2, "PRED")):
            for c in classes:
                m = df_w[name].to_numpy() == c
                if m.any():
                    fig.add_trace(go.Bar(y=df_w["DEPTH"][m], x=np.ones(m.sum()), orientation="h",
                                         marker_color=_class_color(c, classes), marker_line_width=0,
                                         width=float(np.median(np.diff(df_w["DEPTH"])))
                                         if len(df_w) > 1 else 1.0,
                                         name=f"{c:g}", legendgroup=f"{c:g}", showlegend=col == 1),
                                  1, col)
        fig.update_xaxes(showticklabels=False, showgrid=False)
        fig.update_layout(barmode="overlay", bargap=0)
    else:
        fig = make_subplots(1, 2, shared_yaxes=True, column_widths=[0.75, 0.25],
                            subplot_titles=("Measured and predicted",
                                            "Error (log10)" if log_target else "Error"),
                            horizontal_spacing=0.03)
        mode = "markers" if len(df_w) < 400 and df_w["DEPTH"].diff().std() > 0.05 else "lines"
        fig.add_trace(go.Scatter(x=df_w["TARGET"], y=df_w["DEPTH"], mode=mode, name="measured",
                                 marker=dict(color="#c0392b", size=5), line=dict(color="#c0392b")),
                      1, 1)
        fig.add_trace(go.Scatter(x=df_w["PRED"], y=df_w["DEPTH"], mode=mode, name="predicted",
                                 marker=dict(color="#2471a3", size=5), line=dict(color="#2471a3")),
                      1, 1)
        t, p_ = df_w["TARGET"].astype(float), df_w["PRED"].astype(float)
        err = np.log10(p_ / t) if log_target else p_ - t
        if log_target:
            fig.update_xaxes(type="log", row=1, col=1)
        fig.add_trace(go.Scatter(x=err, y=df_w["DEPTH"], mode=mode,
                                 name="error", marker=dict(color="#555", size=4),
                                 line=dict(color="#555")), 1, 2)
    fig.update_yaxes(autorange="reversed", title_text="Depth", row=1, col=1)
    layout(fig, 560, title=title)
    return fig


def render(well, zmask, top, base, set_well):
    st.subheader("Machine learning on logs")
    st.caption("Train on one or more wells, check the model on data it never saw, then predict "
               "the current well. Classify a discrete log (lithology, facies, flow unit, rock "
               "type) with a random forest, or predict a curve or core data (permeability, FZI, "
               "porosity, sonic, shear sonic, TOC) with gradient boosting, a random forest or "
               "neural networks.")

    # ----- training wells ----------------------------------------------------------
    c1, c2, c3 = st.columns([1, 1.3, 1.6])
    use_cur = c1.checkbox(f"Current well ({well.name})", value=True, key="ml_cur")
    use_ex = c1.checkbox("Example: 8 wells through the SedArch delta model (LITH)",
                         value=False, key="ml_ex",
                         help="Synthetic logs (GR, RHOB, NPHI, DT, PEF, RT) through the deltaic "
                              "dispersion model. LITH: 1 coarse sand, 2 fine sand, 3 shale.")
    ups = c2.file_uploader("More wells (LAS or CSV)", type=["las", "LAS", "csv"],
                           accept_multiple_files=True, key="ml_up")
    wells: list[Well] = []
    if use_cur:
        wells.append(well)
    for u in ups or []:
        try:
            wells.append(_read(u.name, u.getvalue()))
        except Exception as e:                      # noqa: BLE001
            c2.warning(f"{u.name}: {e}")
    if use_ex:
        wells += _example_wells()
    names = [w.name for w in wells]
    if len(set(names)) < len(names):
        seen = {}
        for w in wells:
            seen[w.name] = seen.get(w.name, 0) + 1
            if seen[w.name] > 1:
                w.name = f"{w.name}-{seen[w.name]}"
    if not wells:
        st.info("Pick at least one training well.")
        return
    with c3:
        st.caption("Interval of each well (blank: the whole well; the current well uses the "
                   "zone in the sidebar)")
        iv = pd.DataFrame({"WELL": [w.name for w in wells],
                           "TOP": [top if w is well else np.nan for w in wells],
                           "BASE": [base if w is well else np.nan for w in wells]})
        iv = st.data_editor(iv, hide_index=True, disabled=["WELL"], key=f"ml_iv_{len(wells)}",
                            height=min(38 + 35 * len(wells), 250), use_container_width=True)
    intervals = {r.WELL: (None if pd.isna(r.TOP) else float(r.TOP),
                          None if pd.isna(r.BASE) else float(r.BASE)) for r in iv.itertuples()}

    curves = ml.common_curves(wells)
    if not curves:
        st.warning("These wells have no curve in common.")
        return
    core_cols = sorted({c for w in wells if w.core is not None for c in w.core.columns
                        if c != "DEPTH" and pd.api.types.is_numeric_dtype(w.core[c])})

    # ----- task, target, inputs ------------------------------------------------------
    st.markdown("##### Target and inputs")
    c1, c2, c3 = st.columns([1, 1.2, 2.2])
    task = c1.radio("Task", ["Classify a discrete log", "Predict a curve"], key="ml_task")
    task = "classify" if task.startswith("Classify") else "regress"
    options = curves + ([f"core: {c}" for c in core_cols] if task == "regress" else [])
    default = next((o for o in ("LITH", "FACIES", "HFU", "FLOW_UNIT", "ROCK_TYPE", "MOTIF")
                    if o in options), None) if task == "classify" else \
        ("core: K" if "core: K" in options else next(
            (o for o in options if ml.kind_of(o) in ("perm", "dts", "toc")), options[-1]))
    target = c2.selectbox("Target", options, key=f"ml_t_{task}",
                          index=options.index(default) if default in options else 0)
    core_column = target[6:] if target.startswith("core: ") else None
    pref = [c for c in curves if ml.kind_of(c) in PREFERRED and c != target]
    feats = c3.multiselect("Input logs", [c for c in curves if c != target],
                           default=pref or [c for c in curves if c != target][:4],
                           key=f"ml_f_{task}_{target}")
    if not feats:
        st.info("Pick at least one input log.")
        return
    df = ml.samples(wells, feats, None if core_column else target, core_column, intervals)
    cutoffs = None
    if task == "classify" and len(df):
        uniq = np.unique(df["TARGET"])
        if len(uniq) > 12 or not np.allclose(uniq, np.round(uniq)):
            q = np.nanpercentile(df["TARGET"], [33, 67])
            txt = c2.text_input("Cut-offs into classes", value=f"{q[0]:.3g}, {q[1]:.3g}",
                                key=f"ml_cut_{target}",
                                help=f"{target} is continuous. Class 1 is at or below the first "
                                     "cut-off, class 2 up to the second, and so on.")
            try:
                cutoffs = [float(v) for v in txt.replace(";", ",").split(",") if v.strip()]
            except ValueError:
                c2.warning("Cut-offs must be numbers.")
                return
            df["TARGET"] = ml.to_classes(df["TARGET"], cutoffs)
        else:
            df["TARGET"] = np.round(df["TARGET"])
    if len(df) < 20:
        st.warning(f"Only {len(df)} samples have the target and every input log. Pick other "
                   "logs, wells or intervals.")
        return
    log_default = task == "regress" and ml.wants_log(df["TARGET"])
    log_target = c1.checkbox("Train on log10 of the target", value=log_default,
                             key=f"ml_log_{target}", disabled=task == "classify",
                             help="For skewed positive targets such as permeability and FZI: "
                                  "the prediction can never be negative.") and task == "regress"
    if log_target:
        df = df[df["TARGET"] > 0].reset_index(drop=True)

    # ----- explore --------------------------------------------------------------------
    with st.expander(f"Explore: {len(df)} samples in {df['WELL'].nunique()} well(s)",
                     expanded=False):
        e1, e2 = st.columns(2)
        if task == "classify":
            counts = df.groupby(["TARGET", "WELL"]).size().unstack(fill_value=0)
            fig = go.Figure([go.Bar(x=[f"{c:g}" for c in counts.index], y=counts[w], name=w)
                             for w in counts.columns])
            layout(fig, 330, barmode="stack", title="Samples per class",
                   xaxis_title=target if cutoffs is None else f"{target} class")
        else:
            fig = go.Figure(go.Histogram(x=np.log10(df["TARGET"]) if log_target else df["TARGET"],
                                         nbinsx=40, marker_color="#2471a3"))
            layout(fig, 330, title="Target", xaxis_title=f"log10 {target}" if log_target
                   else target)
        e1.plotly_chart(fig, use_container_width=True)
        method = e2.radio("Correlation", ["spearman", "pearson"], horizontal=True, key="ml_cm")
        dd = df.assign(TARGET=np.log10(df["TARGET"]) if log_target else df["TARGET"])
        c = ml.correlation(dd, feats + ["TARGET"], method)
        lab = feats + [target]
        fig = go.Figure(go.Heatmap(z=c.to_numpy(), x=lab, y=lab, zmin=-1, zmax=1,
                                   colorscale="RdBu", reversescale=True,
                                   text=np.round(c.to_numpy(), 2), texttemplate="%{text}"))
        layout(fig, 330, title=f"{method.title()} correlation").update_yaxes(autorange="reversed")
        e2.plotly_chart(fig, use_container_width=True)
        red = ml.redundant(dd, feats, 0.85, method) if len(feats) > 1 else []
        e2.caption("Redundant logs (|r| > 0.85, the one less correlated with the target): "
                   + (", ".join(red) if red else "none"))

    # ----- model and validation ------------------------------------------------------
    st.markdown("##### Model and validation")
    c1, c2, c3, c4 = st.columns(4)
    params: dict = {}
    if task == "classify":
        algorithm = "random forest"
        c1.caption("Random forest classifier")
        params["n_estimators"] = c1.slider("Trees", 20, 500, 200, 20, key="ml_rf_n")
        params["max_depth"] = c2.slider("Max depth (0: none)", 0, 30, 0, key="ml_rf_d")
        params["min_samples_leaf"] = c2.slider("Min samples per leaf", 1, 30, 2, key="ml_rf_l")
        mf = c3.selectbox("Features per split", ["sqrt", "log2", "all"], key="ml_rf_mf")
        params["max_features"] = None if mf == "all" else mf
        cw = c3.selectbox("Class weight", ["none", "balanced", "balanced_subsample"],
                          key="ml_rf_cw", help="Balanced weights help rare classes.")
        params["class_weight"] = None if cw == "none" else cw
    else:
        algorithm = c1.selectbox("Algorithm", ml.REGRESSORS, key="ml_alg")
        if algorithm == "gradient boosting":
            params["n_estimators"] = c1.slider("Trees", 50, 1000, 300, 50, key="ml_gb_n")
            params["learning_rate"] = c2.select_slider("Learning rate",
                                                       [0.01, 0.02, 0.05, 0.1, 0.2], 0.05,
                                                       key="ml_gb_lr")
            params["max_depth"] = c2.slider("Max depth", 1, 8, 3, key="ml_gb_d")
            params["min_samples_leaf"] = c3.slider("Min samples per leaf", 1, 30, 5,
                                                   key="ml_gb_l")
            params["subsample"] = c3.slider("Subsample", 0.3, 1.0, 0.8, 0.05, key="ml_gb_s")
        elif algorithm == "random forest":
            params["n_estimators"] = c1.slider("Trees", 50, 800, 300, 50, key="ml_rr_n")
            params["max_depth"] = c2.slider("Max depth (0: none)", 0, 30, 0, key="ml_rr_d")
            params["min_samples_leaf"] = c2.slider("Min samples per leaf", 1, 30, 2,
                                                   key="ml_rr_l")
            params["max_features"] = c3.select_slider("Features per split",
                                                      [0.33, 0.5, 0.75, 1.0], 1.0, key="ml_rr_mf")
        else:
            h = c1.text_input("Hidden layers", "32, 16", key="ml_nn_h")
            try:
                params["hidden"] = tuple(int(v) for v in h.split(",") if v.strip())
            except ValueError:
                c1.warning("Hidden layers: whole numbers, e.g. 32, 16.")
                return
            params["activation"] = c2.selectbox("Activation", ["tanh", "relu", "logistic"],
                                                key="ml_nn_a")
            params["alpha"] = c2.select_slider("L2 penalty (alpha)",
                                               [1e-5, 1e-4, 1e-3, 1e-2, 1e-1], 1e-3,
                                               key="ml_nn_al")
            params["ensemble"] = c3.slider("Networks averaged", 1, 10, 5, key="ml_nn_e",
                                           help="Several nets from different random starts, "
                                                "averaged: steadier on small core sets.")
            params["max_iter"] = c3.slider("Max epochs", 100, 3000, 800, 100, key="ml_nn_ep")
    seed = int(c3.number_input("Seed", 0, 10_000, 0, key="ml_seed"))
    nw = df["WELL"].nunique()
    vals = list(ml.VALIDATIONS) if nw > 1 else ["random", "depth block"]
    method = c4.selectbox("Validation", vals, key=f"ml_val_{nw > 1}",
                          index=vals.index("leave one well out") if nw >= 3 else 0,
                          help="Random mixes neighbouring depths into training and test and is "
                               "optimistic. Blind wells and leave one well out show how the "
                               "model does on a new well; depth block holds out the base of "
                               "every well.")
    blind = []
    test_size = 0.25
    if method == "blind wells":
        wl = list(pd.unique(df["WELL"]))
        blind = c4.multiselect("Blind wells", wl, default=wl[-1:], key="ml_blind")
    elif method in ("random", "depth block"):
        test_size = c4.slider("Held out", 0.1, 0.5, 0.25, 0.05, key="ml_ts")
    perm = c4.checkbox("Permutation importance", value=method != "leave one well out",
                       disabled=method == "leave one well out", key="ml_perm")

    sig = repr((task, target, cutoffs, log_target, feats, sorted(intervals.items(), key=str),
                [w.name for w in wells], algorithm, params, method, blind, test_size, seed, perm))
    if st.button("Train and validate", type="primary", key="ml_go"):
        if method == "blind wells" and not blind:
            st.warning("Pick at least one blind well.")
            return
        with st.spinner("Training…"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = ml.validate(df, feats, task, method, test_size, blind, seed, algorithm,
                                  log_target, perm, **params)
                final = ml.fit(df, feats, task, target=target, algorithm=algorithm,
                               log_target=log_target, seed=seed, **params)
            except ValueError as e:
                st.error(str(e))
                return
        st.session_state["ml_res"] = (sig, res, final)
    stored = st.session_state.get("ml_res")
    if not stored or stored[0] != sig:
        st.info("Set the target, inputs and model, then press **Train and validate**.")
        return
    _, res, final = stored
    target = f"{core_column} (core)" if core_column else target
    _results(df, res, task, target, log_target, method, feats)
    _tune(df, feats, task, algorithm, log_target, seed)
    _apply(well, final, task, target, top, base, cutoffs, core_column, log_target, use_cur)


def _results(df, res, task, target, log_target, method, feats):
    st.markdown("##### Validation")
    s = res["scores"]
    cols = st.columns(len(s))
    for c, (k, v) in zip(cols, s.items()):
        c.metric(k, f"{v:.0%}" if k in ("accuracy", "within ×3") else f"{v:.3g}")
    pred = res["predictions"]
    test = pred[pred["SET"] == "test"]
    c1, c2 = st.columns(2)
    if task == "classify":
        cls = res["classes"]
        cm = res["confusion"]
        rows = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        lab = [f"{c:g}" for c in cls]
        fig = go.Figure(go.Heatmap(z=rows, x=lab, y=lab, colorscale="Blues", zmin=0, zmax=1,
                                   text=cm, texttemplate="%{text}", showscale=False))
        layout(fig, 380, title="Confusion matrix",
               xaxis_title="Predicted", yaxis_title="True").update_yaxes(autorange="reversed",
                                                                         type="category")
        fig.update_xaxes(type="category")
        c1.plotly_chart(fig, use_container_width=True)
        c2.dataframe(res["report"].style.format({"precision": "{:.2f}", "recall": "{:.2f}",
                                                 "F1": "{:.2f}", "class": "{:g}"}),
                     hide_index=True, use_container_width=True)
    else:
        x, y = test["TARGET"].astype(float), test["PRED"].astype(float)
        fig = go.Figure()
        for k, (w, g) in enumerate(test.groupby("WELL")):
            fig.add_trace(go.Scatter(x=g["TARGET"], y=g["PRED"], mode="markers", name=w,
                                     marker=dict(size=5, color=COLORS[k % len(COLORS)],
                                                 line=dict(width=0.3, color="#333"))))
        lo, hi = np.nanmin([x.min(), y.min()]), np.nanmax([x.max(), y.max()])
        fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="1:1",
                                 line=dict(color="#333", dash="dash")))
        kw = dict(type="log") if log_target else {}
        fig.update_xaxes(title_text=f"Measured {target}", **kw)
        fig.update_yaxes(title_text=f"Predicted {target}", **kw)
        layout(fig, 400, title="Held-out samples")
        c1.plotly_chart(fig, use_container_width=True)
    imp = res["importance"]
    fig = go.Figure([go.Bar(y=imp.index, x=imp[k], orientation="h", name=k) for k in imp.columns])
    layout(fig, 300 if task == "regress" else 280, barmode="group",
           title="Feature importance").update_yaxes(autorange="reversed")
    (c2 if task == "regress" else c1).plotly_chart(fig, use_container_width=True)
    if res["per_well"]:
        pw = pd.DataFrame(res["per_well"]).T
        c2.dataframe(pw.style.format("{:.3g}"),
                                                     use_container_width=True)
        c2.caption("Each well predicted by a model trained on the others.")
    wl = list(pd.unique(test["WELL"]))
    w = st.selectbox("Well to show", wl, key="ml_show")
    g = test[test["WELL"] == w].sort_values("DEPTH")
    cls = res.get("classes", [])
    st.plotly_chart(_tracks(g, task, cls, f"{w}: held-out depths", log_target),
                    use_container_width=True)
    st.download_button("Validation predictions (CSV)", pred.to_csv(index=False).encode(),
                       f"validation_{target.split()[0]}.csv", "text/csv", key="ml_dl_val")


def _tune(df, feats, task, algorithm, log_target, seed):
    if algorithm == "neural network":
        return
    with st.expander("Auto-tune (grid search)"):
        st.caption("Cross-validation by well with 3 or more wells, else 5-fold. Scored by "
                   + ("macro F1." if task == "classify" else
                      "R²" + (" on log10." if log_target else ".")))
        if task == "classify" or algorithm == "random forest":
            grid = {"max_depth": [None, 6, 12], "min_samples_leaf": [1, 3, 8],
                    "n_estimators": [150]}
        else:
            grid = {"max_depth": [2, 3, 4], "learning_rate": [0.03, 0.1],
                    "n_estimators": [200, 400]}
        st.write({k: [("none" if v is None else v) for v in vs] for k, vs in grid.items()})
        if st.button("Run grid search", key="ml_tune"):
            with st.spinner("Searching…"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t = ml.tune(df, feats, task, grid, seed, algorithm, log_target)
            st.session_state["ml_tuned"] = t
        if "ml_tuned" in st.session_state:
            st.dataframe(st.session_state["ml_tuned"].head(10), hide_index=True,
                         use_container_width=True)
            st.caption("Set the best values above and train again.")


def _apply(well, final, task, target, top, base, cutoffs, core_column, log_target,
           trained_on: bool):
    st.markdown(f"##### Predict {well.name}")
    st.caption("The final model is trained on every sample above. Logs are matched by name or "
               "kind (RHOZ for RHOB, TNPH for NPHI, …).")
    c1, c2, _ = st.columns([1, 1, 2.2])
    whole = c1.checkbox("Whole well (not only the zone)", value=False, key="ml_whole")
    try:
        pred, conf = final.apply(well, None if whole else top, None if whole else base)
    except KeyError as e:
        st.warning(f"{e.args[0]}: train without that log to predict this well.")
        return
    n = 1
    if task == "classify":
        n = c1.slider("Mode filter (samples)", 1, 15, 1, 2, key="ml_mode",
                      help="Most common class in a running window: removes thin flickers.")
        pred = ml.mode_filter(pred, n)
    base_name = (core_column or target).upper()
    name = c2.text_input("Curve name", f"{base_name}_{'RF' if task == 'classify' else 'ML'}",
                         key=f"ml_name_{target}").strip().upper()
    if c2.button("Save to the well", type="primary", key="ml_save", disabled=not name):
        p = {"target": target, "inputs": final.features, "algorithm": final.algorithm,
             "params": {k: str(v) for k, v in final.params.items()},
             "cutoffs": cutoffs, "log_target": log_target, "mode_filter": n}
        unit = "" if task == "classify" else ("mD" if (core_column or "").upper() == "K" else
                                              (well.curves[target].unit if target in well.curves
                                               else ""))
        save_curve(well, name, pred, unit, f"{target} predicted by {final.algorithm}", "ml", p)
        if conf is not None:
            well.add_curve(f"{name}_CONF", conf, "v/v", "probability of the predicted class",
                           "ml")
    d = well.depth
    has = np.isfinite(pred)
    if not has.any():
        st.warning("No depth has every input log in this interval.")
        return
    m = has if whole else (has | ((d >= (top or -np.inf)) & (d <= (base or np.inf))))
    meas = None
    if core_column and well.core is not None and core_column in well.core:
        meas = well.core[["DEPTH", core_column]].rename(columns={core_column: "V"})
    elif target in well.curves:
        v = well[target]
        if task == "classify" and cutoffs is not None:
            v = ml.to_classes(v, cutoffs)
        meas = pd.DataFrame({"DEPTH": d, "V": v})
    gr = well.find("gr")
    ncol = 3 if task == "classify" else 2
    fig = make_subplots(1, ncol, shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=(gr or "", f"Predicted {base_name}",
                                        "Confidence")[:ncol])
    if gr:
        fig.add_trace(go.Scatter(x=well[gr][m], y=d[m], line=dict(color="#2e7d32", width=1),
                                 name=gr), 1, 1)
    if task == "classify":
        classes = list(final.classes)
        step = well.step or 1.0
        for c in classes:
            k = m & (pred == c)
            if k.any():
                fig.add_trace(go.Bar(y=d[k], x=np.ones(k.sum()), orientation="h", width=step,
                                     marker_color=_class_color(c, classes), marker_line_width=0,
                                     name=f"class {c:g}"), 1, 2)
        if meas is not None:
            mm = meas[(meas.DEPTH >= d[m].min()) & (meas.DEPTH <= d[m].max())]
            fig.add_trace(go.Scatter(x=np.full(len(mm), 1.08), y=mm["DEPTH"], mode="markers",
                                     marker=dict(symbol="square", size=4,
                                                 color=[_class_color(v, classes)
                                                        for v in mm["V"]]),
                                     name="measured (right edge)"), 1, 2)
        fig.add_trace(go.Scatter(x=conf[m], y=d[m], line=dict(color="#6c3483", width=1),
                                 name="confidence"), 1, 3)
        fig.update_xaxes(showticklabels=False, range=[0, 1.12], row=1, col=2)
        fig.update_xaxes(range=[0, 1], row=1, col=3)
        fig.update_layout(barmode="overlay", bargap=0)
    else:
        if meas is not None:
            mm = meas[(meas.DEPTH >= d[m].min()) & (meas.DEPTH <= d[m].max())]
            fig.add_trace(go.Scatter(x=mm["V"], y=mm["DEPTH"],
                                     mode="markers" if core_column else "lines",
                                     marker=dict(color="#c0392b", size=5),
                                     line=dict(color="#c0392b", width=1), name="measured"), 1, 2)
        fig.add_trace(go.Scatter(x=pred[m], y=d[m], line=dict(color="#2471a3", width=1.2),
                                 name="predicted"), 1, 2)
        if log_target:
            fig.update_xaxes(type="log", row=1, col=2)
    fig.update_yaxes(autorange="reversed", title_text=f"Depth ({well.depth_unit})", row=1, col=1)
    layout(fig, 620)
    st.plotly_chart(fig, use_container_width=True)
    if meas is not None and len(meas):
        p_at = np.interp(meas["DEPTH"], d, np.where(has, pred, np.nan), left=np.nan,
                         right=np.nan) if core_column else pred
        v = meas["V"].to_numpy(float)
        if task == "classify":
            p_at = np.where(np.isfinite(p_at), p_at, np.nan)
        ok = np.isfinite(p_at) & np.isfinite(v)
        if ok.sum() > 2:
            sc = ml.scores(v[ok], p_at[ok], task, log_target)
            st.caption("Against the measured values in this well: " + ", ".join(
                f"{k} {val:.0%}" if k in ("accuracy", "within ×3") else f"{k} {val:.3g}"
                for k, val in sc.items())
                + (" — this well is in the training set, so this is not a blind test."
                   if trained_on else " (blind)."))
