"""Helpers shared by the app's tabs."""
from __future__ import annotations

import numpy as np
import streamlit as st

from petrolab import Well


def save_curve(well: Well, mnemonic: str, values, unit: str, descr: str, module: str,
               params: dict) -> None:
    well.add_curve(mnemonic, values, unit, descr, module)
    well.params[module] = params
    # Tabs drawn earlier in this run (Logs, the curve list) still show the old
    # well, so the end of the script reruns once and the toast shows then.
    st.session_state["_saved"] = f"Saved {mnemonic} to the well"


def curve_select(well: Well, label: str, kind: str, key: str, prefer: str | None = None,
                 optional: bool = False):
    options = well.candidates(kind)
    if prefer and prefer in options:
        options.remove(prefer)
        options.insert(0, prefer)
    if optional:
        hits = [a for a in options if a in well.curves and well.find(kind) == a]
        return st.selectbox(label, ["(none)"] + options, key=key,
                            index=1 if hits else 0) if options else None
    if not options:
        st.warning(f"No curves in the well for {label}.")
        return None
    return st.selectbox(label, options, key=key)


def picked(name):
    return None if name in (None, "(none)") else name


def zmean(x, mask):
    x = np.asarray(x, float)[mask]
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def tvd(well: Well) -> tuple[np.ndarray, str]:
    """True vertical depth for each sample and where it came from."""
    if "TVD" in well:
        return well["TVD"], "TVD curve (from the Trajectory tab)"
    return well.depth, "measured depth (vertical well assumed; compute TVD on the Trajectory tab)"


def layout(fig, height=420, **kw):
    fig.update_layout(height=height, plot_bgcolor="white", margin=dict(t=40, b=40, l=50, r=20),
                      **kw)
    fig.update_xaxes(showgrid=True, gridcolor="#e5e5e5")
    fig.update_yaxes(showgrid=True, gridcolor="#e5e5e5")
    return fig
