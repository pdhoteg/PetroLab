"""Plotly figures shared by the app: log tracks and crossplots."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .well import Well

PALETTE = ["#2a6f97", "#c44536", "#3a7d44", "#8a5a9e", "#d08c32", "#4a4a4a"]

# Kind -> default display: x range, log scale, colour.
DISPLAY = {
    "gr": dict(range=(0, 150), color="#3a7d44"),
    "cali": dict(range=(6, 16), color="#4a4a4a"),
    "sp": dict(range=None, color="#4a4a4a"),
    "rt": dict(range=(0.2, 2000), log=True, color="#c44536"),
    "rxo": dict(range=(0.2, 2000), log=True, color="#2a6f97"),
    "rhob": dict(range=(1.95, 2.95), color="#c44536"),
    "nphi": dict(range=(0.45, -0.15), color="#2a6f97"),
    "dt": dict(range=(140, 40), color="#8a5a9e"),
    "pef": dict(range=(0, 10), color="#d08c32"),
}


def default_tracks(well: Well) -> list[dict]:
    """Pick sensible tracks from whatever curves the well has."""
    # Curves in one track share the first curve's x scale, so only group
    # curves that share a scale.
    groups = [("Caliper", ["cali"]), ("Gamma ray", ["gr"]), ("SP", ["sp"]),
              ("Resistivity", ["rt", "rxo"]),
              ("Density", ["rhob"]), ("Neutron", ["nphi"]), ("Sonic", ["dt", "pef"])]
    tracks = []
    used = set()
    for title, kinds in groups:
        curves = []
        for k in kinds:
            m = well.find(k)
            if m and m not in used:
                used.add(m)
                d = DISPLAY.get(k, {})
                curves.append(dict(mnemonic=m, color=d.get("color"), range=d.get("range"),
                                   log=d.get("log", False)))
        if curves:
            tracks.append(dict(title=title, curves=curves))
    computed = [n for n, c in well.curves.items() if c.source != "input" and n not in used]
    flags = [n for n in computed if n.endswith("_FLAG")]
    fractions = [n for n in computed if n not in flags]
    for i in range(0, len(fractions), 3):
        tracks.append(dict(title="Computed", curves=[
            dict(mnemonic=n, color=PALETTE[j % len(PALETTE)], range=(0, 1), log=False)
            for j, n in enumerate(fractions[i:i + 3])]))
    if flags:
        tracks.append(dict(title="Flags", curves=[
            dict(mnemonic=n, color=PALETTE[j % len(PALETTE)], range=(0, 1), log=False, fill=True)
            for j, n in enumerate(flags)]))
    return tracks


def log_plot(well: Well, tracks: list[dict] | None = None, top=None, base=None,
             height: int = 800, tops: dict[str, float] | None = None) -> go.Figure:
    tracks = tracks or default_tracks(well)
    n = max(len(tracks), 1)
    fig = make_subplots(rows=1, cols=n, shared_yaxes=True, horizontal_spacing=0.012)
    mask = well.interval(top, base)
    depth = well.depth[mask]
    for col, track in enumerate(tracks, start=1):
        for c in track["curves"]:
            y = well[c["mnemonic"]][mask]
            unit = well.curves[c["mnemonic"]].unit
            fig.add_trace(go.Scattergl(
                x=y, y=depth, mode="lines", name=c["mnemonic"],
                line=dict(color=c.get("color"), width=1),
                fill="tozerox" if c.get("fill") else None,
                hovertemplate=f"{c['mnemonic']} %{{x:.3f}} {unit}<br>%{{y:.2f}}<extra></extra>"),
                row=1, col=col)
        first = track["curves"][0] if track["curves"] else {}
        rng = first.get("range")
        if first.get("log"):
            fig.update_xaxes(type="log", row=1, col=col,
                             range=[np.log10(rng[0]), np.log10(rng[1])] if rng else None)
        elif rng:
            fig.update_xaxes(range=list(rng), row=1, col=col)
        fig.update_xaxes(side="top", showgrid=True, gridcolor="#e5e5e5",
                         title_text="<br>".join(c["mnemonic"] for c in track["curves"]),
                         title_font_size=11, row=1, col=col)
    fig.update_yaxes(autorange="reversed", showgrid=True, gridcolor="#e5e5e5")
    fig.update_yaxes(title_text=f"Depth ({well.depth_unit})", row=1, col=1)
    for name, d in (tops or {}).items():
        fig.add_hline(y=d, line=dict(color="#444", dash="dash", width=1),
                      annotation_text=name, annotation_position="top left")
    fig.update_layout(height=height, margin=dict(l=60, r=20, t=90, b=20),
                      legend=dict(orientation="h", y=-0.02), plot_bgcolor="white")
    return fig


def crossplot(x, y, color=None, xlabel="", ylabel="", log_x=False, log_y=False,
              color_label="", height=450) -> go.Figure:
    fig = go.Figure(go.Scattergl(
        x=x, y=y, mode="markers",
        marker=dict(size=4, color=color, colorscale="Viridis", showscale=color is not None,
                    colorbar=dict(title=color_label) if color is not None else None)))
    fig.update_layout(height=height, xaxis_title=xlabel, yaxis_title=ylabel,
                      margin=dict(l=60, r=20, t=30, b=50), plot_bgcolor="white")
    fig.update_xaxes(type="log" if log_x else "linear", gridcolor="#e5e5e5")
    fig.update_yaxes(type="log" if log_y else "linear", gridcolor="#e5e5e5")
    return fig
