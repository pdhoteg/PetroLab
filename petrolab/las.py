"""Minimal LAS 2.0 reader and writer.

Reads both wrapped and unwrapped files: the ~A section is read as one stream
of numbers and reshaped by the number of curves in ~C.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np


def _parse_header_line(line: str) -> tuple[str, str, str, str]:
    """Split 'MNEM.UNIT  DATA : DESCRIPTION' into its four parts."""
    dot = line.find(".")
    if dot < 0:
        return line.strip(), "", "", ""
    mnem = line[:dot].strip()
    rest = line[dot + 1:]
    colon = rest.rfind(":")
    descr = rest[colon + 1:].strip() if colon >= 0 else ""
    body = rest[:colon] if colon >= 0 else rest
    # Unit runs from the dot to the first space.
    space = body.find(" ")
    if space < 0:
        unit, data = body.strip(), ""
    else:
        unit, data = body[:space].strip(), body[space:].strip()
    return mnem, unit, data, descr


def read_las(source) -> dict:
    """Read a LAS file from a path, text or a binary/text file object.

    Returns a dict with keys: version, well, params, curves (list of
    (mnemonic, unit, description)), data (2-D array, NaN for nulls).
    """
    if isinstance(source, (str, Path)) and Path(str(source)).exists():
        text = Path(source).read_text(errors="replace")
    elif isinstance(source, str):
        text = source
    else:
        raw = source.read()
        text = raw.decode(errors="replace") if isinstance(raw, bytes) else raw

    sections: dict[str, list[str]] = {}
    current = None
    for line in io.StringIO(text):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("~"):
            current = stripped[1:2].upper()
            sections.setdefault(current, [])
            continue
        if current:
            sections[current].append(line.rstrip("\n"))

    def table(key):
        out = {}
        for line in sections.get(key, []):
            mnem, unit, data, descr = _parse_header_line(line)
            out[mnem.upper()] = {"unit": unit, "value": data, "description": descr}
        return out

    version = table("V")
    well = table("W")
    params = table("P")
    curves = []
    for line in sections.get("C", []):
        mnem, unit, _, descr = _parse_header_line(line)
        curves.append((mnem, unit, descr))
    if not curves:
        raise ValueError("LAS file has no ~Curve section")

    numbers = " ".join(sections.get("A", [])).split()
    values = np.array([float(v) for v in numbers], dtype=float)
    n = len(curves)
    if values.size % n:
        raise ValueError(
            f"~A section has {values.size} values, not a multiple of {n} curves")
    data = values.reshape(-1, n)

    null = well.get("NULL", {}).get("value")
    if null:
        try:
            data[np.isclose(data, float(null))] = np.nan
        except ValueError:
            pass
    return {"version": version, "well": well, "params": params,
            "curves": curves, "data": data}


def write_las(path, well_info: dict, curves: list[tuple[str, str, str]],
              data: np.ndarray, null: float = -999.25) -> None:
    """Write an unwrapped LAS 2.0 file. The first curve must be depth."""
    data = np.asarray(data, dtype=float)
    depth = data[:, 0]
    step = float(np.round(depth[1] - depth[0], 6)) if len(depth) > 1 else 0.0
    unit = curves[0][1]
    lines = [
        "~Version Information",
        " VERS.   2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0",
        " WRAP.   NO  : ONE LINE PER DEPTH STEP",
        "~Well Information",
        f" STRT.{unit} {depth[0]:.4f} : START DEPTH",
        f" STOP.{unit} {depth[-1]:.4f} : STOP DEPTH",
        f" STEP.{unit} {step:.4f} : STEP",
        f" NULL.   {null} : NULL VALUE",
    ]
    for key, value in well_info.items():
        lines.append(f" {key}.   {value} : ")
    lines.append("~Curve Information")
    for mnem, cunit, descr in curves:
        lines.append(f" {mnem}.{cunit}   : {descr}")
    lines.append("~A")
    filled = np.where(np.isnan(data), null, data)
    for row in filled:
        lines.append(" ".join(f"{v:12.5f}" for v in row))
    Path(path).write_text("\n".join(lines) + "\n")
