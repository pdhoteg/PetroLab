"""Synthetic wells from SedArch_v1 results and SedArchPostPro_v1 output.

SedArch_v1 (a sedimentary forward model) writes its result as keyword
records, as text (.grid) or 32-bit binary (.gridb): a header (TITLE,
SED_DIAMETERS, CELLSIDE, XORIGIN, YORIGIN, ROTATION), then one block per
time step starting with TIME: SEALEVEL, the surface at the end of the step
(BATHYMETRY for step 0, SURFACE_<time> after it) and the maps of the step,
among them SED1, SED2, ... (fraction of each sediment type in the deposit of
the step), TECTONICS and, when the run models them, TOC_MAP, FACIES, PROV_...
SedArchPostPro_v1 reads the same files and writes more of them: rockprops
adds THICKNESS, DEPO_LEVEL, BURIAL, POR, PERMH and PERMV to every step, crop
cuts out part of a model, fitdepth moves it to present-day depth. Its wells
tool writes a text table (.xyz) of virtual wells: per well and step the
surface elevation z and every map.

Layers follow the rule PostPro uses: the surfaces lie at their values plus
the TECTONICS of the last step (less HORIZON_SHIFT, the sinking by
compaction, when the result holds it), each cut by every later surface; the
layer of step k lies between surfaces k - 1 and k. Step 0 is the base.

A well samples these layers in equal intervals down from the top surface.
Each interval averages every layer it cuts, weighted by the part of the
layer inside it, as a logging tool averages over its window. Below the
deposit, basement fills the interval.

Logs follow from a lithology for each sediment type (coarse -> quartz, fine
-> shale by default) and the linear response model of the multimineral
solver, with water in the pores and kerogen from TOC_MAP. Porosity is POR
from rockprops where the file holds it, else Athy's curve phi0 exp(-c z) at
the depth in the model (Sclater and Christie 1980). Depths are below the
model top plus a burial depth; with compaction the column is also buried by
that much: each interval keeps its solids and takes the porosity of Athy's
curve at its new depth, so it thins.
"""
from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..well import Well
from . import multimineral as mm

LOGS = ("GR", "RHOB", "NPHI", "DT", "PEF", "RT")
# Athy surface porosity and compaction coefficient (1/km), Sclater and Christie (1980)
ATHY = {"Quartz": (0.49, 0.27), "Shale": (0.63, 0.51), "Calcite": (0.70, 0.71),
        "Dolomite": (0.70, 0.71), "Illite": (0.63, 0.51), "Kaolinite": (0.63, 0.51),
        "Anhydrite": (0.05, 0.0)}
LITHOLOGIES = ("Quartz", "Shale", "Calcite", "Dolomite", "Illite", "Kaolinite", "Anhydrite")
SHALES = ("Shale", "Illite", "Kaolinite", "Smectite", "Chlorite")
# kerogen: density 1.25 g/cc, uranium-rich (GR), slow, hydrogen-rich, non-conductive
KEROGEN = {"GR": 500.0, "RHOB": 1.25, "NPHI": 0.67, "DT": 160.0, "PEF": 0.20, "R": np.nan}
# maps that are classes, not quantities: a log takes the value of the layer at its centre
CLASS_MAPS = ("FACIES", "NET_BODY", "SYSTEMS_TRACT", "BEDROCK_UNIT_MAP")
_SURFACE = re.compile(r"(BATHYMETRY|SURFACE|SURFACE_(0|[NP]\d+(p\d+)?))$")
_SED = re.compile(r"SED(\d+)$")
MAGIC = b"SEDGRIDB"


class SedArchError(ValueError):
    pass


# ------------------------------------------------------------------ reading

def _records_binary(data: bytes):
    """(keyword, value) records of a .gridb file"""
    if data[:8] != MAGIC:
        raise SedArchError("not a .gridb file")
    pos = 12
    rows_key, rows = None, []

    def u32(n=1):
        nonlocal pos
        v = struct.unpack_from(f"<{n}I", data, pos)
        pos += 4 * n
        return v

    def floats(n):
        nonlocal pos
        a = np.frombuffer(data, "<f4", n, pos).astype(float)
        pos += 4 * n
        return a

    def text():
        nonlocal pos
        (n,) = u32()
        s = data[pos:pos + n].decode("latin-1")
        pos += n
        return s

    def flush():
        return rows_key, (rows[0][:, :, 0] if len(rows) == 1 else np.concatenate(rows, axis=2))

    while pos < len(data):
        kind, klen = struct.unpack_from("<BH", data, pos)
        pos += 3
        key = data[pos:pos + klen].decode("latin-1")
        pos += klen
        if kind == 9:                                   # rows of a text grid
            (nlines,) = u32()
            lines = []
            for _ in range(nlines):
                (n,) = u32()
                lines.append(floats(n))
            layer = np.array(lines).T[:, :, None]
            if not key and rows and rows[0].shape == layer.shape:
                rows.append(layer)
                continue
            if rows:
                yield flush()
            rows_key, rows = key, [layer]
            continue
        if rows:
            yield flush()
            rows_key, rows = None, []
        if kind == 0:
            continue
        if kind == 1:
            yield key, float(floats(1)[0])
        elif kind == 2:
            (n,) = u32()
            yield key, floats(n)
        elif kind == 3:
            nx, ny = u32(2)
            yield key, floats(nx * ny).reshape((nx, ny), order="F")
        elif kind == 4:
            pos += 1
            nx, ny, nz = u32(3)
            v = floats(nx * ny * nz).reshape((nx, ny, nz), order="F")
            yield key, v[:, :, 0] if nz == 1 else v
        elif kind == 5:
            (count,) = u32()
            parts = []
            for _ in range(count):
                nx, ny, nz = u32(3)
                parts.append(floats(nx * ny * nz).reshape((nx, ny, nz), order="F"))
            if parts and all(p.shape[:2] == parts[0].shape[:2] for p in parts):
                yield key, np.concatenate(parts, axis=2)
        elif kind == 6:
            (n,) = u32()
            floats(2 * n)
        elif kind == 7:
            yield key, text()
        elif kind == 8:
            pos += 1
            (count,) = u32()
            yield key, " ".join(text() for _ in range(count))
        elif kind == 10:
            kv = _text_line(text())
            if kv:
                yield kv
        else:
            raise SedArchError(f"unknown record kind {kind}")
    if rows:
        yield flush()


def _text_line(line: str):
    if "=" not in line:
        return None
    key, val = (t.strip() for t in line.split("=", 1))
    if val.startswith('"'):
        return key, val.strip('"')
    try:
        nums = [float(w) for w in val.split()]
    except ValueError:
        return key, val
    if not nums:
        return None
    return key, nums[0] if len(nums) == 1 else np.array(nums)


def _records_text(text: str):
    """(keyword, value) records of a .grid file: grids are rows (south row
    first) below "KEYWORD =", a blank line starts the next layer"""
    key, layers, rows = None, [], []

    def close_layer():
        nonlocal rows
        if rows:
            if len({len(r) for r in rows}) != 1:
                raise SedArchError(f"rows of unequal length in {key}")
            layers.append(np.array(rows).T)
            rows = []

    def flush():
        nonlocal key, layers
        close_layer()
        out = None
        if key is not None and layers:
            out = (key, layers[0] if len(layers) == 1 else np.stack(layers, axis=2))
        key, layers = None, []
        return out

    for raw in text.splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line:
            close_layer()
            continue
        if "=" in line:
            rec = flush()
            if rec:
                yield rec
            k, v = (t.strip() for t in line.split("=", 1))
            if v:
                kv = _text_line(line)
                if kv:
                    yield kv
            else:
                key = k
            continue
        if key is None:
            continue
        try:
            rows.append([float(w) for w in line.split()])
        except ValueError:
            raise SedArchError(f"cannot read the numbers of {key}: {line[:40]}")
    rec = flush()
    if rec:
        yield rec


@dataclass
class Result:
    """A SedArch_v1 result. Arrays per step are (n, nx, ny); step 0 is the base."""
    time: np.ndarray
    sealevel: np.ndarray
    surface: np.ndarray
    maps: dict
    title: str = ""
    diameters: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cellside: float = 100.0
    x0: float = 0.0
    y0: float = 0.0
    rotation: float = 0.0
    volumes: dict = field(default_factory=dict)

    @property
    def nx(self):
        return self.surface.shape[1]

    @property
    def ny(self):
        return self.surface.shape[2]

    @property
    def nsteps(self):
        return len(self.time)

    @property
    def sed_names(self) -> list[str]:
        found = sorted((int(m.group(1)), k) for k in self.maps if (m := _SED.match(k)))
        return [k for i, (n, k) in enumerate(found) if n == i + 1]

    def to_world(self, fx, fy):
        a = math.radians(self.rotation)
        mx, my = np.asarray(fx, float) * self.cellside, np.asarray(fy, float) * self.cellside
        return self.x0 + mx * math.cos(a) + my * math.sin(a), \
            self.y0 - mx * math.sin(a) + my * math.cos(a)

    def to_node(self, x, y):
        a = math.radians(self.rotation)
        dx, dy = np.asarray(x, float) - self.x0, np.asarray(y, float) - self.y0
        return (dx * math.cos(a) - dy * math.sin(a)) / self.cellside, \
            (dx * math.sin(a) + dy * math.cos(a)) / self.cellside

    def surfaces(self) -> np.ndarray:
        """Each step's surface where it lies at the end of the run, before
        erosion: plus the last step's tectonics, less the compaction shift
        (n, nx, ny)"""
        s = self.surface.copy()
        if "TECTONICS" in self.maps:
            s = s + np.nan_to_num(self.maps["TECTONICS"][-1])
        shift = self.volumes.get("HORIZON_SHIFT")
        if shift is not None and shift.shape == s.shape:
            s = s - np.nan_to_num(shift)
        return s

    @property
    def moved(self) -> bool:
        """True when tectonics or compaction moved the surfaces after they formed"""
        return "TECTONICS" in self.maps or "HORIZON_SHIFT" in self.volumes

    def horizons(self) -> np.ndarray:
        """Surfaces as they lie at the end of the run, eroded (n, nx, ny)"""
        return eroded(self.surfaces())

    def thickness(self) -> np.ndarray:
        """Total preserved deposit (nx, ny)"""
        h = self.horizons()
        return h[-1] - h[0]


def eroded(surfaces: np.ndarray) -> np.ndarray:
    """Each surface cut by every later one (axis 0 is the step)"""
    return np.minimum.accumulate(np.asarray(surfaces, float)[::-1], axis=0)[::-1]


def _bytes(source) -> bytes:
    if isinstance(source, (bytes, bytearray)):
        return bytes(source)
    if hasattr(source, "read"):
        return source.read()
    with open(source, "rb") as f:
        return f.read()


def read_result(source) -> Result:
    """Read a SedArch_v1 result or a PostPro model (.gridb or .grid).

    source is a path, bytes or a file-like object."""
    data = _bytes(source)
    recs = _records_binary(data) if data[:8] == MAGIC else \
        _records_text(data.decode("latin-1"))
    header, steps, volumes = {}, [], {}
    for key, val in recs:
        if _SURFACE.match(key):
            key = "SURFACE"
        if key == "TIME":
            steps.append({"TIME": float(np.ravel(val)[0])})
            continue
        if isinstance(val, np.ndarray) and val.ndim == 3:
            volumes[key] = np.moveaxis(val, 2, 0)
            continue
        (steps[-1] if steps else header)[key] = val
    if not steps or not isinstance(steps[0].get("SURFACE"), np.ndarray):
        raise SedArchError("not a SedArch result: no TIME with a BATHYMETRY")
    nx, ny = steps[0]["SURFACE"].shape
    n = len(steps)
    surface = np.empty((n, nx, ny))
    maps: dict[str, np.ndarray] = {}
    for k, st in enumerate(steps):
        s = st.get("SURFACE")
        if not isinstance(s, np.ndarray) or s.shape != (nx, ny):
            raise SedArchError(f"the surface of step {k} is missing or has another size")
        surface[k] = s
        for key, val in st.items():
            if key not in ("TIME", "SEALEVEL", "SURFACE") and isinstance(val, np.ndarray) \
                    and val.shape == (nx, ny):
                maps.setdefault(key, np.full((n, nx, ny), np.nan))[k] = val

    def num(key, default):
        v = header.get(key)
        return float(np.ravel(v)[0]) if v is not None and not isinstance(v, str) else default

    title = header.get("TITLE")
    diam = header.get("SED_DIAMETERS")
    return Result(np.array([st["TIME"] for st in steps]),
                  np.array([float(np.ravel(st.get("SEALEVEL", 0.0))[0]) for st in steps]),
                  surface, maps, title if isinstance(title, str) else "",
                  np.ravel(np.asarray(diam if diam is not None else [], float)),
                  num("CELLSIDE", 100.0), num("XORIGIN", 0.0), num("YORIGIN", 0.0),
                  num("ROTATION", 0.0), volumes)


def write_gridb(r: Result, path) -> None:
    """Write a result as .gridb (for tests and cropped examples)"""
    out = bytearray(MAGIC + struct.pack("<I", 1))

    def rec(kind, key, payload=b""):
        k = key.encode("latin-1")
        out.extend(struct.pack("<BH", kind, len(k)) + k + payload)

    def grid(a):
        a = np.asarray(a, "<f4")
        return struct.pack("<II", *a.shape) + a.ravel(order="F").tobytes()

    if r.title:
        t = r.title.encode("latin-1")
        rec(7, "TITLE", struct.pack("<I", len(t)) + t)
    if r.diameters.size:
        rec(2, "SED_DIAMETERS", struct.pack("<I", r.diameters.size) +
            np.asarray(r.diameters, "<f4").tobytes())
    for key, v in (("CELLSIDE", r.cellside), ("XORIGIN", r.x0), ("YORIGIN", r.y0),
                   ("ROTATION", r.rotation)):
        rec(1, key, np.float32(v).tobytes())
    for k in range(r.nsteps):
        rec(0, "")
        rec(1, "TIME", np.float32(r.time[k]).tobytes())
        rec(1, "SEALEVEL", np.float32(r.sealevel[k]).tobytes())
        rec(3, "BATHYMETRY" if k == 0 else f"SURFACE_P{r.time[k]:g}".replace(".", "p"),
            grid(r.surface[k]))
        for name, v in r.maps.items():
            if np.isfinite(v[k]).any():
                rec(3, name, grid(v[k]))
    for name, v in r.volumes.items():
        a = np.asarray(np.moveaxis(v, 0, 2), "<f4")
        rec(4, name, b"\x00" + struct.pack("<III", *a.shape) + a.ravel(order="F").tobytes())
    with open(path, "wb") as f:
        f.write(bytes(out))


def crop(r: Result, ix: slice, iy: slice, steps=None) -> Result:
    """Part of a result: a window of nodes (slices) and some steps"""
    st = slice(None) if steps is None else steps
    x0, y0 = r.to_world(ix.start or 0, iy.start or 0)
    return Result(r.time[st], r.sealevel[st], r.surface[st][:, ix, iy],
                  {k: v[st][:, ix, iy] for k, v in r.maps.items()}, r.title, r.diameters,
                  r.cellside, float(x0), float(y0), r.rotation,
                  {k: v[st][:, ix, iy] for k, v in r.volumes.items()})


# ------------------------------------------------------------------ PostPro wells

def read_wells_xyz(source) -> dict[int, dict]:
    """Read the well table of SedArchPostPro's wells tool.

    Returns {well number: {"x", "y", "time" (n,), "z" (n,), "maps": {name: (n,)}}}."""
    lines = _bytes(source).decode("latin-1").splitlines()
    head = next((ln for ln in lines if ln.startswith("#")), None)
    if head is None:
        raise SedArchError("no '# well x y step time z ...' header")
    cols = head.lstrip("#").split()
    if cols[:6] != ["well", "x", "y", "step", "time", "z"]:
        raise SedArchError("the header must start with: well x y step time z")
    rows = [ln.split() for ln in lines if ln.strip() and not ln.startswith("#")]
    if not rows:
        raise SedArchError("the well table has no rows")
    df = pd.DataFrame([r[:len(cols)] for r in rows], columns=cols).apply(
        pd.to_numeric, errors="coerce")
    wells = {}
    for num, g in df.groupby("well", sort=True):
        g = g.sort_values("step")
        wells[int(num)] = {"x": float(g["x"].iloc[0]), "y": float(g["y"].iloc[0]),
                           "time": g["time"].to_numpy(float), "z": g["z"].to_numpy(float),
                           "maps": {c: g[c].to_numpy(float) for c in cols[6:]}}
    return wells


# ------------------------------------------------------------------ one well

@dataclass
class Layers:
    """The layers at one well, step 0 (the base) first.

    top (n,) elevation of the eroded surface of each step; the layer of step
    k > 0 lies between top[k - 1] and top[k]. maps: name -> (n,)."""
    top: np.ndarray
    time: np.ndarray
    maps: dict
    x: float = np.nan
    y: float = np.nan
    source: str = ""

    @property
    def sed_names(self) -> list[str]:
        found = sorted((int(m.group(1)), k) for k in self.maps if (m := _SED.match(k)))
        return [k for i, (n, k) in enumerate(found) if n == i + 1]

    @property
    def thickness(self) -> float:
        return float(self.top[-1] - self.top[0])

    def table(self) -> pd.DataFrame:
        """One row per preserved layer, top first"""
        df = pd.DataFrame({"LAYER": np.arange(1, len(self.top)), "TIME": self.time[1:],
                           "TOP": self.top[1:], "BASE": self.top[:-1],
                           "THICKNESS": np.diff(self.top)})
        for k, v in self.maps.items():
            df[k] = v[1:]
        return df[df["THICKNESS"] > 0].iloc[::-1].reset_index(drop=True)


def _bilinear(grid, fx, fy):
    nx, ny = grid.shape
    fx, fy = float(np.clip(fx, 0, nx - 1)), float(np.clip(fy, 0, ny - 1))
    i0, j0 = min(int(fx), max(nx - 2, 0)), min(int(fy), max(ny - 2, 0))
    i1, j1 = min(i0 + 1, nx - 1), min(j0 + 1, ny - 1)
    u, v = fx - i0, fy - j0
    return (grid[i0, j0] * (1 - u) + grid[i1, j0] * u) * (1 - v) + \
        (grid[i0, j1] * (1 - u) + grid[i1, j1] * u) * v


def layers_at(r: Result, x: float, y: float) -> Layers:
    """The layers under world point (x, y), bilinear between the four nodes
    around it, as PostPro's wells tool takes them"""
    fx, fy = r.to_node(x, y)
    if not (-1e-6 <= fx <= r.nx - 1 + 1e-6 and -1e-6 <= fy <= r.ny - 1 + 1e-6):
        raise SedArchError(f"({x:g}, {y:g}) is outside the grid")
    top = eroded(np.array([_bilinear(s, fx, fy) for s in r.horizons()]))
    maps = {}
    for k, v in r.maps.items():
        if k == "TECTONICS":
            continue
        if k in CLASS_MAPS:                   # classes: the nearest node, not a blend
            maps[k] = v[:, int(round(fx)), int(round(fy))].copy()
        else:
            a = np.nan_to_num(v, nan=0.0) if _SED.match(k) else v
            maps[k] = np.array([_bilinear(g, fx, fy) for g in a])
    return Layers(top, r.time.copy(), maps, float(x), float(y), r.title)


def layers_at_node(r: Result, i: int, j: int) -> Layers:
    x, y = r.to_world(i, j)
    return layers_at(r, float(x), float(y))


def layers_from_xyz(well: dict, source: str = "") -> Layers:
    """Layers of one well of a PostPro well table (z as written, not eroded)"""
    maps = {k: v.copy() for k, v in well["maps"].items() if k != "TECTONICS"}
    return Layers(eroded(well["z"]), well["time"].copy(), maps, well["x"], well["y"], source)


def default_lithologies(names: list[str], diameters=None) -> dict[str, str]:
    """Quartz for sand and gravel (>= 0.0625 mm), shale for silt and clay.
    When no type is that fine (or diameters are missing) the finest type is
    taken as the shale, so the section has a contrast; change it as needed."""
    n = len(names)
    d = np.ravel(np.asarray(diameters if diameters is not None else [], float))
    if d.size != n or not np.all(np.isfinite(d) & (d > 0)):
        d = np.arange(n, 0, -1, dtype=float)              # SED1 coarsest, as SedArch orders
    lith = {s: "Quartz" if dd >= 0.0625 else "Shale" for s, dd in zip(names, d)}
    if n > 1 and "Shale" not in lith.values():
        lith[names[int(np.argmin(d))]] = "Shale"
    return lith


def column(lay: Layers, spacing: float = 0.25, basement: float = 5.0) -> pd.DataFrame:
    """Sample the layers in intervals down from the top.

    Fractions (F_SED1, ...) are the thickness-weighted mean of the layers in
    each interval, normalised; other maps are thickness-weighted means, class
    maps the layer at the centre. DEPTH is below the top. BASEMENT is 1 in
    the basement m below the deposit."""
    top = lay.top
    n = max(int(np.ceil((lay.thickness + basement) / spacing - 1e-9)), 1)
    z_hi = top[-1] - np.arange(n) * spacing
    z_lo = z_hi - spacing
    mid = 0.5 * (z_hi + z_lo)
    thick = np.diff(top)

    def mean(v):
        v = np.asarray(v, float)[1:]
        ok = np.isfinite(v)
        cum = np.concatenate(([0.0], np.cumsum(np.where(ok, v * thick, 0))))
        wt = np.concatenate(([0.0], np.cumsum(np.where(ok, thick, 0))))
        a = np.interp(z_hi, top, cum) - np.interp(z_lo, top, cum)
        b = np.interp(z_hi, top, wt) - np.interp(z_lo, top, wt)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(b > 1e-9, a / b, np.nan)

    layer = np.clip(np.searchsorted(top, mid, side="right"), 1, len(top) - 1)
    inside = (mid >= top[0]) & (mid <= top[-1])
    df = pd.DataFrame({"DEPTH": top[-1] - mid, "ELEV": mid,
                       "TIME": np.where(inside, lay.time[layer], np.nan),
                       "BASEMENT": (~inside).astype(float)})
    seds = lay.sed_names
    if seds:
        fr = np.column_stack([mean(np.nan_to_num(lay.maps[s])) for s in seds])
        with np.errstate(invalid="ignore", divide="ignore"):
            fr = fr / np.nansum(fr, axis=1, keepdims=True)
        for g, s in enumerate(seds):
            df[f"F_{s}"] = np.where(inside, fr[:, g], np.nan)
    for k, v in lay.maps.items():
        if k in seds:
            continue
        df[k] = np.where(inside, v[layer], np.nan) if k in CLASS_MAPS else \
            np.where(inside, mean(v), np.nan)
    return df


def _athy(col, seds, lithology):
    fr = np.column_stack([col[f"F_{s}"].fillna(0).to_numpy() for s in seds])
    p0 = np.array([ATHY.get(lithology[s], ATHY["Quartz"])[0] for s in seds])
    cc = np.array([ATHY.get(lithology[s], ATHY["Quartz"])[1] for s in seds])
    tot = fr.sum(axis=1)
    w = fr / np.clip(tot[:, None], 1e-9, None)
    return np.where(tot > 0, w @ p0, 0.05), np.where(tot > 0, w @ cc, 0.0)


def porosity(col: pd.DataFrame, seds: list[str], lithology: dict[str, str],
             basement_porosity: float = 0.05) -> np.ndarray:
    """POR from rockprops where present, else Athy at the depth in the model"""
    phi0, c = _athy(col, seds, lithology)
    athy = phi0 * np.exp(-c * col["DEPTH"].to_numpy() / 1000)
    phi = col["POR"].to_numpy(float) if "POR" in col else np.full(len(col), np.nan)
    phi = np.where(np.isfinite(phi), phi, athy)
    return np.where(col["BASEMENT"].to_numpy() > 0, basement_porosity, phi)


def compact(col: pd.DataFrame, seds: list[str], lithology: dict[str, str], burial: float,
            spacing: float | None = None) -> pd.DataFrame:
    """Bury a column (with PHIT) by burial m and compact it by Athy's curve.

    Solids per interval are kept; porosity falls to Athy's value at the new
    depth where that is lower, and the interval thins. Returns the column
    re-sampled at spacing, DEPTH below its new top."""
    d = col["DEPTH"].to_numpy()
    step = float(np.median(np.diff(d))) if len(d) > 1 else 1.0
    spacing = spacing or step
    phi0, c = _athy(col, seds, lithology)
    phit = col["PHIT"].fillna(0).to_numpy()
    solid = (1 - phit) * step
    new_len, new_phi = np.empty_like(solid), np.empty_like(solid)
    z = burial
    for k in range(len(solid)):
        ln = step
        for _ in range(4):
            ph = min(phit[k], phi0[k] * np.exp(-c[k] * (z + ln / 2) / 1000))
            ln = solid[k] / (1 - ph)
        new_len[k], new_phi[k] = ln, ph
        z += ln
    top = np.concatenate(([0.0], np.cumsum(new_len)))
    mid = 0.5 * (top[1:] + top[:-1])
    grid = np.arange(spacing / 2, top[-1], spacing)
    out = {"DEPTH": grid, "PHIT": np.interp(grid, mid, new_phi)}
    idx = np.clip(np.searchsorted(top, grid) - 1, 0, len(col) - 1)
    for k in col.columns:
        if k in ("DEPTH", "PHIT", "ELEV"):
            continue
        v = col[k].to_numpy(float)
        if k in CLASS_MAPS or k in ("TIME", "BASEMENT"):
            out[k] = v[idx]
        else:  # next to a gap (e.g. the deposit's base) keep the interval's value
            w = np.interp(grid, mid, v)
            out[k] = np.where(np.isfinite(w), w, v[idx])
    return pd.DataFrame(out)


def logs(col: pd.DataFrame, seds: list[str], lithology: dict[str, str], rw: float = 0.05,
         n_exp: float = 2.0, basement: str = "Shale") -> dict[str, np.ndarray]:
    """GR, RHOB, NPHI, DT, PEF and RT for a column with PHIT, water-filled.

    Kerogen from TOC_MAP (wt %) takes part of the solids."""
    comps = sorted(set(lithology.values()) | {basement}, key=list(mm.LIBRARY.index).index)
    table = mm.LIBRARY.loc[comps + ["Water"]].copy()
    table.loc["Water", "R"] = rw
    table.loc["Kerogen"] = ["mineral"] + [KEROGEN[k] for k in ("GR", "RHOB", "NPHI", "DT",
                                                               "PEF", "R")]
    table = table.loc[comps + ["Kerogen", "Water"]]
    phi = col["PHIT"].fillna(0).to_numpy()
    toc = col["TOC_MAP"].fillna(0).to_numpy() if "TOC_MAP" in col else np.zeros(len(col))
    v_ker = np.clip(1.2 * toc / 100 * 2.65 / KEROGEN["RHOB"], 0, 0.5)   # part of the solids
    vols = np.zeros((len(col), len(comps) + 2))
    base = col["BASEMENT"].to_numpy() > 0
    for s in seds:
        f = col[f"F_{s}"].fillna(0).to_numpy()
        vols[:, comps.index(lithology[s])] += f * (1 - v_ker) * (1 - phi)
    vols[base, comps.index(basement)] = 1 - phi[base]
    vols[:, -2] = v_ker * (1 - phi)
    vols[:, -1] = phi
    out = mm.forward(vols, table, list(LOGS), n_exp)
    vsh = sum(vols[:, comps.index(c)] for c in comps if c in SHALES)
    out["VSH_TRUE"] = np.clip(np.asarray(vsh, float) / np.clip(1 - phi, 1e-6, None), 0, 1)
    out["VKER"] = vols[:, -2]
    return out


UNITS = {"GR": "gAPI", "RHOB": "g/cc", "NPHI": "v/v", "DT": "us/ft", "PEF": "b/e", "RT": "ohm.m"}
NOISE = {"GR": 3.0, "RHOB": 0.01, "NPHI": 0.01, "DT": 1.0, "PEF": 0.1, "RT": 0.05}
MAP_CURVES = {"PERMH": ("PERM_TRUE", "mD", "Horizontal permeability from rockprops"),
              "PERMV": ("PERMV_TRUE", "mD", "Vertical permeability from rockprops"),
              "TOC_MAP": ("TOC_TRUE", "wt%", "Organic carbon of the deposit"),
              "FACIES": ("FACIES", "", "Facies class of the deposit"),
              "DEPO_LEVEL": ("DEPO_LEVEL", "m", "Water depth at deposition"),
              "OXYGEN_MAP": ("OXYGEN", "", "Bottom-water oxygen at deposition"),
              "SYSTEMS_TRACT": ("TRACT", "", "Systems tract (0-4)")}


def make_well(lay: Layers, lithology: dict[str, str], spacing: float = 0.25,
              burial: float = 1000.0, rw: float = 0.05, name: str = "SEDARCH",
              noise: bool = True, seed: int = 0, compaction: bool = True,
              basement: float = 5.0) -> Well:
    """A Well through the layers; depth = burial + depth below the model top."""
    seds = lay.sed_names
    if not seds:
        raise SedArchError("the file holds no sediment fractions (SED1, ...)")
    col = column(lay, spacing, basement)
    col["PHIT"] = porosity(col, seds, lithology)
    if compaction and burial > 0:
        col = compact(col, seds, lithology, burial, spacing)
    lg = logs(col, seds, lithology, rw)
    rng = np.random.default_rng(seed)
    w = Well(name, np.round(burial + col["DEPTH"].to_numpy(), 4), "m")
    src = "sedarch"
    for k in LOGS:
        v = lg[k]
        if noise:
            v = v * np.exp(rng.normal(0, NOISE[k], v.size)) if k == "RT" else \
                v + rng.normal(0, NOISE[k], v.size)
        w.add_curve(k, v, UNITS[k], f"{k} from the SedArch layers", src)
    w.add_curve("PHIT_TRUE", col["PHIT"], "v/v", "Model porosity", src)
    w.add_curve("VSH_TRUE", lg["VSH_TRUE"], "v/v", "Model shale fraction of solids", src)
    if np.nanmax(lg["VKER"], initial=0) > 0:
        w.add_curve("VKER_TRUE", lg["VKER"], "v/v", "Model kerogen volume", src)
    w.add_curve("AGE", col["TIME"], "ka", "Model time of deposition", src)
    for s in seds:
        w.add_curve(f"F_{s}", col[f"F_{s}"], "v/v",
                    f"{s} ({lithology[s]}) fraction of the sediment", src)
    for k, (mnem, unit, desc) in MAP_CURVES.items():
        if k in col:
            w.add_curve(mnem, col[k], unit, desc, src)
    w.header.update({"SRC": lay.source, "X": f"{lay.x:.2f}", "Y": f"{lay.y:.2f}"})
    return w
