"""The shared well: one depth index, input curves and computed curves.

Every module reads the curves it needs from a Well and writes its results
back as new curves, so results flow from one module to the next.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .las import read_las, write_las

# Common mnemonics for each curve kind, most usual first.
ALIASES: dict[str, list[str]] = {
    "depth": ["DEPT", "DEPTH", "MD", "DEP"],
    "gr": ["GR", "GRC", "SGR", "CGR", "GR_EDTC", "HGR", "ECGR"],
    "rhob": ["RHOB", "RHOZ", "DEN", "ZDEN", "RHO", "DENB"],
    "nphi": ["NPHI", "TNPH", "NPOR", "CNC", "NPHI_LS", "PHIN"],
    "dt": ["DT", "DTC", "DTCO", "AC", "SONIC"],
    "dts": ["DTS", "DTSM", "DTSH"],
    "pef": ["PEF", "PE", "PEFZ"],
    "rt": ["RT", "RD", "ILD", "LLD", "RDEP", "AT90", "RLA5", "RES_DEEP", "RESD"],
    "rxo": ["RXO", "MSFL", "RXOZ", "SFL"],
    "cali": ["CALI", "CAL", "HCAL", "C1"],
    "sp": ["SP", "SPBR"],
    "vsh": ["VSH", "VCL", "VSHALE", "V_SHALE"],
    "phi": ["PHIE", "PHIT", "PHID", "PHI", "POR", "PHI_MM"],
    "sw": ["SW", "SWT", "SWE", "SW_MM", "SW_SHF"],
    "perm": ["PERM", "KLOG", "K", "PERMEABILITY", "KINT", "KSDR", "KTIM"],
    "toc": ["TOC", "TOC_PASSEY", "TOC_DENS"],
}


@dataclass
class Curve:
    mnemonic: str
    unit: str
    values: np.ndarray
    description: str = ""
    source: str = "input"   # "input" or the name of the module that made it


@dataclass
class Well:
    name: str
    depth: np.ndarray
    depth_unit: str = "m"
    curves: dict[str, Curve] = field(default_factory=dict)
    header: dict[str, str] = field(default_factory=dict)
    params: dict[str, dict] = field(default_factory=dict)   # per-module settings
    survey: pd.DataFrame | None = None                       # MD, INC, AZI (+ TVD...)
    core: pd.DataFrame | None = None                         # DEPTH, PHI, K at plug depths
    micp: pd.DataFrame | None = None                         # SAMPLE, PC, SHG (+ DEPTH, PHI, K)
    pressure: pd.DataFrame | None = None                     # DEPTH (TVD), KIND, PRESSURE (MPa)

    # ----- access ---------------------------------------------------------
    def __getitem__(self, mnemonic: str) -> np.ndarray:
        return self.curves[mnemonic.upper()].values

    def __contains__(self, mnemonic: str) -> bool:
        return mnemonic.upper() in self.curves

    @property
    def names(self) -> list[str]:
        return list(self.curves)

    def find(self, kind: str) -> str | None:
        """Return the mnemonic of the first curve matching a kind, e.g. 'gr'."""
        for alias in ALIASES.get(kind, [kind.upper()]):
            if alias in self.curves:
                return alias
        return None

    def candidates(self, kind: str) -> list[str]:
        """All curves for a kind, aliases first, then every other curve."""
        hits = [a for a in ALIASES.get(kind, []) if a in self.curves]
        return hits + [n for n in self.curves if n not in hits]

    def add_curve(self, mnemonic: str, values, unit: str = "",
                  description: str = "", source: str = "") -> None:
        values = np.asarray(values, dtype=float)
        if values.shape != self.depth.shape:
            raise ValueError(
                f"{mnemonic}: {values.shape} values for {self.depth.shape} depths")
        self.curves[mnemonic.upper()] = Curve(
            mnemonic.upper(), unit, values, description, source or "input")

    def interval(self, top: float | None = None, base: float | None = None) -> np.ndarray:
        mask = np.ones_like(self.depth, dtype=bool)
        if top is not None:
            mask &= self.depth >= top
        if base is not None:
            mask &= self.depth <= base
        return mask

    @property
    def step(self) -> float:
        return float(np.nanmedian(np.diff(self.depth))) if len(self.depth) > 1 else 0.0

    # ----- import / export -------------------------------------------------
    @classmethod
    def from_las(cls, source, name: str | None = None) -> "Well":
        las = read_las(source)
        data = las["data"]
        mnem0, unit0, _ = las["curves"][0]
        header = {k: v["value"] for k, v in las["well"].items()}
        well = cls(name=name or header.get("WELL") or "Well",
                   depth=data[:, 0].copy(), depth_unit=(unit0 or "m").lower(),
                   header=header)
        for i, (mnem, unit, descr) in enumerate(las["curves"][1:], start=1):
            well.add_curve(mnem, data[:, i], unit, descr, "input")
        return well

    @classmethod
    def from_csv(cls, source, name: str = "Well", depth_column: str | None = None,
                 depth_unit: str = "m") -> "Well":
        df = pd.read_csv(source)
        df.columns = [str(c).strip() for c in df.columns]
        if depth_column is None:
            upper = {c.upper(): c for c in df.columns}
            depth_column = next((upper[a] for a in ALIASES["depth"] if a in upper),
                                df.columns[0])
        well = cls(name=name, depth=df[depth_column].to_numpy(float),
                   depth_unit=depth_unit)
        for col in df.columns:
            if col == depth_column:
                continue
            values = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
            values[np.isclose(values, -999.25)] = np.nan
            well.add_curve(col, values)
        return well

    def to_dataframe(self) -> pd.DataFrame:
        data = {"DEPT": self.depth}
        data.update({n: c.values for n, c in self.curves.items()})
        return pd.DataFrame(data)

    def to_csv(self, path) -> None:
        self.to_dataframe().to_csv(path, index=False)

    def to_las(self, path) -> None:
        curves = [("DEPT", self.depth_unit, "Depth")]
        curves += [(c.mnemonic, c.unit, c.description or c.source)
                   for c in self.curves.values()]
        data = self.to_dataframe().to_numpy(float)
        write_las(path, {"WELL": self.name}, curves, data)

    def save(self, path) -> None:
        path = Path(path)
        if path.suffix.lower() == ".las":
            self.to_las(path)
        else:
            self.to_csv(path)
