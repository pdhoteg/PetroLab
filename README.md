# PetroLab

Petrophysics workflows on **one shared well**. Load a LAS or CSV file once;
every module reads the curves it needs from the well and saves its results
back as new curves, so Vsh feeds porosity, porosity feeds Archie Sw, and all
three feed the pay summary without re-entering anything.

All equations are standard published methods, implemented from scratch and
covered by tests.

## Modules (phase 1)

| Tab | Method | Writes to the well |
|---|---|---|
| Logs | Auto-built log tracks from whatever curves exist | — |
| Shale volume | GR index; linear, Larionov (Tertiary / older), Clavier, Stieber; net-to-gross by model | `VSH` |
| Density porosity | φD = (ρma − ρb)/(ρma − ρfl); first-order error budget | `PHID`, `PHID_SD` |
| Formation water | Rw ↔ NaCl salinity ↔ temperature (Bateman & Konen fit, Arps correction) | Rw (well parameter) |
| Archie Sw | Sw, Pickett plot, tornado and Monte Carlo sensitivity | `SW`, `BVW` |
| Pay summary | Vsh, φ and Sw cutoffs; net reservoir, net pay, HC pore thickness | `RES_FLAG`, `PAY_FLAG` |
| Trajectory | Minimum-curvature survey; 3D path; TVD at log depths | `TVD` |

The settings each module used are stored on the well (`well.params`) and the
curve inventory shows which module made each curve. Export the whole well as
LAS or CSV from the sidebar.

## Install and run

```bash
pip install -e ".[app,test]"
streamlit run app/app.py
```

The app opens with a synthetic sand–shale well (`examples/make_synthetic.py`)
whose answer is known: Rw = 0.05 ohm.m, a = 1, m = n = 2, oil above 1745 m.

## Use from Python

```python
from petrolab import Well
from petrolab.modules import vsh, porosity, archie

well = Well.from_las("examples/synthetic_well.las")
well.add_curve("VSH", vsh.vsh(well["GR"], 30, 130, "larionov_tertiary"), "v/v", source="vsh")
well.add_curve("PHID", porosity.density_porosity(well["RHOB"], 2.65, 1.0), "v/v", source="porosity")
well.add_curve("SW", archie.sw_archie(well["RT"], well["PHID"], rw=0.05), "v/v", source="archie")
well.to_las("out.las")
```

## Tests

```bash
pytest
```

## Roadmap

1. Permeability (Timur, Tixier, Coates) and flow units (Winland R35, Lorenz)
2. Multimineral least-squares solver
3. MICP: Thomeer/GEV fitting, saturation–height, Purcell/Burdine kr
4. TOC (Passey ΔlogR) and brittleness
5. GR motifs and depositional environment
6. Synthetic seismogram and AVO (Zoeppritz, Aki–Richards, Shuey)
7. Pore pressure and fracture gradient (Eaton, Bowers)
8. NMR T2 simulation
9. Synthetic wells from SedArch3D volumes
