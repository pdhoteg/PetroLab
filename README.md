# PetroLab

Petrophysics workflows on **one shared well**. Load a LAS or CSV file once;
every module reads the curves it needs from the well and saves its results
back as new curves, so Vsh feeds porosity, porosity feeds Archie Sw, and all
three feed the pay summary without re-entering anything.

All equations are standard published methods, implemented from scratch and
covered by tests.

## Modules

| Tab | Method | Writes to the well |
|---|---|---|
| Logs | Auto-built log tracks from whatever curves exist | — |
| Shale volume | GR index; linear, Larionov (Tertiary / older), Clavier, Stieber; net-to-gross by model | `VSH` |
| Density porosity | φD = (ρma − ρb)/(ρma − ρfl); first-order error budget | `PHID`, `PHID_SD` |
| Formation water | Rw ↔ NaCl salinity ↔ temperature (Bateman & Konen fit, Arps correction) | Rw (well parameter) |
| Archie Sw | Sw, Pickett plot, tornado and Monte Carlo sensitivity | `SW`, `BVW` |
| Permeability | Timur, Tixier, Coates; Swi from the Sw curve or a Buckles number; core calibration (multiplier or power law) | `PERM`, `SWI` |
| Flow units | Winland R35 and pore-throat classes, RQI/FZI, Lorenz plot and coefficient, stratigraphic flow profile, flow units with storage and flow capacity | `R35`, `FZI`, `FLOW_UNIT` |
| Multimineral | Weighted non-negative least squares of GR, RHOB, NPHI, DT, PEF (as U) and resistivity against an editable mineral and fluid library, volumes summing to one; modelled-vs-measured logs, misfit, and a synthetic check of which components the logs can resolve | `V_<COMPONENT>`, `PHI_MM`, `SW_MM`, `MM_MISFIT` |
| MICP & Sw-height | Closure correction; Thomeer fit (one or two pore systems); pore-throat radius, R35 and size distribution; k from the curve (Thomeer, Swanson, Purcell with its lithology factor calibrated to core); pore systems as a sum of GEV curves (ξ = 1 is Thomeer's hyperbola); drainage relative permeability (Purcell, Burdine, Brooks–Corey); lab to reservoir Pc and height above the free-water level; saturation-height on the log from Thomeer Pd and G tied to √(k/φ), or a Leverett J power law; a search for the free-water level that best matches log Sw | `SW_SHF`, `HAFWL` |
| Pay summary | Vsh, φ and Sw cutoffs; net reservoir, net pay, HC pore thickness | `RES_FLAG`, `PAY_FLAG` |
| Trajectory | Minimum-curvature survey; 3D path; TVD at log depths | `TVD` |

The settings each module used are stored on the well (`well.params`) and the
curve inventory shows which module made each curve. Export the whole well as
LAS or CSV from the sidebar.

Core data (a CSV with depth, porosity and permeability columns; porosity in
percent is converted) is loaded in the sidebar and kept on the well as
`well.core`. The Permeability tab calibrates to it, and the Flow units tab
can work on core plugs or on the log curves. MICP data (a CSV with one row
per pressure step: SAMPLE, PC in psi air–mercury, SHG as a fraction or percent
of pore volume, and DEPTH, PHI, K for saturation-height) is loaded the same
way and kept as `well.micp`.

## Install and run

```bash
pip install -e ".[app,test]"
streamlit run app/app.py
```

The app opens with a synthetic sand–shale well (`examples/make_synthetic.py`)
whose answer is known: Rw = 0.05 ohm.m, a = 1, m = n = 2, sandstone matrix.
It comes with 274 core plugs over two cored intervals, whose permeability
follows a Winland R35 that falls as the rock gets shalier, and 12 MICP curves
spread across rock quality. Water saturation is set by capillary pressure:
each depth is a Thomeer rock (Pd from its permeability, G = 0.25 + 0.4 Vsh)
at its height above a free-water level at 1682.7 m TVD (about 1746.5 m MD;
oil–water, Δρ 0.25 g/cc), so clean sand reaches Sw = 1 near 1745 m MD.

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

1. TOC (Passey ΔlogR) and brittleness
2. GR motifs and depositional environment
3. Synthetic seismogram and AVO (Zoeppritz, Aki–Richards, Shuey)
4. Pore pressure and fracture gradient (Eaton, Bowers)
5. NMR T2 simulation
6. Synthetic wells from SedArch3D volumes
