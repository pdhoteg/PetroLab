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
| NMR | T2 distributions forward-modelled from φ, Vsh, Sw and k (clay-bound water, log-normal pore sizes tied to k by inverse SDR, hydrocarbon filling the largest pores, oil T2 from viscosity, gas hydrogen index, polarisation); noisy CPMG echo trains inverted again (SVD compression, Tikhonov NNLS); bound and free fluid, T2 log mean, SDR and Timur–Coates k | `MPHI`, `MBVI`, `MFFI`, `MCBW`, `T2LM`, `KSDR`, `KTIM` |
| TOC & brittleness | Passey ΔlogR with LOM, baselines from a shale trend or an interval; density TOC (Schmoker-type, kerogen density and conversion factor); dynamic Young's modulus and Poisson's ratio from Vp, Vs and density (Vs from DTS or Castagna / Greenberg–Castagna); Rickman brittleness and mineral brittleness from multimineral volumes; Gassmann fluid substitution in `elastic` | `TOC_PASSEY`, `TOC_DENS`, `DLOGR`, `YME`, `PR`, `BRIT` |
| GR motifs | Sand bodies below a GR-index cutoff; shape from trend, symmetry and roughness: bell (fining up), funnel (coarsening up), cylinder, symmetrical, serrated, each with its usual depositional settings; stacking pattern (progradational, retrogradational, aggradational) | `MOTIF` |
| Pore pressure | Overburden from density (mudline ramp above the log); shale picks from GR or Vsh; normal compaction trends for sonic and resistivity; Eaton (sonic, resistivity) and Bowers (virgin curve fitted, optional unloading); fracture gradient by Eaton (ν) or Matthews–Kelly (K0); EMW or pressure; RFT and LOT points compared | `SV`, `PP`, `PP_EMW`, `FG` |
| Seismic & AVO | Time–depth from the sonic; logs to time; Ricker or Ormsby wavelet; reflectivity and synthetic; angle gather; AVO at any interface by exact Zoeppritz, Aki–Richards and Shuey (2 and 3 term), critical angle, class I–IV; Gassmann substitution of the lower layer; intercept–gradient crossplot | — |
| SedArch wells | Virtual wells through a SedArch_v1 result or SedArchPostPro_v1 output; see below | a new well |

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

## Pore-pressure data

Measured pressures (RFT, MDT, leak-off tests) are a CSV with `DEPTH` (TVD,
m), `PRESSURE` (MPa) or `EMW` (g/cc), and optionally `KIND` (e.g. RFT,
LOT). Load it in the Pore pressure tab; it is kept on the well as
`well.pressure` and plotted with the computed curves.

## Wells from SedArch models

The SedArch wells tab drills virtual wells into a model of the
[SedArch_v1](https://github.com/pdhoteg/SedArch_v1) sedimentary forward
model. It reads:

- a result (`result.gridb` or `.grid`) of SedArch_v1, and any model a
  SedArchPostPro_v1 tool writes (`rockprops` adds POR, PERMH, PERMV and
  more to every layer; `crop`, `fitdepth`, ...);
- the well table (`.xyz`) of PostPro's `wells` tool.

Each time step is a layer. Its surface lies where PostPro puts it: its
elevation plus the last step's TECTONICS, less HORIZON_SHIFT (compaction)
when the result holds it, cut by every later surface. On the deltaic example
of SedArch_v1 this matches its own `model.csv` export to 5×10⁻⁵ m. A well at
any x, y takes the layers bilinearly between the four nodes around it, as
PostPro's `wells` does. Its sediment fractions match PostPro's table to
2×10⁻⁸.

The well samples the layers at the log spacing, averaging every layer in
each interval. Each sediment type gets a lithology. The default is quartz at
sand size and coarser, shale for finer types, and the finest type as shale
when none is finer than sand. Logs (GR, RHOB, NPHI, DT, PEF, RT) follow from
the multimineral responses, with water in the pores and kerogen where the
model carries TOC_MAP. Porosity is rockprops' POR where the file has it,
else Athy's curve at the depth in the model. The column can be buried by a
chosen depth and compacted (Athy, solids kept). The true porosity, shale
fraction, sediment fractions, deposition time, and TOC, facies and
permeability where present come with the logs, so every module can be
checked against the model. Make any well the current well, or download it
as LAS.

`examples/sedarch_dispersion.gridb` is the dispersion example model of
SedArchPostPro_v1 (61 × 41 nodes, 101 steps, 4 sediment types).
`examples/sedarch_dispersion_wells.xyz` is the `wells` table that PostPro
wrote for it.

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

A second sample, SYNTH-2 (`examples/synthetic_deep.las`, with pressures in
`examples/synthetic_pressure.csv`), is a 1000–3600 m well built for the
later tabs:

- **Compaction:** shale compacts by Bowers' curve (A = 12, B = 0.75) and is
  undercompacted below 2850 m, where pore pressure rises from hydrostatic to
  1.27 g/cc at TD.
- **Source rock:** 2300–2380 m at LOM 10 (TOC about 3.9 wt %), with a Passey
  separation.
- **Gas sand:** 2050–2080 m, Gassmann-substituted to 85 % gas, an AVO
  class III.
- **Sands:** six sands with cylinder, funnel and bell GR shapes.
- **Shear sonic:** a DTS curve.
- **Pressure data:** RFT points in each sand and four leak-off tests.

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

The first roadmap is complete: TOC and brittleness, GR motifs, synthetic
seismogram and AVO, pore pressure and fracture gradient, NMR T2 simulation,
and wells from SedArch models.
