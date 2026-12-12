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
| MICP & Sw-height | Closure correction; Thomeer fit (one or two pore systems); pore-throat radius, R35 and size distribution; k from the curve (Thomeer, Swanson, Purcell with its lithology factor calibrated to core); pore systems as a sum of GEV curves (ξ = 1 is Thomeer's hyperbola); drainage relative permeability (Purcell, Burdine, Brooks–Corey); lab to reservoir Pc and height above the free-water level; saturation-height on the log from Thomeer Pd and G tied to √(k/φ), a Leverett J power law, or the Lambda model Sw = a·Pc^−λ (+ b) fitted to each sample at reservoir Pc with a and λ tied to RQI = 0.0314 √(k/φ) (samples can be left out of either trend); a search for the free-water level that best matches log Sw | `SW_SHF`, `HAFWL` |
| Pay summary | Vsh, φ and Sw cutoffs; net reservoir, net pay, HC pore thickness | `RES_FLAG`, `PAY_FLAG` |
| Trajectory | Minimum-curvature survey; 3D path; TVD at log depths | `TVD` |
| NMR | T2 distributions forward-modelled from φ, Vsh, Sw and k (clay-bound water, log-normal pore sizes tied to k by inverse SDR, hydrocarbon filling the largest pores, oil T2 from viscosity, gas hydrogen index, polarisation); noisy CPMG echo trains inverted again (SVD compression, Tikhonov NNLS); bound and free fluid, T2 log mean, SDR and Timur–Coates k | `MPHI`, `MBVI`, `MFFI`, `MCBW`, `T2LM`, `KSDR`, `KTIM` |
| TOC & brittleness | Passey ΔlogR with LOM, baselines from a shale trend or an interval; density TOC (Schmoker-type, kerogen density and conversion factor); dynamic Young's modulus and Poisson's ratio from Vp, Vs and density (Vs from DTS or Castagna / Greenberg–Castagna); Rickman brittleness and mineral brittleness from multimineral volumes; Gassmann fluid substitution in `elastic` | `TOC_PASSEY`, `TOC_DENS`, `DLOGR`, `YME`, `PR`, `BRIT` |
| GR motifs | Sand bodies below a GR-index cutoff; shape from trend, symmetry and roughness: bell (fining up), funnel (coarsening up), cylinder, symmetrical, serrated, each with its usual depositional settings; stacking pattern (progradational, retrogradational, aggradational) | `MOTIF` |
| Pore pressure | Overburden from density (mudline ramp above the log); shale picks from GR or Vsh; normal compaction trends for sonic and resistivity; Eaton (sonic, resistivity) and Bowers (virgin curve fitted, optional unloading); fracture gradient by Eaton (ν) or Matthews–Kelly (K0); EMW or pressure; RFT and LOT points compared | `SV`, `PP`, `PP_EMW`, `FG` |
| Seismic & AVO | Time–depth from the sonic; logs to time; Ricker or Ormsby wavelet; reflectivity and synthetic; angle gather; AVO at any interface by exact Zoeppritz, Aki–Richards and Shuey (2 and 3 term), critical angle, class I–IV; Gassmann substitution of the lower layer; intercept–gradient crossplot | — |
| SedArch wells | Virtual wells through a SedArch_v1 result or SedArchPostPro_v1 output; see below | a new well |
| Stratigraphy | The views of Sylvester, Straub & Covault (2024) for a SedArch model, all at one time step: map of the surface or deposit with the shoreline; section along x or y coloured by age or facies (topset, foreset, deep by water depth at deposition), with erosion surfaces, optionally flattened; Barrell plot of the elevation history at a probe with its preserved column and the share of time in deposition, erosion, vacuity and stasis; Wheeler diagram along the section | — |
| Machine learning | Train on one or more wells (the current well, LAS/CSV uploads, or eight example wells through the SedArch delta model) and predict the current well. Classify a discrete log (lithology, facies, flow unit, or classes cut from a continuous log) with a random forest, with class probability as confidence and a mode filter; or predict a curve or core data (permeability, FZI, porosity, sonic, TOC) with gradient boosting, a random forest or an ensemble of neural networks, log10 for skewed targets. Validation by random split, blind wells, depth block or leave one well out; confusion matrix and per-class report or measured-vs-predicted crossplot; impurity and permutation importance; correlation heatmap with redundant logs flagged; grid search by well-based cross-validation; logs matched across wells by kind (RHOZ for RHOB, TNPH for NPHI) | `<TARGET>_RF` and `_CONF`, or `<TARGET>_ML` |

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

`examples/sedarch_source_rock_rockprops.gridb` is rockprops output with
porosity and TOC. It comes from SedArch_v1's silled-basin source-rock example
(44), in which organic-rich clay and ooze settle in a basin whose water below
the sills is anoxic. A strip across the model (x nodes 20–159, y nodes 45–55:
140 × 11 nodes, 51 steps) was taken with PostPro's `crop`. Then `rockprops`
added POR, PERMH and PERMV, using the parameters in
`examples/sedarch_source_rock_rockprops_parm.toml`:

| | Sand (SED1) | Clay (SED2) | Ooze (SED3) |
|---|---|---|---|
| Porosity at deposition / 1000 m | 0.42 / 0.32 | 0.65 / 0.35 | 0.70 / 0.45 |
| Permeability at deposition / 1000 m (mD) | 2000 / 500 | 0.5 / 0.005 | 20 / 1 |
| kh/kv | 2 | 10 | 5 |

```bash
python -m sedarchpostpro crop result.gridb crop.gridb 20 159 45 55
python -m sedarchpostpro rockprops crop.gridb sedarch_source_rock_rockprops_parm.toml sedarch_source_rock_rockprops.gridb
```

Its default wells cross the model at y = 5000 m:

- **W1, x = 4000 m:** the oxic shelf, with about 2–4 wt % TOC.
- **W2, x = 9000 m:** the anoxic basin, with 6–7 wt % TOC, a source rock with
  a low density and a high GR.
- **W3, x = 14800 m:** the open water beyond the sill, with 0.6 wt % TOC.

## Stratigraphy in space and time

The Stratigraphy tab follows Sylvester, Straub & Covault (2024), *The
stratigraphic record in space and time*, Earth-Science Reviews 250, 104706,
and their [stratigraph app](https://zsylvester.github.io/stratigraph-app/).
`petrolab.modules.stratigraphy` implements their definitions from scratch
for any stack of surfaces (time on axis 0):

- **Stratigraphy:** each surface is cut by every later one.
- **Resolution:** an elevation history is held until it moves by at least a
  resolution, so smaller changes count as stasis.
- **Step classes:** each step is deposition (the surface rose), erosion
  (fell) or stasis (held). Deposition that later erosion removed entirely is
  vacuity.
- **Wheeler diagram:** each deposition step shows its preserved thickness,
  and each erosion step the thickness removed.
- **Facies:** set by water depth when a layer formed, with the depth limits
  chosen in the tab.

On the bundled deltaic model, the middle of the shelf keeps 8 % of the time
as deposition and loses 59 % as vacuity to the two falls of sea level. The
anoxic basin of the source-rock model keeps all of it.

## Lambda saturation-height

The Lambda model fits Sw = a·Pc^−λ, optionally + b, to each MICP sample.
The fit uses the closure-corrected curve at reservoir Pc and only pressures
the reservoir reaches (200 psi by default). Then a and λ are each fitted as
a straight line in log RQI, and b is the mean of the samples. On the log,
height above the free-water level gives Pc, and the PERM and porosity
curves give RQI.

On SYNTH-1 with b fitted, each sample's misfit is 0.006–0.021 Sw. Better
rock has a lower a and a higher λ. Searching for the free-water level that
best matches the Archie Sw gives these results (the true level is
1682.7 m TVD):

| Model | Free-water level (m TVD) | RMS difference in Sw |
|---|---|---|
| Thomeer | 1687.4 | 0.023 |
| Lambda | 1687.7 | 0.028 |
| Leverett J | 1682.4 | 0.065 |

## Machine learning on logs

The Machine learning tab uses scikit-learn (`petrolab.modules.ml`). Scaling
and the log10 transform sit inside each model, so every validation fold
fits them on its own training data. A random split mixes neighbouring
depths into training and test and is optimistic; blind wells, depth blocks
and leave one well out show how a model does on a well it has not seen.

Two built-in checks:

- **Core permeability on SYNTH-1:** gradient boosting on GR, RHOB, NPHI, DT
  and RT predicts held-out plugs with R² 0.99 on log10 k.
- **Lithology in the delta wells:** a random forest predicts coarse sand,
  fine sand and shale with 63 % accuracy when each well is left out in turn.
  Shale is almost always right. The two sands are often confused, because
  their logs differ only through porosity.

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
and wells from SedArch models. Since then: stratigraphy in space and time,
and machine learning on logs.
