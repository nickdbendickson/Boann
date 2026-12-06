# Boann — GPU flood engine

**Boann** (the Irish river goddess) is a 2-D flood engine: GPU compute kernels for the Apple GPU
(Metal) and OpenCL, with a CPU build of the same kernels.

Solvers (`--solver`):

1. **ACC** (`engine_acc9.py`, `kernels_acc9.metal`) — the local-inertial scheme (Bates et al.
   2010, de Almeida et al. 2012), written clean-room for Boann 9.
2. **Shock-capturing FV** (`engine_fv.py`, `kernels_fv.metal`) — a well-balanced,
   positivity-preserving **HLLC finite-volume** solver of the full 2-D shallow-water equations
   (FV1, MUSCL FV2, RKDG2 DG2). It resolves hydraulic jumps and dam-break fronts the ACC scheme
   diffuses, at the cost of a shorter time step.
3. **Sub-grid** — sub-grid FV (`engine_subfv.py`) and NIT (`engine_nit.py`, the sub-grid
   local-inertial scheme; the old `subli` words run it).

It reads a `.par` deck (`.par`, `.dem.asc`, `.bci`, `.bdy`, optional `.n.asc`, `.start`,
`.gauge`, `.rain`, breach file) and writes ESRI ASCII result grids (`.max`, `.maxVc`, `.maxDV`,
`.inittm`, `.maxtm`, `.mxe`, `-NNNN.wd`) plus `.mass`, `.discharge` and, only when a breach file is
set, `.bed` and `.pool`.

On a Mac with a Metal GPU it runs there; elsewhere on OpenCL or the CPU build of the same kernels
(a C++ compiler, or a prebuilt library). `DAMSAFETY_MF_BACKEND=metal|opencl|cpu` forces one.

## Files

| File | What it is |
|---|---|
| `kernels_acc9.metal`, `cpu_kernels_acc9.cpp`, `cpu_kernels_acc9_f32.cpp`, `acc9_backend.py`, `engine_acc9.py` | The ACC (local-inertial) engine: one kernel source for Metal/OpenCL (float32) and the CPU (float64, and float32 to check the GPU arithmetic). See the ACC section below. `engine.py` is an alias of `engine_acc9.py` for old callers. |
| `kernels_fv.metal` | The shock-capturing HLLC finite-volume scheme (FV1/FV2/DG2), as Metal kernels. |
| `mf_shim.h`, `cpu_kernels_fv.cpp` | The CPU build of `kernels_fv.metal`, compiled as C++, and the fast ASCII grid writer. |
| `backends.py` | `MetalBackend` / `CpuBackend`, parameterised by a `Spec`: one Metal/`ctypes` and one C++ build path. |
| `fvdeck.py` | The FV family's deck (boundaries through `bc9.py`) and the terrain breach. |
| `engine_fv.py`, `engine_fv2.py`, `engine_dg2.py`, `engine_subfv.py`, `engine_nit.py` | The FV1/FV2/DG2, sub-grid FV and NIT drivers: the same deck and result files. |
| `tomldeck.py` | The TOML case file: tables `[domain]`, `[time]`, `[sources]`, `[output]`, `[solver]` (see its docstring), translated to a `.par` deck and run as one. |
| `bc9.py` | The boundary loader (edges, points, series, gauges, breach notch), written fresh from the Boann 9 spec. |
| `cases.py` | Synthetic valley decks for the tests and the speed test. |
| `bench.py` | The speed test (GPU, CPU build, and another program with `--ref-exe`), with `--profile`. |
| `cli.py`, `boann.py`, `version.py` | The standalone command line, its launcher, and Boann's own version number. |

Nothing to install on a Mac: Metal compiles the kernel source at run time, and the framework is
called with `ctypes` (no PyObjC, no Xcode). It needs a Mac with a Metal GPU (Apple silicon; no
float atomics are used, so the paravirtual GPU of a macOS virtual machine works too). The CPU build needs a C++ compiler (`c++`, `clang++` or
`g++`); it is compiled once into `~/Library/Caches/DamSafety/metalflood` (macOS) or
`~/.cache/DamSafety/metalflood`.

## Run it

**As a program of its own (Runner 3.62.0, Boann 1.0.0)** - no QGIS, only Python 3 and numpy:

```
python3 boann.py run DECK.par [--solver acc|fv|fv2|dg2|subfv|nit] [--backend auto|metal|cpu]
                              [--no-limiter] [--progress] [--quiet] [--stats-json stats.json]
                              [--profile]
python3 boann.py run CASE.toml [--solver ...] [--backend ...]   # a TOML case (Boann 10.1.0)
python3 boann.py convert CASE.toml [-o DECK.par]                # the .par a TOML case runs as
python3 boann.py check        # the device a run would use here
python3 boann.py solvers      # the solvers and the Runner engine words that pick each
python3 boann.py version      # Boann's version (version.py) and each solver's
```

`boann.py` loads this folder as a package named `boann`; nothing here imports from outside it
(`cli.py`, `tests/test_boann_cli.py`). The sub-grid-channel solver (`sgc`) was retired in Boann
8.8.0; `--solver sgc` now stops with a pointer to the sub-grid local-inertial solver. Boann's version is recorded in the Runner's `run_manifest.json`
as `software.boann`.

From inside a plugin (and the older ACC-only form):

```
<python with numpy> -m nd_breach_runner.core.metalflood run.par [-backend metal|cpu] [-v]
<python with numpy> -m nd_breach_runner.core.metalflood.engine_fv run.par [-backend metal|cpu] [-v]
<python with numpy> -m nd_breach_runner.core.metalflood.bench [--size small|medium|large]
```

(`nd_breach_runner` is the repository's test alias for `DamSafety_Runner`; inside QGIS it is
`DamSafety_Runner.core.metalflood`.)

## Standalone products (Boann 10.2.0)

`boann.py run` writes these beside the engine's result grids (`outputs.py`, numpy and the standard
library only). The engine's own files do not change.

| File | What it holds |
|---|---|
| `<resroot>_peak_depth.tif`, `_peak_speed.tif`, `_peak_depth_x_velocity.tif`, `_arrival_time.tif`, `_time_of_peak.tif`, `_peak_wse.tif` (and `_final_bed.tif`, `_coarse_*.tif` when the run writes those grids) | Tiled, deflate-compressed float32 GeoTIFF with the coordinate system, nodata -9999 and units; BigTIFF past 4 GB. |
| `<resroot>_mass.csv` | The mass log with headers, running inflow / outflow / rain totals and the cumulative volume error in per cent. |
| `<resroot>_extent.geojson` | Polygons of the peak depth by class (`extent_depths`, default 0.001 0.3 0.6 1 2 3 m). |
| `<resroot>_arrival.geojson` | Polygons of arrival-time bands (`arrival_bands`, default 0.25 0.5 1 2 4 8 12 24 48 h). |
| `<resroot>_results.nc` | Only when asked for (`nc`): the peak grids in one CF-1.8 NetCDF (classic, 64-bit offsets). |
| `<resroot>_run.json` | Always: Boann and solver versions, device, command, the case's settings, every input file with its SHA-256, every output with its SHA-256, the CRS, the mass balance, the smallest time step and when, and warnings (volume error over 1 %, clipped water over 0.1 %, no coordinate system). |

Case keys: `crs` (`EPSG:26914`, `26914`, WKT, or a path to a .prj; without it a `.prj` beside the
DEM is used), `outputs` (`tif`, `csv`, `geojson`, `nc`, `all` or `none`; default
`tif csv geojson`), `extent_depths`, `arrival_bands`. `--outputs` on the command line overrides
`outputs`. The GeoJSON polygons are traced cell by cell (cells that touch only at a corner are
separate polygons; every ring is simple) in the case's own coordinates, named in the file's `crs`
member. The NetCDF names its CRS with WKT, built in for WGS 84 / NAD83 geographic and their UTM
zones, or taken from the `crs` key's WKT or .prj.

## Time-sampled products (Boann 10.3.0)

While `boann run` writes products, the ACC, FV1 / FV2 / DG2 and NIT engines hand their state to
`tracker.py` at the first batch end at or after every `sampleint` seconds (default 60). Sampling
never shortens a step or a batch, so the engine's own files are byte for byte the same; the times
below are good to the larger of `sampleint` and one batch (at most 64 steps), and run.json gives
the largest gap. Sub-grid FV does not sample.

| File | What it holds |
|---|---|
| `<resroot>_arrival_<d>m.tif`, `_duration_<d>m.tif`, `_recession_<d>m.tif` | For each depth d of `arrival_depths` (default 0.001 0.3 0.6 m): first time at or over d, time spent at or over d (trapezoid between samples), and the time it fell back under d for the last time (NODATA while still over at the end); hours. |
| `<resroot>_results.nc` | With `nc`: depth, water surface, east and north velocity every `ncint` s (default `saveint`, else about 96 frames), plus the peak grids; CF-1.8. |
| `<resroot>_points.csv` | `pointfile` (`name, x, y` per line): depth, water surface, u, v and speed at each point's cell. |
| `<resroot>_flowlines.csv` | `flowlines` (GeoJSON LineStrings with a `name`, or text lines `name x1 y1 x2 y2 ...`): discharge across each line, positive from its left to its right as drawn. The line is snapped to cell edges and sums the engine's own face fluxes, so it books the water the engine moves (on the test valley it matches the engine's section gauge within 0.2 %). NIT's lines follow its coarse cells. |

Velocity is the cell's discharge over its depth (none under 1 cm); NIT's is the coarse cell's,
spread over its fine cells, while depths are the fine grid's.

## Where the time goes (Runner 3.80.0, Boann 5.2.0)

`--profile` on `boann.py run` and on the speed test (or `DAMSAFETY_MF_PROFILE=1` for a run from
the plugin) reports where a run's time went. It changes no result: every result file is byte
for byte the same with it on (`tests/test_boann_profile.py`, on the CPU build and on the GPU).

```
python3 boann.py run DECK.par --profile --stats-json stats.json
python3 -m nd_breach_runner.core.metalflood.bench --size medium --case diagonal --profile
```

| Number | What it is | What it decides |
|---|---|---|
| Python encoding, s and us a step | Wall time building and committing each batch's command buffer. The GPU is idle for it. | Whether to overlap encoding with GPU work, or encode less (fewer dispatches a step). |
| GPU's own time, us a step | `GPUEndTime - GPUStartTime` of each batch's command buffer. | The base every GPU-side change is measured against. |
| GPU time by kernel | The first 2 steps of each batch go one kernel per command buffer (Apple GPUs sample counters at pass boundaries only). Each buffer costs the GPU a fixed time whatever it holds (on the CI Mac, more than a whole batched step), so read the **net** columns: the time above the cheapest one-thread kernel's. | Which kernels a fusion would be worth. |
| The window's share of the grid | The wet bounding box plus its margin, over the grid. | |
| Wet share of the window | Cells holding water, of the cells the kernels run. | How much any dry skip could save at best. |
| Tiles 16 / 32 / 64 | Cells in the tiles that hold water or touch a tile that does. | What a dry-tile skip on the GPU would still run, by tile size. |
| Row ranges | Cells in each row's column range under the CPU dry-cell skip's rule (an estimate from the water alone: 14.6% against the 13.5% the real skip ran on the speed test's small diagonal valley). | What the CPU dry-cell skip would still run, for the solvers that do not have it. |
| Dry-cell skip ran (CPU build, ACC) | The cell updates the kernels really ran, over the window's. | What the skip of Runner 3.76.0 saves on this deck. |

The host's times are kept on every run (`stats["profile"]`, mode `basic`); the GPU's times and the
wet shares only with the profile on (mode `full`), since they cost a little: the split steps add
command buffers, and the wet look reads the window (it is skipped while it would cost more than
2% of the run). The speed test's `--case diagonal` (a corner-to-corner valley: the window is
mostly dry ground) and `--case compact` (a breach on a closed plain: the window is mostly water)
are the two ends.

`DAMSAFETY_MF_TG=WxH` sets the Metal threadgroup size of every kernel in place of the default
(the execution width by up to 8 rows), for A/B speed tests. The kernels use no threadgroup
memory, so the grids do not change; the outflow and clipped totals are summed per SIMD group
before rounding, so the `.mass` file's totals can move by a rounding unit.

## The ACC engine (local inertial, `--solver acc`, Boann 9.0.0)

The ACC engine, written clean-room from the signed Boann 9.0 clean-engine spec, Segais's
clean-room core and the papers it cites (Bates, Horritt & Fewtrell 2010; de Almeida, Bates, Freer &
Souvignet 2012). It came in beside the 8.x ACC as `--solver acc9` (Boann 8.7.0) and replaced it
in Boann 9.0.0, when the 8.x ACC kernels were deleted. `acc9` still names it.
`python3 boann.py run DECK.par [--solver acc] [--backend cpu|metal|opencl]`.

- **One kernel source, three builds.** `kernels_acc9.metal` runs on Metal and OpenCL in float32,
  and is compiled as C++ in float64 (`cpu_kernels_acc9.cpp`), which is the reference and the CPU
  engine, and in float32 (`cpu_kernels_acc9_f32.cpp`) to check the GPU arithmetic without a GPU.
  On the CPU every total is summed per row, then in row order, so a run is the same bit for bit on
  any number of cores. On a GPU the totals use fixed-point atomics.
- **Step** (spec order): dt from the last state, alpha dx / max(sqrt(g h) + |u|), cut to land
  on the next knot, snapshot, bed update or sim_time; every series at mid-step; every face from the
  old state ([A12] weighting, semi-implicit Manning friction, no flow up the surface gradient,
  FREE / HFIX / HVAR edges); the positivity limiter with the step's point inflow and rain counted
  as the cell's water; continuity; point inflows in deck order; rain; the clamp at 0 (reported);
  point levels; maxima and arrival.
- **Deck keywords** as the Runner writes them. A deck without `theta` runs theta 1 (the Runner
  writes the line only for theta < 1); cfl defaults to 0.7 and is capped there. `advection` and
  `sourcecfl` are not part of this engine (noted in the log).
- **Window.** Each batch runs on the box of wet cells (plus sources and level edges) grown by the
  batch's step count; it only grows. Rain runs the whole grid.
- **Dry-tile skip** (every backend). The grid is cut into 8 x 8 tiles; `k_obs` stamps a tile
  when one of its cells is wet, and a step runs only the tiles whose 3 x 3 block was wet in the
  step's starting state or the one before it (`k_tiles`). A face carries water only when the cell
  on its higher side is wet, so a skipped tile's faces are the 0 a full step would write: the
  result is the same bit for bit with the skip off (`DAMSAFETY_ACC9_SKIP=0`; tested). Tiles with
  a point source or a level edge always run; rain runs every tile. The CPU build leaves skipped
  tiles out of the loop entirely, hands rows to cores a few at a time, and stores a row total
  only where it is not 0. The friction power h^(-7/3) is a division-free Newton inverse cube
  root. DWR-2801 30 m 24 h on 4 cloud cores: 81 s before, 30 s now (Boann 8.4 `acc` 27 s; acc9
  takes 17 % more steps because its time step counts the flow speed).
- **Six GPU launches a step** (`k_head`, `k_tiles`, `k_faces`, `k_scale`, `k_update`, `k_obs`).
  On an Intel Arc under Windows a launch costs more than the work in it (about 50 us), so the
  step's single-thread end and start share `k_head`, and everything a cell does after the limiter
  (face scaling, continuity, its point inflows, rain, clamp, point levels) is `k_update`; point
  volumes go through `sdh` and are summed in deck order, so the results are the same bits as the
  eleven-launch version. A batch is sized to the next event or mass row, so few steps are
  launched past its end.
- **Checked** (`DamSafety_Runner/tests/test_boann_acc9.py`, and black-box DWR-2801 30 m 24 h
  against Boann 8.4: max depth P99 1 mm, P99 3 mm beyond 300 m of the breach, breach inflow cells
  the same at cfl 0.5 and 0.7).

## NIT, the sub-grid local-inertial scheme (`--solver nit`, Boann 8.6.0)

The local-inertial scheme run on **coarse cells that keep the DEM's detail**, after Nithila Devi
and Kuiry (2024, *Water Resources Research* 60, e2023WR035334), written clean-room from the Boann
9.0 clean-engine spec and Segais's NIT. It replaced the 3.79-8.4 sub-grid local inertial in 8.6.0:
`--solver subli` and the Runner's `gpu-subli` now run NIT (the CLI prints a deprecation note).
The deck's DEM is the fine grid; `subgrid <r>` (1 to 16, default 4) makes each solver cell r x r
DEM cells.

- **Volume tables.** A cell's volume is `a_f sum max(eta - s_k, 0)` over its sorted fine beds; the
  level is the exact inverse (no fit), so a lake at rest stays at rest bit for bit in float64.
- **Faces.** Each of a face's r sub-edges has a sill, the higher of the two pixels across it. The
  face level is the higher cell level, lowered on a slope by half the upstream cell's mean-bed fall
  (`facerule slope`, default; `facerule subedge` = no drop). Conveyance is the sum over the
  sub-edges, `K = sum d^(5/3) w / dx`, with the semi-implicit Manning friction.
- **Hidden barriers** (on; `nitcrests 0` turns it off): a road or levee crest a sub-cell path
  climbs over between two coarse cells is raised into the face sills when it stands 0.15 m or more
  above the lowest path (`nitcrestheight`).
- **Channel sinuosity** (off; `nitsinuosity 1`): n x sinuosity^1.5 in channel cells. Off by default
  because on Lake Delhi it raised the surveyed marks by 0.45 ft (the fine pixels already hold the
  meander).
- **Time step** `alpha dx / max(sqrt(g h) + |u|)`, alpha = min(cfl, 0.7), also held by each wet
  face's storage; the step's inflow counts as available water, so a breach cell's depth does not
  depend on cfl. Not for in-terrain breaches (`breachfile` is refused).
- One kernel source (`kernels_nit.metal`) runs float32 on the Apple GPU and float64 on the CPU
  (`cpu_kernels_nit.cpp`; `cpu_kernels_nit_f32.cpp` is the float32 CPU build the tests compare).
  Reductions run row by row, so the CPU build equals one core bit for bit at any thread count.

| File | What it is |
|---|---|
| `nit_tables.py` | Volume tables, face sills and crests from the fine DEM. |
| `nit_ref.py` | The float64 reference step (the kernels equal it to 1e-10 m). |
| `kernels_nit.metal`, `cpu_kernels_nit.cpp`, `cpu_kernels_nit_f32.cpp` | The kernels. |
| `nit_backend.py` | Params, buffer layout, dispatch plan; Metal float32, CPU float64. |
| `nit_terrain.py`, `cpu_nit_flow.cpp` | Hidden-barrier scan and channel sinuosity. |
| `engine_nit.py` | The driver: reads an ordinary deck, writes the usual result files at the DEM cell. |

**Outputs** are the usual files at the deck's own cell: depth and level per fine pixel from the
coarse cell's highest level; arrival per fine pixel (the first time the coarse level stands
`inittm_depth` over that pixel); velocity and time of peak of the coarse cell. `nitcoarse` also
writes the coarse `.coarse.max` / `.coarse.inittm`.

**Checks (cloud, CPU build, 2026-12-04).** Lake Delhi 2010, 30 m deck, r = 4, n 0.06, 48 h,
observed breach; model minus surveyed at the 8 marks below the dam (feet):

| Run | Mean | Mean size | Largest |
|---|---|---|---|
| old SGC | +1.20 | | |
| old sub-grid local inertial (8.4) | +1.60 | 1.60 | +3.29 |
| NIT (8.6.0 defaults) | +1.39 | 1.43 | +3.20 |
| NIT with sinuosity on | +1.84 | 1.93 | +3.82 |
| NIT, crests and sinuosity off, `subedge` | +1.18 | 1.26 | +2.89 |

At n 0.05 (the CI gate's case) NIT scores +0.56 mean, 0.86 mean size (old: +0.76, 0.94).

DWR-2801 (Absaraka) 30 m deck, 12 h, against Boann FV1 on the same 30 m deck (CSI at 0.1 ft /
1 ft, median arrival difference): plain ACC 0.742 / 0.865, +21 min; old sub-grid local inertial
r = 4 0.657 / 0.731, -52 min; NIT r = 4 0.611 / 0.718, +7 min; NIT `subedge` 0.689 / 0.776,
-69 min. NIT wets less than FV1 at 30 m (1,904 vs 2,472 ha) where the old engine wet more
(2,653). FV1 at 30 m over-wets this plain about twice against FV1 at 10 m (Segais, 2026-12-04),
so the 10 m reference is the one to judge by; it has not been run for NIT yet.

The
spec gates are tests in `DamSafety_Runner/tests/test_boann_nit.py`: lake at rest with every edge
kind, closed-box mass, FREE / HFIX / HVAR / inflow / rain balance, breach cell depth at cfl 0.5 vs
0.7, Manning normal depth at r = 1, kernel = reference, 1 vs 4 cores bit for bit, float32 within
1 cm of float64, and the Metal GPU against the CPU build (macOS CI).

## Not done (phase 2 and later)

- Speed: one command buffer per batch, six dispatches per step encoded from Python; an
  indirect command buffer or kernel fusion would cut the host cost on small grids.
- The CPU build runs on several cores with OpenMP where the compiler has it (on a Mac, the
  performance cores only by default, Runner 3.89.0; `DAMSAFETY_MF_THREADS=N` picks N, 0 = every
  core). The thread count never changes a result. It exists to run the kernels where there is no
  Apple GPU.
- Shock-capturing finite-volume scheme for steep dam-break fronts.

## The shock-capturing FV scheme

The full 2-D shallow-water equations in conserved form (`h`, `hu`, `hv`), first order in space,
forward Euler in time:

- **Audusse et al. (2004) hydrostatic reconstruction** at each face
  (`h*_L = max(0, η_L − z_face)`, `h*_R = max(0, η_R − z_face)`, `z_face = max(z_L, z_R)`): this is
  what keeps a lake at rest and keeps depths non-negative across a wet/dry front.
- **HLLC** approximate Riemann flux (Toro) with Einfeldt-style wave speeds; the tangential
  momentum rides the contact (HLL would smear the shear).
- The **Audusse bed source** `½ g (h² − h*²)` added per face so still water stays still.
- **Surface reconstruction for thin films on slopes (FV1, Boann 10.0.0)**, the surface
  reconstruction method of Xia, Liang, Ming & Hou (2017, *Water Resources Research* 53:3730,
  section 4.2), written clean-room from the paper (`mf_srm`, `mf_srm_bed`). At each face the lower
  water level is lifted toward the higher one by at most the part of the bed step the two cells'
  minmod-limited bed slopes explain (eq. 24), so a sheet thinner than the bed step between two
  cells meets its neighbour at full depth instead of dropping off a cliff (the paper's "waterfall
  effect"). The face bed stays `max(z_L, z_R)`; the bed term of the lifted side is
  `½ g (h + h*)(z_face − Δb − z)`, where the local face-bed lowering `Δb` cuts a genuine step (a
  road fill, a bank) at the side's own surface and leaves a smooth slope's force alone (eqs. 32-34).
  Project rules on top: the lift fades out in still deep water (shallower side 3-6 face bed steps
  deep and Froude 0.1-0.05), so float32 rounding cannot random-walk a still pond over pits; below a
  bank the bed term blends from the paper's wet-neighbour form to the wall form by the depth ratio
  (a lake against a thin beach film meets a wall, sheet flow keeps the slope force); a flat face, a
  lake at rest and any side the reconstruction leaves alone take the Audusse float form bit for
  bit; a film at or below `MF_HVEL` takes no slope force. A sheet down a 2 % or 30 % plane sits at
  Manning normal depth to 0.1 % (plain Audusse: −43 % to +159 %); a pond whose surface is below a
  neighbour's bed still meets a wall. The face kernel stores both sides' normal momentum flux plus
  bed term (`fxhu`/`fxs` on x faces, `fyhv`/`fys` on y faces).
- **Implicit Manning friction (Boann 8.9.0)**, also in FV2, DG2 and sub-grid FV: the friction
  factor solves `cf² − cf = a` with `a = g n² dt |u*| / h^(4/3)`, i.e. `cf = (1 + √(1 + 4a))/2`.
  The old semi-implicit `cf = 1 + a` took the speed from the friction-free predictor, so it
  over-damped whenever friction was strong (thin films on slopes, long steps). Unconditionally
  stable as before. A velocity desingularisation floor far finer than the 1 mm output "dry" keeps
  a dam-break film's momentum at the front.
- **FV2 friction inside each RK2 stage (Boann 8.11.0)**: `U* = F(U^n + dt L(U^n))`,
  `U^{n+1} = ½ U^n + ½ F(U* + dt L(U*))`. With friction only on the blended step, the frictionless
  predictor drove a thin sheet on a slope 10–20× past its steady speed and the corrector's fluxes
  broke the CFL limit: an inflow-fed sheet of 1–50 mm sat 50–85 % too shallow and never settled.
  Now within 0.1 % of Manning normal depth on 2 % and 30 % planes (1, 5 and 10 m cells).
- `dt = min(initial_tstep, cfl · dx / max_cell(|u|+c, |v|+c))`, `cfl` capped at 0.45 (the 2-D
  explicit stability limit), computed on the GPU every step. FREE edges are transmissive; closed
  edges are reflective walls.

Same float32 care as the ACC scheme (bed relative to the lowest cell; host volumes in float64),
same wet-window batching, same fixed-point atomic reductions.

**Validation (CPU build of the kernels, 2026-11-18):**

| Case | Result |
|---|---|
| Lake at rest, 20×20 bumpy bed, closed, 200 s | surface drift 7×10⁻⁷ m, spurious velocity 2×10⁻⁶ m/s (float32 round-off): well balanced |
| Ritter dry-bed dam break, 801 cells, 8 s | matches a textbook float64 HLLC bit-close; depth at the dam 0.458 m (Ritter 4h₀/9 = 0.444); front a few cells behind the exact h=0 front, as any first-order scheme |
| Closed valley with inflow | mass error under 10⁻³ of the volume injected |

## Not done (phase 2 and later)

- Speed: one command buffer per batch, dispatches per step encoded from Python; an indirect
  command buffer or kernel fusion would cut the host cost on small grids.
- The CPU build runs on several cores with OpenMP where the compiler has it (on a Mac, the
  performance cores only by default, Runner 3.89.0; `DAMSAFETY_MF_THREADS=N` picks N, 0 = every
  core). The thread count never changes a result. It exists to run the kernels where there is no
  Apple GPU.
- FV: a head-to-head of the FV scheme against an independent FV code on a steep dam-break.
