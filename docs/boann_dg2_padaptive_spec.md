# Boann DG2 p-adaptivity: design, results and decision

Status (23 December 2026): **Phase 1 shipped in Boann 14.15.0** (PR #38, merged 20 December 2026) as
the deck word `padaptive`, off by default. It gives the right answers and **saves little time**: about
1.05-1.15x on a CPU with a calm pool, and about 1.0x on the Intel Arc 140T GPU. This page first said
about 1.5x. That was a forecast, and the measurements did not bear it out.

## Decision

- Keep `padaptive` as a modest option that a deck asks for. Do not present it as the way to make DG2
  fast, and do not turn it on by default.
- For speed on a GPU, use **FV2**. It ran 2.9x as fast as DG2 on a real dam deck (below).
- The compaction branch is closed as break-even, the hybrid FV1/DG2 is on hold, and so are the later
  phases. The reasons are below.

## What it does

DG2 carries an average and two slopes for each of depth and the two momentums. `padaptive` runs full
DG2 (p1) where the flow needs it and holds the slopes at zero (p0, first order) on calm tiles. It does
not change the time step (DG2's 1/3 CFL) or the two SSP-RK2 stages, which run on every tile that is on.

| Deck word | Default | Meaning |
|---|---|---|
| `padaptive` | off | turn p-adaptivity on |
| `padapt_deta` | 0.005 m | a free-surface jump to a wet neighbour above this makes a cell p1 |
| `padapt_fr` | 0.25 | a Froude number above this makes a cell p1 |
| `padaptive_all` | off | every on tile p1: ordinary DG2, bit for bit, for checking |

Only DG2 has it. The other solvers stop with an error if the deck asks for it
(`fvdeck.refuse_padaptive`). A deck without the word runs ordinary DG2, bit for bit.

## Measured speed

| Machine and case | Against ordinary DG2 |
|---|---|
| CPU, calm pool | about 1.05-1.15x |
| Arc 140T, basin flood, 60 % of on tiles p0 (PR #38) | 0.97x |
| Arc 140T, the same basin, later run (PR #48) | 1.06x |
| Arc 140T, lake at rest, every tile p0: the most it can save | 1.03x |

The same basin gave 0.97x once and 1.06x once, so read the Arc figures as no clear change.

**Why so little.** A p0 tile skips only the slope arithmetic inside the cell. It still
- reads and writes all three coefficients of each quantity, because they are stored side by side,
- pays for the HLLC solve on every face, which costs the same for p0 and p1,
- takes both SSP-RK2 stages at the 1/3 CFL step.

Memory traffic is a large part of the cost but not all of it. Building the kernels with the GPU's
faster, less exact divide and square root, with the same memory traffic, made DG2 about 1.25x faster
(median, noisy runs). That option is not in Boann and would move results by rounding.

## Gates

| Gate | Result |
|---|---|
| `padaptive_all` equals ordinary DG2, bit for bit | pass, CPU and Arc |
| Lake at rest: every tile p0, no motion, drift at most 5e-4 m | pass, CPU and Arc |
| Mass closes across the p0/p1 boundary | pass, CPU and Arc |
| Basin flood against ordinary DG2 | pass, Arc: extent CSI 1.0000, depth RMS 0.7 mm |
| Soukup: CSI within 0.005, at least 1.5x faster | **withdrawn**: no result recorded, and the speed is out of reach |
| Soares-Frazao G1/G2 and Toce gauges against ordinary DG2 | no result recorded |

The CPU gates are in `tests/test_boann_dg2_padapt.py`; `tools/padapt_gpu_check.py` runs them on a GPU.
Anyone who wants `padaptive` on for a study should first compare it with ordinary DG2 on that deck.

## Design as built

- **A p0 cell is a DG2 cell with its six slopes held at zero.** The dry-cell path already did this, so
  p0 reuses a well-balanced, positivity-safe path. A face between p0 and p1 needs no new flux code.
- **Storage.** DG2's Metal buffers are full (0..29, and Params at 30), so the order rides in the
  dry-tile skip's word for each tile, `ton`: bit 0 is on, bit 1 is p1. The two thresholds use the
  `Params` fields `maxhflow` and `velmin`, which DG2 does not otherwise read.
- **Which cells ask for p1** (`mf_dg2_front`, called in `k_tseed_dg2`): a wet cell with a Froude number
  or surface jump over its threshold, a dry neighbour, a source, or a bridge, weir, road, gate or
  breakline face. The cells of point inflows, culverts, water-level edges and terrain breaches ask for
  it whatever their depth.
- **Reach.** `k_tgrow_dg2` spreads p1 over a one-tile ring, as it does the on tiles. The map is redrawn
  every 4 steps. A front cannot cross the ring in that time, so it never runs into a p0 tile.
- **`k_limit_dg2`** zeroes a p0 cell's slopes before each face sweep, in both stages and also with
  `nolimitslopes`.
- **`k_cont_dg2`** skips the slope terms on p0. The update of the averages runs everywhere.
- **`k_faces_dg2`** is unchanged. The shortcut once planned for a face between two p0 cells was not
  built.
- **With the dry-tile skip off** (rain, `DAMSAFETY_MF_TILES=0`, an empty window) every cell is p1.
- A run reports `on_tiles` and `p1_tiles` from the last redraw.

## Follow-ons looked at

### Compaction: break-even, closed

PR #48 (`claude/dg2-gpu-compaction`) stored averages and slopes in separate blocks, so that a p0 cell
never loads its slopes. Results were bit-identical. On the Arc, against main at the time:

- ordinary DG2 ran 6.6 % slower and `padaptive` tied (0.7 % slower),
- `k_save_dg2` and `k_limit_dg2` took about half the time, but they are about 7 % of the total,
- `k_cont_dg2` and `k_faces_dg2`, about 90 % of the total, did not gain from the skip, and the new
  layout made `k_faces_dg2` about 13 % slower.

So cutting the slope traffic did cut bytes and did not cut the run time.

### Hybrid FV1/DG2: on hold

The prototype (`claude/hybrid-fv1-dg2`, not on main) forecast 1.3-1.6x with 60 % calm cells. It
counted bytes and assumed that time follows them, which the compaction result does not support.

The table below estimates it from measured run times instead. On four grids, one FV1 pass cost
0.36-0.72 of a whole DG2 step (some of those timings were noisy). With 60 % calm cells, and nothing added for the front list or for
joining the two schemes:

| Hybrid | Estimate against DG2 |
|---|---|
| FV1 on all wet cells plus DG2 at the fronts, both stages (as proposed) | 0.5-0.9x |
| FV1 on the calm cells only, both stages | 0.8-1.2x |
| FV1 on the calm cells only, once a step | 1.2-1.6x |

These are estimates, not runs of a hybrid. Only the last one is worth building, and it needs a way to
conserve water where one pass meets two stages. Before any kernel work, time a one-pass calm region
next to a DG2 region on the Arc.

### FV2: already on main, and faster

A real dam at 10 m cells, 3.1 million cells, 5 h, Arc 140T with nothing else running, median of 4 rounds:

| Solver | Time | Against DG2 |
|---|---|---|
| DG2 | 71.5 s | 1.0x |
| FV2 | 24.8 s | 2.9x |
| FV1 | 13.0 s | 5.5x |

At the same cell size DG2 was a little more accurate than FV2 (extent CSI 0.970 against 0.954, scored
on a 5 m run). At about the same run time, FV2 on 7.5 m cells tied with DG2 on 10 m cells.

## On hold

None of these is scheduled. The first two change the limiter or the variables, which is not where the
time goes.

- **Well-balanced FV/DG blend** in place of the minmod limiter (arXiv:2605.02560).
- **Free surface as the DG variable** (arXiv:2505.18743). It would hold a lake at rest exactly, but it
  is a deep change with a risk at wet/dry edges.
- **Local time stepping.** It would cut steps on calm water rather than bytes, so the results above do
  not rule it out. It is a large change and has not been measured in Boann.
- **DG2 on the quadtree.** Only for a wide, flat case that coarsens at least 3-6x. The steep North
  Dakota ravine decks coarsen about 1.2-1.4x.
