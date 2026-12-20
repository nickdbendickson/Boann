# Boann DG2 p-adaptivity — implementation spec (Phase 0)

Status: design, grounded in the current code (`boann/hydro`, Boann 14.14.0). No engine behaviour
changes until Phase 1 lands. Scoping write-up: the project "Cheaper p-adaptive DG2" artifact.

## Goal

Make DG2 cheaper by running the second-order scheme (p=1) only where it is needed — at wave fronts
and wet/dry transitions — and dropping to first order (p=0) on calm, flat, or smoothly varying
tiles. The speed comes from skipping the slope work (internal Gauss fluxes, slope residuals, the
limiter) on p0 tiles. The global time step stays at DG2's 1/3 CFL (both SSP-RK2 stages run on every
on tile), so the honest expected win is the per-cell slope work removed on p0 tiles (~1.5x on
typical dam-break / flood scenes where fronts are a small fraction of wet cells), not a step-count
win. Local time stepping is explicitly out of scope here.

## What is already done (Phase 0)

- **Clean-room SRM is already in this repo.** `mf_srm` / `mf_srm_bed` in `kernels_dg2.metal` carry the
  header "written clean-room from the paper [Xia et al. 2017 WRR 53:3730] and the project's
  functional spec (Boann 10)". The GPL-tainted transcription was replaced (DWR #675, Boann 12.0.0);
  this standalone repo is past that. **No SRM rewrite is needed** — Phase 0 is just this spec.

## Key facts the design rests on (read from the code)

- A **p0 cell is exactly a DG2 cell with its six slope coefficients held at zero.** The kernels
  already do this for dry cells: `k_limit_dg2` zeros the slopes at/below `MF_DRYSLOPE`
  ("already first order, nothing to limit"), `mf_sx`/`mf_sy` return 0, and a flat reconstruction
  (edge value = w0, both internal Gauss points = w0) falls out of the existing face code with no
  change. So p0 reuses a proven, well-balanced, positivity-safe path.
- **Lake-at-rest and mass are safe by construction** for a p0 cell: zero slopes + the SRM/Audusse
  face is the same arithmetic the dry/limited path already uses; `k_cont_dg2` updates the element
  average from face fluxes regardless of order.
- **A p0/p1 face needs no new flux code.** The p0 side presents its average (flat); the p1 side
  presents `w0 ± √3·w1`; `mf_srm` + `mf_hllc` already take arbitrary left/right states and are
  well-balanced at rest (both sides present the same η).
- **Metal's DG2 buffer set is full** (buffers 0..29 + Params at 30; see `dg2_buffer_layout`). A new
  buffer is not possible. The per-tile order flag must ride an existing buffer.

## Storage: pack the order bit into `ton` (no new buffer)

The dry-tile skip keeps one uint per tile in `ton` (buffer 29), written by `k_tgrow_dg2`; `mf_on()`
reads it as 0 (off) / nonzero (on). Repurpose it as a small bitfield:

- bit 0 — tile is **on** (unchanged; `mf_on` keeps reading this bit).
- bit 1 — tile is **p1** (second order). A new inline `mf_p1(ton, tile)` reads it.

`k_tgrow_dg2` sets bit 0 as today and, when p-adaptivity is enabled, sets bit 1 from the indicator
(below). **Default (p-adaptivity off): every on tile is p1** → bit-for-bit uniform DG2.

`tseed`/`tclear`/`tgrow` keep their current sizes; only the meaning of `ton`'s bits widens. The
dry-skip bit-for-bit argument is untouched because `mf_on` still reads bit 0 and an off tile is 0.

Coupling to accept for Phase 1: p-adaptivity rides on the dry-tile skip being on (the only place a
per-tile mask is maintained). When the skip is off — `DAMSAFETY_MF_TILES=0`, a raining batch, or an
empty window — `S_TILES==0` means "every cell runs" and every cell is p1 (uniform DG2). Documented,
not a silent fallback.

## Indicator (per tile, in the tile pass, parameter-light)

Computed per cell in `k_tseed_dg2` (which seeds each tile's on/p1 bits); `k_tgrow_dg2` then only
ORs those seed bits over the one-tile ring (it does not re-evaluate the indicator). A cheap
JRL-style marker. Mark a tile **p1** if any cell in it (or its reach region, below) has, above
small deadbands:

- a **surface-elevation jump** to a neighbour, `|Δη|` beyond `padapt_deta` (a front / shock) —
  an **absolute** jump in metres (`padapt_deta` is in metres everywhere else), *not* a per-cell
  slope `|Δη|/dx`; the as-built code tests `fabs(etaC - (z_nb + h_nb)) > padapt_deta`, or
- a **Froude number** beyond `padapt_fr` (fast flow), or
- a **wet/dry edge** (one neighbour wet, one dry), or
- a **time-varying forcing location** — any cell or face whose forcing can raise a front within the
  freeze window: a point source, a culvert patch cell, a water-level (HFIX/HVAR) edge cell, a
  **breach cell** (its bed drops between batches with the depth unchanged, so the next redraw looks
  calm), and a **structure / gate face with a time-series opening** (a closed gate at matched levels
  can open mid-chunk). The surface/Froude/wet-dry tests see nothing at redraw, so force these tiles
  **p1** unconditionally. Important: `k_tseed_dg2` seeds only wet cells, point sources, and culvert
  cells — **breach cells and gate/structure faces are NOT dry-tile seeds** — so p-adaptivity must
  keep its **own explicit p1 force-list** of these forcing locations (built host-side from the deck,
  the same lists the engine already holds), not piggy-back on the dry-tile seed set.

Otherwise **p0**. A dry tile is already off (never reached). Thresholds live in `Params`
(`padapt_deta`, `padapt_fr`); conservative defaults keep DG2 wherever in doubt (a looser indicator
trades a little speed for safety).

**Reach / freeze window (bug 2).** The order is frozen for the dry-skip redraw chunk (4 steps for
DG2 = 2 stages × 2). A front travels up to that chunk's reach before the next redraw, so a 1-cell
ring is not enough: a tile a front reaches mid-chunk must already be p1. Grow the p1 region by the
**same reach the dry-tile skip uses** — p1 tiles are dilated exactly as `k_tgrow` dilates the on-tile
set for the chunk (chunk 4 + ring). Equivalently, redraw the order every time the dry skip redraws,
with the same grow. This keeps the p1 set a superset of "cells any front can reach this chunk," the
same exactness argument the dry-skip's ring rests on. The indicator reuses the reads the dry-skip
pass already does over the same neighbourhood.

## Kernel changes

- `k_limit_dg2`: clear a p0 cell's six slopes to 0 **ahead of the limiter gate** — the p0 clear must
  run regardless of `Params.limiter`. DG2's limiter is **off by default**, and `k_limit_dg2` returns
  early when `limiter == 0`; if the p0 clear sat behind that gate (as the dry-cell clear does), a
  tile demoted to p0 under `nolimitslopes` would keep its stale p1 slopes and present them to the
  faces. So the kernel order is: `if (dt<=0 || !on) return;` → `if (p0) { zero the six slopes;
  return; }` → `if (limiter==0) return;` → the minmod work. And `k_limit_dg2` is **dispatched
  whenever p-adaptivity is on** (not only when the limiter is on). It runs before the face sweep in
  **both** SSP-RK2 stages, so a p0 cell's slopes are zero before every face read, every stage.
  p1 cells with the limiter off: unchanged (fall straight through to the `limiter==0` return).
- `k_cont_dg2`: wrap the slope reads (`mf_sx`/`mf_sy`), the internal-Gauss physical fluxes, and the
  six slope residuals (`dhx…dhvy`) in `if (p1) { … } else { slopes = 0; dh* = 0; }`. The element
  average update (`dh0/dhu0/dhv0`), source, rainfall, friction, culvert/bridge terms, and the SSP-RK2
  blend are unchanged and run on every on cell. On a p1 cell every float op is in the identical order
  as today → bit-for-bit.
- `k_faces_dg2`: optional speed-only skip of the second Gauss point when both cells on a face are p0
  (correctness needs no change, since p0 slopes are 0). Gate behind p-adaptivity so p1 runs are
  byte-identical; add in Phase 1b if the Phase-1a profile shows it pays.

## Deck / API

- New `.par` word **`padaptive`** (bare word, like `limitslopes`), parsed into `deck.dg2_padapt`
  (default False). `engine_fv.run_par(..., padapt=None)` reads the deck unless overridden. When off,
  `k_tgrow_dg2` sets bit 1 on every on tile (uniform DG2).
- `padapt_deta`, `padapt_fr` optional deck words → `Params` with conservative defaults.
- TOML deck (`tomldeck.py`): `padaptive = true` in the model table, same as `limitslopes`.
- Version: new option, no existing result moves → **minor** bump; a deck without `padaptive` is
  bit-for-bit the current release.

## Gates (all CPU-verifiable in cloud; GPU on a kit)

1. **Bit-for-bit**: `padaptive` off, or `padaptive` on with the indicator forced all-p1, is
   byte-identical to current DG2 across the regression result-hash suite (the 131-hash set).
2. **Lake-at-rest**: `padaptive` on, indicator forced all-p0, over rough bathymetry — `vmax = 0`,
   float32 drift < ~5e-4 (matches the existing DG2 lake test bound).
3. **Mass**: a mixed-mask dam-break conserves mass to float32 rounding across the p0/p1 boundary.
4. **Accuracy / speed** (scene gates, uniform DG2 as reference):
   - **Soukup** (DWR-2653): CSI within 0.005 of uniform DG2, wall ≥ 1.5x faster.
   - **Soares-Frazão G1/G2**: front arrival and building-face peak G4 unchanged vs uniform DG2
     (p-adaptivity is a speed lever; it does **not** claim to fix the inviscid lateral-mixing miss).
   - **Toce**: 9-gauge peak depth within 1–3 cm of uniform DG2.
   Report the real per-case speedup; on an all-front scene it degrades to ≈ uniform DG2.

## Validation plan (no GPU in the build environment)

- Build and run the shared kernel (`kernels_dg2.metal`, compiled directly by the CPU backend) under
  `python tests/run_tests.py` for gates 1–3 and a new `test_boann_dg2_padapt.py` (modelled on
  `test_boann_fv_tiles.py`). The Metal and OpenCL paths use the same `.metal` source
  (OpenCL via `translate()`), so the CPU test exercises the exact kernel logic.
- Ship a Mac (Metal) + PC (Arc OpenCL) verification kit asserting GPU within ~1 mm of the CPU build
  on a mixed-mask deck and on all-p1 (byte-identical), plus the Soukup speed/accuracy gate on real
  GPU — the established pattern, since the win is a GPU wall-time claim.

## Later phases (decide after Phase 1 shows results)

- **Phase 2** — well-balanced node/face-wise FV↔DG blend (replaces minmod; arXiv:2605.02560), and/or
  the ζ-prognostic formulation (free surface as the DG variable; arXiv:2505.18743) which makes
  lake-at-rest exact by construction and removes the float32 limiter-on hack — a deep
  prognostic-variable change with a real wet/dry-positivity risk, prototyped on two tests first.
- **Phase 3** — DG2 on the existing fvq quadtree with subgrid conveyance, gated on a wide/flat case
  that coarsens ≥3–6x (not ND ravine decks, where the quadtree is known to coarsen only ~1.2–1.4x).
