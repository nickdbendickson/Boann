# Embedding Boann

Contract for a library caller (`from boann import run_par` or `boann.hydro.cli.run` /
`engine_*.run_par`). The CLI applies the same rules.

## SI and units

Every engine `run_par` calls `deckio.enforce_si` before the solver. A case whose CRS is in feet or
degrees, or whose grid units are declared in feet, raises `EngineError`. Supply metre grids and a
metre CRS (for example `crs EPSG:26914`), and declare `z_units metres` / `xy_units metres` when
you stamp units into the deck. Do not rely on the CLI alone: a direct `python -m
boann.hydro.engine_fv case.par` gets the same stop.

## Reservoirs

An engine's `run_par` does not route a `reservoirfile`: since Boann 14.19.1 it raises `EngineError` on a
deck that names one, where it used to run without the dam break. Call `boann.hydro.cli.run`, or
`boann.hydro.reservoir.prepare(par_path)`, which writes the derived deck and returns its path and a
summary, and give `run_par` that path. `prepare` routes the pool once; a tailwater of `"grid"` needs the
passes `cli.run` makes.

## Solvers and backends

Built-in solvers: `acc`, `accq`, `fv`, `fv2`, `fv2h` (16.2.0), `fvq`, `dg2`, `subfv`, `nit`. Backends: `auto`,
`metal`, `opencl`, `cpu` (and `cpu32` where the engine supports it). `auto` takes a Metal GPU on a
Mac; on Windows an Intel Arc for `acc`, `fv`, `fv2`, `dg2` and `subfv` (Boann 14.19.0) and `fv2h`; else the CPU.
An embedder that needs the float64 ACC on every computer passes `cpu`, or `precision="double"`.

**Precision** (Boann 16.1.0): `cli.run(..., precision=)` and every engine's `run_par(..., precision=)` take
`single`, `double` or `auto` (also the deck word `precision`, and `DAMSAFETY_MF_PRECISION`; the argument wins,
then the deck, then the environment). `auto` leaves it to the next of them; where none says, it is double for
`acc`, `accq` and `nit` on the CPU and single otherwise, as before. The stats and `run.json` record what ran (`"precision": "float32"` or `"float64"`).
Metal has no double: `metal` with `double` raises, `auto` with `double` runs on the CPU build. `cpu32` is
`cpu` with `single`. A restart file only resumes in the precision that wrote it.

**Optional external solver** (`--solver external` / `plugin` / `optional`): this package does not
ship third-party binaries. To bind one (including a LISFLOOD / `NDBREACH_LISFLOOD` installation),
set `DAMSAFETY_EXTERNAL_SOLVER` to an importable module that exports `run_par` (and typically
`NAME` / `VERSION`). Without that env var, `--solver external` raises a clear optional-solver
message instead of “unknown solver”. The `boann/` tree never names other flood models; this
document is the place that does.

## Cache and integrity

- Compiled CPU kernels: `DAMSAFETY_MF_CACHE` (default under `~/.cache/DamSafety/metalflood` or the
  macOS Library Caches path). Entries are named by a content hash of the kernel sources; a
  `.sha256` sidecar is verified before `CDLL` load.
- Culvert rating tables: same cache root, also content-hashed.
- Optional prebuilt libraries under `boann/hydro/prebuilt/<platform>/`: when that folder has a
  `HASHES.json` (written by `tools/write_prebuilt_hashes.py` at release), each library must match
  before load. Absent `HASHES.json` keeps the older “trust the package” behaviour.
- What the hashes are: an integrity check (a corrupt, truncated or stale binary is refused), not an
  authenticity check. `HASHES.json` and the cache `.sha256` sidecars sit beside the binaries they
  describe, so someone who can replace a binary can replace its hash. `boann/FILES.json` does not
  close that gap: it deliberately excludes `prebuilt/` and every `.so` / `.dll` / `.dylib`, so a
  vendored copy of it covers none of these binaries and cannot detect a swapped library whose
  sidecar hash was swapped with it. To defend against a deliberate swap, pin the release's own
  `HASHES.json` out of band (a signed tag, or its hash recorded somewhere the install cannot reach)
  and keep the install and cache folders writable only by the account that runs Boann.
- Breach level trigger: a `trigger_level_m` that is never met leaves the embankment uncut. Every
  engine records `triggered_at_s: null` and `run.json` carries a warning; treat that warning as a
  failed scenario, not a quiet no-breach result.

## Cancel, restart, products

- Pass `cancel=callable` returning true to stop a run; engines raise `Cancelled` and
  `Tracker.abort()` drops a half-written NetCDF that this run created. Once a restart file counts
  its frames (this run wrote one, or was **resumed** from one) it is kept for the next resume. A
  kept file is not a result: it reads as zero time steps with peak grids of no data. A resume that
  writes the NetCDF needs that file in the results folder, and stops without it or with another run's
  frames in it. If the run before it wrote no NetCDF, the resume starts a new file, without the frames
  before the restart, and `run.json` warns of it.
- Restart: `restartint` / `restartfile` / `boann run --restart`. A resumed run is bit-for-bit the
  uninterrupted one on the CPU build for the engines that support it (ACC, FV1, FV2, `fv2h`, DG2, NIT). The
  others stop on `restartfile` / `--restart` and warn that `restartint` does nothing; a reservoir
  run of several passes (tailwater `"grid"`) cannot be resumed. It raises `RestartError`
  (`CliError` from `cli.run`) when the case's lines, the contents of any input file it names, the
  solver, DG2's `limiter`, the precision or Boann's version differ from the first run's. An engine's
  `run_par` called without `boann run` writes restart files with no product samples in them; a later
  `boann run --restart` that is asked for products warns in `run.json` of what they miss. A reservoir
  case may change over between `reservoir.prepare` + `run_par` and `boann run` in the same way.
- A resumed run does not write the depth snapshots from before the restart again. The restart file
  holds their checksums; those that are gone or another run's are named in the stats'
  `snapshot_warnings` and in `run.json`.
- `saveint 0`: no depth snapshots; `massint 0`: one mass row, at the end; `restartint 0`: no restart
  files; `sampleint 0` / `ncint 0`, or longer than the run: the default, with a warning. Negative or
  not a number stops.
- A reused results folder: files of the same `resroot` that the run did not write are named in
  `run.json`'s `warnings` ("did not write") and are left where they are, on a resumed run too. A resumed
  run lists the products an earlier session of it wrote as its own. An entry of `outputs` with
  `begins_s` holds no samples from before that time (s): the run was resumed there and had not been
  asked for them before. `warnings` says so in every later session.
- Time series on FV1, FV2, `fv2h`, DG2, `fvq` and `subfv` are read once per solver step, which on dry ground is
  `initial_tstep` long (shorter where a point inflow enters it): one-minute rain data
  with `initial_tstep` 60 can lose 4 % of a short storm.
  Their stats say what was taken: `series_m3` holds, for `rain` and `inflow` (absent with
  water-level edges), the volume taken, the series' exact integral, and that integral without regard to
  sign; `skipped_s`, `skipped_m3` and `skipped_share` hold the time passed over before events, the
  water due in it and its share of the run's inflow and rain, and `skipped_at` the intervals that
  caused it. `run.json` warns above 1 % and 0.1 %; an embedder that writes no `run.json` gets the same
  text from `outputs.manifest_warnings(stats, ...)`.
- Products (`outputs` / `--outputs`): GeoTIFF, CSV, GeoJSON, NetCDF frames. Mass balance and
  non-finite volume errors are recorded as warnings in `run.json`.

## Ensemble

Diverged members (non-finite or large mass error) are dropped from percentile / exceedance maps
rather than treated as dry. If more than `DAMSAFETY_ENSEMBLE_DROP_FRAC` (default 0.25) of the
members drop, the ensemble refuses to write maps so a milder subset cannot silently understate
hazard. Set the env to `1` only when you deliberately accept that. An ensemble of fewer than four
members may lose one, but not all but one (17.1.7).

## GPU mass-balance diagnostic

On Metal / OpenCL, edge and clipped volume diagnostics use fixed-point `uint32` atomics. The
conversion saturates below `UINT_MAX` so a huge step cannot wrap to a tiny value and understate
the diagnostic. The step accumulator can still saturate past roughly 4295 m³ of clip in one step;
that path is a diagnostic, not the hydro solution. Prefer the CPU build when you need an exact
mass ledger.

## Version and vendoring

`boann/FILES.json` lists every shipped file’s sha256 and `BOANN_VERSION`. Regenerate it when
cutting a release (the package tests check it). Tag a release with prebuilt libraries and
`HASHES.json` so embedders can pin a known artifact:

```bash
git checkout main && git pull
./tools/publish_release.sh          # build this platform, tag v*, gh release create
# or, when every platform's prebuilt/ folder is on main already:
./tools/publish_release.sh --skip-build
```
