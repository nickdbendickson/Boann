# Boann

A 2-D flood engine: local-inertial (ACC), HLLC finite-volume (FV1, MUSCL FV2, RKDG2 DG2) and
sub-grid (sub-grid FV, NIT) solvers as Metal and OpenCL compute kernels, with a CPU build of the
same kernels (C++, OpenMP). Python 3.9+ and numpy; a working C++ compiler for the CPU build
(`g++` preferred; `boann check` smoke-compiles so a PATH stub without headers is not reported ready).

```
python3 boann.py run DECK.par  [--solver acc|fv|fv2|fv2h|dg2|subfv|nit] [--backend auto|metal|opencl|cpu]
                               [--precision auto|single|double]
python3 boann.py run CASE.toml                 # a TOML case (see boann/hydro/tomldeck.py)
python3 boann.py convert CASE.toml             # the .par a TOML case runs as
python3 boann.py score RESULT.max --ref MAP.tif [--points PTS.geojson] [--buildings BLDG.geojson]
python3 boann.py check | solvers | version
python3 -m boann.hydro run DECK.par            # same CLI as the root launcher
python3 tests/run_tests.py                     # the tests
```

`pip install .` installs the `boann` command (same as the root `boann.py` / `python -m boann.hydro`).
`boann/hydro/boann.py` is only a legacy launcher for a flat vendored copy of the hydro tree.

`boann run` stops before the solver when the case CRS is in feet or degrees (a 10 ft cell would
be read as 10 m); reproject to a metre system first. Details in
[boann/hydro/README.md](boann/hydro/README.md). The terrain conditioner is in
[boann/grid/README.md](boann/grid/README.md). `boann/FILES.json` lists every file's sha256 and
the version, so a vendored copy can be checked. Embedders: see
[docs/EMBEDDING.md](docs/EMBEDDING.md).

## Scoring a flood map

`boann score` checks a peak-depth map against what really flooded (or against another model): a
reference flood map (satellite map or depth grid; only its cells with data are scored, and
`--mask` leaves out permanent water), wet / dry points marked from aerial photos (`--points`, field
`--label`, default `flooded`) and building footprints (`--buildings`, judged on the reference grid
or a `--building-label` field). It prints hit rate, miss rate, precision, false alarm ratio,
false positive rate, CSI, F1, MCC, Cohen's kappa and bias, and `--json` saves them. `--marks`
scores surveyed high-water marks (field `--mark-field`, default `depth_m`; `--levels` for water
levels against a `.mxe` grid): RMSE, mean error, mean absolute error and correlation over the
marks the model wets, and how many it leaves dry. CSI alone ignores the dry
cells both maps agree on; F1 and MCC (as in Nikrou et al. 2025's five-model comparison) and the
footprint count make the score harder to game. `.asc` grids need no GDAL; GeoTIFFs do. Details in
`boann/hydro/score.py`.

## Optional solvers

**LISFLOOD** (and other site-specific binaries) stay available as an **optional external solver**.
This package does not ship the `NDBREACH_LISFLOOD` binary. Bind it with
`DAMSAFETY_EXTERNAL_SOLVER=<importable module exporting run_par>` and `--solver external` (aliases:
`plugin`, `optional`). Without that binding, the word is recognised and refused clearly. Built-in
engines cover the default flood-hazard path. Details: [docs/EMBEDDING.md](docs/EMBEDDING.md).

## Tests

`python3 tests/run_tests.py [substring ...]` runs every `tests/test_*.py`. A test that cannot run
here (no C++ compiler, no Metal GPU, no GDAL) skips and says why. `BOANN_TEST_SHARD` / `--shard K/N`
and `DAMSAFETY_TEST_FLOOR` are used by CI. The macOS runner has a real Metal device; OpenCL in CI
uses PoCL (CPU). A real OpenCL GPU remains optional / out of band for GitHub-hosted runners.

Most engine tests were ported from the Runner's `DamSafety_Runner/tests/` (culverts, bridges,
structures, breaklines, sub-grid structures, losses, rain, restart, outputs and more), with the
Runner's registry decorators replaced by plain `test_*` functions. These cases are not ported on
purpose:

| Runner test | Why it is not here |
| --- | --- |
| LISFLOOD cases (`core/lisflood.py`, the `NDBREACH_LISFLOOD` binary) | Optional: not shipped here; bind with `DAMSAFETY_EXTERNAL_SOLVER` and `--solver external`. |
| `test_boannmesh` | The Runner's mesh generation and its project plumbing. |
| `test_boann_one_copy` | The Runner's check that one copy of Boann is vendored. |
| `test_v3121_boann_default` | The Runner's default-engine choice. |
| `test_v3153_boann_breaklines`, `test_v3154_boann_breakline_runner` | The Runner's layer reading and crest sampling. The engine side is covered here by `test_boann_breakline_thin_fill` and `test_boann_breakline_units`. |
| `test_boann_culvert_links` | The Runner's culvert planning. The engine side is `test_boann_culvert_link_pool`. |

Release smoke: `python3 tests/run_tests.py test_boann_release_smoke`. Prebuilt library hashes for a
release: `python3 tools/write_prebuilt_hashes.py`. To cut a GitHub release from a clean `main`
(after CI is green): `./tools/publish_release.sh` (see that script’s header for multi-platform
prebuilts and `--dry-run`).

## License

Copyright (c) 2026 Nicholas Bendickson. All rights reserved. Boann is proprietary software: no use,
copying, modification or distribution without the copyright holder's written permission. See
[LICENSE](LICENSE).
