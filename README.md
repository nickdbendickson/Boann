# Boann

A 2-D flood engine: local-inertial (ACC), HLLC finite-volume (FV1, MUSCL FV2, RKDG2 DG2) and
sub-grid (sub-grid FV, NIT) solvers as Metal and OpenCL compute kernels, with a CPU build of the
same kernels (C++, OpenMP). Python 3.9+ and numpy; a working C++ compiler for the CPU build
(`g++` preferred; `boann check` smoke-compiles so a PATH stub without headers is not reported ready).

```
python3 boann.py run DECK.par  [--solver acc|fv|fv2|dg2|subfv|nit] [--backend auto|metal|opencl|cpu]
python3 boann.py run CASE.toml                 # a TOML case (see boann/hydro/tomldeck.py)
python3 boann.py convert CASE.toml             # the .par a TOML case runs as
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
the version, so a vendored copy can be checked.

## Tests

`python3 tests/run_tests.py [substring ...]` runs every `tests/test_*.py`. A test that cannot run
here (no C++ compiler, no Metal GPU, no GDAL) skips and says why. `BOANN_TEST_SHARD=K/N` runs the
K-th of N slices of the files; CI splits the Linux and macOS jobs this way and caches the compiled
CPU kernels. The macOS runner has a real Metal device, so the Metal-versus-CPU tests
(`test_boann_metal_*.py`) run there; no CI runner has an OpenCL device, so OpenCL is only covered
by tests that do not need one.

Most engine tests were ported from the Runner's `DamSafety_Runner/tests/` (culverts, bridges,
structures, breaklines, sub-grid structures, losses, rain, restart, outputs and more), with the
Runner's registry decorators replaced by plain `test_*` functions. These cases are not ported on
purpose, because what they test is not in Boann:

| Runner test | Why it is not here |
| --- | --- |
| LISFLOOD cases (`core/lisflood.py`, the `NDBREACH_LISFLOOD` binary) | A different solver, not part of Boann. |
| `test_boannmesh` | The Runner's mesh generation and its project plumbing. |
| `test_boann_one_copy` | The Runner's check that one copy of Boann is vendored. |
| `test_v3121_boann_default` | The Runner's default-engine choice. |
| `test_v3153_boann_breaklines`, `test_v3154_boann_breakline_runner` | The Runner's layer reading and crest sampling. The engine side is covered here by `test_boann_breakline_thin_fill` (a breach held behind a fill thinner than the cell) and `test_boann_breakline_units` (the 14.1.0 unit warnings and stops). |
| `test_boann_culvert_links` | The Runner's culvert planning. The engine side, a link holding the pool a cut would drain, is `test_boann_culvert_link_pool`. |

## License

Copyright (c) 2026 Nicholas Bendickson. All rights reserved. Boann is proprietary software: no use,
copying, modification or distribution without the copyright holder's written permission. See
[LICENSE](LICENSE).
