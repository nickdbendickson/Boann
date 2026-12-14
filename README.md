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

## License

Copyright (c) 2026 Nicholas Bendickson. All rights reserved. Boann is proprietary software: no use,
copying, modification or distribution without the copyright holder's written permission. See
[LICENSE](LICENSE).
