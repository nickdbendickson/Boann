# Boann

A 2-D flood engine: local-inertial (ACC), HLLC finite-volume (FV1, MUSCL FV2, RKDG2 DG2) and
sub-grid (sub-grid FV, NIT) solvers as Metal and OpenCL compute kernels, with a CPU build of the
same kernels (C++, OpenMP). Python 3.9+ and numpy; a C++ compiler for the CPU build.

```
python3 boann.py run DECK.par  [--solver acc|fv|fv2|dg2|subfv|nit] [--backend auto|metal|opencl|cpu]
python3 boann.py run CASE.toml                 # a TOML case (see boann/hydro/tomldeck.py)
python3 boann.py convert CASE.toml             # the .par a TOML case runs as
python3 boann.py check | solvers | version
python3 tests/run_tests.py                     # the tests
```

`pip install .` installs the `boann` command. The engine and its solvers are described in
[boann/hydro/README.md](boann/hydro/README.md); the terrain conditioner in
[boann/grid/README.md](boann/grid/README.md). `boann/FILES.json` lists every file's sha256 and
the version, so a vendored copy can be checked.
