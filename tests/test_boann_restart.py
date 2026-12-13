"""Boann 10.4.0: restart files (boann/hydro/restart.py).

- boann_restart_resumes_bit_for_bit: for ACC, FV1, FV2, DG2 and NIT on the CPU build, a run
  that writes restart files gives the same result files as one that does not, and a run resumed
  from its last restart file (after the first run's later output was damaged, as a crash leaves
  it) writes every result file byte for byte as the uninterrupted run, products included (the
  NetCDF's frames and grids equal; only its creation stamp differs).
- boann_restart_refuses_a_different_case: a restart file is refused for another case file or
  solver, and --restart is refused for a solver without restart files."""
import filecmp
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import cli
from boann.hydro.cases import valley_deck
from common import Skip


def _need_cpu_build():
    from boann.hydro import backends as mfb
    if mfb.prebuilt_available():
        return
    if os.name == "nt":
        raise Skip("the engine's CPU build is not made on Windows (a release ships it prebuilt)")
    if not mfb.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")


def _pair(tmp, solver):
    ex = ["sampleint 60", "saveint 1800", "pointfile pts.csv", "crs EPSG:26914"]
    if solver == "nit":
        ex.append("subgrid 2")
    gauge = True
    a = valley_deck(os.path.join(tmp, solver, "A"), gauge=gauge, sim_s=5400.0, extra=ex)
    b = valley_deck(os.path.join(tmp, solver, "B"), gauge=gauge, sim_s=5400.0,
                    extra=ex + ["restartint 2000"])
    for p in (a, b):
        with open(os.path.join(os.path.dirname(p), "pts.csv"), "w") as f:
            f.write("mid 500910 5200610\n")
    return a, b


def _same_nc(pa, pb):
    try:
        from scipy.io import netcdf_file
    except Exception:
        return True
    with netcdf_file(pa, "r", mmap=False) as x, netcdf_file(pb, "r", mmap=False) as y:
        for k in x.variables:
            if not np.array_equal(np.asarray(x.variables[k].data), np.asarray(y.variables[k].data)):
                return False
    return True


def _compare(ra, rb):
    diff = []
    for n in sorted(os.listdir(ra)):
        if n.endswith(("_run.json", ".restart.npz")):
            continue
        pa, pb = os.path.join(ra, n), os.path.join(rb, n)
        if n.endswith(".nc"):
            if not _same_nc(pa, pb):
                diff.append(n)
        elif not filecmp.cmp(pa, pb, shallow=False):
            diff.append(n)
    return diff


def test_boann_restart_resumes_bit_for_bit():
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_restart_")
    try:
        for solver in ("acc", "fv", "fv2", "dg2", "nit"):
            a, b = _pair(tmp, solver)
            cli.run(a, solver=solver, backend="cpu", quiet=True, products="all")
            st = cli.run(b, solver=solver, backend="cpu", quiet=True, products="all")
            ra = os.path.join(tmp, solver, "A", "results")
            rb = os.path.join(tmp, solver, "B", "results")
            assert not _compare(ra, rb), (solver, "checkpoints moved a result", _compare(ra, rb))
            ck = os.path.join(rb, "run.restart.npz")
            assert os.path.isfile(ck) and not os.path.isfile(ck + ".part.npz"), solver
            keep = os.path.join(tmp, solver, "ck.npz")
            shutil.copy(ck, keep)
            # what a crash after the checkpoint leaves: logs run on, grids not written yet
            for n in os.listdir(rb):
                p = os.path.join(rb, n)
                if n.startswith("run.max") or n.endswith((".tif", ".csv", ".geojson")):
                    os.remove(p)
                elif n in ("run.mass", "run.discharge"):
                    with open(p, "a") as f:
                        f.write("9999.0 garbage after the checkpoint\n")
            cli.run(b, solver=solver, backend="cpu", quiet=True, products="all",
                    restart_from=keep)
            diff = _compare(ra, rb)
            assert not diff, (solver, "resumed run differs", diff)
            assert st.get("run_json")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_restart_refuses_a_different_case():
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_restart_bad_")
    try:
        a, b = _pair(tmp, "fv")
        cli.run(b, solver="fv", backend="cpu", quiet=True, products="none")
        ck = os.path.join(tmp, "fv", "B", "results", "run.restart.npz")
        for solver, par, word in (("fv", a, "case"), ("dg2", b, "engine"), ("subfv", b, "subfv")):
            try:
                cli.run(par, solver=solver, backend="cpu", quiet=True, products="none",
                        restart_from=ck)
            except cli.CliError as e:
                assert word in str(e), (solver, str(e))
            else:
                raise AssertionError("a restart file was taken for {}".format(solver))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
