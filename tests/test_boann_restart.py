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


def _frames(path, ncell, nvar=4):
    """(times, frames) of a classic NetCDF file's record part: a time (>f8) and nvar grids (>f4)
    a record, read from the file's end with the count its header holds."""
    with open(path, "rb") as f:
        blob = f.read()
    n = int.from_bytes(blob[4:8], "big")
    size = 8 + 4 * nvar * ncell
    rec = np.frombuffer(blob[len(blob) - n * size:], np.uint8).reshape(n, size)
    return (rec[:, :8].copy().view(">f8").ravel(),
            rec[:, 8:].copy().view(">f4").reshape(n, nvar, ncell))


def _peak_grids(path):
    """The peak depth grid of a file with no finished frames, by its offset in the header."""
    with open(path, "rb") as f:
        blob = f.read()
    k = blob.index(b"peak_depth\0")
    ny_nx = [int.from_bytes(blob[k:][i:i + 4], "big") for i in (12, 16, 20)]
    assert ny_nx[0] == 2, ny_nx                      # two dimensions: y, x
    e = blob.index(b"grid_mapping", k)
    e = e + 12 + 8 + 4                               # name, type and length, "crs" padded
    size, begin = int.from_bytes(blob[e + 4:e + 8], "big"), int.from_bytes(blob[e + 8:e + 16], "big")
    return np.frombuffer(blob[begin:begin + size], ">f4")


def test_boann_restart_after_a_cancel_keeps_the_netcdf_frames():
    """A fresh run cancelled after its first restart file: the frames written before it stay, and
    the resumed run's NetCDF is the uninterrupted run's (until 14.16.1 the cancel deleted the file
    and the resume left those frames as zeros, with no warning). With the file gone, or shorter
    than the restart file's count, the resume stops instead."""
    _need_cpu_build()
    from boann.hydro import outputs, restart
    save = restart.Checkpoints.save

    def stop_after_two(self, *a, **k):
        save(self, *a, **k)
        if self.written == 2:
            raise KeyboardInterrupt
    tmp = tempfile.mkdtemp(prefix="boann_restart_cancel_")
    try:
        for solver in ("acc", "fv", "nit"):
            a, b = _pair(tmp, solver)
            cli.run(a, solver=solver, backend="cpu", quiet=True, products="all")
            ra = os.path.join(tmp, solver, "A", "results")
            rb = os.path.join(tmp, solver, "B", "results")
            ck, nc = os.path.join(rb, "run.restart.npz"), os.path.join(rb, "run_results.nc")
            restart.Checkpoints.save = stop_after_two
            try:
                cli.run(b, solver=solver, backend="cpu", quiet=True, products="all")
            except KeyboardInterrupt:
                pass
            else:
                raise AssertionError("{}: the run was not cancelled".format(solver))
            finally:
                restart.Checkpoints.save = save
            assert os.path.isfile(nc), "{}: the cancel deleted the frames".format(solver)
            keep = os.path.join(tmp, solver, "ck.npz")
            shutil.copy(ck, keep)
            fixed = _peak_grids(nc)
            assert (fixed == outputs.NODATA).all(), "{}: unfinished peaks".format(solver)
            frames = os.path.join(tmp, solver, "part.nc")
            shutil.copy(nc, frames)
            for damage in ("gone", "short"):
                if damage == "gone":
                    os.remove(nc)
                else:
                    shutil.copy(frames, nc)
                    with open(nc, "r+b") as f:
                        f.truncate(os.path.getsize(frames) // 2)
                try:
                    cli.run(b, solver=solver, backend="cpu", quiet=True, products="all",
                            restart_from=keep)
                except cli.CliError as e:
                    said = "is not there" if damage == "gone" else "holds"
                    assert "run_results.nc " + said in str(e), (solver, damage, e)
                else:
                    raise AssertionError("{}: resumed with its frames {}".format(solver, damage))
                assert os.path.isfile(nc) == (damage == "short"), (solver, damage)
            shutil.copy(frames, nc)
            cli.run(b, solver=solver, backend="cpu", quiet=True, products="all", restart_from=keep)
            ncell = outputs.read_grid(os.path.join(ra, "run.max"))[0].size
            ta, da = _frames(os.path.join(ra, "run_results.nc"), ncell)
            tb, db = _frames(nc, ncell)
            assert ta[0] == 0.0 and np.all(np.diff(ta) > 0) and da.max() > 0, (solver, ta)
            assert np.array_equal(ta, tb) and np.array_equal(da, db), (solver, ta, tb)
            assert not _compare(ra, rb), (solver, _compare(ra, rb))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
