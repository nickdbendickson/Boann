"""Boann 10.4.0: restart files (boann/hydro/restart.py).

- boann_restart_resumes_bit_for_bit: for ACC, FV1, FV2, DG2 and NIT on the CPU build, a run
  that writes restart files gives the same result files as one that does not, and a run resumed
  from its last restart file (after the first run's later output was damaged, as a crash leaves
  it) writes every result file byte for byte as the uninterrupted run, products included (the
  NetCDF's frames and grids equal; only its creation stamp differs).
- boann_restart_refuses_a_different_case: a restart file is refused for another case file or
  solver, and --restart is refused for a solver without restart files.
- boann_restart_holds_the_losses_grids_as_arrays: not as text, and they read back bit for bit."""
import filecmp
import json
import os
import re
import shutil
import subprocess
import sys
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
    """The same file but for the time it was made."""
    out = []
    for p in (pa, pb):
        with open(p, "rb") as f:
            out.append(re.sub(rb"[-0-9T:]{19}Z created", b"", f.read()))
    return out[0] == out[1]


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
        for solver in ("acc", "fv", "fv2", "fv2h", "dg2", "nit"):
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


def test_boann_restart_inside_a_split_step_resumes_bit_for_bit():
    """15.0.0: ACC and NIT hold their full step through events, so a restart file can be written with
    part of one still to move. A run resumed from there writes the uninterrupted run's results."""
    _need_cpu_build()
    from boann.hydro import acc9_backend as ab
    from boann.hydro import nit_backend as nb
    from boann.hydro import restart
    from test_boann_acc9 import Case, _knots, _pool_deck, _tide_deck
    z, h = _pool_deck()
    save, copies = restart.Checkpoints.save, []
    for solver, tide in (("acc", ""), ("nit", ""), ("acc", "edge"), ("nit", "edge"),
                         ("acc", "point"), ("nit", "point")):
        k = 2 if solver == "nit" else 1
        more = "z_units metres\nxy_units metres\n" + ("subgrid 2\n" if k == 2 else "")
        if tide:                # a level finer than the step, whose mean a split step sees
            c = _tide_deck(lambda t: 0.5 * np.sin(2 * np.pi * t / 6.2), tide == "point", fine=k,
                           extra=more, sim=900.0)[0]
        else:
            c = Case(np.kron(z, np.ones((k, k))), dx=10.0 / k, start=np.kron(h, np.ones((k, k))),
                     rain=_knots(3.0, 10.0, 900.0, 30.0), sim=900.0, n=0.04, saveint=60.0, extra=more)
        del copies[:]

        def keep(self, t, arrays, *a, **kw):
            save(self, t, arrays, *a, **kw)
            left = arrays["st"][ab.S_PART] if solver == "acc" else arrays["cst"][nb.C["PART"]]
            copies.append((os.path.join(c.d, "ck{}.npz".format(len(copies))), float(left)))
            shutil.copy(self.path, copies[-1][0])
        try:
            a, b = os.path.join(c.d, "a.par"), os.path.join(c.d, "b.par")
            with open(c.par, encoding="utf-8") as f:
                text = f.read()
            for p, res, more in ((a, "ra", ""), (b, "rb", "restartint 97\n")):
                with open(p, "w", encoding="utf-8") as f:
                    f.write(text.replace("dirroot res", "dirroot " + res) + more)
            cli.run(a, solver=solver, backend="cpu", quiet=True)
            restart.Checkpoints.save = keep
            cli.run(b, solver=solver, backend="cpu", quiet=True)
            restart.Checkpoints.save = save
            ra, rb = os.path.join(c.d, "ra"), os.path.join(c.d, "rb")
            assert not _compare(ra, rb), (solver, "checkpoints moved a result", _compare(ra, rb))
            mid = [p for p, left in copies if left > 0.0]
            assert mid, (solver, "no restart file inside a step", copies)
            for p in mid[:2]:
                cli.run(b, solver=solver, backend="cpu", quiet=True, restart_from=p)
                assert not _compare(ra, rb), (solver, "resumed run differs", _compare(ra, rb))
        finally:
            restart.Checkpoints.save = save
            c.close()


def test_boann_restart_keeps_the_rain_still_to_fall_in_float32():
    """15.0.0: in float32 each NIT cell keeps the part of its rain too small to add for its next step, and
    each ACC cell what rounding left over of its depth (16.0.0: FV1, FV2 and DG2 cells too). A restart
    file holds it: a run resumed from there writes the uninterrupted run's results."""
    _need_cpu_build()
    from boann.hydro import engine_acc9, engine_fv, engine_nit, restart
    from test_boann_acc9 import _rain_pool
    from test_boann_nit import _deck
    z, h = _rain_pool(22, 21)
    fine = np.ones((2, 2))
    decks = {"nit": (np.kron(z, fine), 45.0, np.kron(h, fine), ("subgrid 2",), "a__src", "a__V"),
             "acc": (z, 90.0, h, (), "a__inq", "a__h"),
             "fv": (z, 90.0, h, (), "a__vmax", "a__h"), "fv2": (z, 90.0, h, (), "a__vmax", "a__h"),
             "fv2h": (z, 90.0, h, (), "a__vmax", "a__h"),
             "dg2": (z, 90.0, h, (), "a__vmax", "a__hmax")}
    runs = {"nit": lambda p: engine_nit.run_par(p, backend="cpu", precision="f32"),
            "acc": lambda p: engine_acc9.run_par(p, backend="cpu32"),
            "fv": lambda p: engine_fv.run_par(p, backend="cpu", order=1),
            "fv2": lambda p: engine_fv.run_par(p, backend="cpu", order=2),
            "fv2h": lambda p: engine_fv.run_par(p, backend="cpu", order=2, one_stage=True),
            "dg2": lambda p: engine_fv.run_par(p, backend="cpu", order=3)}
    tmp = tempfile.mkdtemp(prefix="boann_restart_r32_")
    try:
        for solver, extra in ((s, e) for s in runs for e in ((), ("losses scs", "cn 80"))):
            zz, dx, hh, own, carry, water = decks[solver]
            run, res = {}, {}
            for k, more in (("a", ()), ("b", ("restartint 1700",))):
                f = os.path.join(tmp, solver + k + str(len(extra)))
                run[k] = _deck(f, zz, dx, 3600.0, start=hh, n=0.04,
                               rain="c\n2 seconds\n30 0\n30 1e6\n", extra=own + extra + more)
                res[k] = os.path.join(f, "results")
                runs[solver](run[k])
            ck = os.path.join(res["b"], "run.restart.npz")
            with np.load(ck) as f:
                n = f[water].size
                # vmax: peak speed, peak depth x speed, then what is left over
                left = f[carry][2 * n:3 * n] if carry == "a__vmax" else f[carry][n:]
                assert left.size == n and left.max() > 0.0, (solver, extra, left.size)
            assert not _compare(res["a"], res["b"]), (solver, extra, "restart files moved a result")
            keep = os.path.join(tmp, "ck.npz")
            shutil.copy(ck, keep)
            restart.RESUME = keep
            runs[solver](run["b"])
            restart.RESUME = None
            assert not _compare(res["a"], res["b"]), (solver, extra, _compare(res["a"], res["b"]))
    finally:
        restart.RESUME = None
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


def test_boann_restart_holds_the_losses_grids_as_arrays():
    """18.0.0: as text they took about 1 kB of memory a cell, so a run with losses on a very large
    grid ended at its first restart file."""
    from boann.hydro import losses, restart
    tmp = tempfile.mkdtemp(prefix="boann_restart_losses_")
    try:
        par = valley_deck(os.path.join(tmp, "a"), extra=["restartint 600"])
        root, rng = os.path.join(tmp, "a", "run"), np.random.default_rng(3)
        lo, back = (losses.Losses(np.ones((20, 30), bool), 60.0) for _ in range(2))
        grids = [k for k, v in vars(lo).items() if isinstance(v, np.ndarray) and v.shape == (20, 30)
                 and k in lo.state()]
        for k in grids:
            setattr(lo, k, rng.random((20, 30)))
        lo.swe[0, 0], lo.p_cum, lo.t1 = np.nan, 0.1, 60.0
        restart.for_run(par, root, "acc", (20, 30), np.float64).save(
            60.0, {}, {"losses": {"state": lo.state(), "plan": {"sumf": 1.0}}})
        with np.load(root + ".restart.npz") as f:
            text = json.loads(bytes(f["state"]).decode())
            assert not any(isinstance(v, list) for v in text["losses"]["state"].values())
        restart.RESUME = root + ".restart.npz"
        st = restart.for_run(par, root, "acc", (20, 30), np.float64).load()[2]
        assert st["losses"]["plan"] == {"sumf": 1.0}
        back.restore(st["losses"]["state"])
        assert len(grids) == 19 and (back.p_cum, back.t1) == (0.1, 60.0), grids
        for k in grids:
            assert getattr(back, k).tobytes() == getattr(lo, k).tobytes(), k
    finally:
        restart.RESUME = None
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
            whole = open(frames, "rb").read()
            for damage, blob, said in (
                    ("gone", None, "is not there"), ("cut", whole[:-1], "holds"),
                    ("cut in its header", whole[:99], "holds 0"),
                    ("another grid's", whole.replace(b"GeoTransform", b"GeoTransfarm"),
                     "is not laid out")):
                os.remove(nc)
                if blob is not None:
                    with open(nc, "wb") as f:
                        f.write(blob)
                try:
                    cli.run(b, solver=solver, backend="cpu", quiet=True, products="all",
                            restart_from=keep)
                except cli.CliError as e:
                    assert "run_results.nc " + said in str(e), (solver, damage, e)
                else:
                    raise AssertionError("{}: resumed with its frames {}".format(solver, damage))
                if blob is None:
                    assert not os.path.isfile(nc), solver
                    shutil.copy(frames, nc)
                assert open(nc, "rb").read() == (blob or whole), (solver, damage, "was touched")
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


def test_boann_restart_frames_outlive_a_kill_and_a_cancel_at_the_rename():
    """The frames are on disk when the restart file that counts them is (the process is killed
    right after it is written), and a cancel right after the rename keeps them. A finished file
    reopened by a resume that is cancelled reads as unfinished again."""
    _need_cpu_build()
    from boann.hydro import outputs, restart
    tmp = tempfile.mkdtemp(prefix="boann_restart_kill_")
    try:
        a, b = _pair(tmp, "acc")
        cli.run(a, solver="acc", backend="cpu", quiet=True, products="all")
        ra, rb = (os.path.join(tmp, "acc", k, "results") for k in "AB")
        ck, nc = os.path.join(rb, "run.restart.npz"), os.path.join(rb, "run_results.nc")
        ncell = outputs.read_grid(os.path.join(ra, "run.max"))[0].size
        want = _frames(os.path.join(ra, "run_results.nc"), ncell)
        code = ("import os, shutil, sys\nfrom boann.hydro import cli, outputs, restart\n"
                "save = restart.Checkpoints.save\n"
                # a buffer that holds every frame, so what is on disk was flushed
                "outputs.open = lambda *a, **k: open(*a, buffering=1 << 26, **k)\n"
                "def kill(self, *a, **k):\n    save(self, *a, **k)\n"
                "    if self.written == 2:\n        os._exit(9)\n"
                "    shutil.copy(self.path, sys.argv[2])\n"
                "restart.Checkpoints.save = kill\n"
                "cli.run(sys.argv[1], solver='acc', backend='cpu', quiet=True, products='all')\n")
        top = os.path.dirname(os.path.dirname(os.path.abspath(cli.__file__)))
        env = dict(os.environ, PYTHONPATH=os.path.dirname(top))
        first = os.path.join(tmp, "first.npz")
        r = subprocess.run([sys.executable, "-c", code, b, first], env=env, stdout=subprocess.DEVNULL)
        assert r.returncode == 9, r.returncode
        cli.run(b, solver="acc", backend="cpu", quiet=True, products="all", restart_from=ck)
        got = _frames(nc, ncell)
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])

        # a wrong restart file (none there, another case's, another solver's) touches no result
        with open(nc, "rb") as f:
            whole = f.read()
        with open(b, "a") as f:
            f.write("# another case\n")
        for solver, path in (("acc", first + "x"), ("acc", first), ("fv", first)):
            if solver == "fv":
                with open(b) as f:
                    text = f.read()
                with open(b, "w") as f:
                    f.write(text.replace("# another case\n", ""))
            try:
                cli.run(b, solver=solver, backend="cpu", quiet=True, products="all",
                        restart_from=path)
            except cli.CliError:
                pass
            else:
                raise AssertionError("resumed from " + path)
            with open(nc, "rb") as f:
                assert f.read() == whole, (solver, path)

        replace = os.replace

        def cancel(src, dst):
            replace(src, dst)
            if dst.endswith(".restart.npz"):
                raise KeyboardInterrupt
        for restart_from in (first, None):         # over the finished file, then a fresh run
            if restart_from is None:
                os.remove(nc)
            restart.os.replace = cancel
            try:
                cli.run(b, solver="acc", backend="cpu", quiet=True, products="all",
                        restart_from=restart_from)
            except KeyboardInterrupt:
                pass
            else:
                raise AssertionError("the run was not cancelled")
            finally:
                restart.os.replace = replace
            with open(nc, "rb") as f:
                assert f.read(8)[4:] == b"\0\0\0\0", "a cancelled file reads as finished"
            assert (_peak_grids(nc) == outputs.NODATA).all()
        cli.run(b, solver="acc", backend="cpu", quiet=True, products="all", restart_from=ck)
        got = _frames(nc, ncell)
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_restart_refused_leaves_every_result_as_it_was():
    """A resume that is refused (another solver, a damaged file, the NetCDF gone) leaves the
    finished run's folder byte for byte: its NetCDF, also when the restart file counts none of
    its frames, and its .mass and .discharge logs."""
    _need_cpu_build()

    def folder(d):
        out = {}
        for name in sorted(os.listdir(d)):
            with open(os.path.join(d, name), "rb") as f:
                out[name] = f.read()
        return out
    tmp = tempfile.mkdtemp(prefix="boann_restart_refused_")
    try:
        for solver, other in (("acc", "fv"), ("fv", "acc"), ("nit", "acc")):
            _a, b = _pair(tmp, solver)
            res = os.path.join(tmp, solver, "B", "results")
            ck = os.path.join(res, "run.restart.npz")
            files = {}
            for kind, products in (("counts", "all"), ("none", "csv")):
                cli.run(b, solver=solver, backend="cpu", quiet=True, products=products)
                files[kind] = os.path.join(tmp, solver, kind + ".npz")
                shutil.copy(ck, files[kind])
            with open(files["none"], "rb") as f:
                blob = bytearray(f.read())
            for name, data in (("cut", blob[:len(blob) // 2]), ("text", b"not a restart file")):
                files[name] = os.path.join(tmp, solver, name + ".npz")
                with open(files[name], "wb") as f:
                    f.write(data)
            nc = os.path.join(res, "run_results.nc")
            for kind, run_as, said in (("none", other, "different engine"),
                                       ("cut", solver, "cannot be read"),
                                       ("text", solver, "cannot be read"),
                                       ("counts", solver, "is not there")):
                if kind == "counts":
                    os.remove(nc)
                was = folder(res)
                try:
                    cli.run(b, solver=run_as, backend="cpu", quiet=True, products="all",
                            restart_from=files[kind])
                except cli.CliError as e:
                    assert said in str(e), (solver, kind, e)
                else:
                    raise AssertionError((solver, kind, "was not refused"))
                now = folder(res)
                changed = [k for k in set(was) | set(now) if was.get(k) != now.get(k)]
                assert not changed, (solver, kind, changed)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_run_stopped_before_its_first_frame_leaves_the_last_netcdf():
    """A run stopped by a bad deck or a .mass file it cannot open leaves the earlier run's NetCDF
    file as it was."""
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_no_frame_")
    try:
        for solver in ("acc", "fv", "nit"):
            a, _b = _pair(tmp, solver)
            res = os.path.join(tmp, solver, "A", "results")
            pts = os.path.join(tmp, solver, "A", "pts.csv")
            cli.run(a, solver=solver, backend="cpu", quiet=True, products="nc")
            nc, mass = (os.path.join(res, "run" + e) for e in ("_results.nc", ".mass"))
            with open(nc, "rb") as f:
                was = f.read()
            faults = ["point"] if solver == "acc" else ["point", "mass"]    # ACC logs at the end
            for fault in faults:
                if fault == "point":
                    with open(pts) as f:
                        keep = f.read()
                    with open(pts, "a") as f:
                        f.write("bad 1 1\n")
                else:
                    os.remove(mass)
                    os.mkdir(mass)
                try:
                    cli.run(a, solver=solver, backend="cpu", quiet=True, products="nc")
                except (cli.CliError, ValueError, OSError):
                    pass
                else:
                    raise AssertionError((solver, fault, "ran"))
                with open(nc, "rb") as f:
                    assert f.read() == was, (solver, fault)
                if fault == "point":
                    with open(pts, "w") as f:
                        f.write(keep)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
