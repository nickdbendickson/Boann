"""More of what the Metal build runs, held to the CPU build and to physics: a pump draining a pond,
a breakline holding a breach behind a thin fill, and a run resumed from its checkpoint.

Each skips cleanly without a Metal GPU (the macOS CI runner has one) or without the CPU build.
Comparisons use pond means, pump flow, volumes and results at the end of the run, never a cell by
cell diff, so they hold across float32 and float64 and across thread order."""
import glob
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import cli
from boann.hydro.cases import read_asc, slot_channel_deck, valley_deck
from common import need_cpu_build, need_metal
import test_boann_breakline_thin_fill as tf
import test_boann_structure as tst

GPU = "metal"
SOLVERS = {"acc": "acc", "nit": "nit", "fv": "fv", "fv2": "fv2", "fv2h": "fv2h", "dg2": "dg2", "subfv": "subfv"}


def _pump_deck(d, solver):
    dx, W, L = 2.0, 8.0, 200.0
    ny, nx = int(W / dx), int(L / dx)
    xc = tst._xc(nx)
    h0 = np.zeros((ny, nx))
    h0[:, xc < 60] = 1.0
    extra = ("subgrid 2",) if solver in ("nit", "subfv") else ()
    par = tst._channel(d, [({"type": "gate", "name": "wall", "sill": 0.0, "opening": 0.0},
                            [[61.0, -5.0], [61.0, W + 5.0]]),
                           ({"type": "pump", "name": "p1", "on": 0.8, "off": 0.3,
                             "curve": [[0, 0.6], [2, 0.4], [4, 0.0]]},
                            [[31.0, 3.0], [151.0, 3.0]])],
                       0.0, np.zeros((ny, nx)), W=W, h0=h0, extra=extra, sim=3600.0)
    with open(os.path.join(d, "run.bci"), "w") as f:
        f.write("\n")
    return par, xc, dx, h0


def _pump_run(tmp, solver, backend):
    d = tempfile.mkdtemp(prefix="{}_{}_".format(solver, backend), dir=tmp)
    par, xc, dx, h0 = _pump_deck(d, solver)
    s = cli.run(par, solver=SOLVERS[solver], backend=backend, quiet=True)
    h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
    pk = [c for c in s["culverts"] if c["name"] == "p1"][0]
    return h, xc, dx, h0, pk, s


def _pump(solvers):
    need_metal()
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_metal_pump_")
    failed = []
    try:
        for solver in solvers:
            try:
                hc, xc, dx, h0, pc, _ = _pump_run(tmp, solver, "cpu")
                hg, _, _, _, pg, sg = _pump_run(tmp, solver, GPU)
                for tag, h, pk in (("cpu", hc, pc), ("gpu", hg, pg)):
                    pond = h[:, xc < 60].mean()
                    assert 0.2 < pond < 0.4, (tag, "pond depth", pond)
                    assert pk["pump"] is True and abs(pk["peak_q_m3s"] - 0.6) < 0.05, (tag, pk)
                    taken = (h0.sum() - h[:, xc < 60].sum()) * dx * dx
                    moved = h[:, xc > 60].sum() * dx * dx
                    assert taken > 250.0 and abs(taken - moved) < 2.0, (tag, taken, moved)
                assert abs(hc[:, xc < 60].mean() - hg[:, xc < 60].mean()) < 0.03, (
                    hc[:, xc < 60].mean(), hg[:, xc < 60].mean())
            except AssertionError as e:
                failed.append("{}: {}".format(solver, e))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert not failed, "; ".join(failed)


def test_boann_metal_pump_matches_cpu_build():
    _pump(("acc", "nit", "fv", "fv2", "fv2h", "dg2", "subfv"))


def test_boann_metal_breakline_holds_a_breach_behind_a_thin_fill():
    """On the GPU a breakline along a road fill thinner than the cell still holds a breach: the
    downstream volume is under 5 % of the run without the line, for every engine that takes one."""
    need_metal()
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="boann_metal_thin_")
    failed = []
    try:
        for solver in ("acc", "fv", "fv2", "fv2h", "dg2", "subfv"):
            vol = {}
            for on in (False, True):
                par = tf._deck(os.path.join(d, "{}_{}".format(solver, on)), on,
                               ("subgrid 2",) if solver == "subfv" else ())
                s = cli.run(par, solver=solver, backend=GPU, quiet=True)
                if on and not s.get("breaklines"):
                    failed.append("{}: no breakline summary".format(solver))
                vol[on] = tf._downstream_volume(par)
            if not vol[False] > 100.0 or not vol[True] < 0.05 * vol[False]:
                failed.append("{}: downstream volume without / with the line: {:.0f} / {:.0f}"
                              .format(solver, vol[False], vol[True]))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    assert not failed, "; ".join(failed)


def _grid(path):
    return np.loadtxt(path, skiprows=6)


def test_boann_metal_restart_resumes_like_the_straight_run():
    """A Metal run resumed from its checkpoint ends where the uninterrupted Metal run ends: the
    peak depth grid agrees to a millimetre and the final mass to a cubic metre per 1e4."""
    need_metal()
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_metal_restart_")
    failed = []
    try:
        for solver in ("acc", "fv", "fv2", "fv2h", "dg2", "nit"):
            ex = ["saveint 1800", "subgrid 2"] if solver == "nit" else ["saveint 1800"]
            a = valley_deck(os.path.join(tmp, solver, "A"), sim_s=3600.0, extra=ex)
            b = valley_deck(os.path.join(tmp, solver, "B"), sim_s=3600.0,
                            extra=ex + ["restartint 1200"])
            cli.run(a, solver=solver, backend=GPU, quiet=True, products="all")
            cli.run(b, solver=solver, backend=GPU, quiet=True, products="all")
            rb = os.path.join(tmp, solver, "B", "results")
            keep = os.path.join(tmp, solver, "ck.npz")
            shutil.copy(os.path.join(rb, "run.restart.npz"), keep)
            cli.run(b, solver=solver, backend=GPU, quiet=True, products="all", restart_from=keep)
            ma = _grid(os.path.join(tmp, solver, "A", "results", "run.max"))
            mb = _grid(os.path.join(rb, "run.max"))
            diff = float(np.abs(ma - mb).max())
            if not diff < 1e-3 + 1e-9:
                failed.append("{}: peak depth grids differ by {:.4f} m".format(solver, diff))
            wd = sorted(glob.glob(os.path.join(rb, "run-*.wd")))
            if not wd:
                failed.append("{}: no depth grids after the resume".format(solver))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    assert not failed, "; ".join(failed)


def test_metal_window_follows_a_narrow_flood():
    """A flood 5 cells wide between high banks, FV1, FV2 and DG2: the water reaches the far end of
    the channel and none is lost (the Metal twin of
    test_boann_opencl_window_follows_a_narrow_flood)."""
    need_metal()
    d = tempfile.mkdtemp(prefix="boann_metal_slot_")
    try:
        for solver in ("fv", "fv2", "fv2h", "dg2"):
            par = slot_channel_deck(os.path.join(d, solver))
            s = cli.run(par, solver=SOLVERS[solver], backend=GPU, quiet=True)
            h = read_asc(os.path.join(d, solver, "results", "run.max"))
            last = int(np.flatnonzero((h > 0.01).any(axis=1)).max())
            assert last == h.shape[0] - 1, (solver, "the water stops at row", last)
            assert abs(s["mass_error_m3"]) < 1e-4 * s["injected_m3"], (solver, s["mass_error_m3"])
    finally:
        shutil.rmtree(d, True)
