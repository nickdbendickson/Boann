"""ACC's idle cells on the CPU build against a build that leaves none out (Boann 17.1.4).

Most cells of a tile that runs are dry ground beside the water. Before the kernels of a step run,
the CPU build (cpu_kernels_acc9.cpp and its float32 twin) finds the cells at which all four cell
kernels would only write what is there already, and leaves them out of the step's dispatches
(a9_idle_cells). The claim is that no array differs by a bit.

- boann_acc9_idle_cells_give_the_full_builds_files_byte_for_byte: both builds of ACC, float64 and
  float32, are made twice: as shipped, and with MF_DRY_FULL defined and the dry-tile skip off, so
  that every kernel runs at every cell of the run window. Both must write the same files byte for
  byte and book the same volumes, on
    - a valley flood over dry ground with a NoData hole, a pond and open edges;
    - the same valley with a breakline, a gate, a bridge and a weir across it;
    - a box whose culvert fills its dry half;
    - a column of water let go on a steep, bumpy slope (cells wet, dry again, and overdrawn
      within a step);
    - the valley with a shower in the middle of the flood (no cell is idle while it rains, and
      few after it: the ground keeps a film);
    - a valley fed by a level held on its west edge and by point levels that rise above the bed
      and fall below it again (cells filled and emptied to exactly 0), with a one-cell pit of
      still water off to the side: no face of it moves, yet its depth sets the first steps.
- boann_acc9_idle_cells_are_most_of_what_a_valley_flood_calls: the shipped build does leave cells
  out, more than half of those it calls on the valley flood, and the full build none, so the
  comparison above is between two different paths.
- boann_acc9_idle_rule_cell_by_cell: the floods cannot reach every state the rule guards against
  (a discharge left on a face between two empty cells, a factor other than 1 at an empty cell, a
  zero with its sign bit set: a restart file or a later change could bring them). So the rule is
  also checked directly. Grids are filled at random with such states, the library marks one
  step's idle cells (a9_idle_selftest, no kernel runs), and the marks are compared with the rule
  worked out here in numpy: on both builds, on 1, 2, 3, 4 and 7 cores, on windows that touch the
  grid's edges and begin inside a tile. A dispatch then calls every thread of the marked tiles
  once except the idle cells, the faces past the window's last row and column included; and with
  rain in the step, no step to take, or an arrival, dry or speed depth below 0 (a depth of 0 would
  then count as water), no cell is left out.

That the files are the same on 1, 3 and 4 cores is test_boann_pcores.py.
"""
import ctypes
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import acc9_backend as ab
from boann.hydro import backends as be
from boann.hydro import culvert_cases as cc
from boann.hydro import engine_acc9 as e9
from boann.hydro.cases import valley_deck, write_asc
from common import Skip, need_cpu_build
from test_boann_dry_exit import _files, _lines, _rough

FULL = "-DMF_DRY_FULL=1"
SKIP = "DAMSAFETY_ACC9_SKIP"
BUILDS = (("float64", None, ab.ACC9_SPEC), ("float32", "single", ab.ACC9_GPU_SPEC))
STATS = ("steps", "injected_m3", "inflow_m3", "rain_m3", "outflow_m3", "final_volume_m3",
         "clipped_m3", "mass_error_m3")


def _shower(d):
    """valley_deck with 30 mm/h of rain from 500 s to 820 s of its 1500 s."""
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "run.rain"), "w", encoding="utf-8") as f:
        f.write("shower\n6 seconds\n0 0\n0 500\n30 520\n30 800\n0 820\n0 100000\n")
    return valley_deck(d, sim_s=1500.0, extra=("rainfall run.rain",))


def _levels(d, ny=30, nx=60, dx=10.0, sim=1200.0):
    """A dry valley: a level held on the west edge fills its head, the east edge is open, and two
    groups of point levels down the valley rise 0.7 m above the bed and fall below it again."""
    os.makedirs(d, exist_ok=True)
    x = np.arange(nx) * dx
    y = np.arange(ny) * dx
    xx, yy = np.meshgrid(x, y)
    z = (100.0 - 0.002 * xx + 0.0004 * (yy - y.mean()) ** 2 / 10.0 +
         0.05 * np.random.RandomState(3).rand(ny, nx))
    z[4, 45] -= 3.0                       # the pit: 2.5 m of water that no face can move
    h0 = np.zeros_like(z)
    h0[4, 45] = 2.5
    write_asc(os.path.join(d, "run.dem.asc"), z, 0.0, 0.0, dx)
    write_asc(os.path.join(d, "run.start"), h0, 0.0, 0.0, dx)
    mid = ny // 2
    pts = [(mid + dr, c) for c in (20, 21, 40) for dr in (-1, 0, 1)]
    with open(os.path.join(d, "run.bci"), "w", encoding="utf-8") as f:
        f.write("W 0 9999 HFIX 100.35\nE 0 9999 FREE\n")
        for r, c in pts:
            f.write("P {:g} {:g} HVAR lv\n".format((c + 0.5) * dx, (ny - r - 0.5) * dx))
    t = np.arange(0.0, sim + 60.0, 60.0)
    lv = 99.0 + 1.3 * np.clip(np.sin(np.pi * t / (0.6 * sim)), 0.0, None)
    with open(os.path.join(d, "run.bdy"), "w", encoding="utf-8") as f:
        f.write("levels\nlv\n{} seconds\n".format(len(t)))
        f.write("".join("{:.6f} {:g}\n".format(v, s) for v, s in zip(lv, t)))
    with open(os.path.join(d, "run.par"), "w", encoding="utf-8") as f:
        f.write("\n".join(["DEMfile run.dem.asc", "resroot run", "dirroot results",
                           "sim_time {:.1f}".format(sim), "initial_tstep 10.0", "massint 60.0",
                           "saveint {:.1f}".format(sim / 2.0), "fpfric 0.05", "bcifile run.bci",
                           "bdyfile run.bdy", "startfile run.start", "acceleration"]) + "\n")
    return os.path.join(d, "run.par")


DECKS = (("valley", lambda d: valley_deck(d, sim_s=1500.0)),
         ("lines", _lines),
         ("culvert", lambda d: cc.u2_box(d, dx=1.0, sim=300.0)),
         ("rough", _rough),
         ("shower", _shower),
         ("levels", _levels))


def _stat(spec):
    """(cells called in steps that asked for their idle cells, cells left out) of spec's library as
    be.CPU_FLAGS build it, since it was loaded."""
    lib = ctypes.CDLL(be.build_cpu_library(spec))
    if not hasattr(lib, "a9_idle_stat"):
        raise Skip("this CPU library has no a9_idle_stat")
    lib.a9_idle_stat.argtypes = [ctypes.c_int]
    lib.a9_idle_stat.restype = ctypes.c_longlong
    return int(lib.a9_idle_stat(0)), int(lib.a9_idle_stat(1))


def _with_skip(value, fn):
    """fn() with ACC's dry-tile skip switch at value (None: unset, as shipped)."""
    keep = os.environ.get(SKIP)
    try:
        os.environ.pop(SKIP, None)
        if value is not None:
            os.environ[SKIP] = value
        return fn()
    finally:
        os.environ.pop(SKIP, None)
        if keep is not None:
            os.environ[SKIP] = keep


def _all_runs(d, tag):
    """Every deck on both builds of ACC under the current be.CPU_FLAGS."""
    got = {}
    for deck, mk in DECKS:
        for name, prec, _spec in BUILDS:
            par = mk(os.path.join(d, "{}_{}_{}".format(tag, deck, name)))
            st = e9.run_par(par, backend="cpu", precision=prec)
            got[deck, name] = _files(par), {k: st[k] for k in STATS}
    return got


def _need_compiler():
    need_cpu_build()
    if not be.find_compiler():
        raise Skip("no C++ compiler to build ACC without its idle cells")


def test_boann_acc9_idle_cells_give_the_full_builds_files_byte_for_byte():
    _need_compiler()
    d = tempfile.mkdtemp(prefix="boann_acc9_idle_")
    keep = be.CPU_FLAGS
    try:
        fast = _with_skip(None, lambda: _all_runs(d, "fast"))
        shipped = {spec.name: be.build_cpu_library(spec) for _n, _p, spec in BUILDS}
        be.CPU_FLAGS = keep + (FULL,)       # in the library's name, so a build of its own
        for _n, _p, spec in BUILDS:
            path = be.build_cpu_library(spec)
            assert path != shipped[spec.name], (spec.name, path)
            assert FULL in be.cpu_build_command(spec, "c++", path), spec.name
        full = _with_skip("0", lambda: _all_runs(d, "full"))
    finally:
        be.CPU_FLAGS = keep
        shutil.rmtree(d, True)
    assert sorted(fast) == sorted(full) and len(fast) == len(DECKS) * len(BUILDS)
    for key in sorted(fast):
        fa, sa = fast[key]
        fb, sb = full[key]
        assert sa["final_volume_m3"] > 0.0 and len(fa) >= 7, (key, sa, sorted(fa))
        assert sorted(fa) == sorted(fb), (key, sorted(set(fa) ^ set(fb)))
        for n in sorted(fa):
            assert fa[n] == fb[n], "{} on the {} deck: {} is not the full build's".format(
                key[1], key[0], n)
        assert sa == sb, (key, sa, sb)


def test_boann_acc9_idle_cells_are_most_of_what_a_valley_flood_calls():
    _need_compiler()
    d = tempfile.mkdtemp(prefix="boann_acc9_idle_")
    keep = be.CPU_FLAGS
    try:
        for name, prec, spec in BUILDS:
            asked0, idle0 = _stat(spec)
            par = valley_deck(os.path.join(d, "fast_" + name), sim_s=1500.0)
            st = _with_skip(None, lambda: e9.run_par(par, backend="cpu", precision=prec))
            asked, idle = _stat(spec)
            asked, idle = asked - asked0, idle - idle0
            assert st["steps"] > 100 and asked > 100 * st["steps"], (name, st["steps"], asked)
            assert 0.5 * asked < idle < asked, (name, asked, idle)
        be.CPU_FLAGS = keep + (FULL,)
        for name, prec, spec in BUILDS:
            par = valley_deck(os.path.join(d, "full_" + name), sim_s=1500.0)
            st = _with_skip(None, lambda: e9.run_par(par, backend="cpu", precision=prec))
            assert st["steps"] > 100 and _stat(spec) == (0, 0), (name, _stat(spec))
    finally:
        be.CPU_FLAGS = keep
        shutil.rmtree(d, True)


def _bits0(a):
    """True where a holds +0 itself."""
    return a.view(np.uint64 if a.dtype == np.float64 else np.uint32) == 0


def _rule(a, ny, nx):
    """The cells with nothing to do, worked out here on its own: (ny, nx) booleans."""
    cells = ny * nx
    h = _bits0(a["h"][:cells]).reshape(ny, nx)
    qxn, qx = (_bits0(a[k]).reshape(ny, nx + 1) for k in ("qxn", "qx"))
    qyn, qy = (_bits0(a[k]).reshape(ny + 1, nx) for k in ("qyn", "qy"))
    ok = a["ok"][:cells].reshape(ny, nx)
    idle = np.zeros((ny, nx), bool)
    idle[1:-1, 1:-1] = (
        h[1:-1, 1:-1] & h[1:-1, :-2] & h[1:-1, 2:] & h[:-2, 1:-1] & h[2:, 1:-1] &
        qxn[1:-1, 1:nx - 1] & qxn[1:-1, 2:nx] & qyn[1:ny - 1, 1:-1] & qyn[2:ny, 1:-1] &
        qx[1:-1, 1:nx - 1] & qy[1:ny - 1, 1:-1] &
        (a["fac"][:cells].reshape(ny, nx)[1:-1, 1:-1] == 1.0) &
        ((ok[1:-1, 1:-1] & (ab.OK_QVAR | ab.OK_LEVEL)) == 0))
    if a["h"].dtype == np.float32:
        idle[1:-1, 1:-1] &= _bits0(a["inq"][cells:2 * cells]).reshape(ny, nx)[1:-1, 1:-1]
    return idle


def _sprinkle(rng, a, share, values):
    k = rng.random_sample(a.shape) < share
    a[k] = rng.choice(np.asarray(values, a.dtype), size=int(k.sum()))


def _random_state(rng, a, ny, nx):
    """Grids as a step may find them, and as none should: water, zeros of either sign, discharges
    left on faces, factors other than 1, sources, levels, NoData, bridge and crest bits."""
    cells = ny * nx
    for k in ("h", "qx", "qy", "qxn", "qyn", "inq"):
        a[k][:] = 0.0
    a["fac"][:] = 1.0
    a["ok"][:] = ab.OK_VALID
    _sprinkle(rng, a["h"], 0.04, (0.3, 1.0e-7, 2.0e-30))
    _sprinkle(rng, a["h"], 0.01, (-0.0,))
    for k in ("qx", "qy", "qxn", "qyn"):
        _sprinkle(rng, a[k], 0.008, (0.01, -0.02, 3.0e-30))
        _sprinkle(rng, a[k], 0.004, (-0.0,))
    _sprinkle(rng, a["fac"], 0.01, (0.5, 0.0))
    _sprinkle(rng, a["ok"], 0.02, (ab.OK_VALID | ab.OK_QVAR, ab.OK_VALID | ab.OK_LEVEL))
    _sprinkle(rng, a["ok"], 0.02, (0,))
    _sprinkle(rng, a["ok"], 0.10, (ab.OK_VALID | 8, ab.OK_VALID | 16, ab.OK_VALID | 32 | 64))
    if a["h"].dtype == np.float32:
        _sprinkle(rng, a["inq"][cells:], 0.01, (1.0e-9, -1.0e-9))
        _sprinkle(rng, a["inq"][cells:], 0.005, (-0.0,))
    _sprinkle(rng, a["inq"][:cells], 0.01, (2.0,))      # a point inflow alone does not wake a cell: ok does


def test_boann_acc9_idle_rule_cell_by_cell():
    _need_compiler()
    ny, nx = 43, 61
    nr, nc = (ny >> ab.TSH) + 1, (nx >> ab.TSH) + 1
    windows = ((0, 0, ny, nx), (0, 0, 17, 24), (3, 5, 30, 41), (8, 16, 35, 45), (20, 37, 23, 24),
               (1, 1, 41, 59), (12, 0, 9, 61))
    checked = 0
    for name, prec, spec in BUILDS:
        bk = ab.make("cpu", prec=prec or "double")
        lib = bk.inner.lib
        if not hasattr(lib, "a9_idle_selftest"):
            raise Skip("this CPU library has no a9_idle_selftest")
        lib.a9_idle_selftest.argtypes = [ctypes.c_void_p, ctypes.POINTER(spec.params_cls),
                                         ctypes.POINTER(ctypes.c_uint8),
                                         ctypes.POINTER(ctypes.c_uint32)]
        lib.a9_idle_selftest.restype = ctypes.c_longlong
        a = bk.allocate(ab.layout(ny, nx, 0, 0, bk.real))
        assert a["h"].dtype == (np.float64 if prec is None else np.float32), (name, a["h"].dtype)
        rng = np.random.RandomState(20261231)
        was = int(lib.mf_threads(0))
        try:
            for r0, c0, wr, wc in windows:
                for share in (0.35, 1.0):
                    _random_state(rng, a, ny, nx)
                    marks = (rng.random_sample((nr, nc)) < share).astype(np.uint32)
                    a["tile"][:] = 0
                    a["tile"][nr * nc:2 * nr * nc] = (marks * rng.randint(1, 4, marks.shape)).ravel()
                    a["st"][:] = 0.0
                    a["st"][ab.S_DT] = 1.5
                    p = bk.params()
                    p.nx, p.ny, p.r0, p.c0, p.wr, p.wc = nx, ny, r0, c0, wr, wc
                    p.dx, p.g, p.h_dry, p.h_vel, p.arr_depth = 10.0, 9.81, 0.001, 0.001, 0.001
                    yy, xx = np.mgrid[0:wr + 1, 0:wc + 1]
                    allowed = marks[(r0 + yy) >> ab.TSH, (c0 + xx) >> ab.TSH] != 0
                    want = _rule(a, ny, nx)[r0:r0 + wr, c0:c0 + wc] & allowed[:wr, :wc]
                    assert share < 1.0 or 0.3 * wr * wc < want.sum() < 0.9 * wr * wc, (
                        name, want.sum(), wr * wc)

                    def ask(cores):
                        lib.mf_threads(cores)
                        idle = np.full(wr * wc, 7, np.uint8)
                        calls = np.zeros((wr + 1) * (wc + 1), np.uint32)
                        n = int(lib.a9_idle_selftest(
                            bk.inner._ptrs, ctypes.byref(p),
                            idle.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                            calls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))))
                        return n, idle.reshape(wr, wc), calls.reshape(wr + 1, wc + 1)

                    for cores in (1, 2, 3, 4, 7):
                        n, idle, calls = ask(cores)
                        why = (name, (r0, c0, wr, wc), share, cores)
                        assert np.array_equal(idle == 2, ~allowed[:wr, :wc]), why
                        bad = np.argwhere((idle == 1) != want)
                        assert bad.size == 0, (why, "cell (row, column) of the window", bad[:5].tolist())
                        called = allowed.astype(np.uint32)
                        called[:wr, :wc] -= want.astype(np.uint32)
                        assert np.array_equal(calls, called), why
                        assert n == int(want.sum()), (why, n, int(want.sum()))
                        checked += 1
                    # a step that may leave no cell out: rain, no step, the t = 0 sample's mode, or
                    # a depth of 0 that passes for water (arrival, dry or speed depth below 0)
                    for word, field, value in ((ab.S_RDEPTH, None, 1.0e-9), (ab.S_RDEPTH, None, -1.0e-9),
                                               (ab.S_DT, None, 0.0), (None, "mode", 2),
                                               (None, "arr_depth", -0.001), (None, "h_dry", -0.001),
                                               (None, "h_vel", -0.001)):
                        keep = a["st"][word] if field is None else getattr(p, field)
                        if field is None:
                            a["st"][word] = value
                        else:
                            setattr(p, field, value)
                        n, idle, calls = ask(3)
                        assert n == -1 and np.all(idle == 2), (name, word, field, n)
                        assert np.array_equal(calls, allowed.astype(np.uint32)), (name, word, field)
                        if field is None:
                            a["st"][word] = keep
                        else:
                            setattr(p, field, keep)
        finally:
            lib.mf_threads(was)
            bk.close()
    assert checked == 2 * len(windows) * 2 * 5
