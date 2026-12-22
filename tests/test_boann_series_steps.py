"""Sudden steps in a time series: two or more knots at one time (bc9.side_values).

- boann_series_step_helpers: the value on either side of a step, the line ACC draws over a batch, the
  sum of rain and melt, a rain depth and the degree-day melt all keep both sides of every step (a
  step in one series or both, three knots at one time, the first and the last knot).
- boann_series_step_rain_and_melt_volume: a rain block, a melt block and a temperature block with
  steps put their exact depth on a closed flat, with every solver that takes rain.
- boann_series_step_inflow_volume: the same for a point inflow with every solver.
- boann_series_step_water_level: a water-level edge that steps up holds the old level until then.
- boann_series_step_gate: a gate that opens or shuts in one step, or whose series has knots the run
  would otherwise not land on, does so at that time; the knots at one time keep their order.
- boann_series_step_nit_keeps_its_log_rows: no .mass row is lost after a step that lands on a knot.
- boann_series_step_restart: a restart file written on a step resumes byte for byte."""
import filecmp
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import bc9, cli, fvdeck, losses
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_subfv as es
from boann.hydro import structure as stc
from boann.hydro.cases import valley_deck
from boann.hydro.culvert_cases import _asc
import test_boann_structure as tst
from common import need_cpu_build

RUN = dict(tst.RUN, accq=lambda p: tst.eaq.run_par(p, backend="cpu", log=tst._quiet),
           fvq=lambda p: tst.efq.run_par(p, backend="cpu", log=tst._quiet),
           subfv=lambda p: es.run_par(p, backend="cpu", log=tst._quiet))
EXACT = ("acc", "accq", "nit")            # float64, every series read as its exact integral
DX = 10.0


def _series(knots, unit="seconds"):
    return "{} {}\n".format(len(knots), unit) + "".join("{!r} {!r}\n".format(v, t)
                                                        for t, v in knots)


def _box(d, sim, files, extra=(), h0=0.0, n=8, massint=None):
    """A closed flat n x n box; files {name: text}. Returns the .par."""
    z = np.zeros((n, n))
    _asc(os.path.join(d, "dem.asc"), z, DX)
    _asc(os.path.join(d, "start.asc"), z + h0, DX)
    for name, text in files.items():
        with open(os.path.join(d, name), "w") as f:
            f.write(text)
    path = os.path.join(d, "run.par")
    with open(path, "w") as f:
        f.write("\n".join(["DEMfile dem.asc", "startfile start.asc", "sim_time {!r}".format(sim),
                           "saveint {!r}".format(10 * sim), "massint {!r}".format(massint or sim),
                           "initial_tstep 7", "fpfric 0.04", "dirroot res", "resroot run"]
                          + list(extra)) + "\n")
    return path


def _mass(d):
    with open(os.path.join(d, "res", "run.mass")) as f:
        return np.array([[float(v) for v in ln.split()] for ln in f.readlines()[1:]])


def _volume(engine, *a, **k):
    d = tempfile.mkdtemp(prefix="ser_")
    try:
        RUN[engine](_box(d, *a, **k))
        return float(_mass(d)[-1][5])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _integral(knots, t1):
    """The exact integral of a series from 0 to t1 (its knots include 0 and t1)."""
    t, v = np.array(knots, float).T
    on = t[1:] <= t1
    return float(np.sum((0.5 * (v[1:] + v[:-1]) * np.diff(t))[on]))


def _close(engine, got, want, where):
    tol = 1e-6 if engine in EXACT else 1e-4       # float32 sums; 6e-4 m3: the .mass print
    assert abs(got - want) <= tol * want + 6e-4, (where, engine, got, want)


def test_boann_series_step_helpers():
    t, v = [0.0, 0.0, 5.0, 5.0, 5.0, 9.0, 9.0], [1.0, 2.0, 2.0, 7.0, 4.0, 4.0, 0.0]
    s = bc9.Series("s", t, v)
    assert s.ends(0.0, 5.0) == (2.0, 2.0) and s.ends(5.0, 9.0) == (4.0, 4.0)
    assert s.ends(9.0, 12.0) == (0.0, 0.0) and s.ends(1.0, 3.0) == (2.0, 2.0)
    # a run that stands a rounding error from the step's time, as two files' units may leave it
    e = 2e-13
    assert s.ends(5.0 - e, 9.0 + e) == (4.0, 4.0) and s.ends(5.0 + e, 9.0 - e) == (4.0, 4.0)
    assert e9._Series(bc9.Series("r", [0, 10, 10, 20], [0, 5, 1, 1])).line(0.0, 10.0) == (0.0, 0.5)
    # no step: np.interp to the bit
    x = np.linspace(-1.0, 11.0, 97)
    ts, vs = np.array([0.0, 0.3, 7.7, 10.0]), np.array([0.1, 3.3, 0.7, 2.9])
    for right in (False, True):
        assert np.array_equal(bc9.side_values(x, ts, vs, right), np.interp(x, ts, vs))
        assert np.array_equal(bc9.side_values(ts, ts, vs, right), vs)

    # the sum of two series against the sum of their exact integrals, both ways round
    flat = (np.array([0.0, 20.0]), np.array([0.0, 0.0]))
    a = (np.array([0.0, 0.0, 4.0, 4.0, 10.0, 10.0]), np.array([9.0, 1.0, 1.0, 3.0, 3.0, 0.0]))
    b = (np.array([4.0, 4.0, 4.0, 6.0, 6.0, 12.0, 12.0]), np.array([2.0, 8, 5, 5, 0, 0, 1.0]))
    for p, q in ((a, flat), (flat, a), (b, flat), (a, b), (b, a)):
        g = losses.add_series(p, q)
        assert np.all(np.diff(g[0]) >= 0.0)
        for t0, t1 in ((0, 4), (4, 6), (6, 10), (0, 10), (3, 11), (10, 20), (0, 20)):
            want = losses.rain_depth(p[0], p[1], t0, t1) + losses.rain_depth(q[0], q[1], t0, t1)
            assert abs(losses.rain_depth(g[0], g[1], t0, t1) - want) < 1e-12, (t0, t1)
    # rain_depth itself: 1 x 4 + 3 x 6, held at 0 after; its pieces add up
    assert losses.rain_depth(a[0], a[1], 0.0, 20.0) == 22.0
    assert losses.rain_depth(a[0], a[1], 0.0, 4.0) == 4.0
    assert losses.rain_depth(a[0], a[1], 3.0, 5.0) == 4.0
    assert losses.rain_depth(b[0], b[1], 0.0, 20.0) == 2.0 * 4 + 5.0 * 2 + 1.0 * 8
    # a series with no step on the union of the knots: as before
    g = losses.add_series((np.array([0.0, 10.0]), np.array([0.0, 5.0])),
                          (np.array([0.0, 4.0]), np.array([1.0, 1.0])))
    assert np.array_equal(g[0], [0.0, 4.0, 10.0]) and np.array_equal(g[1], [1.0, 3.0, 6.0])
    # degree-day melt of a temperature that jumps over the base and back
    tt, m = losses.degree_day_melt([0, 100, 100, 300, 300, 400], [-5, -5, 5, 5, -5, -5], 86.4, 0.0)
    assert abs(losses.rain_depth(tt, m, 0.0, 400.0) - 5 * 86.4e-3 / 86400.0 * 200.0) < 1e-15

    # the FV kernels' knots: one just before the step, one on it; none added without a step
    plain = ("p", [0.0, 1.0], [2.0, 3.0])
    out, at = fvdeck.step_knots([plain, ("s", t, v)])
    assert out[0] == plain and list(at) == [5.0, 9.0]
    assert list(out[1][2]) == [2.0, 2.0, 4.0, 4.0, 0.0]
    assert out[1][1][1] < 5.0 == out[1][1][2] and out[1][1][1] > 4.999
    late, _at = fvdeck.step_knots([("s", t, v)], late=True)
    assert 5.0 < late[0][1][1] < late[0][1][2] < 5.001
    assert fvdeck.next_step(at, 0.0) == 5.0 and fvdeck.next_step(at, 5.0) == 9.0
    assert fvdeck.next_step(at, 9.0) == float("inf")


# Mostly not on a multiple of the 7 s solver step. Level between the steps: the FV solvers read a
# series once a solver step, so a ramp is first-order in it (not what is tested here), and end the run on the first one past sim_time,
# hence the step to 0 there.
RAIN = {  # mm/h
    "first": [(0, 60.0), (900, 60.0), (900, 0.0), (1800, 0.0)],
    "last": [(0, 0.0), (1111, 0.0), (1111, 60.0), (1800, 60.0), (1800, 0.0)],
    "start": [(0, 0.0), (0, 60.0), (500, 60.0), (500, 10.0), (500, 30.0), (1800, 30.0),
              (1800, 0.0)]}


def test_boann_series_step_rain_and_melt_volume():
    need_cpu_build()
    area = (8 * DX) ** 2
    zero = "c\n" + _series([(0, 0.0), (1800, 0.0)])
    for engine in ("acc", "accq", "nit", "fv1", "fvq", "fv2", "dg2"):
        for k, knots in RAIN.items():
            want = _integral(knots, 1800.0) / 3.6e6 * area
            text = "c\n" + _series(knots)
            _close(engine, _volume(engine, 1800.0, {"r": text}, ["rainfall r"]), want, k)
            if engine in ("fv2", "dg2", "fvq") and k != "start":
                continue                                   # the sum is the same code
            _close(engine, _volume(engine, 1800.0, {"r": text, "m": zero},
                                   ["rainfall r", "snowmelt m"]), want, k + " + no melt")
            _close(engine, _volume(engine, 1800.0, {"r": zero, "m": text},
                                   ["rainfall r", "snowmelt m"]), want, k + " as melt")
    # a step of both at one time, and a cold spell that ends in one step (24 mm/deg C/day)
    a, b = RAIN["first"], [(0, 20.0), (900, 20.0), (900, 50.0), (1800, 50.0), (1800, 0.0)]
    want = (_integral(a, 1800.0) + _integral(b, 1800.0)) / 3.6e6 * area
    temp = [(0, -4.0), (900, -4.0), (900, 6.0), (1800, 6.0), (1800, -4.0)]
    for engine in ("acc", "nit", "fv1"):
        _close(engine, _volume(engine, 1800.0, {"r": "c\n" + _series(a), "m": "c\n" + _series(b)},
                               ["rainfall r", "snowmelt m"]), want, "both")
        _close(engine, _volume(engine, 1800.0, {"r": zero, "t": "c\n" + _series(temp)},
                               ["rainfall r", "snow_tempfile t", "snow_ddf 240"]),
               0.240 * 6.0 / 86400.0 * 900.0 * area, "temperature")


def test_boann_series_step_loss_intervals():
    """The curve number sees the rain that falls: steps inside and on the loss intervals."""
    need_cpu_build()
    knots = [(0, 0.0), (610, 0.0), (610, 80.0), (1200, 80.0), (1200, 0.0), (1800, 0.0)]
    P = _integral(knots, 1800.0) / 3.6e6
    S = (1000.0 / 90.0 - 10.0) * 0.0254
    want = float(losses.scs_q(P, 0.2 * S, S)) * (8 * DX) ** 2
    for engine in ("acc", "nit", "fv1"):
        got = _volume(engine, 1800.0, {"r": "c\n" + _series(knots)},
                      ["rainfall r", "losses scs", "cn 90"])
        assert abs(got - want) < 0.01 * want, (engine, got, want)


INFLOW = {  # m2/s; the step at 301 s comes just after a mass row
    "block": [(0, 0.0), (301, 0.0), (301, 0.5), (900, 0.5), (900, 0.0), (1500, 0.0)],
    "start": [(0, 0.0), (0, 0.5), (600, 0.5), (600, 0.9), (600, 0.2), (1500, 0.2), (1500, 0.0)]}


def test_boann_series_step_inflow_volume():
    need_cpu_build()
    bci = "P 35 35 QVAR q\nP 45 35 QVAR w\n"
    for engine in ("acc", "accq", "nit", "fv1", "fvq", "fv2", "dg2", "subfv"):
        for k, knots in INFLOW.items():
            want = (_integral(knots, 1500.0) + 0.1 * 1500.0) * DX
            bdy = "c\nq\n" + _series(knots) + "w\n" + _series(
                [(0, 0.1), (1500, 0.1), (1500, 0.0)])
            got = _volume(engine, 1500.0, {"b": bci, "s": bdy},
                          ["bcifile b", "bdyfile s"], h0=0.2, massint=300.0) - 0.2 * 6400.0
            _close(engine, got, want, k)
    # one time named in hours and in seconds: 0.07 h is 252.00000000000003 s. The run stops at the
    # knot at 252 s and takes the step there with it, rather than ramp over the time that follows
    knots = [(0, 0.5), (0.07, 0.5), (0.07, 0.0), (0.6, 0.0)]
    bdy = "c\nq\n" + _series(knots, "hours") + "w\n" + _series(
        [(0, 0.1), (252, 0.1), (2160, 0.1), (2160, 0.0)])
    for engine in ("acc", "nit", "fv1"):
        got = _volume(engine, 2160.0, {"b": bci, "s": bdy}, ["bcifile b", "bdyfile s"])
        _close(engine, got, (0.5 * 252 + 0.1 * 2160) * DX, "hours")


def test_boann_series_step_water_level():
    """Water 1 m deep at rest against a level edge at 1 m that steps to 1.5 m at 700 s: still
    until then, and rising from the next step on."""
    need_cpu_build()
    bdy = "c\nw\n" + _series([(0, 1.0), (700, 1.0), (700, 1.5), (1400, 1.5)])
    for engine in ("acc", "accq", "nit", "fv1", "fv2", "dg2"):
        d = tempfile.mkdtemp(prefix="ser_")
        try:
            RUN[engine](_box(d, 1400.0, {"b": "E 0 80 HVAR w\n", "s": bdy},
                             ["bcifile b", "bdyfile s"], h0=1.0, massint=50.0))
            m = _mass(d)
            v0 = 6400.0
            before, after = m[m[:, 0] <= 700.0], m[m[:, 0] > 700.0]
            assert len(before) >= 14 and np.abs(before[:, 5] - v0).max() < 1e-4 * v0, (engine, before)
            assert after[0][0] <= 760.0 and after[0][5] > 1.1 * v0, (engine, after[0])
            assert abs(after[-1][5] - 1.5 * v0) < 0.15 * v0, (engine, after[-1])  # it still sloshes
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_series_step_gate():
    need_cpu_build()
    s = stc.Structure("g", "gate", [[0.0, 0.0], [0.0, 1.0]],
                      props={"sill": 0.0, "opening": [[1, 2.0], [0, 2.0], [1, 0.0], [2, 0.0]]})
    assert list(s.opening.vs) == [2.0, 2.0, 0.0, 0.0]        # shuts at 1 h, as written
    assert s.opening.ends(0.0, 3600.0) == (2.0, 2.0) and s.opening.ends(3600.0, 7200.0) == (0, 0)
    # shut to 600 s: in one step, or over 1 s
    z = np.zeros((4, 60))
    for engine in ("acc", "nit", "fv1", "fv2", "dg2", "subfv"):
        for op in ([[0, 0], [1 / 6, 0], [1 / 6, 0.3], [1, 0.3]],
                   [[0, 0], [1 / 6, 0], [601 / 3600, 0.3], [1, 0.3]]):
            d = tempfile.mkdtemp(prefix="ser_")
            try:
                par = tst._channel(d, [({"type": "gate", "name": "g1", "sill": 0.0, "opening": op},
                                        [[61.0, -5.0], [61.0, 13.0]])], 0.2, z, W=8.0, sim=900.0)
                RUN[engine](par)
                with open(os.path.join(d, "res", "run.structure")) as f:
                    k = f.readline().split().index("g1_Q")
                    v = np.array([[float(x) for x in ln.split()] for ln in f])
                shut = v[v[:, 0] <= 600.0, k]
                assert len(shut) >= 9 and np.abs(shut).max() == 0.0, (engine, op, shut)
                assert v[v[:, 0] > 602.0, k].min() > 0.2, (engine, op, v[:, k])
            finally:
                shutil.rmtree(d, ignore_errors=True)


def test_boann_series_step_written_over_a_second():
    """A step whose two knots lie a second apart, not at one time: a solver step across them read
    the old rate for all of it, 3 % of an hour's rain with initial_tstep 60."""
    need_cpu_build()
    knots = [(0.0, 0.0), (1800.0, 0.0), (1801.0, 60.0), (3600.0, 60.0), (3600.0, 0.0),
             (3700.0, 0.0)]
    want = 60.0 / 3.6e6 * (0.5 + 1799.0) * 6400.0
    for engine in ("acc", "nit", "fv1", "fvq", "fv2", "dg2"):
        extra = ["rainfall r.rain", "initial_tstep 60"] + (["subgrid 2"] if engine == "nit" else [])
        got = _volume(engine, 3700.0, {"r.rain": "rain\n" + _series(knots)}, extra)
        assert abs(got - want) < 1.5e-3 * want, (engine, got, want)
    out, at = fvdeck.step_knots([("s", [0.0, 100.0, 101.0, 200.0], [0.0, 0.0, 1.0, 2.0])], gap=10.0)
    assert list(at) == [100.0, 101.0] and list(out[0][1]) == [0.0, 100.0, 101.0, 200.0]
    assert list(fvdeck.step_knots([("s", [0.0, 5.0, 9.0], [1.0, 1.0, 1.0])], gap=10.0)[1]) == []


def test_boann_series_step_subfv_lands_on_a_gate_step():
    """Off the mass rows too, which its solver steps end on anyway."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="ser_")
    try:
        op = [[0, 0], [617 / 3600, 0], [617 / 3600, 0.3], [1, 0.3]]
        par = tst._channel(d, [({"type": "gate", "name": "g1", "sill": 0.0, "opening": op},
                                [[61.0, -5.0], [61.0, 13.0]])], 0.2, np.zeros((4, 60)), W=8.0,
                           sim=900.0)
        ends, real = [], es.Engine.batch

        def batch(self, t, *a, **k):
            ends.append(t)
            return real(self, t, *a, **k)
        es.Engine.batch = batch
        try:
            RUN["subfv"](par)
        finally:
            es.Engine.batch = real
        assert min(abs(t - 617.0) for t in ends) < 1e-6, ends
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_series_step_nit_keeps_its_log_rows():
    """NIT writes a log row on the first step end past each massint. The short step that lands on
    a knot (or a snapshot) once set the length of the next batch, which ran past the rows due
    after it: the peak behind a gate opened at 600 s was in no row."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="ser_")
    try:
        op = [[0, 0], [1 / 6, 0], [1 / 6, 0.3], [1, 0.3]]
        RUN["nit"](tst._channel(d, [({"type": "gate", "name": "g1", "sill": 0.0, "opening": op},
                                     [[61.0, -5.0], [61.0, 13.0]])], 0.2, np.zeros((4, 60)),
                                W=8.0, sim=900.0, extra=["saveint 250"]))
        t = _mass(d)[:, 0]
        due = np.arange(1, 16) * 60.0
        assert len(t) == 15 and np.all(t >= due - 1e-3) and np.all(t - due < 5.0), t
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_series_step_restart():
    """A checkpoint on the very time of a step of the rain and of the inflow: the resumed run is
    the uninterrupted one."""
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="ser_")
    try:
        for solver in ("acc", "fv", "fv2", "dg2", "nit"):
            res = {}
            for w in ("a", "b"):
                par = valley_deck(os.path.join(tmp, solver, w), sim_s=2400.0, extra=[
                    "saveint 1200", "rainfall r"] + (["restartint 1200"] if w == "b" else []))
                p = os.path.dirname(par)
                with open(os.path.join(p, "r"), "w") as f:
                    f.write("c\n" + _series([(0, 5.0), (1200, 5.0), (1200, 90.0), (1200, 40.0),
                                             (2400, 40.0)]))
                with open(os.path.join(p, "run.bdy")) as f:
                    name = f.read().splitlines()[1]
                with open(os.path.join(p, "run.bdy"), "w") as f:
                    f.write("c\n{}\n".format(name) + _series(
                        [(0, 1.0), (1200, 1.0), (1200, 4.0), (2400, 4.0)]))
                res[w] = os.path.join(p, "results")
                cli.run(par, solver=solver, backend="cpu", quiet=True, products="none")
            ck = os.path.join(res["b"], "run.restart.npz")
            t = bytes(np.load(ck)["meta"]).decode()
            assert '"t": 1200.0' in t, (solver, t)
            names = [n for n in os.listdir(res["a"]) if not n.endswith("_run.json")]
            assert len(names) > 5
            keep = shutil.copy(ck, os.path.join(tmp, solver + ".npz"))
            for resumed in (False, True):
                if resumed:
                    for n in (n for n in names if not n.endswith(".wd")):
                        os.remove(os.path.join(res["b"], n))
                    cli.run(par, solver=solver, backend="cpu", quiet=True, products="none",
                            restart_from=keep)
                for n in names:
                    assert filecmp.cmp(os.path.join(res["a"], n), os.path.join(res["b"], n),
                                       shallow=False), (solver, resumed, n)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
