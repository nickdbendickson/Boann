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
- boann_series_step_nit_keeps_its_log_rows: no .mass row is lost after a step that lands on a knot,
  nor where every full step is split by one.
- boann_series_step_fine_series_is_no_step: a series that is fine throughout sets no step times: no
  inflow lost on a fine grid, no solver step per knot.
- boann_series_step_blocks_with_edges: blocks whose steps are written over a second keep their volume.
- boann_series_step_blocks_close_together: steps every few ms on a fine grid lose no time or water.
- boann_series_step_time_passed_over: the water due in the time the kernels leave before an event.
- boann_series_step_coarse_reading_is_said: run.json's warning when a run took more than 1 % less
  or more than its series hold.
- boann_series_step_nit_batches: many knots fit in one of NIT's batches, and every log row is there.
- boann_series_step_nit_samples: NIT's products are sampled every sampleint, and move no result.
- boann_series_step_restart: a restart file written on a step resumes byte for byte."""
import filecmp
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import bc9, cli, fvdeck, losses, outputs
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


FV = ("fv1", "fvq", "fv2", "dg2")


def _stats(engine, *a, **k):
    """(a run's stats, its .mass rows)."""
    d = tempfile.mkdtemp(prefix="ser_")
    try:
        return RUN[engine](_box(d, *a, **k)), _mass(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _flume(engine, knots, sim, extra=(), more={}, **k):
    """A 16 cm square tank of 2 cm cells, 0.3 m deep: solver steps of about 5 ms."""
    global DX
    keep, DX = DX, 0.02
    try:
        return _stats(engine, sim, dict(more, b="P 0.07 0.07 QVAR q\n", s="c\nq\n" + _series(knots)),
                      ["bcifile b", "bdyfile s"] + list(extra), h0=0.3, **k)[0]
    finally:
        DX = keep


def _warned(st, words):
    return [w for w in outputs.manifest_warnings(st, 0.0, outputs.Crs(epsg=26914)) if words in w]


def test_boann_series_step_fine_series_is_no_step():
    """Every pair of knots closer than initial_tstep was a step time: a surge logged at 100 Hz lost
    up to 9 % of its inflow on a 2 cm grid, and rain every second set FV1's time step."""
    need_cpu_build()
    t = [round(0.01 * i, 2) for i in range(201)]
    surge = [(a, float(0.05 * np.sin(np.pi * a / 2.0) ** 2)) for a in t]
    for engine in FV:
        for knots in (surge, surge[::50]):
            st = _flume(engine, knots, 2.0)
            want = _integral(knots, 2.0) * 0.02
            assert abs(st["injected_m3"] - want) < 0.005 * want, (engine, st["injected_m3"], want)
            assert st["skipped_s"] < 0.003 and not _warned(st, "passed over"), (engine, st)
    rain = "c\n" + _series([(a, 30.0 + a % 2) for a in range(1801)])
    for engine in FV:
        st, _m = _stats(engine, 1800.0, {"r": rain}, ["rainfall r"], massint=300.0)
        assert st["batches"] <= 60, (engine, st["batches"])
    # only a jump that stands alone, short against what is around it; doubled knots always
    def at(ts, vs, gap=10.0):
        return list(fvdeck.step_knots([("s", ts, vs)], gap=gap)[1])
    assert at(t, [v for _t, v in surge]) == []
    assert at([0, 60, 120, 180], [0, 5, 0, 5], gap=61.0) == []
    assert at([0, 30, 31, 32, 90], [0, 0, 4, 9, 9]) == []
    assert at([0, 2, 60, 62, 120, 122], [1, 5, 5, 1, 1, 5]) == [2, 60, 62, 120, 122]
    assert at([0, 300, 301, 600, 601], [0, 0, 5, 5, 0], gap=400.0) == [300, 301, 600, 601]
    assert at([0, 1, 1, 2, 3], [0, 1, 3, 2, 0]) == [1]
    # blocks less their edges: 59 s of 60, 9 s of 10; blocks of 3 s are a fine series
    assert at([0, 59.9, 60, 119.9, 120], [0, 0, 4, 4, 9], gap=60.0) == [59.9, 60, 119.9, 120]
    assert at([0, 10, 11, 20, 21, 30], [1, 1, 5, 5, 2, 2]) == [10, 11, 20, 21]
    assert at([0, 30, 31, 60, 61, 90], [1, 1, 5, 5, 2, 2], gap=60.0) == [30, 31, 60, 61]
    assert at([0, 3, 3.1, 6, 6.1, 9], [1, 1, 5, 5, 2, 2]) == []


def test_boann_series_step_blocks_with_edges():
    """One-minute blocks written with an edge of 1 s: the 59 s left between two edges were too few
    with initial_tstep 60, and the run took up to 5 % less rain."""
    need_cpu_build()
    v = [12.0, 80.0, 35.0, 60.0, 5.0, 90.0, 20.0, 0.0]
    for block, dt0 in ((60.0, 60), (30.0, 30), (10.0, 10)):
        knots = [(0.0, v[0])]
        for i in range(1, len(v)):
            knots += [(block * i, v[i - 1]), (block * i + 1.0, v[i])]
        knots.append((1800.0, 0.0))
        for engine in FV:
            st, _m = _stats(engine, 1800.0, {"r": "c\n" + _series(knots)},
                            ["rainfall r", "initial_tstep {}".format(dt0)])
            took, exact, _size = st["series_m3"]["rain"]
            assert abs(took - exact) < 0.006 * exact, (engine, block, took, exact)


def test_boann_series_step_blocks_close_together():
    """Two knots at one time are a step however close the next one is. The kernels start no solver
    step in the last 1 ms before a batch's end: blocks of 10 ms lost 3 %, blocks under 1 ms all."""
    need_cpu_build()
    for engine in FV + ("subfv",):
        for G in (0.01, 0.0008):
            n = int(round(0.4 / G))
            knots = [(round((i + j) * G, 6), 0.02 + 0.05 * (i % 2)) for i in range(n) for j in (0, 1)]
            knots += [(knots[-1][0], 0.0), (0.6, 0.0)]
            st = _flume(engine, knots, 0.6, massint=0.07)
            want = _integral(knots, 0.6) * 0.02
            assert abs(st["injected_m3"] - want) < 1e-4 * want, (engine, G, st["injected_m3"], want)
            assert abs(st["mass_error_m3"]) < 1e-7, (engine, G, st["mass_error_m3"])


def test_boann_series_step_time_passed_over():
    """The time left unrun before an event, the water due in it and the word that names the event:
    judged by the run's share alone, a surge of a second in a day's run could lose any part unseen."""
    need_cpu_build()
    for engine in FV:
        st = _flume(engine, [(0.0, 0.05), (9.0, 0.05)], 1.5, massint=0.03)
        want = 0.05 * 0.02 * st["sim_time_s"]
        assert st["skipped_s"] > 0.002 and st["skipped_at"] == ["massint"], (engine, st)
        lost = want - st["injected_m3"]
        assert abs(st["skipped_m3"] - lost) < 1e-3 * lost + 1e-8, (engine, st["skipped_m3"], lost)
        assert abs(st["skipped_share"] * want - lost) < 0.05 * lost, (engine, st["skipped_share"])
        assert "massint" in _warned(st, "passed over")[0], engine
    # sub-grid FV ends a solver step on every event: nothing is passed over
    st = _flume("subfv", [(0.0, 0.05), (9.0, 0.05)], 1.5, massint=0.03)
    assert st["skipped_s"] < 1e-5 and not _warned(st, "passed over"), st["skipped_s"]
    assert abs(st["injected_m3"] - 0.05 * 0.02 * 1.5) < 1e-8, st["injected_m3"]
    # the other two events
    breach = {"version": 1, "cells": [[3, 3, -0.01], [3, 4, 0.01]], "start_s": 0.03, "update_s": 0.03,
              "formation_s": 1.0, "invert_start_m": 0.0, "invert_final_m": -0.05, "side_slope_h": 0.0,
              "bottom_width_final_m": 0.04, "crest_m": 0.0}
    for word, name, text, extra in (
            ("lossint", "r", "c\n" + _series([(0, 90.0), (9, 90.0)]),
             ["rainfall r", "losses scs", "cn 80", "lossint 0.03"]),
            ("update_s", "br.json", json.dumps(breach), ["breachfile br.json"])):
        for engine in FV:
            st = _flume(engine, [(0.0, 0.05), (9.0, 0.05)], 1.0, extra, more={name: text})
            assert st["skipped_at"][0] == word, (engine, word, st["skipped_at"])
    long = {"skipped_s": 0.02, "sim_time_s": 86400.0, "skipped_m3": 0.5, "injected_m3": 30.0,
            "skipped_at": ["saveint", "massint"]}
    assert "saveint and massint" in _warned(dict(long, skipped_share=0.016), "passed over")[0]
    assert not _warned(dict(long, skipped_share=0.0005), "passed over")


def test_boann_series_step_coarse_reading_is_said():
    need_cpu_build()
    rain = [(60.0 * i, 120.0 if 10 <= i < 20 else 0.0) for i in range(41)]
    files = {"r": "c\n" + _series(rain)}
    for engine in FV:
        for dt0 in (60, 10):
            st, _m = _stats(engine, 2400.0, files, ["rainfall r", "initial_tstep {}".format(dt0)])
            took, exact, _size = st["series_m3"]["rain"]
            assert abs(exact - _integral(rain, 2400.0) / 3.6e6 * 6400.0) < 1e-9 * exact
            assert abs(took - st["injected_m3"]) < 1e-6 * took
            got = _warned(st, "series hold")
            assert len(got) == (1 if dt0 == 60 else 0), (engine, dt0, got)
            assert dt0 == 10 or took < 0.97 * exact, (engine, took, exact)
    # water put in and taken out again: judged by what moved, not by the difference
    knots = [(0.0, 0.2), (500.0, 0.2), (500.0, -0.2), (1000.0, -0.2), (1000.0, 0.0), (1200.0, 0.0)]
    files = {"b": "P 35 35 QVAR q\n", "s": "c\nq\n" + _series(knots)}
    for engine in FV + ("subfv",):
        st, _m = _stats(engine, 1200.0, files, ["bcifile b", "bdyfile s"], h0=1.0)
        took, exact, size = st["series_m3"]["inflow"]
        assert abs(exact) < 1e-6 and abs(size - 2000.0) < 1e-6 and abs(took) < 1.0, (engine, took)
        assert not _warned(st, "series hold"), engine
    # one sign only: every solver counts what it took
    files["s"] = "c\nq\n" + _series([(0.0, 0.2), (1200.0, 0.2)])
    for engine in FV + ("subfv",):
        st, _m = _stats(engine, 1200.0, files, ["bcifile b", "bdyfile s"], h0=1.0)
        took, exact, size = st["series_m3"]["inflow"]
        assert abs(took - st["injected_m3"]) < 1e-6 * took, (engine, took, st["injected_m3"])
        assert abs(exact - 2.0 * st["sim_time_s"]) < 1e-6 and size == exact, (engine, exact, size)
        assert not _warned(st, "series hold"), (engine, took)
    # a water-level edge's water is counted with the inflow: no comparison
    files["b"] += "E 0 80 HFIX 1.2\n"
    st, _m = _stats("fv1", 1200.0, files, ["bcifile b", "bdyfile s"], h0=1.0)
    assert "inflow" not in st["series_m3"] and not _warned(st, "series hold")


def test_boann_series_step_nit_batches():
    """Rain every second: the kept step length made a batch of nearly every step."""
    need_cpu_build()
    rain = "c\n" + _series([(a, 30.0 + a % 2) for a in range(1801)])
    # the same times named in hours: a rounding error apart, one knot to the kernels
    flow = "c\nq\n" + _series([(a / 3600.0, 0.01 * (a % 2)) for a in range(1801)], "hours")
    files = {"r": rain, "b": "P 35 35 QVAR q\n", "s": flow}
    for step in (60.0, 7.0):
        st, m = _stats("nit", 1800.0, files, ["rainfall r", "bcifile b", "bdyfile s", "saveint 250"],
                       massint=step)
        due = np.arange(1, int(1800 // step) + 1) * step
        assert st["steps"] == 1800 and st["batches"] <= 1.2 * len(due) + 10, (step, st["batches"])
        assert np.array_equal(m[:len(due), 0], due), (step, m[:, 0])


def test_boann_series_step_nit_samples():
    """A batch of NIT's may be far longer than sampleint: the products were sampled every 256 s
    whatever it was, and a flow line's peak read half. The engine's own files do not move."""
    need_cpu_build()
    flow = "c\nq\n" + _series([(0, 0.0), (400, 3.0), (900, 0.5), (1800, 0.0)])
    for rain in ([(a, 30.0 + a % 2) for a in range(1801)], [(60 * a, 7.0 * (a % 9)) for a in range(31)]):
        files = {"r": "c\n" + _series(rain), "b": "P 35 35 QVAR q\n", "s": flow, "p": "a, 45, 35\n"}
        d = tempfile.mkdtemp(prefix="ser_")
        try:
            st = {}
            for w in ("plain", "products"):
                os.mkdir(os.path.join(d, w))
                p = _box(os.path.join(d, w), 1800.0, files, ["rainfall r", "bcifile b", "bdyfile s",
                         "pointfile p", "sampleint 10", "crs EPSG:26914"], massint=300.0)
                st[w] = RUN["nit"](p) if w == "plain" else cli.run(
                    p, solver="nit", backend="cpu", quiet=True, products="csv")
            dt = max(r[1] for r in _mass(os.path.join(d, "products")))
            got = st["products"]
            assert got["sample_gap_max_s"] <= 10.0 + 2.0 * dt, (got["sample_gap_max_s"], dt)
            assert got["samples"] >= 1800.0 / (10.0 + 2.0 * dt), got["samples"]
            assert got["steps"] == st["plain"]["steps"] and st["plain"]["batches"] < 60, st["plain"]
            for n in ("run.mass", "run.max", "run.inittm"):
                assert filecmp.cmp(os.path.join(d, "plain", "res", n),
                                   os.path.join(d, "products", "res", n), shallow=False), n
        finally:
            shutil.rmtree(d, ignore_errors=True)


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


def test_boann_series_step_nit_keeps_its_log_rows_among_split_steps():
    """Rain knots every 7 or 13 s split most of NIT's full steps (15.0.0). The pieces are shorter
    than the steps that follow, so a batch sized by them ran past the rows due: 15 of 60 lost."""
    need_cpu_build()
    for every, massint in ((7.0, 60.0), (13.0, 20.0)):
        d = tempfile.mkdtemp(prefix="ser_")
        try:
            t = np.arange(0.0, 1800.0 + every, every)
            rain = [(float(a), 5.0 + (k % 2)) for k, a in enumerate(t)]
            RUN["nit"](_box(d, 1800.0, {"r.rain": "# r\n" + _series(rain)}, ["rainfall r.rain"],
                            h0=2.0, n=12, massint=massint))
            got = _mass(d)[:, 0]
            due = np.arange(1, int(1800.0 / massint) + 1) * massint
            assert len(got) == len(due), (every, len(got), len(due))
            assert np.all(got >= due - 1e-3) and np.all(got - due < 8.0), (every, got - due)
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
                whole = cli.run(par, solver=solver, backend="cpu", quiet=True, products="none")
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
                    st = cli.run(par, solver=solver, backend="cpu", quiet=True, products="none",
                                 restart_from=keep)
                    for key in ("series_m3", "skipped_s", "skipped_m3"):
                        assert st.get(key) == whole.get(key), (solver, key, st[key], whole[key])
                for n in names:
                    assert filecmp.cmp(os.path.join(res["a"], n), os.path.join(res["b"], n),
                                       shallow=False), (solver, resumed, n)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
