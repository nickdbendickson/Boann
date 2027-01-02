"""Boann 9 clean-room ACC engine (boann/hydro/engine_acc9.py + kernels_acc9.metal),
against the acceptance gates of the Boann 9.0 clean-engine spec that a cloud runner can check:
lake at rest with every edge kind, closed-box mass, inflow and rainfall balance, the breach inflow
cell not depending on cfl, Manning normal depth, water-level edges filling and draining, the
breach-in-terrain outputs, gauges, CPU threads 1 == N bit for bit, and the float32 GPU arithmetic
(CPU float32 build, and OpenCL when a device is present) against the float64 CPU engine."""

# boann9_acc_dry_tile_skip_changes_nothing is not decorated in DamSafety_Runner (it is only in
# that file's __main__ list); it is a test here.
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import acc9_backend as ab
from boann.hydro import engine_acc9 as e9
from common import Skip, need_cpu_build


def _asc(path, a, dx, fmt="%.12f"):
    ny, nx = a.shape
    with open(path, "w", encoding="utf-8") as f:
        f.write("ncols {}\nnrows {}\nxllcorner 0\nyllcorner 0\ncellsize {}\nNODATA_value -9999\n"
                .format(nx, ny, dx))
        np.savetxt(f, a, fmt=fmt)


def _read(path):
    a = np.loadtxt(path, skiprows=6)
    return np.where(a == -9999.0, np.nan, a)


class Case:
    """A deck in a temporary folder."""

    def __init__(self, z, dx=10.0, start=None, bci=None, bdy=None, rain=None, gauge=None,
                 breach=None, extra="", sim=1800.0, n=0.05, saveint=None):
        self.d = tempfile.mkdtemp(prefix="acc9_")
        self.dx = dx
        _asc(os.path.join(self.d, "dem.asc"), z, dx)
        lines = ["DEMfile dem.asc", "resroot run", "dirroot res", "sim_time {:g}".format(sim),
                 "initial_tstep 10", "massint 300",
                 "saveint {:g}".format(saveint if saveint else sim + 10), "fpfric {:g}".format(n),
                 "acceleration", "inittm_depth 0.01"]
        if start is not None:
            _asc(os.path.join(self.d, "start.asc"), start, dx)
            lines.append("startfile start.asc")
        for key, name, text in (("bcifile", "run.bci", bci), ("bdyfile", "run.bdy", bdy),
                                ("rainfall", "run.rain", rain), ("gaugefile", "run.gauge", gauge)):
            if text is not None:
                with open(os.path.join(self.d, name), "w", encoding="utf-8") as f:
                    f.write(text)
                lines.append("{} {}".format(key, name))
        if breach is not None:
            breach(self.d)
            lines.append("breachfile run.breach.json")
        self.par = os.path.join(self.d, "run.par")
        with open(self.par, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n" + extra)

    def run(self, backend="cpu", extra=None, res="res"):
        if extra is not None or res != "res":
            with open(self.par, encoding="utf-8") as f:
                text = f.read().replace("dirroot res", "dirroot " + res)
            p = os.path.join(self.d, res + ".par")
            with open(p, "w", encoding="utf-8") as f:
                f.write(text + (extra or ""))
        else:
            p = self.par
        self.stats = e9.run_par(p, backend=backend)
        return self.stats

    def out(self, ext, res="res"):
        return _read(os.path.join(self.d, res, "run" + ext))

    def close(self):
        shutil.rmtree(self.d, True)


def _valley(ny=30, nx=60, dx=10.0):
    x = np.arange(nx) * dx
    y = np.arange(ny) * dx
    X, Y = np.meshgrid(x, y)
    rng = np.random.default_rng(7)
    return 100.0 - 0.002 * X + 0.0004 * (Y - y.mean()) ** 2 / 10.0 + rng.random((ny, nx)) * 0.05


BREACH_BDY = "inflow\nbreach\n4 seconds\n0 0\n6 300\n6 1200\n0 1500\n"


def test_boann9_acc_lake_at_rest_every_edge_kind():
    """A lake at rest over a bumpy bed, with FREE, HFIX (at the lake level) and closed edges:
    nothing moves (float64: exactly 0)."""
    need_cpu_build()
    rng = np.random.default_rng(3)
    z = 10.0 + rng.random((20, 24)) * 2.0
    start = 13.0 - z
    c = Case(z, start=start, sim=600.0,
             bci="N 0 999 FREE\nS 0 999 HFIX 13.0\nW 0 999 HFIX 13.0\n")
    try:
        s = c.run()
        hmax = c.out(".max")
        assert np.nanmax(np.abs(hmax - start)) <= 5.0001e-4, np.nanmax(np.abs(hmax - start))  # %.3f
        assert abs(s["final_volume_m3"] - s["initial_volume_m3"]) == 0.0, s
        assert np.nanmax(c.out(".maxVc")) == 0.0
    finally:
        c.close()


def test_boann9_acc_closed_box_dam_break_conserves_mass():
    need_cpu_build()
    z = np.zeros((20, 40))
    start = np.where(np.arange(40)[None, :] < 15, 2.0, 0.0) * np.ones((20, 1))
    c = Case(z, start=start, sim=900.0, n=0.02)
    try:
        s = c.run()
        assert abs(s["mass_error_m3"]) / s["initial_volume_m3"] < 1e-9, s
        assert s["clipped_m3"] < 1e-9 * s["initial_volume_m3"], s
    finally:
        c.close()


def _pool_deck(depth=5.0):
    """A pool (depth m, level 9 m) between steep sides under a flat plateau at 12 m; walls at the rim."""
    z = np.full((22, 21), 12.0)
    z[8:18, :] = 9.0 - depth
    z[0] = z[-1] = 20.0
    z[:, 0] = z[:, -1] = 20.0
    return z, np.where(z == 9.0 - depth, depth, 0.0)


def test_boann9_acc_runoff_into_a_deep_pool_keeps_its_level():
    """15.0.0: rain running off steep sides into a deep pool, a snapshot a minute: the pool rises
    by the runoff (22 cm) and no more. Steps cut to land on the snapshots pumped short waves: the
    same deck read metres too high, at theta 1 and below. This one rang only at the default cfl; with
    interleaved events (next test) cfl 0.3 rang as well."""
    need_cpu_build()
    z, h = _pool_deck()
    rain = "c\n2 hours\n50 0\n50 100\n"
    c = Case(z, start=h, rain=rain, sim=2700.0, n=0.04, saveint=60.0)
    try:
        for extra in ("", "theta 0.8\n", "cfl 0.3\n"):
            s = c.run(extra=extra, res="r")
            top = np.nanmax((c.out(".max", res="r") + z)[8:18, 1:20])
            assert top < 9.3, (extra, top)
            assert abs(s["mass_error_m3"]) < 1e-9 * s["initial_volume_m3"], s
    finally:
        c.close()


def test_boann9_acc_small_waves_on_deep_water_do_not_grow():
    """15.0.0: 2 cm waves on 5 m of still water, a snapshot a minute: they stay centimetres, at
    theta 1 and under the [A12] weighting (they reached 9 m; the weight's floor, a9_theta, keeps the
    short ones bounded at theta 0.7). The long one is still there at the end: nothing damps what
    the grid carries."""
    need_cpu_build()
    ny, nx = 12, 21
    x, y = (np.arange(nx) + 0.5) / nx, (np.arange(ny) + 0.5) / ny
    for mx, my in ((2, 1), (10, 6), (20, 11)):
        a = 0.02 * np.cos(np.pi * mx * x)[None, :] * np.cos(np.pi * my * y)[:, None]
        for extra in ("", "theta 0.7\n"):
            c = Case(np.zeros((ny, nx)), start=5.0 + a, sim=1200.0, n=0.03, saveint=60.0,
                     extra=extra)
            try:
                c.run()
                assert np.nanmax(c.out(".max")) < 5.2, (mx, my, extra, np.nanmax(c.out(".max")))
                if (mx, extra) == (2, ""):
                    snaps = sorted(f for f in os.listdir(os.path.join(c.d, "res"))
                                   if f.endswith(".wd"))
                    last = [_read(os.path.join(c.d, "res", f)) for f in snaps[-4:]]
                    assert max(np.ptp(w) for w in last) > 0.01, [np.ptp(w) for w in last]
            finally:
                c.close()


def _knots(first, every, sim, rate):
    """A rain file: rate (mm/h), with a knot at first, first + every, ... that a step must land on."""
    t = [0.0] + list(np.arange(first, sim + every, every))
    return "c\n{} seconds\n".format(len(t)) + "".join(
        "{:g} {:g}\n".format(rate + 0.001 * (i % 2), x) for i, x in enumerate(t))


def test_boann9_acc_interleaved_events_do_not_pump_a_deep_pool():
    """15.0.0: runoff into a deep pool with two series of events that interleave: a snapshot a
    minute, and rain knots every 10 s from 3 s or every 20 s from 7 s. The pool rises by the runoff
    (17 to 20 cm), and no result depends on how the run is cut into batches. Steps cut to land on
    each event pumped it to 10 or 20 m; steps made equal up to the next one still set it 0.3 m
    (90 m cells) to 0.8 m (30 m cells) too high, and rising."""
    need_cpu_build()
    keep = e9.BATCH_STEPS
    try:
        for dx, depth, first, every in ((30.0, 5.0, 3.0, 10.0), (90.0, 10.0, 3.0, 10.0),
                                        (90.0, 10.0, 7.0, 20.0)):
            z, h = _pool_deck(depth)
            c = Case(z, dx=dx, start=h, rain=_knots(first, every, 7200.0, 50.0), sim=7200.0,
                     n=0.04, saveint=60.0)
            try:
                for extra in ("", "theta 0.8\n"):
                    e9.BATCH_STEPS = keep
                    s = c.run(extra=extra, res="r")
                    top = c.out(".max", res="r")
                    assert np.nanmax((top + z)[8:18, 1:20]) < 9.23, (
                        dx, first, extra, np.nanmax(top))
                    assert abs(s["mass_error_m3"]) < 1e-9 * s["initial_volume_m3"], s
                    for n in (7, 1):
                        e9.BATCH_STEPS = n
                        s2 = c.run(extra=extra, res="n")
                        assert s2["steps"] == s["steps"], (n, s2["steps"], s["steps"])
                        assert np.array_equal(c.out(".max", res="n"), top, equal_nan=True), n
            finally:
                c.close()
    finally:
        e9.BATCH_STEPS = keep


def test_boann9_acc_batch_size_does_not_move_a_float32_shock():
    """15.0.0: dam breaks over rough ground at theta 1 amplify a rounding to decimetres, so the time
    to the next event is counted down in the state (S_TO), not worked out from each batch's own
    clock: in float32, the GPU builds' precision, a run in batches of 1, 7 or 512 steps is the same
    bit for bit (0.5 m apart from the batch's clock, metres with the old cut steps)."""
    need_cpu_build()
    keep = e9.BATCH_STEPS
    try:
        for seed in range(4):
            g = np.random.default_rng(seed)
            z = g.uniform(0, 1.5, (30, 40))
            h = np.where(np.arange(40) < 12, g.uniform(3, 12), 0.0) * np.ones((30, 1))
            c = Case(z, start=h, sim=600.0, n=0.04, saveint=g.uniform(3, 20))
            try:
                got = []
                for n in (512, 7, 1):
                    e9.BATCH_STEPS = n
                    c.run(backend="cpu32")
                    got.append(c.out(".max"))
                    assert np.array_equal(got[0], got[-1], equal_nan=True), (
                        seed, n, np.nanmax(np.abs(got[0] - got[-1])))
            finally:
                c.close()
    finally:
        e9.BATCH_STEPS = keep


def _swing_deck(period, swing, sim):
    """2 cm waves on a 5 m pool; behind a wall, a pit whose level a series swings, and the wave limit
    of the whole grid with it. (bed, start depth, .bci points, .bdy, for 10 m cells)"""
    ny, nx = 16, 25
    z = np.zeros((ny, nx))
    z[:, 21] = 30.0
    h = np.where(z == 0.0, 5.0, 0.0)
    h[:, :21] += 0.02 * np.random.default_rng(0).uniform(-1, 1, (ny, 21))
    t = np.arange(0.0, sim + period, period / 2)
    bdy = "x\nlv\n{} seconds\n".format(len(t)) + "".join(
        "{:g} {:g}\n".format(5.0 + swing * (i % 2), x) for i, x in enumerate(t))
    bci = "".join("P {:g} {:g} HVAR lv\n".format((c + 0.5) * 10.0, (ny - r - 0.5) * 10.0)
                  for r in range(6, 10) for c in range(22, 25))
    return z, h, bci, bdy


def test_boann9_acc_a_swinging_wave_limit_does_not_pump_a_pool():
    """15.0.0: where the wave limit itself swings, the held step has to change again and again. The
    step before each change goes half way, which takes out more than the change can put in: 2 cm
    waves stay centimetres (metres without it, at the swings that take the limit up by a fifth). The
    last deck has a rain knot every 0.35 s, so that events split the half-way steps too."""
    need_cpu_build()
    for period, swing, knots in ((60.0, 0.6, 0), (31.0, 1.5, 0), (60.0, 4.0, 0), (31.0, 6.0, 0),
                                 (31.0, 6.0, 0.35)):
        z, h, bci, bdy = _swing_deck(period, swing, 3600.0)
        c = Case(z, start=h, bci=bci, bdy=bdy, sim=3600.0, n=0.04, saveint=60.0,
                 rain=_knots(0.2, knots, 3600.0, 0.001) if knots else None)
        try:
            c.run()
            top = np.nanmax(c.out(".max")[:, :21])
            assert top < 5.1, (period, swing, knots, top)
        finally:
            c.close()


def _seiche_deck(every, periods=12, wave=20, ny=6, nx=60):
    """A long wave (10 cm, `wave` cells) on 10 m of water in a closed channel of 90 m cells whose level
    rises 0.6 m, so the held step has to change; rain knots every `every` s (0: none).
    (bed, start depth, rain, sim, the wave's height in a depth grid over its start height)"""
    dx = 90.0
    x = np.arange(nx) + 0.5
    cos = np.cos(2 * np.pi * x / wave)
    period = wave * dx / np.sqrt(9.81 * 10.0)
    sim = round(periods * period)
    t = np.arange(0.0, sim + every, every) if every else np.array([0.0, 1e7])
    rate = 0.6 / sim * 3.6e6
    rain = "c\n{} seconds\n".format(len(t)) + "".join("{:.9g} {:g}\n".format(rate, v) for v in t)

    def height(w):
        w = np.asarray(w).reshape(ny, -1, nx, w.shape[1] // nx).mean((1, 3))
        e = w[3] - w[3].mean()
        return abs(2 * np.mean(e * np.exp(2j * np.pi * x / wave))) / 0.1
    return np.zeros((ny, nx)), np.tile(10.0 + 0.1 * cos, (ny, 1)), rain, sim, period, height


def _wave_left(folder, height, last):
    """the tallest the wave is in the last `last` snapshots"""
    snaps = sorted(f for f in os.listdir(folder) if f.endswith(".wd"))
    return max(height(_read(os.path.join(folder, f))) for f in snaps[-last:])


def test_boann9_acc_dense_events_do_not_damp_a_resolved_wave():
    """15.0.0: events closer together than the step split it, and no more: a long wave on a rising pool
    is as tall after 12 periods with a rain knot every second or two, or a snapshot every 2 s, as
    without. The step before a change of the held one goes half way once, not again at each event
    until the limit happens to come back: that took it down to a tenth."""
    need_cpu_build()
    got = {}
    for every, save in ((0, 0), (1, 0), (2, 0), (0, 2)):
        z, h, rain, sim, period, height = _seiche_deck(every)
        c = Case(z, dx=90.0, start=h, rain=rain, sim=sim, n=1e-4, saveint=save or round(period / 8))
        try:
            c.run()
            got[every, save] = _wave_left(os.path.join(c.d, "res"), height,
                                          int(period / save) if save else 9)
        finally:
            c.close()
    assert got[0, 0] > 0.9, got
    assert max(abs(v - got[0, 0]) for v in got.values()) < 0.06, got


def _front_peaks(run, up, down, slope, dx, extra=""):
    """Peak depth 5, 15 and 30 cells behind a dam-break front (120 cells, the dam at the 40th)."""
    nx = 120
    z = (slope * dx * (nx - 1 - np.arange(nx)))[None, :] * np.ones((8, 1))
    h = np.full((8, nx), float(down))
    h[:, :40] = up - (z[:, :40] - z[0, 39])
    return run(z, h, dx, float(round(dx * 70 / np.sqrt(9.81 * up))), extra)[3][[45, 55, 70]]


def test_boann9_acc_dam_break_peaks_do_not_depend_on_the_snapshots():
    """15.0.0: the peaks behind a dam-break front are the same with a snapshot every second as with none
    (2.5 to 3.5 m lower when each event damped the step again), and at the default cfl they are within
    0.8 m of the scheme's own small-step ones, not lowered by a half-way step at every other step where
    the wave limit flutters (2.7 to 4.5 m)."""
    need_cpu_build()

    def run(z, h, dx, sim, extra):
        c = Case(z, dx=dx, start=h, sim=sim, n=0.03, extra=extra)
        try:
            c.run()
            return c.out(".max")
        finally:
            c.close()
    deck = (run, 15.0, 2.0, 0.001, 90.0)
    want = _front_peaks(*deck)
    for extra, tol in (("saveint 1\n", 0.4), ("saveint 5\n", 0.4), ("cfl 0.1\n", 0.8)):
        got = _front_peaks(*deck, extra=extra)
        assert np.abs(got - want).max() < tol, (extra, got, want)


def _rain_pool(ny, nx):
    """A pool 40 m deep (90 m cells) in a plateau a metre above it, all inside a wall."""
    z = np.full((ny, nx), 21.0)
    z[8:18] = -20.0
    z[0] = z[-1] = z[:, 0] = z[:, -1] = 60.0
    return z, np.where(z == -20.0, 40.0, 0.0)


def test_boann9_acc_float32_rain_keeps_its_volume():
    """15.0.0: the GPUs' arithmetic adds all the rain. At a constant step every cell of a deep pool
    rounded the same few micrometres the same way each step, and 2 to 4 % of the rain was lost or made
    (14.16.2 too). Without and with losses, whose cells each get a share."""
    need_cpu_build()
    z, h = _rain_pool(22, 21)
    for every, extra, most in ((60.0, "", 5e-4), (7.0, "", 5e-4),
                               (7.0, "losses scs\ncn 80\n", 4e-3)):
        c = Case(z, dx=90.0, start=h, rain="c\n2 seconds\n20 0\n20 1e6\n", sim=7200.0, n=0.04,
                 saveint=every, extra=extra)
        try:
            s = c.run(backend="cpu32")
            assert abs(s["mass_error_m3"]) < most * s["rain_m3"], (
                every, extra, s["mass_error_m3"], s["rain_m3"])
            exact = 0.04 * z.size * 90.0 ** 2      # with losses rain_m3 is what they leave of it
            assert extra or 0.0 <= s["rain_m3"] - exact * (1 - 1e-7) < 1e-4 * exact, (s["rain_m3"], exact)
        finally:
            c.close()


def _deep_rain(backend):
    """ACC and its quadtree in float32 on closed ground: every deck's grid holds the water booked, to the
    spacing of float32 numbers at its depth (what a cell can have left over is half of that)."""
    from boann.hydro import engine_accq as eq

    def off(depth, rate, area, dx, what, tops=1, **kw):
        c = Case(kw.pop("z"), dx=dx, **kw)
        try:
            for run in (e9.run_par, eq.run_par):
                s = run(c.par, backend=backend)
                assert s["injected_m3"] > 0.0
                most = (np.spacing(np.float32(depth)) * area + 1e-3 * s["injected_m3"])
                assert abs(s["mass_error_m3"]) < most, (run.__module__, backend, what, depth, dx, rate,
                                                        s["mass_error_m3"], s["injected_m3"])
        finally:
            c.close()
    rain = "c\n2 seconds\n{0:g} 0\n{0:g} 1e6\n"
    for depth in (70.0, 150.0, 300.0):
        for dx, sim in ((10.0, 900.0), (90.0, 7200.0)):
            for rate in (2.0, 5.0, 20.0):
                z = np.zeros((6, 6))
                off(depth, rate, 36 * dx * dx, dx, "a still pool", z=z, start=z + depth, sim=sim, n=0.03,
                    rain=rain.format(rate))
    # ... and with the runoff of its banks, which the flow between cells spreads in as small amounts
    z, h = _rain_pool(22, 21)
    for depth, theta in ((40.0, 0.7), (150.0, 1.0), (150.0, 0.7)):
        off(depth, 5.0, z.size * 8100.0, 90.0, "a pool with banks, theta %g" % theta,
            z=np.where(h > 0.0, 20.0 - depth, z), start=np.where(h > 0.0, depth, 0.0), sim=7200.0,
            n=0.04, rain=rain.format(5.0), extra="theta %g\n" % theta)
    # ... and an inflow at one cell of a lake
    z = np.zeros((20, 20))
    for theta in (1.0, 0.7):
        off(70.0, 0.5, z.size * 8100.0, 90.0, "an inflow, theta %g" % theta, z=z, start=z + 70.0,
            sim=3600.0, n=0.03, bci="P 945 945 QVAR in\n",
            bdy="c\nin\n2 seconds\n{0:.9g} 0\n{0:.9g} 1e6\n".format(5.0 / 90.0),
            extra="theta %g\n" % theta)


def test_boann9_acc_float32_adds_all_the_water_at_any_depth():
    """15.0.0: ACC and its quadtree in the GPUs' arithmetic lost all of a light rain on more than 64 m of
    water, a step of it being less than half the spacing of float32 numbers there, and up to 90 % of what
    ran off into a deep pool or in at a point of it at theta 0.7 (up to 63 % at theta 1 on 300 m). Each
    cell keeps what rounding leaves over for its next step."""
    need_cpu_build()
    _deep_rain("cpu32")


def test_boann9_acc_opencl_adds_all_the_water_at_any_depth():
    """the same through OpenCL"""
    need_cpu_build()
    _need_opencl()
    _deep_rain("opencl")


def _need_metal():
    from boann.hydro import backends as be
    ok, why = be.metal_available()
    if not ok:
        raise Skip("no Metal GPU ({})".format(why))


def test_boann9_acc_metal_adds_all_the_water_at_any_depth():
    """the same on an Apple GPU"""
    _need_metal()
    _deep_rain("metal")


def test_boann9_events_a_rounding_apart_are_one():
    """15.0.0: 3 x 33.3 s is a rounding below 99.9 s. A run lands once on such a pair, and each kind of
    event finds its own time there; times apart by more stay apart."""
    a, b = 3 * 33.3, 99.9
    assert a < b
    for one, two in ((a, b), (b, a)):
        ev, on = e9.event_clock(dict(bed=[0.0, one, 200.0], gates=[two], snaps=[250.0]), 300.0)
        assert ev.tolist() == [a, 200.0, 250.0, 300.0], ev
        assert on == dict(bed=[0.0, a, 200.0], gates=[a], snaps=[250.0]), on
    # at a day and more the run loop's tolerance is wider than nine decimals
    t = 33.3333333333 * 3600.0
    ev, on = e9.event_clock(dict(bed=[t], losses=[120000.0], series=[120000.1]), 2e5)
    assert t < 120000.0 and ev.tolist() == [t, 120000.1, 2e5] and on["losses"] == on["bed"] == [t], (ev, on)
    # a rounding past the end is the end, and what is later is not run
    ev, on = e9.event_clock(dict(snaps=np.arange(1, 4) * 0.1, bed=[0.4]), 0.3)
    assert 3 * 0.1 > 0.3 and ev.tolist() == [0.1, 0.2, 0.3] == on["snaps"] and not on["bed"], (ev, on)
    ev, on = e9.event_clock(dict(series=[np.nextafter(0.0, 1.0), 5.0]), 10.0)
    assert ev.tolist() == [5.0, 10.0], ev
    # at the tolerance itself the run loop's own test decides: a bed update at 231.000000231 s, which the
    # loop takes as done at the snapshot of 231 s, was an event of its own that no step landed on
    ev, on = e9.event_clock(dict(snaps=np.arange(1, 10) * 77.0 / 3, bed=77.0 * (1 + 3e-9) + np.arange(3) * 77.0),
                            231.5)
    assert ev[-2] == on["bed"][-1] == on["snaps"][-1] == 231.0, (ev, on)
    rng = np.random.default_rng(1)
    for t, k in zip(rng.uniform(1.0, 1e5, 60000), rng.normal(size=60000)):
        ev = e9.event_clock(dict(a=[t], b=[t + 1e-9 * t * (1.0 + 1e-6 * k)]), 2e5)[0]
        assert not (ev[1:] <= ev[:-1] + 1e-9 * np.maximum(1.0, ev[:-1])).any(), ev.tolist()


def test_boann9_a_loss_interval_begins_at_its_time_or_a_rounding_before():
    """15.0.0: a series knot at 33.3333333333 h lies 0.4 microseconds before the loss interval that begins at
    120000 s, and the run lands on the first of the two. The interval planned there had no length, so its
    shares were 1, and all the rain of the next minute ran off."""
    from boann.hydro.losses import Losses
    lo = Losses.__new__(Losses)
    lo.lossint, lo.thaw = 60.0, 0.0
    t = 33.3333333333 * 3600.0
    assert 0.0 < 120000.0 - t < 1e-6
    assert lo.next_time(t) == lo.next_time(120000.0) == 120060.0
    assert lo.next_time(119999.0) == 120000.0 and lo.next_time(0.0) == 60.0


def _losses_deck(mm):
    """24 h of steady rain, mm in all, on flat ground of one curve number: the cells' share of it
    changes every minute."""
    return Case(np.zeros((8, 8)), dx=30.0, sim=86400.0, n=0.03,
                rain="c\n2 seconds\n{0} 0\n{0} 1e6\n".format(mm / 24.0),
                extra="losses scs\ncn 80\n")


def _losses_keep_the_rain(run_par, backend):
    for mm in (20.0, 22.0, 24.0, 25.0):
        c = _losses_deck(mm)
        try:
            s = run_par(c.par, backend=backend)
            assert s["rain_m3"] > 0.0 and abs(s["mass_error_m3"]) < 1e-3 * s["rain_m3"], (
                backend, mm, s["mass_error_m3"], s["rain_m3"])
        finally:
            c.close()


def test_boann9_acc_float32_losses_keep_the_rain():
    """15.0.0: a day of gentle rain with losses, whose cells' shares change every minute, in the GPUs'
    arithmetic: the grid holds the rain booked. A share rounded to 2^-18 m at each change put 3.7 % less
    (20 mm) or 7.5 % more (22 mm) on it, over the 1 % that warns and the 5 % that drops a run from an
    ensemble."""
    need_cpu_build()
    for _name, run, _fine, _extra in _three_engines()[:2]:
        _losses_keep_the_rain(run, "cpu32")


def test_boann9_acc_opencl_losses_keep_the_rain():
    """the same through OpenCL"""
    _need_opencl()
    for _name, run, _fine, _extra in _three_engines()[:2]:
        _losses_keep_the_rain(run, "opencl")


def test_boann9_acc_metal_losses_keep_the_rain():
    """the same on an Apple GPU"""
    _need_metal()
    for _name, run, _fine, _extra in _three_engines()[:2]:
        _losses_keep_the_rain(run, "metal")


def _three_engines():
    """[(name, run_par, fine cells per cell, extra .par lines)] of ACC, its quadtree and NIT."""
    from boann.hydro import engine_accq as eq
    from boann.hydro import engine_nit as en
    return (("acc", e9.run_par, 1, ""), ("accq", eq.run_par, 1, ""),
            ("nit", en.run_par, 2, "subgrid 2\n"))


def _tide_deck(noise, point=False, breach=False, fine=1, extra="", sim=7200.0):
    """A 10 m deep channel of 90 m cells up to a dike, its west end held at a gauge's record: a 1.5 m
    surge over two hours and a `noise` finer than the step, a reading a second. (the deck, the highest
    level between the edge and the dike)"""
    dx, ny, nx = 90.0, 3, 40
    z = np.zeros((ny, nx))
    z[:, 30:] = 5.0
    z[:, 30] = 13.5
    h = np.where(np.arange(nx) < 30, 10.0, 0.0) * np.ones((ny, 1))
    t = np.arange(0.0, 7201.0)
    v = 10.0 + 1.5 * np.sin(np.pi * t / 7200.0) ** 2 + noise(t)
    bdy = "x\ntide\n{} seconds\n".format(len(t)) + "".join(
        "{:.6f} {:g}\n".format(a, b) for a, b in zip(v, t))
    bci = "".join("P 45 {:g} HVAR tide\n".format((r + 0.5) * dx) for r in range(ny)) if point \
        else "W 0 {:g} HVAR tide\n".format(ny * dx)

    def cut(d):
        _asc(os.path.join(d, "mask.asc"), (h > 0.0).astype(float), dx)
        with open(os.path.join(d, "run.breach.json"), "w", encoding="utf-8") as f:
            json.dump(dict(version=1, start_s=10.0, formation_s=600.0, invert_start_m=13.5,
                           invert_final_m=5.0, bottom_width_final_m=90.0, side_slope_h=1.0,
                           update_s=10.0, trigger_level_m=12.2, trigger_duration_s=0.0,
                           pool_mask="mask.asc",
                           cells=[[1, 30, 0.0]]), f)
    k = np.ones((fine, fine))
    c = Case(np.kron(z, k), dx=dx / fine, start=np.kron(h, k), bci=bci, bdy=bdy, sim=sim, n=0.03,
             breach=cut if breach else None, extra=extra)
    return c, lambda: np.nanmax(c.out(".mxe")[:, fine:30 * fine])


def test_boann9_a_level_series_finer_than_the_step_is_not_aliased():
    """15.0.0: a tide gauge's record a second apart with 0.5 m of swell of 6.2 or 7 s in it, at a step of
    about 6 s, on a level edge or point levels: the channel sees the surge, a few centimetres
    of the swell, and as much at cfl 0.1. The edge's faces, updated once a step from one reading of
    it, folded the swell into slow waves 1.4 m high; a breach 0.7 m above the surge fired."""
    need_cpu_build()
    for name, run, fine, extra in _three_engines():
        got = {}
        for period in (None, 6.2, 7.0):
            for point in (False, True):
                c, top = _tide_deck(lambda t: 0.5 * np.sin(2 * np.pi * t / period) if period
                                    else 0.0 * t, point, fine=fine, extra=extra)
                try:
                    run(c.par, backend="cpu")
                    got[period, point] = top()
                finally:
                    c.close()
        assert abs(got[None, False] - 11.53) < 0.05, (name, got)
        assert max(abs(v - got[None, False]) for v in got.values()) < 0.15, (name, got)
    from boann.hydro import engine_accq as eq
    for period in (6.2, 7.0):
        c, _top = _tide_deck(lambda t: 0.5 * np.sin(2 * np.pi * t / period), breach=True)
        try:
            for run in (e9.run_par, eq.run_par):
                s = run(c.par, backend="cpu")
                assert s["breach_trigger"]["triggered_at_s"] is None, (period, s["breach_trigger"])
        finally:
            c.close()


def test_boann9_a_point_level_between_close_knots_takes_its_water_evenly():
    """15.0.0: a point level's cell goes straight to the level its full step ends at, however often a
    knot stops it on the way: the .mass rows' inflow rate stays that of the surge and what is left of the
    swell. Jumping to a level in the last sliver of a step, it was 5.9 million m3/s in ACC."""
    need_cpu_build()
    for name, run, fine, extra in _three_engines():
        c, _top = _tide_deck(lambda t: 0.5 * np.sin(2 * np.pi * t / 6.2), True, fine=fine,
                             extra=extra + "massint 10\n")
        try:
            run(c.par, backend="cpu")
            with open(os.path.join(c.d, "res", "run.mass"), encoding="utf-8") as f:
                head = f.readline().split()
                rows = np.loadtxt(f)
            rate = max(np.abs(rows[:, head.index(k)]).max() for k in ("Qin", "Qout"))
            assert len(rows) > 700 and 400.0 < rate < 3000.0, (name, rate, len(rows))
        finally:
            c.close()


def test_boann9_events_beside_a_level_edge_do_not_pump_a_pool():
    """15.0.0: 2 cm waves on 20 m of water beside an edge held at its level, with rain knots 1.3 or 2.6
    steps apart: they stay centimetres. A level edge's faces too are updated once a full step: updating
    them at every event, which would follow a fine series as well, took these to 0.6 m."""
    need_cpu_build()
    step = 0.98 * 0.7 * 10.0 / np.sqrt(9.81 * 20.0)
    h = 20.0 + 0.02 * np.random.default_rng(0).uniform(-1, 1, (6, 8))
    for apart in (1.3, 2.6):
        t = np.arange(0.0, 7200.0, apart * step)
        c = Case(np.zeros((6, 8)), start=h, sim=7200.0, n=0.001, bci="W 0 60 HFIX 20\n",
                 rain="c\n{} seconds\n".format(len(t)) + "".join(
                     "{:g} {:.9g}\n".format(1e-4 * (i % 2), x) for i, x in enumerate(t)))
        try:
            c.run()
            top = np.nanmax(c.out(".max"))
            assert top < 20.06, (apart, top)
        finally:
            c.close()


def _landing_decks():
    """(z, start, dx, sim_time, saveint): runoff into a pool, over many cell sizes and event times."""
    z = np.full((24, 24), 12.0)
    z[8:18] = 4.0
    z[0] = z[-1] = z[:, 0] = z[:, -1] = 20.0
    h = np.where(z == 4.0, 5.0, 0.0)
    for dx in (4.0, 5.0, 7.0, 10.0):
        for sim, every in ((1200.0, 1200.0), (1200.0, 600.0), (600.0, 300.0), (900.0, 7.3)):
            yield z, h, dx, sim, every


def test_boann9_acc_float32_lands_on_every_event():
    """15.0.0: no snapshot is passed by in the GPUs' arithmetic. The time left to an event is counted
    down in float32; a sliver of it left when the clock was there made the run skip the event, its last
    snapshot most often, and a bed update of a breach just as well."""
    need_cpu_build()
    for z, h, dx, sim, every in _landing_decks():
        c = Case(z, dx=dx, start=h, rain="c\n2 seconds\n50 0\n50 1e6\n", sim=sim, n=0.04,
                 saveint=every)
        try:
            c.run(backend="cpu32")
            got = len([f for f in os.listdir(os.path.join(c.d, "res")) if f.endswith(".wd")])
            assert got == int(sim / every + 1e-9) + 1, (dx, sim, every, got)
        finally:
            c.close()


def _jump_deck():
    """Half a metre of water, and behind a wall a pit whose level jumps to 20 m between two rain knots."""
    z = np.zeros((16, 25))
    z[:, 21] = 40.0
    return (z, np.where(z == 0.0, 0.5, 0.0), "P 235 75 HVAR lv\n",
            "x\nlv\n5 seconds\n0.5 0\n0.5 40\n20 41\n20 300\n0.5 301\n",
            _knots(3.0, 5.0, 400.0, 0.1))


def test_boann9_acc_no_step_passes_the_wave_limit():
    """15.0.0: a held step, and the rest of one, never run on past the wave limit when it falls: a
    pit's level jumps from 0.5 to 20 m between two rain knots. Each step is at most 1.05 of the limit
    (cfl 0.7) of the state it starts from."""
    need_cpu_build()
    z, h, bci, bdy, rain = _jump_deck()
    c = Case(z, start=h, bci=bci, bdy=bdy, rain=rain, sim=400.0, n=0.04)
    keep, batch, seen = e9.BATCH_STEPS, e9.Engine.batch, []

    def one(self, *a):
        smax = float(self.bk.arrays["st"][ab.S_SMAX])
        out = batch(self, *a)
        if smax > 0.0:
            seen.append(float(self.bk.arrays["st"][ab.S_LASTDT]) * smax / c.dx)
        return out
    try:
        e9.BATCH_STEPS, e9.Engine.batch = 1, one
        c.run()
        assert len(seen) > 100 and max(seen) <= 0.7 * 1.05 * (1 + 1e-9), (len(seen), max(seen))
    finally:
        e9.BATCH_STEPS, e9.Engine.batch = keep, batch
        c.close()


def test_boann9_acc_wave_the_grid_cannot_carry_does_not_grow():
    """15.0.0: 30 cm waves two and three cells long (0.6 m from trough to crest), which the grid
    cannot carry, are under half that after 20 minutes (they grew to metres)."""
    need_cpu_build()
    ny, nx = 12, 21
    x, y = (np.arange(nx) + 0.5) / nx, (np.arange(ny) + 0.5) / ny
    for a in (0.3 * (-1.0) ** np.add.outer(np.arange(ny), np.arange(nx)),
              0.3 * np.cos(np.pi * 14 * x)[None, :] * np.cos(np.pi * 8 * y)[:, None]):
        c = Case(np.zeros((ny, nx)), start=5.0 + a, sim=1200.0, n=0.03, saveint=60.0)
        try:
            c.run()
            snaps = sorted(f for f in os.listdir(os.path.join(c.d, "res")) if f.endswith(".wd"))
            left = np.ptp(_read(os.path.join(c.d, "res", snaps[-1])))
            assert left < 0.3, left
        finally:
            c.close()


def test_boann9_acc_inflow_balance_and_breach_cell_ignores_cfl():
    """Point inflow + FREE outlet: the books close, and the breach inflow cell's peak depth is the
    same at cfl 0.5 and 0.7 within 1 cm (spec decision 2)."""
    need_cpu_build()
    z = _valley()
    c = Case(z, bci="P 15 155 QVAR breach\nE 0 999 FREE\n", bdy=BREACH_BDY, sim=1800.0)
    try:
        peaks = []
        for k, cfl in enumerate((0.5, 0.7)):
            s = c.run(extra="cfl {}\n".format(cfl), res="r{}".format(k))
            assert abs(s["mass_error_m3"]) < 1e-9 * s["injected_m3"], s
            assert abs(s["injected_m3"] - 6 * 10 * (300 / 2 + 900 + 300 / 2)) < 1e-6, s
            peaks.append(np.nanmax(c.out(".max", res="r{}".format(k))[:, 1]))
        assert abs(peaks[0] - peaks[1]) < 0.01, peaks
    finally:
        c.close()


def test_boann9_acc_rain_fills_a_closed_box_to_rate_times_time():
    need_cpu_build()
    z = np.zeros((10, 12))
    c = Case(z, rain="rain\n2 seconds\n36 0\n36 3600\n", sim=3600.0)
    try:
        s = c.run()
        h = c.out(".max")
        assert np.allclose(h, 0.036, atol=6e-4), (h.min(), h.max())
        assert abs(s["rain_m3"] - 0.036 * 120 * 100.0) < 1e-6, s
        assert abs(s["mass_error_m3"]) < 1e-9 * s["rain_m3"], s
    finally:
        c.close()


def test_boann9_acc_manning_normal_depth():
    """theta 1 on a uniform slope 1e-3, n 0.03, q 0.5 m2/s: the steady depth mid-channel is the
    Manning normal depth (q n / sqrt(S))^(3/5) = 0.6392 m."""
    need_cpu_build()
    nx, ny, dx = 120, 3, 10.0
    z = 50.0 - 1e-3 * dx * np.arange(nx)[None, :] * np.ones((ny, 1))
    bdy = "in\nq\n2 seconds\n0.5 0\n0.5 100000\n"
    bci = "".join("P 5 {} QVAR q\n".format(5 + 10 * j) for j in range(ny)) + "E 0 999 FREE\n"
    c = Case(z, bci=bci, bdy=bdy, sim=14400.0, n=0.03, saveint=14400.0,
             extra="1dfriction\n")
    try:
        c.run()
        h = np.loadtxt(os.path.join(c.d, "res", "run-0001.wd"), skiprows=6)
        hn = (0.5 * 0.03 / np.sqrt(1e-3)) ** 0.6
        mid = h[1, 40:80]
        assert np.max(np.abs(mid - hn)) < 2e-3, (mid.min(), mid.max(), hn)
    finally:
        c.close()


def test_boann9_acc_floods_deeper_than_10_m_flow_at_their_full_depth():
    """18.0.0: a flood 15 m deep down a valley is as deep as FV1's, on ACC and on its quadtree with cells
    of 1 to 4 fine ones a side. A face carried at most what 10 m of water would: 9 m too deep near the source."""
    from boann.hydro import engine_accq as eq
    from boann.hydro import engine_fv as fv
    need_cpu_build()
    nx, ny, dx, n, slope = 80, 8, 50.0, 0.06, 0.002
    z = np.tile(slope * dx * np.arange(nx)[::-1], (ny, 1))
    q = 15.0 ** (5.0 / 3.0) * np.sqrt(slope) / n                 # normal depth 15 m
    c = Case(z, dx=dx, n=n, sim=2400.0, bdy="c\nq\n3 seconds\n0 0\n{0:g} 600\n{0:g} 9999\n".format(q),
             bci="".join("P 25 {:g} QVAR q\n".format((r + 0.5) * dx) for r in range(ny)) + "E 0 999 FREE\n",
             extra="qt_tol 1\nqt_tile 4\nqt_point_radius 50\n")
    try:
        got = {}
        for name, run, kw in (("fv1", fv.run_par, {"order": 1}), ("acc", e9.run_par, {}), ("accq", eq.run_par, {})):
            s = run(c.par, backend="cpu", **kw)
            got[name] = c.out(".max")[3, [20, 40, 60]]
        assert s["leaf_cells"] < nx * ny / 4, s["leaf_cells"]
        for name in ("acc", "accq"):
            assert np.abs(got[name] - got["fv1"]).max() < 0.7, got
    finally:
        c.close()


def test_boann9_acc_says_when_its_water_is_over_10_m_deep():
    """18.0.0: ACC's false front piles are no longer held near 20 m, so an ACC or accq run with over 10 m of
    water is named (and a NIT run, whose scheme piles them too) in run.json, with FV1 and FV2 as the check; 9 m is not, nor FV1's own run."""
    from boann.hydro import engine_accq as eq
    from boann.hydro import engine_fv as fv
    from boann.hydro import engine_nit as nit
    from boann.hydro import outputs
    need_cpu_build()
    z = np.zeros((8, 8))
    for deep in (9.0, 12.0):
        c = Case(z, start=z + deep, sim=5.0)
        try:
            for run in (e9.run_par, eq.run_par, nit.run_par, fv.run_par):
                said = [w for w in outputs.manifest_warnings(run(c.par, backend="cpu"), 0.0, None) if "fv2" in w]
                named = deep > 10.0 and run is not fv.run_par
                assert len(said) == named and (not named or "12.0 m deep" in said[0]), (deep, run, said)
        finally:
            c.close()


def test_boann9_acc_level_edge_fills_and_drains():
    """An HVAR edge rising then falling fills a basin and drains it; the books close."""
    need_cpu_build()
    z = np.tile(np.linspace(1.0, 3.0, 30)[None, :], (8, 1))
    bdy = "lvl\ntide\n3 seconds\n0.5 0\n2.5 1800\n0.5 3600\n"
    c = Case(z, bci="W 0 999 HVAR tide\n", bdy=bdy, sim=3600.0)
    try:
        s = c.run()
        assert s["injected_m3"] > 0.0 and s["outflow_m3"] > 0.0, s
        assert abs(s["mass_error_m3"]) < 1e-9 * s["injected_m3"], s
        h = c.out(".max")
        assert np.nanmax(h[:, 0]) > 1.0
    finally:
        c.close()


def _breach_files(d):
    import json
    ny, nx = 20, 50
    pool = np.zeros((ny, nx))
    pool[:, :20] = 1
    _asc(os.path.join(d, "pool.asc"), pool, 10.0, "%d")
    cells = [[r, 20, (r - 10) * 10.0] for r in range(4, 17)]
    with open(os.path.join(d, "run.breach.json"), "w", encoding="utf-8") as f:
        json.dump(dict(version=1, start_s=60.0, formation_s=600.0, invert_start_m=106.0,
                       invert_final_m=100.5, bottom_width_final_m=30.0, side_slope_h=2.0,
                       update_s=60.0, cells=cells, pool_mask="pool.asc"), f)


def test_boann9_acc_breach_in_terrain_writes_bed_and_pool():
    need_cpu_build()
    ny, nx = 20, 50
    z = 101.0 - 0.001 * 10.0 * np.arange(nx)[None, :] * np.ones((ny, 1))
    z[:, 20] = 106.0
    start = np.where(np.arange(nx)[None, :] < 20, 105.0 - z, 0.0) * np.ones((ny, 1))
    c = Case(z, start=start, bci="E 0 999 FREE\n", breach=_breach_files, sim=2400.0)
    try:
        s = c.run()
        assert abs(s["mass_error_m3"]) < 1e-8 * s["initial_volume_m3"], s
        bed = np.loadtxt(os.path.join(c.d, "res", "run.bed"), skiprows=6)
        assert bed[10, 20] == 100.5 and bed[0, 20] == 106.0
        with open(os.path.join(c.d, "res", "run.pool"), encoding="utf-8") as f:
            rows = [r.split(",") for r in f.read().splitlines()[1:]]
        t = np.array([float(r[0]) for r in rows])
        v = np.array([float(r[1]) for r in rows])
        q = np.array([float(r[2]) for r in rows])
        assert t[0] == 60.0 and np.allclose(np.diff(t), 60.0)
        # the pool drains through the notch: volume falls, outflow is out of the pool, and it
        # peaks while the notch is forming
        assert v[-1] < 0.5 * v[0] and np.all(np.diff(v) <= 1e-6), v
        assert q.min() > -1e-6 and 60.0 < t[int(np.argmax(q))] <= 900.0, (t, q)
    finally:
        c.close()


def test_boann9_acc_gauges_measure_the_8x_faces():
    """E and W gauges at one point measure the same face with opposite signs (as Boann 8.4)."""
    need_cpu_build()
    z = _valley()
    c = Case(z, bci="P 15 155 QVAR breach\nE 0 999 FREE\n", bdy=BREACH_BDY,
             gauge="2\n300 300 E 300\n300 300 W 300\n")
    try:
        c.run()
        rows = np.loadtxt(os.path.join(c.d, "res", "run.discharge"), skiprows=1)
        assert np.allclose(rows[:, 1], -rows[:, 2]) and rows[:, 1].max() > 1.0, rows
    finally:
        c.close()


def test_boann9_acc_cpu_threads_bit_identical():
    need_cpu_build()
    from boann.hydro import acc9_backend as ab
    z = _valley()
    c = Case(z, bci="P 15 155 QVAR breach\nE 0 999 FREE\n", bdy=BREACH_BDY)
    was = os.environ.get("DAMSAFETY_MF_THREADS")
    try:
        outs = []
        for k, n in enumerate(("1", "3")):
            os.environ["DAMSAFETY_MF_THREADS"] = n
            bk = ab.make("cpu")
            bk.inner.lib.mf_threads(int(n))
            bk.close()
            c.run(res="t{}".format(k))
            outs.append([c.out(e, res="t{}".format(k)) for e in (".max", ".maxVc", ".inittm")])
        for a, b in zip(*outs):
            assert np.array_equal(np.nan_to_num(a), np.nan_to_num(b))
        with open(os.path.join(c.d, "t0", "run.mass")) as f0, \
                open(os.path.join(c.d, "t1", "run.mass")) as f1:
            assert f0.read() == f1.read()
    finally:
        if was is None:
            os.environ.pop("DAMSAFETY_MF_THREADS", None)
        else:
            os.environ["DAMSAFETY_MF_THREADS"] = was
        c.close()


def test_boann9_acc_dry_tile_skip_changes_nothing():
    """The dry-tile skip (kernels_acc9.metal) is speed only: with it off (DAMSAFETY_ACC9_SKIP=0)
    both CPU builds give the same bits. A wide dry valley, so most tiles start skipped."""
    need_cpu_build()
    z = _valley(ny=40, nx=120)
    c = Case(z, bci="P 15 205 QVAR breach\nE 0 999 FREE\n", bdy=BREACH_BDY)
    was = os.environ.get("DAMSAFETY_ACC9_SKIP")
    try:
        for be in ("cpu", "cpu32"):
            outs = []
            for flag in ("1", "0"):
                os.environ["DAMSAFETY_ACC9_SKIP"] = flag
                res = "{}{}".format(be, flag)
                c.run(be, res=res)
                outs.append([c.out(e, res=res) for e in (".max", ".maxVc", ".inittm", ".mxe")])
                with open(os.path.join(c.d, res, "run.mass")) as f:
                    outs[-1].append(f.read())
            for a, b in zip(*outs):
                if isinstance(a, str):
                    assert a == b, be
                else:
                    assert np.array_equal(np.nan_to_num(a), np.nan_to_num(b)), be
    finally:
        if was is None:
            os.environ.pop("DAMSAFETY_ACC9_SKIP", None)
        else:
            os.environ["DAMSAFETY_ACC9_SKIP"] = was
        c.close()


def _gpu_vs_cpu(backend):
    z = _valley()
    c = Case(z, bci="P 15 155 QVAR breach\nE 0 999 FREE\n", bdy=BREACH_BDY)
    try:
        c.run("cpu", res="f64")
        c.run(backend, res="f32")
        a, b = c.out(".max", res="f64"), c.out(".max", res="f32")
        assert np.nanmax(np.abs(a - b)) < 0.01, np.nanmax(np.abs(a - b))
        wa, wb = a > 0.1, b > 0.1
        assert (wa & wb).sum() / max((wa | wb).sum(), 1) >= 0.99
    finally:
        c.close()


def test_boann9_acc_float32_cpu_build_matches_float64():
    need_cpu_build()
    _gpu_vs_cpu("cpu32")


def _need_opencl():
    from boann.hydro import opencl_backend as ob
    try:
        if not ob.devices():
            raise Skip("no OpenCL device")
    except Skip:
        raise
    except Exception as e:
        raise Skip("no OpenCL ({})".format(e))


def test_boann9_acc_opencl_matches_float64():
    need_cpu_build()
    _need_opencl()
    _gpu_vs_cpu("opencl")


def test_boann9_acc_metal_matches_float64():
    need_cpu_build()
    from boann.hydro import backends as be
    ok, why = be.metal_available()
    if not ok:
        raise Skip("no Metal GPU ({})".format(why))
    _gpu_vs_cpu("metal")
