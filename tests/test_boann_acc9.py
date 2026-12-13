"""Boann 9 clean-room ACC engine (boann/hydro/engine_acc9.py + kernels_acc9.metal),
against the acceptance gates of the Boann 9.0 clean-engine spec that a cloud runner can check:
lake at rest with every edge kind, closed-box mass, inflow and rainfall balance, the breach inflow
cell not depending on cfl, Manning normal depth, water-level edges filling and draining, the
breach-in-terrain outputs, gauges, CPU threads 1 == N bit for bit, and the float32 GPU arithmetic
(CPU float32 build, and OpenCL when a device is present) against the float64 CPU engine."""

# boann9_acc_dry_tile_skip_changes_nothing is not decorated in DamSafety_Runner (it is only in
# that file's __main__ list); it is a test here.
import os
import shutil
import tempfile

import numpy as np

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


def test_boann9_acc_opencl_matches_float64():
    need_cpu_build()
    from boann.hydro import opencl_backend as ob
    try:
        if not ob.devices():
            raise Skip("no OpenCL device")
    except Skip:
        raise
    except Exception as e:
        raise Skip("no OpenCL ({})".format(e))
    _gpu_vs_cpu("opencl")


def test_boann9_acc_metal_matches_float64():
    need_cpu_build()
    from boann.hydro import backends as be
    ok, why = be.metal_available()
    if not ok:
        raise Skip("no Metal GPU ({})".format(why))
    _gpu_vs_cpu("metal")
