"""Boann 17.0.7: the speeds ACC, accq and NIT show (.maxVc, .maxDV, point gauges). They carry a discharge,
which follows late where water thins within a few steps, and q / h read hundreds of m/s there."""
import csv
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from common import need_cpu_build
from test_boann_acc9 import _asc, _read

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
G = 9.81


def _run(z, dx, bci, bdy, n, sim, solver, extra="", args=(), points=None):
    """{ext: grid} of a run, and its _points.csv rows when points is given."""
    d = tempfile.mkdtemp(prefix="shown_")
    try:
        _asc(os.path.join(d, "dem.asc"), z, dx)
        files = {"run.bci": bci, "run.bdy": bdy,
                 "run.par": "DEMfile dem.asc\nresroot run\ndirroot res\nsim_time {0:g}\ninitial_tstep 10\n"
                            "massint 300\nsaveint {1:g}\nfpfric {2:g}\nacceleration\nbcifile run.bci\n"
                            "bdyfile run.bdy\n{3}".format(sim, sim + 10, n, extra)}
        if points is not None:
            files["points.csv"] = points
            files["run.par"] += "pointfile points.csv\nncint 5\n"
        for name, text in files.items():
            with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                f.write(text)
        r = subprocess.run([sys.executable, os.path.join(ROOT, "boann.py"), "run", os.path.join(d, "run.par"),
                            "--solver", solver, "--backend", "cpu", *args], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        out = {e: _read(os.path.join(d, "res", "run" + e)) for e in (".max", ".maxVc", ".maxDV")}
        rows = None
        if points is not None:
            with open(os.path.join(d, "res", "run_points.csv"), encoding="utf-8") as f:
                rows = list(csv.reader(f))
        return out, rows
    finally:
        shutil.rmtree(d, True)


def _steep_rough_valley():
    """A 3 % valley of 4 m cells, 0.3 m of roughness, two road banks; 600 m3/s let in at its head."""
    dx, ny, nx = 4.0, 50, 160
    X, Y = np.meshgrid(np.arange(nx) * dx, np.arange(ny) * dx)
    yc = ny * dx / 2 + 20 * np.sin(X / 90)
    off = np.abs(Y - yc)
    z = 100 - 0.03 * X + np.minimum(off * 0.25, 12) - np.where(off < 8, 1.5, 0)
    for xr in (200, 420):
        z += np.where((np.abs(X - xr) < 6) & (off > 10), 3.0, 0)
    z += np.random.default_rng(1).normal(0, 0.3, z.shape)
    jc = int(round(yc[0, 3] / dx))
    bci = "".join("P {:g} {:g} QVAR b\n".format(3.5 * dx, (ny - 1 - (jc + k)) * dx + dx / 2)
                  for k in range(-2, 3)) + "E 0 9999 FREE\n"
    bdy = "b\nb\n4 seconds\n0 0\n30 300\n30 420\n3 720\n"
    return z, dx, bci, bdy


def _no_spikes(solver, extra=""):
    need_cpu_build()
    z, dx, bci, bdy = _steep_rough_valley()
    out, _ = _run(z, dx, bci, bdy, 0.05, 720.0, solver, extra)
    v, h, dv = out[".maxVc"], out[".max"], out[".maxDV"]
    # q / h read 100s of m/s here; the full equations (FV1) stay under 10
    assert 5.0 < np.nanmax(v) < 35.0, np.nanmax(v)
    assert np.nanmax(dv) < 200.0, np.nanmax(dv)
    assert np.nanmax(h) > 3.0


def test_acc_shows_no_false_speed_where_water_thins():
    _no_spikes("acc")


def test_accq_shows_no_false_speed_where_water_thins():
    _no_spikes("accq")


def test_nit_shows_no_false_speed_where_water_thins():
    _no_spikes("nit", "subgrid 2\n")


def _chute(solver, extra="", points=None):
    """Steady flow down a smooth 10 % chute: Froude 4, well over the bound of 2 for other flow."""
    need_cpu_build()
    dx, nx, ny, n, S, q = 4.0, 100, 4, 0.02, 0.1, 6.0
    z = np.tile(100.0 - S * dx * np.arange(nx), (ny, 1))
    bci = "".join("P 2 {:g} QVAR b\n".format(j * dx + dx / 2) for j in range(ny)) + "E 0 9999 FREE\n"
    out, rows = _run(z, dx, bci, "b\nb\n3 seconds\n0 0\n{0} 120\n{0} 600\n".format(q), n, 600.0, solver,
                     extra, ("--outputs", "none") if points is None else (), points)
    h = (q * n / S ** 0.5) ** 0.6
    assert q / h > 3.5 * (G * h) ** 0.5
    mid = out[".maxVc"][:, 40:80]
    # the peak is that of the front running down the dry chute, over the steady speed: ACC piles it up to
    # 12 to 14 m here (1.48 times on accq since 18.0.0, which has no 10 m cap; 1.27 before)
    assert mid.min() > 0.96 * q / h and mid.max() < 1.6 * q / h, (mid.min(), mid.max(), q / h)
    return q / h, rows


def test_acc_shows_the_speed_of_a_steep_smooth_chute():
    u, rows = _chute("acc", points="mid,240,8\n")
    head = [c.lower() for c in rows[0]]
    k = next(i for i, c in enumerate(head) if "speed" in c)
    assert abs(float(rows[-1][k]) / u - 1.0) < 0.04, (rows[0], rows[-1], u)


def test_accq_shows_the_speed_of_a_steep_smooth_chute():
    _chute("accq")


def test_sampled_velocity_is_bounded_like_the_peak_speed():
    """tracker.cell_velocity: a late discharge over thin water is held; a frictionless cell is not."""
    from boann.hydro import tracker
    qx, qy = np.full((3, 6), 5.0), np.zeros((4, 5))
    h = np.full((3, 5), 0.1)
    top = 2.0 * (G * 0.1) ** 0.5
    eta = np.full((3, 5), 10.0)
    eta[1, 1] = np.nan
    u, v = tracker.cell_velocity(qx, qy, h, surface=(eta, np.full((3, 5), 0.05), 4.0, h))
    assert np.allclose(u, top) and np.all(v == 0.0)
    u, _v = tracker.cell_velocity(-qx, qy, h, surface=(eta, np.full((3, 5), 0.05), 4.0, h))
    assert np.allclose(u, -top)
    u, _v = tracker.cell_velocity(qx, qy, h, surface=(eta, np.zeros((3, 5)), 4.0, h))
    assert np.allclose(u, 50.0)


def test_nit_gauge_shows_a_channel_narrower_than_its_cell():
    """A 1 m deep, one-pixel channel in 4-pixel cells, steady: the gauge shows its speed, as .maxVc does,
    though the cell's mean depth is a quarter of the channel's."""
    need_cpu_build()
    dx, nx, ny, n, S = 4.0, 160, 12, 0.03, 0.02
    z = np.tile(100.0 - S * dx * np.arange(nx), (ny, 1)) + 5.0
    z[5] -= 5.0
    q = S ** 0.5 / n                                 # m2/s of the channel at a depth of 1 m
    out, rows = _run(z, dx, "P 2 {:g} QVAR b\nE 0 9999 FREE\n".format((ny - 1 - 5) * dx + dx / 2),
                     "b\nb\n3 seconds\n0 0\n{0:g} 120\n{0:g} 1200\n".format(q), n, 1200.0, "nit",
                     "subgrid 4\n", (), "mid,320,26\n")
    u = float(rows[-1][-1])
    assert abs(u / q - 1.0) < 0.05, (u, q, rows[-1])


def test_nit_peak_speed_does_not_depend_on_the_channel_share_of_its_cell():
    """A surge down a flat-floored channel between walls, 8-pixel cells: the channel one pixel wide has the
    peak speeds it has 8 pixels wide. The bound went by the face's mean depth, an eighth of the
    channel's there, and showed the narrow one up to 25 % slow (17.0.7)."""
    need_cpu_build()
    dx, r, nx, n, q = 4.0, 8, 320, 0.03, 8.0
    peak = []
    for rows in (range(r, 2 * r), [r + 3]):
        z = np.full((3 * r, nx), 110.0)
        bci = "E 0 9999 FREE\n"
        for j in rows:
            z[j] = 100.0 - 0.001 * dx * np.arange(nx)
            bci += "P 14 {:g} QVAR b\n".format((3 * r - 1 - j) * dx + dx / 2)
        out, _ = _run(z, dx, bci, "b\nb\n4 seconds\n0 0\n{0:g} 10\n{0:g} 300\n0 310\n".format(q), n, 900.0,
                      "nit", "subgrid {}\n".format(r))
        peak.append(out[".maxVc"][r + 3, 8:300:8])
    ratio = peak[1] / peak[0]                        # the front's peaks wander by some percent
    assert abs(ratio.mean() - 1.0) < 0.03 and np.abs(ratio - 1.0).max() < 0.12, ratio
