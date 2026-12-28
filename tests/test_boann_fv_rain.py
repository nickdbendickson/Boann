"""Boann 16.0.0: rain on deep water in the finite-volume solvers (FV1, FV2, DG2 and the quadtree FV1).

They compute in float32 on every backend. Up to 15.0.0 a step's few micrometres of rain were rounded
away, or up, the same way at each step: a flat pool gained 0 to 181 % of the rain booked. With rain each
cell now keeps what rounding leaves over of its depth (mf_add, mf_add_rk; vmax's third grid) for its next
step. ACC's own tests of the same are in test_boann_acc9.py.

    python3 tests/run_tests.py fv_rain
"""
import filecmp
import os

import numpy as np

from boann.hydro import backends as be
from boann.hydro import engine_fv, engine_fvq, qtmesh
from common import kernel_source, need_cpu_build, need_metal
from test_boann_acc9 import Case, _need_opencl, _rain_pool

SOLVERS = {"fv": lambda p, **k: engine_fv.run_par(p, order=1, **k),
           "fv2": lambda p, **k: engine_fv.run_par(p, order=2, **k),
           "fv2h": lambda p, **k: engine_fv.run_par(p, order=2, one_stage=True, **k),
           "dg2": lambda p, **k: engine_fv.run_par(p, order=3, **k),
           "fvq": lambda p, **k: engine_fvq.run_par(p, **k)}
RAIN = "c\n2 seconds\n{0:g} 0\n{0:g} 1e6\n"


def _holds(backend, what, names, z, depth, extra="", fell=None, levels=None, **kw):
    """Each solver's closed deck holds the water booked, to the spacing of float32 numbers at its depth
    (what a cell can have left over is half of that) and 0.1 %: ACC's yardstick (_deep_rain)."""
    c = Case(z, extra=extra, **kw)
    try:
        for name in names:
            k = {} if levels is None or name != "fvq" else {"levels": levels}
            s = SOLVERS[name](c.par, backend=backend, **k)
            most = np.spacing(np.float32(depth)) * z.size * c.dx ** 2 + 1e-3 * s["injected_m3"]
            assert s["rain_m3"] > 0.0 and s["clipped_m3"] == 0.0, (name, what, s["rain_m3"])
            assert abs(s["mass_error_m3"]) < most, (name, backend, what, depth, c.dx, s["mass_error_m3"],
                                                    s["injected_m3"])
            if fell is not None:                # ... and what was booked is what fell
                gross = s.get("rain_gross_m3", s["rain_m3"])
                assert abs(gross - fell) < 0.01 * fell, (name, what, gross, fell)   # to a step
    finally:
        c.close()


def _deep_rain(backend):
    z = np.zeros((6, 6))
    area = z.size * 8100.0
    names = tuple(SOLVERS)
    for depth, rate in ((5.0, 2.0), (70.0, 20.0), (90.0, 12.5), (300.0, 5.0)):
        _holds(backend, "a still pool", names, z, depth, dx=90.0, start=z + depth, sim=1800.0, n=0.03,
               rain=RAIN.format(rate), fell=rate / 2000.0 * area)
    _holds(backend, "small cells", names, z, 70.0, dx=10.0, start=z + 70.0, sim=300.0, n=0.03,
           rain=RAIN.format(100.0), fell=100.0 / 12000.0 * 3600.0)
    # losses: each cell gets a share, and run-on takes water off a pool between two steps
    for extra in ("losses scs\ncn 80\n", "losses greenampt\nga_ks 5\nga_psi 50\nga_dtheta 0.2\nrunon\n"):
        _holds(backend, extra, names, z, 150.0, extra=extra, dx=90.0, start=z + 150.0, sim=1800.0,
               n=0.03, rain=RAIN.format(100.0), fell=0.05 * area)
    _holds(backend, "p-adaptive", ("dg2",), z, 70.0, extra="padaptive\n", dx=90.0, start=z + 70.0,
           sim=1800.0, n=0.03, rain=RAIN.format(20.0))
    # the runoff of a pool's banks, which the flow between cells spreads in as small amounts
    z, h = _rain_pool(22, 21)
    _holds(backend, "a pool with banks", names, np.where(h > 0.0, -130.0, z), 150.0, dx=90.0,
           start=np.where(h > 0.0, 150.0, 0.0), sim=1800.0, n=0.04, rain=RAIN.format(5.0))
    # an inflow at one cell of a lake, while it rains
    z = np.zeros((20, 20))
    _holds(backend, "an inflow", names, z, 70.0, dx=90.0, start=z + 70.0, sim=1800.0, n=0.03,
           rain=RAIN.format(0.5), bci="P 945 945 QVAR in\n",
           bdy="c\nin\n2 seconds\n{0:.9g} 0\n{0:.9g} 1e6\n".format(1.0 / 90.0))
    # coarse quadtree cells
    z = np.zeros((32, 32))
    lev = np.full(qtmesh.tiles_of(32, 32), 2, int)
    _holds(backend, "coarse cells", ("fvq",), z, 70.0, levels=lev, dx=30.0, start=z + 70.0, sim=1800.0,
           n=0.03, rain=RAIN.format(5.0), fell=2.5e-3 * z.size * 900.0)


def test_boann_fv_rain_is_all_kept_at_any_depth():
    """16.0.0: light and heavy rain on 5 to 300 m of water, with losses, runoff, an inflow and coarse
    quadtree cells, is all on the grid."""
    need_cpu_build()
    _deep_rain("cpu")


def test_boann_fv_rain_opencl_is_all_kept_at_any_depth():
    """the same through OpenCL"""
    need_cpu_build()
    _need_opencl()
    _deep_rain("opencl")


def test_boann_fv_rain_metal_is_all_kept_at_any_depth():
    """the same on an Apple GPU"""
    need_metal()
    _deep_rain("metal")


def _still_lake(backend):
    x, y = np.meshgrid(np.arange(24), np.arange(24))
    z = 30.0 + 28.0 * np.sin(x / 5.0) * np.cos(y / 6.0)
    c = Case(z, dx=30.0, start=66.0 - z, sim=1800.0, n=0.03, rain=RAIN.format(20.0))
    try:
        for name, run in SOLVERS.items():
            s = run(c.par, backend=backend)
            speed = np.nanmax(c.out(".maxVc"))
            rise = c.out(".max") - (66.0 - z)
            assert speed <= (0.002 if name == "dg2" else 0.0005), (name, backend, speed)
            assert np.abs(rise - 0.01).max() < 6e-4, (name, backend, rise.min(), rise.max())   # %.3f
            assert abs(s["mass_error_m3"]) < 0.02 * s["rain_m3"], (name, backend, s["mass_error_m3"])
    finally:
        c.close()


def test_boann_fv_rain_leaves_a_lake_at_rest():
    """Rain on a lake 8 to 64 m deep over uneven ground lifts it evenly and starts no current. In 15.0.0
    each depth range gained its own share of it."""
    need_cpu_build()
    _still_lake("cpu")


def test_boann_fv_rain_opencl_leaves_a_lake_at_rest():
    """the same through OpenCL"""
    need_cpu_build()
    _need_opencl()
    _still_lake("opencl")


def test_boann_fv_rain_metal_leaves_a_lake_at_rest():
    """the same on an Apple GPU"""
    need_metal()
    _still_lake("metal")


def test_boann_fv_rain_of_zero_is_no_rain():
    """A rainfall file of 0 mm/h throughout writes the files of the deck without the word, byte for byte:
    the kernels keep what rounding leaves over only where some rain falls in the run."""
    need_cpu_build()
    x = np.arange(30) * 10.0
    z = 20.0 - 0.01 * x + 0.02 * np.arange(20)[:, None]
    z[5:12, 10:20] = -15.0
    start = np.where(z < 0.0, 30.0, 0.0)
    kw = dict(start=start, sim=600.0, n=0.03, saveint=300.0, bci="E 0 200 FREE\nP 15 105 QVAR q\n",
              bdy="c\nq\n2 seconds\n0.4 0\n0.4 1e6\n",
              extra="qt_dryskip 0\n")           # else fvq skips dry tiles without the word only
    a, b = Case(z, **kw), Case(z, rain=RAIN.format(0.0), **kw)
    try:
        for name, run in SOLVERS.items():
            for c in (a, b):
                run(c.par, backend="cpu")
            ra, rb = (os.path.join(c.d, "res") for c in (a, b))
            names = sorted(os.listdir(ra))
            assert "run.max" in names and names == sorted(os.listdir(rb)), (name, names)
            assert not filecmp.cmpfiles(ra, rb, names, shallow=False)[1], name
    finally:
        a.close()
        b.close()


def _thin_runoff(backend):
    y, x = np.mgrid[0:20, 0:20].astype(float)
    # 10 mm/h on a plot of 1 m cells runs off over a free edge at 1e-5 m3/s a cell: booked to 1e-4, 18 % too
    # much of it was
    c = Case(10.0 + 0.02 * (20.0 - x), dx=1.0, sim=3600.0, n=0.03, rain=RAIN.format(10.0),
             bci="E 0 1e9 FREE\n")
    # a pond that a water-level edge fills by a trickle
    e = Case(0.0 * x, dx=1.0, sim=600.0, n=0.03, rain=RAIN.format(1.0), start=0.0 * x + 0.05,
             bci="W 0 1e9 HFIX 0.0505\n")
    try:
        for name, run in SOLVERS.items():
            s = run(c.par, backend=backend)
            assert s["outflow_m3"] > 0.5 * s["rain_m3"], (name, backend, s["outflow_m3"])
            assert abs(s["mass_error_m3"]) < 1e-3 * s["rain_m3"], (name, backend, s["mass_error_m3"],
                                                                   s["rain_m3"])
            with open(os.path.join(c.d, "res", "run.mass"), encoding="utf-8") as f:
                rate = float(f.read().split("\n")[-2].split()[8])
            steady = 0.01 / 3600.0 * c.dx ** 2 * x.size
            assert abs(rate - steady) < 0.05 * steady, (name, backend, rate, steady)
            if name != "fvq":                   # which has no water-level edges
                s = run(e.par, backend=backend)
                came = s["injected_m3"] - s["rain_m3"]
                assert came > 0.01 and abs(s["mass_error_m3"]) < 0.01 * came, (name, backend, came,
                                                                               s["mass_error_m3"])
    finally:
        c.close()
        e.close()


def test_boann_fv_rain_books_thin_runoff_at_the_edges():
    """What runs off a small plot, a hundred thousandth of a m3/s a cell, is booked as it is. Up to 15.0.0 each
    cell's flow was rounded to 1e-4 m3/s and correct runs warned of volume errors of up to 18 %."""
    need_cpu_build()
    _thin_runoff("cpu")


def test_boann_fv_rain_opencl_books_thin_runoff_at_the_edges():
    """the same through OpenCL"""
    need_cpu_build()
    _need_opencl()
    _thin_runoff("opencl")


def test_boann_fv_rain_metal_books_thin_runoff_at_the_edges():
    """the same on an Apple GPU"""
    need_metal()
    _thin_runoff("metal")


def test_boann_fv_rain_books_a_flood_over_the_edge():
    """A dam 80 m high gone at once sends more than 215,000 m3/s over the grid's edge, where the count of FV2
    and DG2 ran over and began again from 0; where it rains it holds 2 million."""
    need_cpu_build()
    y, x = np.mgrid[0:40, 0:80].astype(float)
    z = 32.0 + 1.6 * np.abs(y - 19.5) - 0.32 * x
    c = Case(z, dx=90.0, start=np.where(x < 25, np.maximum(80.0 - z, 0.0), 0.0), sim=900.0, n=0.04,
             rain=RAIN.format(1.0), bci="E 0 1e9 FREE\n")
    try:
        for name, run in SOLVERS.items():
            s = run(c.par, backend="cpu")
            with open(os.path.join(c.d, "res", "run.mass"), encoding="utf-8") as f:
                peak = max(float(ln.split()[8]) for ln in f.read().split("\n")[1:] if ln)
            assert peak > 2.2e5, (name, peak)
            assert abs(s["mass_error_m3"]) < 1e-5 * s["initial_volume_m3"], (name, s["mass_error_m3"])
    finally:
        c.close()


def test_boann_fv_rain_leaves_nothing_over_in_an_emptied_cell():
    """A cell pumped dry has no water, so what rounding left over of its depth goes too."""
    need_cpu_build()
    rng = np.random.default_rng(0)
    z = np.zeros((12, 12))
    start = 0.01 * (1.0 + rng.random(z.shape))
    at = [(r, c) for r in range(1, 12, 3) for c in range(1, 12, 3)]
    q = 0.3 * (1.0 + rng.random(len(at)))
    c = Case(z, start=start, sim=10.0, n=0.03, rain=RAIN.format(20.0),
             bci="".join("P {} {} QVAR q{}\n".format(10 * i + 5, 115 - 10 * r, k)
                         for k, (r, i) in enumerate(at)),
             bdy="c\n" + "".join("q{0}\n2 seconds\n{1:.9g} 0\n{1:.9g} 1e6\n".format(k, -v)
                                 for k, v in enumerate(q)))
    seen = {}
    was = engine_fv.Engine.batch, engine_fvq.Engine.batch

    def spy(batch):
        def run(self, *a, **k):
            seen["eng"] = self
            return batch(self, *a, **k)
        return run
    engine_fv.Engine.batch, engine_fvq.Engine.batch = (spy(b) for b in was)
    try:
        for name, run in SOLVERS.items():
            s = run(c.par, backend="cpu")
            a = seen["eng"].a
            h = a["Uh"][0::3] if "Uh" in a else a["h"]
            left = a["vmax"][2 * h.size:3 * h.size]
            assert s["clipped_m3"] > 0.0 and (h == 0.0).sum() >= 10, (name, s["clipped_m3"])
            assert not left[h == 0.0].any() and left[h > 0.0].any(), name
    finally:
        engine_fv.Engine.batch, engine_fvq.Engine.batch = was
        c.close()


def test_boann_fv_rain_grids_are_there_only_when_it_rains():
    """Without rain the kernels' buffers are 15.0.0's; with it vmax grows by one grid a cell (FV1, fvq)
    or two (FV2, DG2, whose second stage needs the step's start too)."""
    for lay, args, more in ((be.fv_buffer_layout, (20, 30, 1, 2, 9), 1),
                            (be.fv2_buffer_layout, (20, 30, 1, 2, 9), 2),
                            (be.fv2h_buffer_layout, (20, 30, 1, 2, 9), 1),
                            (be.dg2_buffer_layout, (20, 30, 1, 2, 9), 2),
                            (be.fvq_buffer_layout, (600, 1300, 2400, 1, 2, 9), 1)):
        dry, wet = lay(*args), lay(*args, rain=True)
        assert [n for n, _d, _c in dry] == [n for n, _d, _c in wet]
        grown = {n: (c, k) for (n, _d, c), (_n, _e, k) in zip(dry, wet) if c != k}
        assert grown == {"vmax": (1200, 1200 + more * 600)}, (lay.__name__, grown)


def test_boann_fv_rain_kernels_share_the_sum():
    """mf_add and the booking of the edges' flow are word for word the same in the four kernel files, and
    mf_add_rk in the two-stage ones."""
    def func(src, name):
        i = src.index(" {}(".format(name), src.index("inline float mf_add(") - 20)
        return src[i:src.index("\n}\n", i)]
    files = [kernel_source("kernels_{}.metal".format(k)) for k in ("fv", "fvq", "fv2", "dg2")]
    for name in ("mf_add", "mf_book", "mf_booked"):
        assert len({func(s, name) for s in files}) == 1, name
    assert func(files[2], "mf_add_rk") == func(files[3], "mf_add_rk")
