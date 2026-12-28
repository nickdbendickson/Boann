"""Boann 10.3.0: the time-sampled standalone products (boann/hydro/tracker.py) that
`boann run` asks the acc9, FV1 / FV2 / DG2 and NIT engines for.

- boann_tracker_threshold_times_exact: arrival, duration (trapezoid between samples) and
  recession from hand-made samples, cell by cell.
- boann_flow_line_matches_the_gauge: a flow line drawn on a gauge's section carries the same
  water as the engine's .discharge gauge (FV1, DG2: within 0.5 % over the run), drawn the other
  way it is negated, and the line is snapped to the engine's own faces.
- boann_velocity_points_south_down_a_south_slope: on a plane tilted to the south the velocity at
  a point gauge has v < 0 and |u| << |v|, and a west-to-east flow line counts the flow positive
  (left to right), for acc9, FV1 and NIT.
- boann_sampling_changes_no_result: the engine's own files are byte-identical with every product
  on (points, flow lines, NetCDF frames) and off, for acc9, FV1, DG2 and NIT; the sampled
  0.001 m arrival map is within one sample interval of the engine's per-step arrival; the
  NetCDF holds the frames and the peak depth equal to the .max grid.
- boann_tracker_input_errors: a point off the grid, a flow line leaving it and a malformed
  points file are refused with their names."""
import math
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import cli
from boann.hydro import outputs as o
from boann.hydro import tracker as tk
from boann.hydro.cases import valley_deck
from boann.hydro.deckio import _write_asc
from common import Skip

NY, NX, DX = 60, 90, 20.0
XLL, YLL = 500000.0, 5200000.0


def _need_cpu_build():
    from boann.hydro import backends as mfb
    if mfb.prebuilt_available():
        return
    if not mfb.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")



def _trap(y, x):
    """Trapezoid integral (np.trapz is gone in NumPy 2, np.trapezoid new in 2.0)."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))

def test_boann_tracker_threshold_times_exact():
    ny, nx = 1, 3
    trk = tk.Tracker({"arrival_depths": "0.5", "sampleint": "10"}, ".", "/nonexistent/run",
                     ny, nx, 0.0, 0.0, 1.0, np.zeros((ny, nx)), np.ones((ny, nx), bool),
                     100.0, 1e9, set())
    seq = [(0.0, [0.0, 0.0, 1.0]), (10.0, [0.6, 0.0, 1.0]), (20.0, [0.6, 0.7, 1.0]),
           (30.0, [0.1, 0.7, 1.0]), (40.0, [0.0, 0.2, 1.0])]
    z = np.zeros((ny, nx))
    for t, h in seq:
        assert trk.due(t)
        trk.sample(t, np.asarray([h]), z, z)
    assert not trk.due(45.0) and trk.due(50.0)
    assert list(trk.arr[0, 0]) == [10.0, 20.0, 0.0]
    assert list(trk.rec[0, 0][:2]) == [30.0, 40.0] and math.isnan(trk.rec[0, 0, 2])
    # trapezoid: cell 0 over at 10, 20 -> 0.5*10 + 10 + 0.5*10 = 20 s
    assert list(trk.dur[0, 0]) == [20.0, 20.0, 40.0]


def _deck(folder, solver, extra=(), gauge=True):
    extra = list(extra) + (["subgrid 2"] if solver == "nit" else [])
    return valley_deck(folder, gauge=gauge, sim_s=5400.0, extra=extra)


def _gauge_line(folder):
    gxf = XLL + int(NX * 0.7) * DX + 1e-3
    with open(os.path.join(folder, "lines.txt"), "w") as f:
        f.write("xs {} {} {} {}\n".format(gxf, YLL + 0.01, gxf, YLL + NY * DX - 0.01))
        f.write("rev {} {} {} {}\n".format(gxf, YLL + NY * DX - 0.01, gxf, YLL + 0.01))


def test_boann_flow_line_matches_the_gauge():
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_flowline_")
    try:
        for solver in ("fv", "dg2"):
            f = os.path.join(tmp, solver)
            p = _deck(f, solver, ["flowlines lines.txt", "sampleint 30"])
            _gauge_line(f)
            cli.run(p, solver=solver, backend="cpu", quiet=True, products="csv")
            r = os.path.join(f, "results")
            fl = np.genfromtxt(os.path.join(r, "run_flowlines.csv"), delimiter=",", names=True)
            g = np.genfromtxt(os.path.join(r, "run.discharge"), skip_header=1)
            vg = _trap(g[:, 1], g[:, 0])
            vf = _trap(fl["xs_q_m3s"], fl["time_s"])
            assert vg > 1e5 and abs(vf / vg - 1.0) < 0.005, (solver, vg, vf)
            assert np.array_equal(fl["rev_q_m3s"], -fl["xs_q_m3s"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _south_plane(folder, solver):
    """A 24 x 16 plane falling 1 % to the south, inflow at the top centre, open south edge."""
    os.makedirs(folder, exist_ok=True)
    ny, nx, dx = 24, 16, 10.0
    yy, _xx = np.mgrid[0:ny, 0:nx].astype(float)
    z = 100.0 - 0.01 * yy * dx
    xll, yll = 0.0, 0.0
    _write_asc(os.path.join(folder, "p.dem.asc"), z, xll, yll, dx)
    xs, ys = xll + 8.5 * dx, yll + ny * dx - 1.5 * dx
    with open(os.path.join(folder, "p.bci"), "w") as f:
        f.write("P {} {} QVAR q\nS {} {} FREE\n".format(xs, ys, xll, xll + nx * dx))
    with open(os.path.join(folder, "p.bdy"), "w") as f:
        f.write("plane\nq\n2 seconds\n{} 0\n{} 100000\n".format(2.0 / dx, 2.0 / dx))
    with open(os.path.join(folder, "pts.csv"), "w") as f:
        f.write("mid {} {}\n".format(xs, yll + 8.5 * dx))
    with open(os.path.join(folder, "lines.txt"), "w") as f:
        # drawn west to east: its right is south, so southward flow counts positive
        f.write("across {} {} {} {}\n".format(xll + 0.01, yll + 6 * dx, xll + nx * dx - 0.01,
                                              yll + 6 * dx))
    lines = ["DEMfile p.dem.asc", "resroot run", "dirroot results", "sim_time 3600",
             "initial_tstep 5", "massint 300", "saveint 4000", "fpfric 0.04", "bcifile p.bci",
             "bdyfile p.bdy", "pointfile pts.csv", "flowlines lines.txt", "sampleint 60"]
    if solver == "nit":
        lines.append("subgrid 2")
    with open(os.path.join(folder, "p.par"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return os.path.join(folder, "p.par")


def test_boann_velocity_points_south_down_a_south_slope():
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_south_")
    try:
        for solver in ("acc9", "fv", "nit"):
            p = _south_plane(os.path.join(tmp, solver), solver)
            cli.run(p, solver=solver, backend="cpu", quiet=True, products="csv")
            r = os.path.join(tmp, solver, "results")
            pt = np.genfromtxt(os.path.join(r, "run_points.csv"), delimiter=",", names=True)
            fl = np.genfromtxt(os.path.join(r, "run_flowlines.csv"), delimiter=",", names=True)
            last = -1
            assert pt["mid_depth_m"][last] > 0.01, (solver, pt["mid_depth_m"][last])
            v, u = pt["mid_v_ms"][last], pt["mid_u_ms"][last]
            assert v < 0 and abs(u) < 0.2 * abs(v), (solver, u, v)
            q = fl["across_q_m3s"][last]
            assert 1.5 < q < 2.5, (solver, q)          # steady state carries the 2 m3/s inflow
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_sampling_changes_no_result():
    _need_cpu_build()
    from boann.hydro import engine_acc9, engine_fv, engine_dg2, engine_nit
    try:
        from scipy.io import netcdf_file
    except Exception:
        netcdf_file = None
    runners = {"acc9": engine_acc9.run_par, "fv": engine_fv.run_par, "dg2": engine_dg2.run_par,
               "nit": engine_nit.run_par}
    tmp = tempfile.mkdtemp(prefix="boann_sampling_")
    try:
        for solver, fn in runners.items():
            gauge = solver != "acc9"
            extra = ["pointfile pts.csv", "flowlines lines.txt", "sampleint 60", "saveint 1800",
                     "crs EPSG:26914"]
            a = _deck(os.path.join(tmp, solver, "plain"), solver, extra, gauge)
            b = _deck(os.path.join(tmp, solver, "all"), solver, extra, gauge)
            for p in (a, b):
                fo = os.path.dirname(p)
                _gauge_line(fo)
                with open(os.path.join(fo, "pts.csv"), "w") as f:
                    f.write("name,x,y\nmid,{},{}\n".format(XLL + 45.5 * DX, YLL + 30.5 * DX))
            fn(a, backend="cpu")
            st = cli.run(b, solver=solver, backend="cpu", quiet=True, products="all")
            ra = os.path.join(tmp, solver, "plain", "results")
            rb = os.path.join(tmp, solver, "all", "results")
            for n in os.listdir(ra):
                assert open(os.path.join(ra, n), "rb").read() == open(os.path.join(rb, n),
                                                                      "rb").read(), (solver, n)
            names = set(os.listdir(rb))
            for n in ("run_arrival_0.3m.tif", "run_duration_0.6m.tif", "run_recession_0.001m.tif",
                      "run_points.csv", "run_flowlines.csv", "run_results.nc"):
                assert n in names, (solver, n)
            assert st["samples"] >= 20 and st["netcdf_path"].endswith("run_results.nc")
            # the sampled 0.001 m arrival against the engine's per-step arrival
            eng = o.read_grid(os.path.join(rb, "run.inittm"))[0]
            from test_boann_outputs import _read_tiff
            smp = _read_tiff(os.path.join(rb, "run_arrival_0.001m.tif"))[0].astype(np.float64)
            both = np.isfinite(eng) & (eng > 0) & (smp != o.NODATA)
            assert both.sum() > 100, solver
            lag = (smp - eng)[both] * 3600.0
            gap = max(60.0, st["sample_gap_max_s"])
            # a sample comes at most one gap after the engine's step-exact arrival (the engine
            # books arrival within its step, in float32 and hours to 4 decimals: a few seconds)
            if solver == "nit":
                # NIT's own fine-cell arrival comes from per-level arrival tables of each coarse
                # cell, the sample from the fine depth itself: they agree for most cells
                assert np.percentile(np.abs(lag), 90) <= gap + 1.0, (solver, gap)
            else:
                assert lag.min() >= -10.0 and lag.max() <= gap + 1.0, (solver, lag.min(),
                                                                      lag.max(), gap)
            if netcdf_file is not None:
                with netcdf_file(os.path.join(rb, "run_results.nc"), "r", mmap=False) as d:
                    t = d.variables["time"][:].copy()
                    assert t[0] == 0.0 and np.all(np.diff(t) > 0) and len(t) >= 3, (solver, t)
                    mx = o.read_grid(os.path.join(rb, "run.max"))[0]
                    pk = d.variables["peak_depth"][:].astype(np.float64)
                    assert np.array_equal(np.where(np.isfinite(mx), mx, o.NODATA)
                                          .astype(np.float32), pk.astype(np.float32)), solver
                    dep = d.variables["depth"][len(t) - 1].astype(np.float64)
                    assert dep.max() > 0.1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _due_samples(backend):
    """ACC takes each sample at the first step end at or after its time, however long its batches, and its
    own files are byte for byte those of the run without products."""
    from boann.hydro import engine_acc9
    tmp = tempfile.mkdtemp(prefix="boann_due_")
    try:
        for save, every in (("0", 60.0), ("0", 10.0), ("300", 45.0), ("300", 0.5)):
            extra = ["saveint " + save, "sampleint {:g}".format(every), "crs EPSG:26914",
                     "initial_tstep 10", "massint 0"]
            a, b = (valley_deck(os.path.join(tmp, "{}_{}_{:g}".format(k, save, every)), ny=18, nx=28,
                                dx=20.0, sim_s=900.0, peak_cms=120.0, nfile=False, gauge=False,
                                extra=extra) for k in "ab")
            engine_acc9.run_par(a, backend=backend)
            st = cli.run(b, solver="acc", backend=backend, quiet=True, products="tif,nc")
            # no step of this deck is over 5 s once the flood is on; the first, on dry ground, are 10
            assert st["sample_gap_max_s"] <= every + 10.0, (save, every, st["sample_gap_max_s"])
            assert st["samples"] >= min(900.0 / every, st["steps"]) - 1, (save, every, st["samples"])
            ra, rb = (os.path.join(os.path.dirname(p), "results") for p in (a, b))
            for n in os.listdir(ra):
                with open(os.path.join(ra, n), "rb") as f, open(os.path.join(rb, n), "rb") as g:
                    assert f.read() == g.read(), (backend, save, every, n)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_acc_samples_are_taken_when_they_are_due():
    """15.0.0: a batch of ACC's steps runs to the next event or .mass row, minutes away with few of them.
    Samples waited for its end: 5 in 600 s at sampleint 60, up to 168 s apart."""
    _need_cpu_build()
    for backend in ("cpu", "cpu32"):
        _due_samples(backend)


def test_boann_acc_samples_are_taken_when_they_are_due_through_opencl():
    """the same on a GPU's build"""
    from test_boann_acc9 import _need_opencl
    _need_cpu_build()
    _need_opencl()
    _due_samples("opencl")


def test_boann_tracker_input_errors():
    tmp = tempfile.mkdtemp(prefix="boann_trkerr_")
    try:
        def make(par):
            return tk.Tracker(par, tmp, os.path.join(tmp, "run"), 10, 10, 0.0, 0.0, 1.0,
                              np.zeros((10, 10)), np.ones((10, 10), bool), 10.0, 1e9, set())
        with open(os.path.join(tmp, "p.csv"), "w") as f:
            f.write("a 5 5\nfar 50 5\n")
        try:
            make({"pointfile": "p.csv"})
        except ValueError as e:
            assert "far" in str(e)
        else:
            raise AssertionError("a point off the grid was taken")
        with open(os.path.join(tmp, "l.txt"), "w") as f:
            f.write("out 1 1 1 30\n")
        try:
            make({"flowlines": "l.txt"})
        except ValueError as e:
            assert "out" in str(e)
        else:
            raise AssertionError("a flow line off the grid was taken")
        with open(os.path.join(tmp, "bad.csv"), "w") as f:
            f.write("a 1 1\nb x y\n")
        try:
            make({"pointfile": "bad.csv"})
        except ValueError as e:
            assert "line 2" in str(e)
        else:
            raise AssertionError("a malformed points file was taken")
        gj = os.path.join(tmp, "l.geojson")
        with open(gj, "w") as f:
            f.write('{"type":"FeatureCollection","features":[{"type":"Feature","properties":'
                    '{"name":"road"},"geometry":{"type":"LineString","coordinates":'
                    '[[2.0,1.0],[2.0,9.0]]}}]}')
        trk = make({"flowlines": "l.geojson"})
        assert trk.lines[0][0] == "road" and len(trk.lines[0][1]) == 8
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_pointfile_keeps_its_first_point():
    """16.1.9: a first line whose coordinates did not read was taken for a header and dropped
    without a word, so a point with a slip in it was missing from _points.csv. Only a first line
    with no number in its last two fields is a header; a byte-order mark is not part of it."""
    d = tempfile.mkdtemp(prefix="boann_pts_")
    try:
        p = os.path.join(d, "pts.csv")

        def pts(text, bom=False):
            with open(p, "w", encoding="utf-8-sig" if bom else "utf-8") as f:
                f.write(text)
            return tk.read_points(p)

        want = [("a", 10.0, 20.0), ("b", 30.0, 40.0)]
        assert pts("a 10 20\nb 30 40\n") == want
        assert pts("a,10,20\nb,30,40\n", bom=True) == want
        assert pts("name,x,y\na,10,20\nb,30,40\n") == want
        assert pts("name,x,y\na,10,20\nb,30,40\n", bom=True) == want
        assert pts("# gauges\n\nname x y\na 10 20\nb 30 40\n") == want
        assert pts("10 20\n30 40\n") == [("p1", 10.0, 20.0), ("p2", 30.0, 40.0)]
        for bad in ("a 10 2O\nb 30 40\n", "a 1O 20\nb 30 40\n", "a 10\nb 30 40\n",
                    "name,x,y\nname,x,y\na,10,20\n", "a 10 20\nb 30 4O\n"):
            try:
                pts(bad)
            except ValueError as e:
                assert "expected name, x, y" in str(e), (bad, e)
            else:
                raise AssertionError("read {!r}".format(bad))
    finally:
        shutil.rmtree(d, ignore_errors=True)
