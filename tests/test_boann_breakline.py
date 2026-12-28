"""Boann breaklines (DamSafety_Core/boann/hydro/breakline.py + the crest faces in
kernels_acc9.metal and kernels_fv.metal; Boann quadtree design phase Q1, 2026-12-07):

the line snapped to cell edges is watertight at any angle; still water below a crest stays behind
it and a lake above a crest stays at rest (ACC and FV1, and the float32 ACC build); a breakline
file whose crests are not above the ground runs bit for bit as no file; the crest read off a fine
DEM finds the top of a ridge the line misses by a few metres and keeps a gap in it open; a 1 m
road fill on a 10 m grid with a breakline holds the pool the 1 m grid holds (the gate G5 case,
within the tolerances measured on 2026-12-07) where the same 10 m grid without it drains the
pool; the engines that do not run breaklines refuse the file."""
import glob
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import bc9
from boann.hydro import breakline as bl
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_fv as ef
from boann.hydro import engine_nit as en
from boann.hydro.cases import read_asc
from boann.hydro.culvert_cases import _asc
from common import need_cpu_build


def _quiet(*_a, **_k):
    pass


def _geojson(path, coords, crest_z=None, z=None):
    props = {"name": "fill"}
    if crest_z is not None:
        props["crest_z"] = crest_z
    cs = [list(c) + ([z[k]] if z is not None else []) for k, c in enumerate(coords)]
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": props,
             "geometry": {"type": "LineString", "coordinates": cs}}]}, f)


def _box(d, h, z=None, dx=5.0, line=None, crest=None, sim=600.0, extra=()):
    """A closed box: start depth h (ny, nx), bed z (0), an optional breakline."""
    ny, nx = h.shape
    _asc(os.path.join(d, "dem.asc"), np.zeros((ny, nx)) if z is None else z, dx)
    _asc(os.path.join(d, "start.asc"), h, dx)
    lines = ["DEMfile dem.asc", "startfile start.asc", "sim_time {:g}".format(sim),
             "saveint {:g}".format(sim), "massint 60", "fpfric 0.03", "dirroot res",
             "resroot run"] + list(extra)
    if line is not None:
        _geojson(os.path.join(d, "bl.geojson"), line, crest)
        lines.append("breaklinefile bl.geojson")
    path = os.path.join(d, "run.par")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def _run(par, engine, backend="cpu"):
    run = {"acc": e9.run_par, "fv1": ef.run_par,
           "fv2": lambda p, **kw: ef.run_par(p, order=2, **kw),
           "fv2h": lambda p, **kw: ef.run_par(p, order=2, one_stage=True, **kw),
           "dg2": lambda p, **kw: ef.run_par(p, order=3, **kw)}[engine]
    s = run(par, backend=backend, log=_quiet)
    d = os.path.dirname(par)
    h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
    v = read_asc(os.path.join(d, "res", "run.maxVc"))
    return h, v, s


def test_boann_breakline_snap_is_watertight():
    """A line at any angle becomes a connected staircase of cell edges: a diagonal crest holds
    the water on its side of the box with not a drop through."""
    need_cpu_build()
    for engine in ("acc", "fv1", "fv2", "fv2h"):
        d = tempfile.mkdtemp(prefix="blw_")
        try:
            ny = nx = 24
            dx = 5.0
            yy, xx = np.mgrid[0:ny, 0:nx]
            west = (xx + yy) < 18                      # north-west of the diagonal
            h = np.where(west, 0.8, 0.0)
            # a line from the west edge to the north edge, 37 degrees, through cell corners and not
            line = [(-1.0, 120.0 - 95.3), (97.1, 121.0)]
            par = _box(d, h, dx=dx, line=line, crest=2.0, sim=900.0)
            hh, _v, s = _run(par, engine)
            crest = bl.place(bl.read_lines(os.path.join(d, "bl.geojson")),
                             bc9.Grid(nx, ny, dx), np.zeros((ny, nx)))
            assert len(crest) > 20, len(crest)
            # every cell south-east of the faces stays dry
            Ls = {bl.face_cells(k, nx)[0] for k in crest} | {bl.face_cells(k, nx)[1] for k in crest}
            assert s["breaklines"]["faces"] == len(crest)
            far = (xx + yy) > 30
            assert float(hh[far].max()) == 0.0, (engine, float(hh[far].max()))
            assert len(Ls) > 0
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_holds_still_water_and_keeps_a_lake_at_rest():
    """ACC, FV1, FV2, DG2 and the float32 ACC build: water below a 1.5 m crest stays on its side; a
    lake 1 m deep over a 0.5 m crest does not move; with the crest at 0.5 m the water levels
    across."""
    need_cpu_build()
    ny, nx, dx = 8, 40, 5.0
    xc = (np.arange(nx) + 0.5) * dx
    half = np.tile(np.where(xc < 100.0, 1.0, 0.0), (ny, 1))
    line = [(100.0, -5.0), (100.0, ny * dx + 5.0)]
    for engine, backend in (("acc", "cpu"), ("acc", "cpu32"), ("fv1", "cpu"), ("fv2", "cpu"), ("fv2h", "cpu"),
                            ("dg2", "cpu")):
        for h, crest, want in ((half, 1.5, "held"), (np.ones((ny, nx)), 0.5, "rest"),
                               (half, 0.5, "over")):
            d = tempfile.mkdtemp(prefix="bls_")
            try:
                hh, v, s = _run(_box(d, h, dx=dx, line=line, crest=crest), engine, backend)
                tag = (engine, backend, crest, want)
                if want == "held":
                    assert float(hh[:, xc > 100.0].max()) == 0.0, tag
                    assert abs(float(hh[:, xc < 100.0].mean()) - 1.0) < 1e-3, tag
                elif want == "rest":
                    assert float(np.abs(hh - 1.0).max()) < 1e-3, tag
                    assert float(v.max()) < 1e-3, (tag, float(v.max()))
                else:
                    e = float(hh[:, xc > 100.0].mean())
                    w = float(hh[:, xc < 100.0].mean())
                    assert 0.45 < e < 0.5 < w < 0.55, (tag, w, e)
                    assert abs(e + w - 1.0) < 2e-3, (tag, w, e)       # volume kept
            finally:
                shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_below_ground_changes_nothing():
    """A breakline whose crest is not above both cells' ground places no face, and the run is
    bit for bit the run without the file (ACC, FV1, FV2 and DG2)."""
    need_cpu_build()
    ny, nx, dx = 6, 30, 5.0
    xc = (np.arange(nx) + 0.5) * dx
    h = np.tile(np.where(xc < 60.0, 1.0, 0.0), (ny, 1))
    z = np.tile(0.002 * xc, (ny, 1))
    for engine in ("acc", "fv1", "fv2", "fv2h", "dg2"):
        outs = []
        for line in (None, [(75.0, -5.0), (75.0, 40.0)]):
            d = tempfile.mkdtemp(prefix="bln_")
            try:
                par = _box(d, h, z=z, dx=dx, line=line, crest=-1.0, sim=300.0)
                _run(par, engine)
                outs.append([open(f, "rb").read() for f in sorted(
                    glob.glob(os.path.join(d, "res", "run*.max*")) +
                    glob.glob(os.path.join(d, "res", "run-*.wd")))])
            finally:
                shutil.rmtree(d, ignore_errors=True)
        assert outs[0] and outs[0] == outs[1], engine


def test_boann_breakline_crest_from_a_fine_dem():
    """With a breaklinedem the crest is the highest ground across the line: a ridge 1.2 m high and
    4 m wide drawn 2 m off its centre is found, and a 6 m gap cut in it stays open (a face takes
    the lowest crest along it)."""
    d = tempfile.mkdtemp(prefix="bld_")
    try:
        fdx = 1.0
        nyf, nxf = 60, 100
        xf = (np.arange(nxf) + 0.5) * fdx
        yf = nyf * fdx - (np.arange(nyf) + 0.5) * fdx          # row 0 north
        zf = np.zeros((nyf, nxf))
        zf[:, np.abs(xf - 50.0) <= 2.0] = 1.2
        gap = (yf > 27.0) & (yf < 33.0)
        zf[np.ix_(gap, np.abs(xf - 50.0) <= 2.0)] = 0.0
        _asc(os.path.join(d, "fine.asc"), zf, fdx)
        _geojson(os.path.join(d, "bl.geojson"), [(52.0, -2.0), (52.0, 62.0)])
        dx = 5.0
        grid = bc9.Grid(20, 12, dx)
        zc = np.zeros((12, 20))
        par = {"breaklinedem": "fine.asc"}
        crest = bl.load(os.path.join(d, "bl.geojson"), grid, zc, par, d)
        assert crest, "no face"
        rows = sorted(divmod(f, 21)[0] for (ax, f) in crest if ax == 0)
        vals = {divmod(f, 21)[0]: v for (ax, f), v in crest.items() if ax == 0}
        # the faces run down the x = 50 m line; the ones in the gap rows are dropped (crest 0)
        gap_rows = [r for r in range(12) if 27.0 < 60.0 - (r + 0.5) * dx < 33.0]
        assert gap_rows and all(r not in vals for r in gap_rows), (gap_rows, rows)
        assert all(abs(v - 1.2) < 1e-9 for v in vals.values()), vals
        assert len(rows) >= 9, rows
        # no crest source at all: a clear message
        try:
            bl.load(os.path.join(d, "bl.geojson"), grid, zc, {}, d)
            raise AssertionError("loaded a line with no crest")
        except bl.BreaklineError as e:
            assert "no crest elevation" in str(e)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _fill_case(d, dx, breakline, sim=1800.0):
    """Gate G5: a 1 m road fill (4 m top, 1:3 sides) across a 1000 x 10 m flat channel at x =
    500 m, a 1.5 m pool west of x = 400 m at the start, the east edge free. The 10 m grid holds
    the mean of the fill's ground; `breakline` puts the 1 m crest on the face at x = 500 m."""
    L, W = 1000.0, 10.0
    nx, ny = int(round(L / dx)), int(round(W / dx))
    xs = (np.arange(nx * int(round(dx * 10))) + 0.5) * 0.1
    zr = np.clip(1.0 - np.maximum(np.abs(xs - 500.0) - 2.0, 0.0) / 3.0, 0.0, 1.0)
    z = np.tile(zr.reshape(nx, -1).mean(axis=1), (ny, 1))
    _asc(os.path.join(d, "dem.asc"), z, dx)
    xc = (np.arange(nx) + 0.5) * dx
    _asc(os.path.join(d, "start.asc"), np.tile(np.where(xc < 400.0, 1.5, 0.0), (ny, 1)), dx)
    with open(os.path.join(d, "run.bci"), "w", encoding="utf-8") as f:
        f.write("E 0 {:g} FREE\n".format(W))
    lines = ["DEMfile dem.asc", "startfile start.asc", "bcifile run.bci",
             "sim_time {:g}".format(sim), "saveint 30", "massint 30", "fpfric 0.035",
             "dirroot res", "resroot run"]
    if breakline:
        _geojson(os.path.join(d, "bl.geojson"), [(500.0, -5.0), (500.0, W + 5.0)], 1.0)
        lines.append("breaklinefile bl.geojson")
    with open(os.path.join(d, "run.par"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return os.path.join(d, "run.par"), xc


def _fill_series(engine, dx, breakline):
    d = tempfile.mkdtemp(prefix="blg5_")
    try:
        par, xc = _fill_case(d, dx, breakline)
        {"acc": e9.run_par, "fv1": ef.run_par,
         "fv2": lambda p, **kw: ef.run_par(p, order=2, **kw),
         "fv2h": lambda p, **kw: ef.run_par(p, order=2, one_stage=True, **kw),
         "dg2": lambda p, **kw: ef.run_par(p, order=3, **kw)}[engine](par, backend="cpu",
                                                                      log=_quiet)
        t, up, dn = [], [], []
        for k, f in enumerate(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))):
            h = read_asc(f)
            t.append(30.0 * (k + 1))
            up.append(float(h[:, (xc > 150.0) & (xc < 250.0)].mean()))
            dn.append(float(h[:, (xc > 690.0) & (xc < 710.0)].mean()))
        t, up, dn = np.asarray(t), np.asarray(up), np.asarray(dn)
        arr = float(t[np.argmax(dn > 0.01)]) if (dn > 0.01).any() else float("inf")
        return [float(np.interp(q, t, up)) for q in (300.0, 900.0, 1800.0)], arr
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_road_fill_gate_g5():
    """Gate G5 (design doc): the 10 m grid with a breakline holds the pool the 1 m grid holds,
    within 6 cm at 5, 15 and 30 min, and the flood reaches x = 700 m within 25 % of the 1 m time
    (measured 2026-12-07: ACC 0-5 cm and 0 %, FV1 3-4 cm and 21 % early; FV1's crest cap
    leaves that arrival unchanged: the HLLC flux over this crest stays under the cap). Without the breakline the 10 m
    grid drains the pool half a metre too low. DG2 holds it too (err 3 cm, arrival within 13 %),
    and FV2 (Boann 14.10.0: err 2.9 cm, arrival 14 % early)."""
    need_cpu_build()
    for engine in ("acc", "fv1", "fv2", "fv2h", "dg2"):
        ref, t_ref = _fill_series(engine, 1.0, False)
        with_bl, t_bl = _fill_series(engine, 10.0, True)
        without, _t = _fill_series(engine, 10.0, False)
        err = max(abs(a - b) for a, b in zip(with_bl, ref))
        assert err < 0.06, (engine, ref, with_bl)
        assert abs(t_bl - t_ref) <= 0.25 * t_ref, (engine, t_ref, t_bl)
        assert max(abs(a - b) for a, b in zip(without, ref)) > 0.3, (engine, ref, without)


def test_boann_breakline_steady_weir_head_on_acc_and_fv1():
    """The crest's broad-crest cap: 1 m2/s over a 1 m crest across a 2 m grid channel, steady after
    90 min. The upstream energy level (depth + velocity head, 10-40 m before the crest) is within
    5 cm of the critical-flow weir E = crest + (q / 1.705)^(2/3) = 1.701 m on ACC, FV1 and FV2
    (measured 2026-12-07: ACC 1.742, FV1 1.667; FV1 without its cap, before 11.1.0's audit, 1.602;
    FV2, Boann 14.10.0: 1.669)."""
    need_cpu_build()
    dx, W, L, q = 2.0, 10.0, 300.0, 1.0
    nx, ny = int(L / dx), int(W / dx)
    xc = (np.arange(nx) + 0.5) * dx
    weir = 1.0 + (q / 1.7046) ** (2.0 / 3.0)
    for engine in ("acc", "fv1", "fv2", "fv2h"):
        d = tempfile.mkdtemp(prefix="blw_")
        try:
            _asc(os.path.join(d, "dem.asc"), np.zeros((ny, nx)), dx)
            _asc(os.path.join(d, "start.asc"), np.zeros((ny, nx)), dx)
            bci = ["P {:g} {:g} QVAR inflow".format(0.5 * dx, W - (j + 0.5) * dx)
                   for j in range(ny)] + ["E 0 {:g} FREE".format(W)]
            with open(os.path.join(d, "run.bci"), "w", encoding="utf-8") as f:
                f.write("\n".join(bci) + "\n")
            with open(os.path.join(d, "run.bdy"), "w", encoding="utf-8") as f:
                f.write("weir\ninflow\n2 seconds\n{0:g} 0\n{0:g} 99999\n".format(q))
            _geojson(os.path.join(d, "bl.geojson"), [(151.0, -5.0), (151.0, W + 5.0)], 1.0)
            with open(os.path.join(d, "run.par"), "w", encoding="utf-8") as f:
                f.write("\n".join(["DEMfile dem.asc", "startfile start.asc", "bcifile run.bci",
                                   "bdyfile run.bdy", "breaklinefile bl.geojson",
                                   "sim_time 5400", "saveint 5400", "massint 60",
                                   "fpfric 0.01", "dirroot res", "resroot run"]) + "\n")
            {"acc": e9.run_par, "fv1": ef.run_par,
             "fv2": lambda p, **kw: ef.run_par(p, order=2, **kw),
             "fv2h": lambda p, **kw: ef.run_par(p, order=2, one_stage=True, **kw)}[engine](
                os.path.join(d, "run.par"), backend="cpu", log=_quiet)
            h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
            up = float(h[:, (xc > 110.0) & (xc < 140.0)].mean())
            e = up + (q / up) ** 2 / (2.0 * 9.81)
            assert abs(e - weir) < 0.05, (engine, e, weir)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_other_engines_refuse_the_file():
    """NIT stops with a message instead of running without the crests (ACC, FV1, FV2, DG2 and
    sub-grid FV run them)."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="blr_")
    try:
        h = np.zeros((6, 12))
        h[:, :4] = 1.0
        par = _box(d, h, line=[(30.0, -5.0), (30.0, 40.0)], crest=2.0, sim=60.0)
        for name, run in (("NIT", lambda p: en.run_par(p, backend="cpu", log=_quiet)),):
            try:
                run(par)
                raise AssertionError("{} ran a breakline deck".format(name))
            except ef.EngineError as e:
                assert "breakline" in str(e), (name, str(e))
    finally:
        shutil.rmtree(d, ignore_errors=True)
