"""Lines that run past the grid, crests that cannot be read, and a culvert whose inlet alone reads
its level from its own patch (review findings 6, 7 and 8, 2026-12-25).

A breakline or weir drawn past the grid's edge keeps its crest on the last face: the points of the
line beyond the grid used to go to that face, and where the levee falls away out there it sank to
the ground and let the water through, one cell wide. A weir or road whose crest the breaklinedem
does not give stops, or takes the crest beside it and says so, where it was an opening at ground
level with no message. A culvert whose inlet level layer is all above its soffit still reads the
outlet level on the outlet's own level layer."""
import glob
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import bc9
from boann.hydro import breakline as bl
from boann.hydro import cli
from boann.hydro import culvert as cv
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_accq as eaq
from boann.hydro import engine_fv as ef
from boann.hydro import engine_fvq as efq
from boann.hydro import engine_nit as en
from boann.hydro import engine_subfv as es
from boann.hydro import structure as stc
from boann.hydro.cases import read_asc
from boann.hydro.culvert_cases import _asc
from boann.hydro.deckio import EngineError
from common import need_cpu_build


def _quiet(*_a, **_k):
    pass


RUN = {"acc": lambda p: e9.run_par(p, backend="cpu", log=_quiet),
       "fv1": lambda p: ef.run_par(p, backend="cpu", log=_quiet),
       "fv2": lambda p: ef.run_par(p, backend="cpu", log=_quiet, order=2),
       "fv2h": lambda p: ef.run_par(p, backend="cpu", log=_quiet, order=2, one_stage=True),
       "dg2": lambda p: ef.run_par(p, backend="cpu", log=_quiet, order=3),
       "nit": lambda p: en.run_par(p, backend="cpu", log=_quiet),
       "subfv": lambda p: es.run_par(p, backend="cpu", log=_quiet),
       "accq": lambda p: eaq.run_par(p, backend="cpu", log=_quiet),
       "fvq": lambda p: efq.run_par(p, backend="cpu", log=_quiet)}
COARSE = ("nit", "subfv")                 # the engines with `subgrid`: here 2 cells to a side


class _Dir:
    def __enter__(self):
        self.d = tempfile.mkdtemp(prefix="rvs_")
        return self.d

    def __exit__(self, *_a):
        shutil.rmtree(self.d, ignore_errors=True)


def _deck(d, z, h, dx, sim, extra=()):
    _asc(os.path.join(d, "dem.asc"), z, dx)
    _asc(os.path.join(d, "start.asc"), h, dx)
    lines = ["DEMfile dem.asc", "startfile start.asc", "sim_time {:g}".format(sim),
             "saveint {:g}".format(sim), "massint 60", "fpfric 0.03", "dirroot res",
             "resroot run"] + list(extra)
    path = os.path.join(d, "run.par")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def _lines(path, feats):
    """A GeoJSON file of LineStrings: [(properties, coordinates)]."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": p,
             "geometry": {"type": "LineString", "coordinates": [list(c) for c in cs]}}
            for p, cs in feats]}, f)


def _depth(d):
    return read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])


def _error(exc, fn, *words):
    try:
        fn()
    except exc as e:
        for w in words:
            assert w in str(e), (w, str(e))
        return str(e)
    raise AssertionError("ran, where it should stop with {}".format(words))


# -- 6: a line past the grid's edge -----------------------------------------------------------------

NY, NX, DX = 12, 20, 5.0
# a levee down x = 50 m, crest 1.5 m on the grid (y 0 to 60) and falling away past both edges
LEVEE = [(50.0, 130.0, -1.0), (50.0, 60.0, 1.5), (50.0, 0.0, 1.5), (50.0, -60.0, -1.0)]


def _leak(engine, word, props):
    """Volume (m3) east of the levee after 10 min with 1 m of still water west of it."""
    h = np.zeros((NY, NX))
    h[:, :10] = 1.0
    with _Dir() as d:
        extra = [word + " line.geojson"]
        _lines(os.path.join(d, "line.geojson"), [(props, LEVEE)])
        if engine in COARSE:
            extra.append("subgrid 2")
        RUN[engine](_deck(d, np.zeros((NY, NX)), h, DX, 600.0, extra))
        return float(_depth(d)[:, 10:].sum()) * DX * DX


def test_boann_review_breakline_past_the_edge_holds_the_water():
    """A levee 1.5 m high across the grid whose vertex z fall below the ground past both edges
    holds 1 m of water on every engine that runs breaklines (before: the last face at each edge
    lost its crest, and hundreds of m3 went through)."""
    need_cpu_build()
    for engine in ("acc", "fv1", "fv2", "fv2h", "dg2", "subfv", "accq", "fvq"):
        v = _leak(engine, "breaklinefile", {"name": "levee"})
        assert v < 0.01, "{}: {:.1f} m3 through a levee 0.5 m above the water".format(engine, v)


def test_boann_review_weir_past_the_edge_holds_the_water():
    """The same line as a weir, on every engine that runs structures."""
    need_cpu_build()
    for engine in ("acc", "fv1", "fv2", "fv2h", "dg2", "nit", "subfv"):
        v = _leak(engine, "structurefile", {"type": "weir", "name": "levee"})
        assert v < 0.01, "{}: {:.1f} m3 through a weir 0.5 m above the water".format(engine, v)


def _pad_key(key, nx, p):
    """Face (axis, f) of a grid nx wide, on the same grid with p more cells on every side."""
    ax, f = key
    r, c = divmod(f, nx + 1 if ax == 0 else nx)
    return ax, (r + p) * (nx + 2 * p + (1 if ax == 0 else 0)) + c + p


def test_boann_review_crest_on_the_grid_is_the_one_a_larger_grid_gives():
    """At any angle, and across one corner, a line past the edge gives the faces on the grid the
    crest they have on a grid that holds the whole line; a constant crest and a line wholly on
    the grid change nothing by it. For breaklines and weirs."""
    p = 30
    g = bc9.Grid(NX, NY, DX, 1000.0, 2000.0)
    big = bc9.Grid(NX + 2 * p, NY + 2 * p, DX, 1000.0 - p * DX, 2000.0 - p * DX)
    z, zb = np.zeros((g.ny, g.nx)), np.zeros((big.ny, big.nx))
    cases = [[(50, 130, 9), (50, 30, 5), (50, -60, 1)],
             [(-70, 20, 1), (60, 31, 6), (180, 50, 2)],
             [(-60, -30, 1), (45, 28, 7), (170, 95, 1.5)],
             [(60, -40, 1), (130, 45, 4)],                   # cuts the south-east corner
             [(12, 8, 3), (47, 41, 5), (88, 13, 4)]]          # wholly on the grid
    for k, c in enumerate(cases):
        c = [(1000.0 + x, 2000.0 + y, float(v)) for x, y, v in c]
        xy, zz = [q[:2] for q in c], [q[2] for q in c]
        a = bl.place([bl.Line("a", xy, zz)], g, z)
        b = bl.place([bl.Line("a", xy, zz)], big, zb)
        assert len(a) >= 2, (k, len(a))
        for key, v in a.items():
            assert abs(v - b[_pad_key(key, g.nx, p)]) < 1e-9, (k, key, v, b[_pad_key(key, g.nx, p)])
        wa = stc.place([stc.Structure("w", "weir", xy, zz)], g, z)
        wb = stc.place([stc.Structure("w", "weir", xy, zz)], big, zb)
        assert set(wa.faces) == set(a), k
        for key, (v, _row) in wa.faces.items():
            assert abs(v - wb.faces[_pad_key(key, g.nx, p)][0]) < 1e-9, (k, key, v)
        flat = bl.place([bl.Line("a", xy, None, 4.0)], g, z)
        assert set(flat) == set(a) and set(flat.values()) == {4.0}, k


def test_boann_review_weir_onto_nodata_keeps_its_crest():
    """A weir drawn on over NoData cells, where its vertex z fall away, keeps its crest on the last
    face between two valid cells, as a breakline does."""
    ok = np.ones((NY, NX), bool)
    ok[8:, :] = False                                          # NoData south of y = 20 m
    g = bc9.Grid(NX, NY, DX, 0.0, 0.0, ok)
    xy, zz = [(50.0, 60.0), (50.0, 20.0), (50.0, 1.0)], [1.5, 1.5, -3.0]
    w = stc.place([stc.Structure("w", "weir", xy, zz)], g, np.zeros((NY, NX)))
    crests = [v for _k, (v, _r) in sorted(w.faces.items())]
    assert len(crests) == 8 and min(crests) > 1.3, crests


# -- 7: a crest that cannot be read -----------------------------------------------------------------

def _fine(d, hole=None, shift=0.0, ridge=1.5):
    """fine.asc: 1 m cells over the grid, a ridge along x = 50 m, NoData where hole(y)."""
    n, m = int(NY * DX), int(NX * DX)
    xf = np.arange(m) + 0.5
    yf = n - (np.arange(n) + 0.5)
    a = np.zeros((n, m))
    a[:, np.abs(xf - 50.0) <= 2.0] = ridge
    if hole is not None:
        a[hole(yf), :] = -9999.0
    with open(os.path.join(d, "fine.asc"), "w") as f:
        f.write("ncols {}\nnrows {}\nxllcorner {:g}\nyllcorner 0\ncellsize 1\n"
                "NODATA_value -9999\n".format(m, n, shift))
        np.savetxt(f, a, fmt="%g")


def _weir_run(d, engine, props, dem=True):
    h = np.zeros((NY, NX))
    h[:, :10] = 1.0
    _lines(os.path.join(d, "st.geojson"), [(props, [(50.0, 65.0), (50.0, -5.0)])])
    extra = ["structurefile st.geojson"] + (["breaklinedem fine.asc"] if dem else [])
    if engine in COARSE:
        extra.append("subgrid 2")
    return RUN[engine](_deck(d, np.zeros((NY, NX)), h, DX, 600.0, extra))


def test_boann_review_weir_with_no_readable_crest_stops():
    """A weir or road whose breaklinedem holds NoData all along it, misses the grid, or whose
    crest_z is not a number stops with its name and the remedy on every engine (before: it ran as
    an opening at ground level). One with its own crest_z runs whatever the breaklinedem is."""
    need_cpu_build()
    for engine, kind in (("acc", "weir"), ("fv1", "road"), ("nit", "weir"), ("subfv", "road")):
        with _Dir() as d:
            _fine(d, lambda y: y < 1000.0)
            _error(EngineError, lambda: _weir_run(d, engine, {"type": kind, "name": "east dike"}),
                   kind + " east dike", "fine.asc", "crest_z", "ground level")
            _fine(d, shift=5000.0)
            _error(EngineError, lambda: _weir_run(d, engine, {"type": kind, "name": "east dike"}),
                   "breaklinedem fine.asc", "covers none of the model grid")
            _weir_run(d, engine, {"type": kind, "name": "east dike", "crest_z": 1.5})
            assert _depth(d)[:, 10:].max() < 1e-4, engine
    for v in (float("nan"), float("inf"), "nan"):
        _error(stc.StructureError,
               lambda: stc.Structure("w1", "weir", [(0, 0), (9, 0)], None, {"crest_z": v}),
               "weir w1", "crest_z", "finite")
    _error(stc.StructureError,
           lambda: stc.Structure("g1", "gate", [(0, 0), (9, 0)], None,
                                 {"sill": float("nan"), "opening": 1.0}), "gate g1", "sill")


def test_boann_review_weir_with_a_gap_in_its_crest_dem_carries_the_crest_and_warns():
    """Where the breaklinedem is NoData under 40 m of the weir, those faces take the crest beside
    them and the run record says so (before: an opening at ground level there, no message). Without
    a gap there is no warning."""
    need_cpu_build()
    for engine in ("acc", "fv1", "nit", "subfv"):
        for hole in (lambda y: (y > 10.0) & (y < 50.0), None):
            with _Dir() as d:
                _fine(d, hole)
                s = _weir_run(d, engine, {"type": "weir", "name": "east dike"})
                v = float(_depth(d)[:, 10:].sum()) * DX * DX
                assert v < 0.01, "{}: {:.1f} m3 through the gap".format(engine, v)
                said = s.get("structure_warnings") or []
                assert len(said) == (0 if hole is None else 1), (engine, said)
                if said:
                    assert "weir east dike" in said[0] and "fine.asc" in said[0], said


def test_boann_review_unread_crest_warnings_reach_run_json():
    """The weir's warning, and the one for a breakline the breaklinedem does not cover (which gives
    no crest there, as before, and said nothing), are in run.json."""
    need_cpu_build()
    with _Dir() as d:
        _fine(d, lambda y: y > 30.0)
        _lines(os.path.join(d, "bl.geojson"), [({"name": "north levee"}, [(75, 58), (75, 35)])])
        _lines(os.path.join(d, "st.geojson"), [({"type": "weir", "name": "east dike"},
                                                [(50.0, 65.0), (50.0, -5.0)])])
        par = _deck(d, np.zeros((NY, NX)), np.zeros((NY, NX)), DX, 60.0,
                    ["structurefile st.geojson", "breaklinefile bl.geojson",
                     "breaklinedem fine.asc"])
        cli.run(par, solver="acc", backend="cpu", quiet=True)
        with open(glob.glob(os.path.join(d, "res", "*run.json"))[0], encoding="utf-8") as f:
            said = json.load(f)["warnings"]
        for word in ("weir east dike", "north levee"):
            assert sum(word in m for m in said) == 1, (word, said)


def _road_deck(d, engine, clip):
    """Volume (m3) that crosses a road at grade running east from a levee, drawn from its breaklinedem
    (1 m), whose ground falls from 1.5 m at the levee (x = 50) to 0 at x = 80; 1 m of water north
    of the road on the low plain. clip: the breaklinedem holds 12 m on each side of the levee."""
    ny, nx = 12, 40

    def ground(x):
        return np.clip(1.5 * (80.0 - x) / 30.0, 0.0, 1.5)

    z = np.tile(ground((np.arange(nx) + 0.5) * DX), (ny, 1))
    h = np.zeros((ny, nx))
    h[:6, 17:] = 1.0
    xf = np.arange(nx * 5) + 0.5
    a = np.tile(ground(xf), (ny * 5, 1))
    if clip:
        a[:, np.abs(xf - 50.0) > 12.0] = -9999.0
    _asc(os.path.join(d, "fine.asc"), a, 1.0)
    _lines(os.path.join(d, "st.geojson"), [({"type": "road", "name": "county road"},
                                            [(50.0, 30.0), (200.0, 30.0)])])
    s = RUN[engine](_deck(d, z, h, DX, 600.0, ["structurefile st.geojson", "breaklinedem fine.asc"]
                          + (["subgrid 2"] if engine in COARSE else [])))
    return float(_depth(d)[6:].sum()) * DX * DX, s.get("structure_warnings") or []


def test_boann_review_road_past_a_clipped_crest_dem_stays_at_grade():
    """A road that runs on past a breaklinedem clipped to the levee it leaves follows the model ground
    there, and the run says so with the count and place (before: the crest read at the levee, 1.5 m,
    ran on as a wall that held nine tenths of the water back)."""
    need_cpu_build()
    for engine in ("acc", "fv1", "nit", "subfv"):
        with _Dir() as d:
            full, said = _road_deck(d, engine, False)
            assert full > 1000.0 and not said, (engine, full, said)
        with _Dir() as d:
            v, said = _road_deck(d, engine, True)
            assert abs(v - full) < 0.02 * full, "{}: {:.1f} m3 across, {:.1f} with lidar all along"\
                .format(engine, v, full)
            assert len(said) == 1, said
            for w in ("road county road", "fine.asc", "past the last crest read", "model ground",
                      "crest_z", "y 30"):
                assert w in said[0], (w, said)


def test_boann_review_gap_in_a_sloping_crest_is_linear_between_the_crests_read():
    """Between two crests read the gap follows the line from one to the other; past them both it is
    the model ground, on either side and whichever way the line is drawn."""
    g = bc9.Grid(NX, NY, DX, 0.0, 0.0)
    f = bl.FineDEM.__new__(bl.FineDEM)
    f.dx, f.xll, f.ytop, f.nx, f.ny = 1.0, 0.0, 60.0, 100, 60
    y = 60.0 - (np.arange(60) + 0.5)
    f.z = np.tile((5.0 + 0.1 * y)[:, None], (1, 100))
    f.z[(y > 19.0) & (y < 41.0)] = np.nan
    f.z[(y < 11.0) | (y > 49.0)] = np.nan
    for xy in ([(50.0, 60.0), (50.0, 0.0)], [(50.0, 0.0), (50.0, 60.0)]):
        w = stc.place([stc.Structure("w", "weir", xy)], g, np.zeros((NY, NX)), f, dem_name="f.asc")
        crest = [w.faces[(0, r * (NX + 1) + 10)][0] for r in range(NY)]
        # read at y 41 to 49 and 11 to 19, on two faces each, the next face takes theirs
        assert crest[0] == stc.NO_SILL and crest[-1] == stc.NO_SILL, crest
        got = np.asarray(crest[1:-1])
        assert np.all(np.diff(got) <= 1e-9) and got[0] > 9.0 and got[-1] < 6.2, crest
        assert np.all(np.abs(np.diff(got[3:7])) < 1.2), crest
        assert len(w.warnings) == 1 and "in a gap" in w.warnings[0] and \
            "2 past the last" in w.warnings[0], w.warnings


def _fine_dem(z, dx=1.0):
    f = bl.FineDEM.__new__(bl.FineDEM)
    f.z, f.dx, f.xll = np.asarray(z, float), dx, 0.0
    f.ny, f.nx = f.z.shape
    f.ytop = f.ny * dx
    return f


def test_boann_review_road_between_two_clipped_levees_stays_at_grade():
    """A road at grade across a plain from one levee to another, its breaklinedem clipped to 12 m on each
    side of both: it passes the water it passes with lidar all along, on every engine, and the run says
    what the faces between were taken to be (before: the 0.93 m read on both levees' sides was laid
    across the plain, and 735 m3 crossed instead of 4808)."""
    need_cpu_build()
    ny, nx = 24, 60

    def ground(x):
        return np.round(1.5 * np.clip(1.0 - np.minimum(abs(x - 50), abs(x - 250)) / 30.0, 0, 1), 3)

    z = np.tile(ground((np.arange(nx) + 0.5) * DX), (ny, 1))
    h = np.zeros((ny, nx))
    h[:12, 12:48] = np.maximum(0.0, 1.0 - z[:12, 12:48])
    xf = np.arange(300) + 0.5
    for engine in ("acc", "fv1", "fv2", "fv2h", "dg2", "nit", "subfv"):
        got = []
        for clip in (False, True):
            a = np.tile(ground(xf), (120, 1))
            if clip:
                a[:, np.minimum(abs(xf - 50), abs(xf - 250)) > 12.0] = -9999.0
            with _Dir() as d:
                _asc(os.path.join(d, "fine.asc"), a, 1.0)
                _lines(os.path.join(d, "st.geojson"), [({"type": "road", "name": "county road"},
                                                        [(50.0, 60.0), (250.0, 60.0)])])
                s = RUN[engine](_deck(d, z, h, DX, 300.0, [
                    "structurefile st.geojson", "breaklinedem fine.asc"]
                    + (["subgrid 2"] if engine in COARSE else [])))
                got.append(float(_depth(d)[12:].sum()) * DX * DX)
                said = s.get("structure_warnings") or []
            assert len(said) == clip, (engine, clip, said)
        assert got[0] > 2000.0 and abs(got[1] - got[0]) < 0.02 * got[0], \
            "{}: {:.0f} m3 across, {:.0f} with lidar all along".format(engine, got[1], got[0])
        for w in ("road county road", "fine.asc", "in a gap", "above the model ground", "at grade",
                  "low spot", "crest_z"):
            assert w in said[0], (w, said)


def test_boann_review_gap_in_a_crest_keeps_its_height_above_the_ground():
    """In a gap the crest's height above the ground is what runs on, right up to the faces next to the
    crests read: over ground that falls and rises again a road at grade is at the ground on every
    face, and a wall 1.5 m high stays 1.5 m high, on a coarser grid too."""
    ny, nx = 24, 60
    x, xf = (np.arange(nx) + 0.5) * DX, np.arange(300) + 0.5

    def ground(v):
        return 0.02 * abs(v - 150.0)

    z = np.tile(ground(x), (ny, 1))
    g = bc9.Grid(nx, ny, DX, 0.0, 0.0)
    for r in (1, 2):
        cg = bc9.Grid(nx // r, ny // r, DX * r, 0.0, 0.0)
        # the coarse cells' own beds are no guide to the ground at their faces
        cz, own = (z, None) if r == 1 else (np.full((ny // r, nx // r), 7.0), (g, z))
        for rise in (0.0, 1.5):
            a = np.tile(ground(xf) + rise, (120, 1))
            a[:, abs(xf - 150.0) < 91.0] = np.nan
            p = stc.place([stc.Structure("r", "road", [(0.0, 60.0), (300.0, 60.0)])], cg, cz,
                          _fine_dem(a), dem_name="f.asc", own=own)
            assert len(p.faces) == nx // r and len(p.warnings) == 1, (r, p.warnings)
            for (_ax, f), (v, _row) in p.faces.items():
                k = f % (nx // r)
                sills = z[0, k * r:(k + 1) * r]
                assert abs(v - sills.min() - rise) < 0.07, (r, rise, k, v, sills)


def _levee(n, dx, deg, sub=1):
    """A level levee, crest 13 m (4 m top, sides 1 to 3) on a plain at 10 m, through the middle of n x n
    cells at an angle: (cell means of the model DEM, 1 m heights, distance along it per 1 m cell, line)."""
    m = int(n * dx)
    c = np.arange(m) + 0.5
    x, y = np.meshgrid(c - m / 2.0, m / 2.0 - c)
    a = np.radians(deg)
    fine = 10.0 + np.clip(3.0 - (abs(y * np.cos(a) - x * np.sin(a)) - 2.0) / 3.0, 0.0, 3.0)
    k = int(dx)
    r = 0.75 * m
    xy = [(m / 2.0 + s * r * np.cos(a), m / 2.0 + s * r * np.sin(a)) for s in (-1, 1)]
    return fine.reshape(n, k, n, k).mean((1, 3)), fine, x * np.cos(a) + y * np.sin(a), xy


def test_boann_review_gap_in_a_level_levee_keeps_its_crest():
    """A level levee that the model DEM shows as well, its lidar cut short: the crest in the gap is the
    crest on either side, neither the ground at the levee's foot nor above the levee (with its height
    above the ground alone: 11.86 to 13.77 m, and 2.8 times the water over it on NIT)."""
    n, dx = 40, 10.0
    for deg in (0.0, 10.0, 25.0, 40.0):
        z, fine, along, xy = _levee(n, dx, deg)
        a = np.where(abs(along) < 100.0, np.nan, fine)
        g = bc9.Grid(n, n, dx, 0.0, 0.0)
        for r in (1, 2):
            cg = bc9.Grid(n // r, n // r, dx * r, 0.0, 0.0)
            cz, own = (z, None) if r == 1 else (z.reshape(n // r, r, n // r, r).mean((1, 3)), (g, z))
            full, gap = (stc.place([stc.Structure("r", "road", xy)], cg, cz, _fine_dem(f), dem_name="f.asc",
                                   own=own) for f in (fine, a))
            assert set(full.faces) == set(gap.faces) and len(gap.warnings) == 1, (deg, r, gap.warnings)
            off = [gap.faces[k][0] - full.faces[k][0] for k in full.faces]
            assert min(off) > -0.35 and max(off) < 0.06, (deg, r, min(off), max(off))
    need_cpu_build()
    z, fine, along, xy = _levee(n, dx, 25.0)
    h = np.zeros((n, n))
    c = (np.arange(n) + 0.5) * dx - n * dx / 2.0
    x, y = np.meshgrid(c, -c)
    up = y * np.cos(np.radians(25.0)) - x * np.sin(np.radians(25.0)) > 0.0
    h[up] = np.maximum(0.0, 13.15 - z[up])
    for engine in ("acc", "fv1", "nit", "subfv"):
        got = []
        for f in (fine, np.where(abs(along) < 100.0, -9999.0, fine)):
            with _Dir() as d:
                _asc(os.path.join(d, "fine.asc"), f, 1.0)
                _lines(os.path.join(d, "st.geojson"), [({"type": "road", "name": "levee"}, xy)])
                RUN[engine](_deck(d, z, h, dx, 300.0, ["structurefile st.geojson", "breaklinedem fine.asc"]
                                  + (["subgrid 2"] if engine in COARSE else [])))
                got.append(float(_depth(d)[~up].sum()) * dx * dx)
        assert got[0] > 500.0 and abs(got[1] - got[0]) < 0.05 * got[0], \
            "{}: {:.0f} m3 over the levee, {:.0f} with lidar all along".format(engine, got[1], got[0])


def test_boann_review_road_through_a_ditch_in_a_gap_is_no_dam():
    """A road at grade between two clipped levees goes down through a ditch: with the highest ground of a
    coarse face for the ground there it stood at the ditch's bank, and nothing passed on NIT and
    sub-grid FV."""
    need_cpu_build()
    ny, nx, dx = 40, 128, 5.0
    x = np.arange(640) + 0.5
    levees = np.clip(3.0 - (np.minimum(abs(x - 100.0), abs(x - 540.0)) - 2.0) / 3.0, 0.0, 3.0)
    for at, wide in ((305.0, 6.0), (310.0, 4.0), (317.0, 10.0)):
        g = 10.0 + levees - 1.5 * np.exp(-((x - at) / wide) ** 2)
        z = np.tile(g.reshape(nx, 5).mean(1), (ny, 1))
        h = np.maximum(0.0, 9.6 - z)
        h[ny // 2:] = 0.0
        void = np.where(np.minimum(abs(x - 100.0), abs(x - 540.0)) > 15.0, -9999.0, g)
        for engine in ("acc", "nit", "subfv"):
            got = []
            for f in (g, void):
                with _Dir() as d:
                    _asc(os.path.join(d, "fine.asc"), np.tile(f, (200, 1)), 1.0)
                    _lines(os.path.join(d, "st.geojson"), [({"type": "road", "name": "r"},
                                                            [(100.0, 100.0), (540.0, 100.0)])])
                    RUN[engine](_deck(d, z, h, dx, 600.0, ["structurefile st.geojson", "breaklinedem fine.asc"]
                                      + (["subgrid 4"] if engine in COARSE else [])))
                    got.append(float(_depth(d)[ny // 2:].sum()) * dx * dx)
            assert got[0] > 100.0 and abs(got[1] - got[0]) < 0.03 * got[0], \
                "{}, ditch at {:g}: {:.0f} m3 across, {:.0f} with lidar all along".format(engine, at, *got[::-1])


def test_boann_review_short_void_in_a_level_levee_has_the_crest_beside_it():
    """A void of a face or two on coarse cells, where the model DEM shows only the levee's foot: the crest
    is the one next to it (it sank by up to 1.9 m, with no warning), and the run says when the ground
    there suggests a lower one."""
    for deg in (20.0, 60.0, 75.0):
        z, fine, along, xy = _levee(20, 20.0, deg)
        k = np.arange(20) * 20 + 10
        for zz in (z, fine[np.ix_(k, k)]):
            g = bc9.Grid(20, 20, 20.0, 0.0, 0.0)
            for gap in (30.0, 40.0):
                p = stc.place([stc.Structure("r", "road", xy)], g, zz,
                              _fine_dem(np.where(abs(along) < gap / 2.0, np.nan, fine)), dem_name="f.asc")
                low = min(v for v, _row in p.faces.values())
                assert low > 12.6 or p.warnings, (deg, gap, low)
                if not any("in a gap" in w for w in p.warnings):
                    assert low > 12.6, (deg, gap, low, p.warnings)


def test_boann_review_gap_in_a_crest_beside_nodata_is_placed():
    """No sub-edge of the road lies between two valid cells of the deck's own DEM (before: numpy's
    'array of sample points is empty')."""
    z = np.zeros((24, 40))
    z[11] = np.nan
    g = bc9.Grid(40, 24, DX, 0.0, 0.0)
    g.valid = np.isfinite(z)
    fine = np.full((120, 200), 2.0)
    fine[:, 60:140] = np.nan
    p = stc.place([stc.Structure("r", "road", [(20.0, 60.0), (180.0, 60.0)])], bc9.Grid(20, 12, 2 * DX, 0.0, 0.0),
                  np.zeros((12, 20)), _fine_dem(fine), dem_name="f.asc", own=(g, z))
    assert len(p.warnings) == 1 and "inf" not in p.warnings[0], p.warnings
    assert all(abs(v - 2.0) < 1e-9 for v, _row in p.faces.values()), p.faces


def test_boann_review_unused_crest_that_is_not_a_number_does_not_stop():
    """crest_z NaN, as an attribute table with blanks is written, on a weir with its own vertex z, a
    pump and a gate, none of which needs it: placed as with the property absent (before: a stop)."""
    nan = float("nan")
    g = bc9.Grid(NX, NY, DX, 0.0, 0.0)
    xy = [(50.0, 60.0), (50.0, 0.0)]
    for kind, z, props in (("weir", [1.5, 1.5], {}), ("road", [1.5, 1.5], {}),
                           ("gate", None, {"opening": 0.5}), ("gate", None, {"opening": 1, "sill": 0.2}),
                           ("pump", None, {"on": 1.0, "q": 1.0})):
        a, b = (stc.place([stc.Structure("s", kind, xy, z, p)], g, np.zeros((NY, NX)))
                for p in (props, dict(props, crest_z=nan)))
        assert a.faces == b.faces and len(a.pumps) == len(b.pumps), kind
        assert b.warnings == [], kind
    need_cpu_build()
    with _Dir() as d:
        h = np.zeros((NY, NX))
        h[:, :10] = 1.0
        _lines(os.path.join(d, "st.geojson"),
               [({"type": "weir", "name": "w", "crest_z": nan}, [(50, 65, 1.5), (50, -5, 1.5)]),
                ({"type": "pump", "name": "p", "crest_z": nan, "on": 5.0, "q": 1.0},
                 [(20, 30), (80, 30)])])
        RUN["acc"](_deck(d, np.zeros((NY, NX)), h, DX, 60.0, ["structurefile st.geojson"]))
        assert _depth(d)[:, 10:].max() < 1e-4


def _gapped(d, engine, north, hole, word="breaklinefile"):
    """(volume east of the ridge, warnings) for a line along it whose breaklinedem has a hole."""
    h = np.zeros((NY, NX))
    h[:, :10] = 1.0
    _fine(d, hole)
    cs = [(50.0, 60.0), (50.0, 0.0)]
    _lines(os.path.join(d, "l.geojson"), [({"name": "dike"}, cs if north else cs[::-1])])
    s = RUN[engine](_deck(d, np.zeros((NY, NX)), h, DX, 600.0,
                          [word + " l.geojson", "breaklinedem fine.asc"]))
    return float(_depth(d)[:, 10:].sum()) * DX * DX, (s["breaklines"].get("warnings") or [])


def test_boann_review_breakline_with_part_of_its_crest_unread_warns():
    """NoData under one end of a breakline: open at ground level there when the line is drawn from that
    end, on the last crest read when drawn toward it. Either way the run says how many faces, where
    and what to do (before: nothing). With the whole crest read there is no warning."""
    need_cpu_build()
    for engine in ("acc", "fv1", "accq"):
        for north, word in ((False, "3 faces open at ground level, the first at x 50, y 2"),
                            (True, "3 faces on the crest read before them, the first at x 50, y 12")):
            with _Dir() as d:
                v, said = _gapped(d, engine, north, lambda y: y < 20.0)
                assert (v < 0.01) == north, (engine, north, v)
                assert len(said) == 1, (engine, said)
                for w in ("dike", word, "fine.asc", "crest_z"):
                    assert w in said[0], (w, said)
    with _Dir() as d:
        assert _gapped(d, "acc", True, None) == (0.0, [])


# -- a line that runs over itself --------------------------------------------------------------------

def _dense(xy):
    """Vertices every 10 m along xy with the crest there, 14 m at the east and 11 m at the west."""
    out = []
    for (x0, y0), (x1, y1) in zip(xy[:-1], xy[1:]):
        n = int(max(abs(x1 - x0), abs(y1 - y0)) // 10)
        out += [(x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * i / n) for i in range(n)]
    return [(x, y, 11.0 + 3.0 * (x - 50.0) / 350.0) for x, y in out + [xy[-1]]]


STEM, RING = [(0.0, 200.0), (200.0, 200.0)], [(200.0, 200.0), (200.0, 300.0), (400.0, 300.0),
                                              (400.0, 200.0), (200.0, 200.0)]


def test_boann_review_breakline_drawn_over_itself_has_the_crest_of_two_lines():
    """A stem, a ring and back down the stem in one line gives the crest and the flow of the stem and the
    ring as two lines, with vertex z and with a breaklinedem, whichever way it is drawn, and no
    warning (before: up to 1.6 m too high on the stem, 44333 m3 over it on ACC instead of 98131, and
    with lidar '19 faces on the crest read before them')."""
    need_cpu_build()
    ny, nx, dx = 40, 60, 10.0
    z = np.full((ny, nx), 10.0)
    z[0] = z[-1] = z[:, 0] = 20.0
    z[:, 40:] = 20.0
    h = np.zeros((ny, nx))
    h[20:-1, 1:40] = 3.2                                       # 13.2 m, over most of the stem's crest
    xf = np.arange(300) * 2.0 + 1.0
    lid = np.tile(11.0 + 3.0 * (xf - 50.0) / 350.0, (200, 1))
    one = STEM[:1] + RING + STEM[:1]
    for fine in (False, True):
        for engine in ("acc", "fv1"):
            got = []
            for lines in ([STEM, RING], [one], [one[::-1]]):
                with _Dir() as d:
                    extra = ["breaklinefile l.geojson"]
                    if fine:
                        _asc(os.path.join(d, "fine.asc"), lid, 2.0)
                        extra.append("breaklinedem fine.asc")
                    _lines(os.path.join(d, "l.geojson"), [
                        ({"name": "levee"}, c if fine else _dense(c)) for c in lines])
                    s = RUN[engine](_deck(d, z, h, dx, 120.0, extra))
                    got.append(float(_depth(d)[1:20].sum()) * dx * dx)
                    assert not s["breaklines"].get("warnings"), s["breaklines"]["warnings"]
            assert got[0] > 5000.0 and max(abs(v - got[0]) for v in got) < 5e-3 * got[0], \
                (engine, fine, got)


def test_boann_review_line_that_laps_itself_reads_its_own_crest():
    """A ring whose end laps its start, on the same edges or a little beside them, and a stem with a
    ring at an angle to the grid: every face has the crest that is there, for breaklines and weirs,
    from vertex z and from a breaklinedem without gaps, and nothing warns that it has any (before: up
    to 2 m too high, and 'the breaklinedem has no height along part of 1 breakline(s)')."""
    ny, nx, dx = 40, 60, 10.0
    g = bc9.Grid(nx, ny, dx, 0.0, 0.0)
    z = np.zeros((ny, nx))

    def crest(x):
        return 3.0 + 0.01 * x

    f = _fine_dem(np.tile(crest(np.arange(300) * 2.0 + 1.0), (200, 1)), 2.0)
    ring = [(200.0, 150.0), (300.0, 150.0), (300.0, 250.0), (200.0, 250.0), (200.0, 150.0)]
    cases = [ring + [(200.0 + m, 150.0)] for m in (20.0, 60.0, 100.0)]
    cases += [ring[:4] + [(203.0, 154.0), (297.0, 146.0)],
              [(60, 60), (230, 140), (300, 330), (520, 40), (230, 140), (60, 60)]]
    for xy in cases:
        for c in (xy, xy[::-1]):
            for zv, dem in (([crest(x) for x, _y in c], None), (None, f)):
                a = bl.place([bl.Line("ring", c, zv)], g, z, dem)
                w = stc.place([stc.Structure("w", "weir", c, zv)], g, z, dem, dem_name="f.asc")
                assert not a.open and not a.carried and not w.warnings, (c, a.carried, w.warnings)
                assert set(a) == set(w.faces), c
                for key in a:
                    want = crest(bl._face_xy(key, g)[0])
                    for v in (a[key], w.faces[key][0]):
                        assert abs(v - want) < 0.2, (c, key, v, want)


# -- the second round: padding of the coarse grid, and a line along the border ----------------------

def test_boann_review_line_past_a_padded_edge_holds_the_water():
    """`subgrid 4` on a DEM of 9 or 10 rows, or 18 columns, which the coarse grid pads: the crest of a
    line beyond the DEM stays off the last coarse face, as on ACC (before: 1080 to 1206 m3 went
    through the levee's last coarse face)."""
    need_cpu_build()
    for ny, nx, cs in ((10, 20, [(40, 50, 1.5), (40, 0, 1.5), (40, -10, 0)]),
                       (9, 20, [(40, -10, 0), (40, 0, 1.5), (40, 45, 1.5)]),
                       (12, 18, [(0, 40, 1.5), (90, 40, 1.5), (100, 40, 0)])):
        for engine, word in (("acc", "breaklinefile"), ("subfv", "breaklinefile"),
                             ("subfv", "structurefile"), ("nit", "structurefile")):
            h = np.zeros((ny, nx))
            dry = np.s_[:, 8:] if cs[0][0] == cs[1][0] else np.s_[4:, :]
            h[:] = 1.0
            h[dry] = 0.0
            with _Dir() as d:
                _lines(os.path.join(d, "l.geojson"), [({"name": "levee", "type": "weir"}, cs)])
                RUN[engine](_deck(d, np.zeros((ny, nx)), h, DX, 600.0, [word + " l.geojson"]
                                  + (["subgrid 4"] if engine in COARSE else [])))
                v = float(_depth(d)[dry].sum()) * DX * DX
                assert v < 0.01, "{} {} {} rows, {} columns: {:.1f} m3 through".format(
                    engine, word, ny, nx, v)


def test_boann_review_line_along_the_border_keeps_its_crest_where_it_turns_in():
    """A line inside the grid that runs low along its border and then turns in as a levee holds the
    water at the turn, whether it runs on the border or a little to either side (before: the crest
    of the border's stretch went to the first face inside, and 1500 m3 went through)."""
    need_cpu_build()
    h = np.zeros((NY, NX))
    h[:, :10] = 1.0
    for y in (0.0, 1.0, -1.0):
        cs = [(0, y, 0), (48, y, 0), (50, y, 1.5), (50, 30, 1.5), (50, 60, 1.5)]
        for engine, word in (("acc", "breaklinefile"), ("fv1", "structurefile")):
            with _Dir() as d:
                _lines(os.path.join(d, "l.geojson"), [({"name": "levee", "type": "weir"}, cs)])
                RUN[engine](_deck(d, np.zeros((NY, NX)), h, DX, 600.0, [word + " l.geojson"]))
                v = float(_depth(d)[:, 10:].sum()) * DX * DX
                assert v < 0.01, "{} y {}: {:.1f} m3 through the levee".format(engine, y, v)


def test_boann_review_lines_near_the_border_get_the_larger_grids_crest():
    """Random lines inside the grid, many along its border: each face on the grid has the crest a
    larger grid gives it."""
    p, rng = 6, np.random.default_rng(7)
    g = bc9.Grid(NX, NY, DX, 0.0, 0.0)
    big = bc9.Grid(NX + 2 * p, NY + 2 * p, DX, -p * DX, -p * DX)
    z, zb = np.full((NY, NX), -100.0), np.full((big.ny, big.nx), -100.0)
    for k in range(300):
        x = np.sort(rng.uniform(0.0, 100.0, 3))
        y = [rng.uniform(0.0, 2.5), rng.uniform(0.0, 2.5), rng.uniform(5.0, 60.0)]
        ln = bl.Line("a", list(zip(x, y)), rng.uniform(0.0, 9.0, 3))
        b = bl.place([ln], big, zb)
        for key, v in bl.place([ln], g, z).items():
            assert v == b[_pad_key(key, NX, p)], (k, key, v, b[_pad_key(key, NX, p)])


# -- 8: a culvert whose inlet alone reads its level from its patch ----------------------------------

def _ditch(flip=False):
    """(z, h, culvert line) at 10 m: a ditch along the fill (three cells wide at the barrels, the
    bank behind it above the soffit) at level 1.5, a one-cell outlet channel opening on a pool
    at 0.5. Its level layer is three cells of the pool. flip: the culvert runs the other way."""
    z = np.full((12, 16), 2.0)
    z[:, 4] = 0.0
    z[5, 10] = 0.0
    z[:, 11:] = 0.0
    h = np.zeros_like(z)
    h[:, 4] = 1.5
    h[5, 10] = 0.5
    h[:, 11:] = 0.5
    a, b = "45 65", "105 65"
    return z, h, ("c1 {} {} shape=box span=3.4 rise=0.9 barrels=6 inv_up=0 inv_dn=0 length=60 "
                  "n=0.012\n".format(*((b, a) if flip else (a, b))))


def test_boann_review_culvert_reads_each_end_on_its_own_level_cells():
    """Two still pools joined by a culvert: the levels it reads at its ends are the pools', 1.5 and
    0.5 m, on every engine and whichever end is the ditch (before: with the inlet in the ditch
    the outlet level was the mean of the outlet cell and two copies of the inlet cell, 1.17 m)."""
    need_cpu_build()
    for flip in (False, True):
        z, h, text = _ditch(flip)
        want = (0.5, 1.5) if flip else (1.5, 0.5)
        for engine in ("acc", "accq", "fv1", "fv2", "fv2h", "dg2", "fvq", "nit", "subfv"):
            with _Dir() as d:
                k = 2 if engine in COARSE else 1
                with open(os.path.join(d, "run.culvert"), "w") as f:
                    f.write(text)
                par = _deck(d, np.repeat(np.repeat(z, k, 0), k, 1),
                            np.repeat(np.repeat(h, k, 0), k, 1), 10.0 / k, 0.2,
                            ["culvertfile run.culvert", "initial_tstep 0.05", "massint 0.1"]
                            + (["subgrid 2"] if k > 1 else []))
                RUN[engine](par)
                row = np.loadtxt(os.path.join(d, "res", "run.culvert"), skiprows=1, ndmin=2)[-1]
                assert abs(row[2] - want[0]) < 0.02 and abs(row[3] - want[1]) < 0.02, (
                    "{}: the culvert reads {:.3f} and {:.3f} m, the pools stand at {} and {}".format(
                        engine, row[2], row[3], *want))


def test_boann_review_culvert_block_points_each_end_at_its_level_cells():
    """The kernel block's level cells are the link's own at each end, for each of the four ways the
    ends can fall back to their patches."""
    z, _h, text = _ditch()
    z2 = z.copy()
    z2[4:7, 11:15] = 2.0                                       # the outlet's level layer blocked
    z3 = z.copy()
    z3[:, :4] = 0.0                                            # open ground behind the ditch
    z4 = z2.copy()
    z4[:, :4] = 0.0
    g = bc9.Grid(16, 12, 10.0)
    fell = set()
    with _Dir() as d:
        path = os.path.join(d, "run.culvert")
        with open(path, "w") as f:
            f.write(text)
        for zz in (z, z2, z3, z4):
            st, links = cv.load(path, g, zz, {})
            lk = links[0]
            fell.add((lk.sin is lk.pin, lk.sout is lk.pout))
            cells, _kinds, _ci, block = cv.kernel_pack(links, g, st, 7)
            for at, own in ((17, lk.sin), (19, lk.sout)):
                s0, n = int(block[at]) - 7, int(block[at + 1])
                assert cells[s0:s0 + n] == [j * 16 + i for j, i in own], (at, fell)
    assert len(fell) == 4, fell
