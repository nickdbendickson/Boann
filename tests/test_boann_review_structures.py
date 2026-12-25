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
    for engine in ("acc", "fv1", "fv2", "dg2", "subfv", "accq", "fvq"):
        v = _leak(engine, "breaklinefile", {"name": "levee"})
        assert v < 0.01, "{}: {:.1f} m3 through a levee 0.5 m above the water".format(engine, v)


def test_boann_review_weir_past_the_edge_holds_the_water():
    """The same line as a weir, on every engine that runs structures."""
    need_cpu_build()
    for engine in ("acc", "fv1", "fv2", "dg2", "nit", "subfv"):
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
        for engine in ("acc", "accq", "fv1", "fv2", "dg2", "fvq", "nit", "subfv"):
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
