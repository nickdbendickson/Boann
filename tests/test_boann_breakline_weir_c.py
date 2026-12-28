"""A breakline's own weir coefficient (Boann 14.17.0; breakline.py `weir_c`, deck word
`breakline_weir_c`): q = C H^1.5 caps a crest face, C = 1.7046 unless a line or the deck gives one.

A smaller C raises the pool behind the crest to the level its own weir law gives, on every engine
that takes it; the default given in words runs bit for bit as no word; the higher of two lines on a
face keeps its own C, in either order; all four flow directions give one pool; under a bridge that
controls the flow C changes nothing; a US customary value stops; the quadtree engines stop."""
import glob
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import bc9
from boann.hydro import breakline as bl
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_accq as eq
from boann.hydro import engine_fv as ef
from boann.hydro import engine_fvq as efq
from boann.hydro import engine_subfv as es
from boann.hydro import opencl_backend as ob
from boann.hydro import structure as st
from boann.hydro.cases import read_asc
from boann.hydro.culvert_cases import _asc
from common import Skip, need_cpu_build

RUN = {"acc": e9.run_par, "fv1": ef.run_par,
       "fv2": lambda p, **kw: ef.run_par(p, order=2, **kw),
       "fv2h": lambda p, **kw: ef.run_par(p, order=2, one_stage=True, **kw),
       "dg2": lambda p, **kw: ef.run_par(p, order=3, **kw),
       "subfv": es.run_par, "fvq": efq.run_par, "accq": eq.run_par}
DX, W, L, Q = 2.0, 12.0, 300.0, 1.0


def _quiet(*_a, **_k):
    pass


def _lines(path, feats):
    """feats: [(x, crest, weir_c or None)], each a line across the channel at x."""
    fs = []
    for x, z, c in feats:
        props = {"name": "x{:g}".format(x), "crest_z": z}
        if c is not None:
            props["weir_c"] = c
        fs.append({"type": "Feature", "properties": props, "geometry": {
            "type": "LineString", "coordinates": [[x, -5.0], [x, W + 5.0]]}})
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": fs}, f)


def _deck(d, feats, extra=(), sim=5400.0, every=None):
    """1 m2/s down a flat 300 m channel over a 1 m crest at x = 150 m, open at the far end."""
    nx, ny = int(L / DX), int(W / DX)
    _asc(os.path.join(d, "dem.asc"), np.zeros((ny, nx)), DX)
    bci = ["P {:g} {:g} QVAR inflow".format(0.5 * DX, W - (j + 0.5) * DX) for j in range(ny)]
    with open(os.path.join(d, "run.bci"), "w", encoding="utf-8") as f:
        f.write("\n".join(bci + ["E 0 {:g} FREE".format(W)]) + "\n")
    with open(os.path.join(d, "run.bdy"), "w", encoding="utf-8") as f:
        f.write("weir\ninflow\n2 seconds\n{0:g} 0\n{0:g} 99999\n".format(Q))
    _lines(os.path.join(d, "bl.geojson"), feats)
    p = os.path.join(d, "run.par")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(["DEMfile dem.asc", "bcifile run.bci", "bdyfile run.bdy", "z_units metres",
                           "xy_units metres", "breaklinefile bl.geojson",
                           "sim_time {:g}".format(sim), "saveint {:g}".format(every or sim),
                           "massint 60",
                           "fpfric 0.01", "dirroot res", "resroot run"] + list(extra)) + "\n")
    return p


def _go(engine, feats, extra=(), backend="cpu", sim=5400.0, every=None):
    """(upstream energy level, last depths, stats). With `every`, the level is the mean over the
    last third of the saved times: the ACC's pool swings by about 5 cm and never settles."""
    d = tempfile.mkdtemp(prefix="wc_")
    try:
        ex = list(extra) + (["subgrid 2"] if engine == "subfv" else [])
        s = RUN[engine](_deck(d, feats, ex, sim, every), backend=backend, log=_quiet)
        fs = sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))
        lev = []
        for f in fs[-(len(fs) // 3 or 1):]:
            h = read_asc(f)
            x = (np.arange(h.shape[1]) + 0.5) * L / h.shape[1]
            up = float(h[:, (x > 110.0) & (x < 140.0)].mean())
            lev.append(up + (Q / up) ** 2 / (2.0 * 9.81))
        return float(np.mean(lev)), h, s
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _head(c):
    return 1.0 + (Q / c) ** (2.0 / 3.0)


def _check(engine, backend):
    base = _go(engine, [(151.0, 1.0, None)], backend=backend, every=60.0)
    own = _go(engine, [(151.0, 1.0, 1.2)], backend=backend, every=60.0)
    assert "weir_c" not in base[2]["breaklines"], base[2]["breaklines"]
    assert own[2]["breaklines"]["weir_c"]["min"] == 1.2, own[2]["breaklines"]
    # the pool rises as the two laws differ (0.185 m for 1.2 against 1.7046), whatever each
    # engine's own offset from the law is (up to 5 cm: test_boann_breakline)
    rise, want = own[0] - base[0], _head(1.2) - _head(bl.WEIR_C)
    assert abs(rise - want) < 0.03, (engine, backend, base[0], own[0], rise, want)
    assert abs(own[0] - _head(1.2)) < 0.05, (engine, backend, own[0], _head(1.2))


def test_boann_weir_c_sets_the_pool_level():
    need_cpu_build()
    for engine in ("acc", "fv1", "fv2", "fv2h", "dg2", "subfv"):
        _check(engine, "cpu")


def test_boann_weir_c_sets_the_pool_level_opencl():
    ok, why = ob.opencl_available()
    if not ok:
        raise Skip("no OpenCL device here ({})".format(why))
    for engine in ("fv1", "fv2", "fv2h", "dg2", "subfv"):
        _check(engine, "opencl")


def test_boann_weir_c_default_in_words_is_bit_for_bit_and_a_feature_beats_the_deck():
    need_cpu_build()
    for engine in ("acc", "fv1", "fv2", "fv2h", "dg2", "subfv"):
        no = _go(engine, [(151.0, 1.0, None)], sim=900.0)[1]
        word = _go(engine, [(151.0, 1.0, None)], ["breakline_weir_c 1.7046"], sim=900.0)[1]
        assert np.array_equal(no, word), engine
        deck = _go(engine, [(151.0, 1.0, None)], ["breakline_weir_c 1.2"], sim=900.0)[1]
        feat = _go(engine, [(151.0, 1.0, 1.2)], ["breakline_weir_c 1.5"], sim=900.0)[1]
        assert np.array_equal(deck, feat) and not np.array_equal(deck, no), engine


def test_boann_weir_c_of_the_higher_line_wins_in_either_order():
    d = tempfile.mkdtemp(prefix="wcp_")
    try:
        grid = bc9.Grid(20, 6, DX, 0.0, 0.0, np.ones((6, 20), bool))
        z, p = np.zeros((6, 20)), os.path.join(d, "a.geojson")
        for a, b, zc, c in (((20.0, 1.0, 1.2), (20.0, 2.0, None), 2.0, None),
                            ((20.0, 1.0, None), (20.0, 2.0, 1.3), 2.0, 1.3),
                            ((20.0, 1.0, 1.2), (20.0, 1.0, None), 1.0, None),
                            ((20.0, 1.0, 1.2), (20.0, 1.0, 1.4), 1.0, 1.4)):
            for order in ((a, b), (b, a)):
                _lines(p, order)
                cr = bl.load(p, grid, z, {"breaklinefile": "a.geojson"}, d)
                assert len(cr) == 6 and set(cr.values()) == {zc}, (order, cr)
                assert set(cr.weir_c.values()) == (set() if c is None else {c}), (order, cr.weir_c)
                words = bl.kernel_pack(cr, 20)[0].reshape(-1, bl.BLOCK)[:, 3]
                assert np.all(words == (0.0 if c is None else -c)), (order, words)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _turned(d, to, weir_c, bridge=False):
    """A 60 x 4 m channel with a 1 m crest across its middle, 1 m2/s flowing toward `to`; with
    `bridge`, a low bridge on the same faces."""
    n, w = 30, 2
    we, down = to in "EW", to in "ES"
    _asc(os.path.join(d, "dem.asc"), np.zeros((w, n) if we else (n, w)), DX)
    far, mid, wide = n * DX, 0.5 * n * DX, w * DX
    a = 0.5 * DX if to in "EN" else far - 0.5 * DX       # y runs north, so a flow to S starts high
    pts = [(a, (j + 0.5) * DX) if we else ((j + 0.5) * DX, a) for j in range(w)]
    ends = [(mid, -5.0), (mid, wide + 5.0)] if we else [(-5.0, mid), (wide + 5.0, mid)]
    with open(os.path.join(d, "run.bci"), "w", encoding="utf-8") as f:
        f.write("".join("P {:g} {:g} QVAR inflow\n".format(*p) for p in pts)
                + "{} 0 {:g} FREE\n".format(to, wide))
    with open(os.path.join(d, "run.bdy"), "w", encoding="utf-8") as f:
        f.write("weir\ninflow\n2 seconds\n{0:g} 0\n{0:g} 99999\n".format(Q))
    props = {"name": "a", "crest_z": 1.0}
    if weir_c is not None:
        props["weir_c"] = weir_c
    with open(os.path.join(d, "bl.geojson"), "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": [{
            "type": "Feature", "properties": props,
            "geometry": {"type": "LineString", "coordinates": ends}}]}, f)
    words = ["DEMfile dem.asc", "bcifile run.bci", "bdyfile run.bdy", "z_units metres",
             "xy_units metres", "breaklinefile bl.geojson", "sim_time 900", "saveint 900",
             "massint 60", "fpfric 0.01", "dirroot res", "resroot run"]
    if bridge:
        (x1, y1), (x2, y2) = ((mid, 0.0), (mid, wide)) if we else ((0.0, mid), (wide, mid))
        with open(os.path.join(d, "b.bridge"), "w", encoding="utf-8") as f:
            f.write("b {:g} {:g} {:g} {:g} low_chord=1.4 deck_top=6\n".format(x1, y1, x2, y2))
        words += ["bridgefile b.bridge", "bridge_rules full"]
    p = os.path.join(d, "run.par")
    with open(p, "w", encoding="utf-8") as f:
        f.write("\n".join(words) + "\n")
    return p


def _pool(engine, to, weir_c, bridge=False):
    """The depth 15 m upstream of the crest."""
    d = tempfile.mkdtemp(prefix="wct_")
    try:
        p = _turned(d, to, weir_c, bridge)
        if engine == "subfv":
            with open(p, "a", encoding="utf-8") as f:
                f.write("subgrid 2\n")
        RUN[engine](p, backend="cpu", log=_quiet)
        h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
        h = h if to in "EW" else h.T
        h = h if to in "ES" else h[:, ::-1]
        x = (np.arange(h.shape[1]) + 0.5) * 60.0 / h.shape[1]
        return float(h[:, np.abs(x - 15.0) < 2.1].mean())
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_weir_c_is_the_same_in_all_four_flow_directions():
    need_cpu_build()
    for engine in ("fv1", "fv2", "fv2h", "dg2", "subfv"):
        got = [_pool(engine, to, 1.2) for to in "EWNS"]
        assert max(got) - min(got) < 1e-3, (engine, got)
        assert got[0] > _pool(engine, "E", None) + 0.1, (engine, got)


def test_boann_weir_c_under_a_bridge_that_controls_the_flow_changes_nothing():
    """The bridge's cap returns the full water pressure, so the crest's push must not come on top
    of it: that put a false step of up to 0.26 m into the pool."""
    need_cpu_build()
    for engine in ("fv1", "fv2", "fv2h", "dg2", "subfv"):
        for to in "EN":
            no, own = (_pool(engine, to, c, True) for c in (None, 0.8))
            assert abs(own - no) < 0.01, (engine, to, no, own)


def test_boann_weir_c_survives_the_merge_with_structures_and_a_high_one_warns():
    cr = bl.CrestFaces()
    cr.put((0, 30), 1.0, 1.2)
    assert abs(st.crest_pack(cr, None, 20, None)[0][3] + 1.2) < 1e-6
    d = tempfile.mkdtemp(prefix="wcw_")
    try:
        grid = bc9.Grid(20, 6, DX, 0.0, 0.0, np.ones((6, 20), bool))
        p = os.path.join(d, "a.geojson")
        for c, warns in ((2.0, True), (1.4, False), (None, False)):
            notes = []
            _lines(p, [(20.0, 1.0, c)])
            bl.load(p, grid, np.zeros((6, 20)), {"breaklinefile": "a.geojson"}, d, notes=notes)
            assert any("US customary" in n for n in notes) == warns, (c, notes)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_weir_c_stops_on_a_bad_value_and_on_the_quadtree():
    need_cpu_build()
    for feat, extra, say in ((3.0, (), "US customary"), (0.1, (), "outside"), ("x", (), "number"),
                             (None, ("breakline_weir_c 2.6",), "US customary"),
                             (None, ("breakline_weir_c",), "no value")):
        for engine in ("acc", "fv1", "subfv"):
            try:
                _go(engine, [(151.0, 1.0, feat)], extra, sim=10.0)
            except (e9.EngineError, ef.EngineError) as e:
                assert say in str(e), (engine, feat, extra, str(e))
            else:
                raise AssertionError((engine, feat, extra, "ran"))
    for engine in ("fvq", "accq"):
        try:
            _go(engine, [(151.0, 1.0, 1.2)], sim=10.0)
        except (e9.EngineError, ef.EngineError) as e:
            assert "weir coefficient" in str(e), (engine, str(e))
        else:
            raise AssertionError((engine, "ran"))
