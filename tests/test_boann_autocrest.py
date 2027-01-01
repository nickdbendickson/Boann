"""Automatic crests (autocrest.py): the lowest pass between two cells over a fine DEM, put on the
model's faces, off unless the deck names the DEM."""
import glob
import heapq
import os
import re
import shutil
import tempfile

import numpy as np

from boann.hydro import autocrest as ac
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_dg2 as ed
from boann.hydro import engine_fv as ef
from boann.hydro import engine_fv2 as e2
from boann.hydro import engine_nit as en
from boann.hydro import engine_subfv as es
from boann.hydro.cases import read_asc
from boann.hydro.culvert_cases import _asc
from boann.hydro.deckio import EngineError
from common import need_cpu_build

NY, NX = 32, 64                 # fine cells of 1 m


def _quiet(*_a, **_k):
    pass


def _dijkstra(a, b):
    z = np.concatenate([a, b], axis=1)
    n = a.shape[1]
    s = np.unravel_index(a.argmin(), a.shape)
    g = np.unravel_index(b.argmin(), b.shape)
    g = (g[0], g[1] + n)
    best, heap = {s: z[s]}, [(z[s], s)]
    while heap:
        h, (r, c) = heapq.heappop(heap)
        if (r, c) == g:
            return h
        for q in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= q[0] < z.shape[0] and 0 <= q[1] < z.shape[1]:
                k = max(h, z[q])
                if k < best.get(q, np.inf):
                    best[q] = k
                    heapq.heappush(heap, (k, q))


def test_boann_autocrest_lowest_pass_is_the_minimax_path():
    rng = np.random.default_rng(7)
    for n in (2, 4, 8, 16):
        a, b = rng.random((2, 60, n, n))
        got = ac.lowest_pass(a, b, ac.lowest(a), ac.lowest(b))
        assert np.array_equal(got, [_dijkstra(x, y) for x, y in zip(a, b)]), n


def _ground(gap=False):
    """Flat ground with a fill 1 m wide and 2 m high at a slant, with a gap in it or not; and which
    fine cells lie left of it."""
    z = np.zeros((NY, NX))
    left = np.zeros((NY, NX), bool)
    for r in range(NY):
        c = 27 + r // 3
        z[r, c] = z[r, c - 1 if r % 3 == 0 and r else c] = 2.0
        left[r, :c] = True
    if gap:
        z[13:16, 25:40] = 0.0
    return z, left


def _mean(a, n):
    return a.reshape(a.shape[0] // n, n, a.shape[1] // n, n).mean(axis=(1, 3))


def _run(engine, dx, auto, gap=False, extra=()):
    """Water (m3) right of the fill after 20 min with a 1.2 m pool left of it, in a closed box."""
    d = tempfile.mkdtemp(prefix="atc_")
    try:
        fine, left = _ground(gap)
        z = _mean(fine, dx)
        pool = _mean(left.astype(float), dx) == 1.0
        h = np.where(pool, 1.2, 0.0)
        _asc(os.path.join(d, "dem.asc"), z, dx)
        _asc(os.path.join(d, "h0.asc"), h, dx)
        _asc(os.path.join(d, "fine.asc"), fine, 1.0)
        open(os.path.join(d, "run.bci"), "w").write("\n")
        par = os.path.join(d, "run.par")
        with open(par, "w") as f:
            f.write("DEMfile dem.asc\nstartfile h0.asc\nresroot run\ndirroot res\nsim_time 1200\n"
                    "initial_tstep 0.5\nmassint 300\nsaveint 1200\nbcifile run.bci\nfpfric 0.03\n"
                    + "\n".join(extra) + ("\nautocrest fine.asc\n" if auto else "\n"))
        s = engine.run_par(par, backend="cpu", log=_quiet)
        w = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
        right = _mean(left.astype(float), dx) == 0.0
        return float(w[right].sum() * dx * dx), s, w
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_autocrest_holds_a_pool_on_every_solver():
    """A slanted 1 m fill that 4 m cells average away: without the option the pool crosses it, with
    it the pool stays; a gap in the fill still lets it through."""
    need_cpu_build()
    for eng in (e9, ef, e2, ed):
        off, s0, _w = _run(eng, 4, False)
        on, s1, _w = _run(eng, 4, True)
        gap, _s, _w = _run(eng, 4, True, gap=True)
        assert off > 50.0 and on < 0.01 * off and gap > 20.0, (eng.__name__, off, on, gap)
        assert "breaklines" not in s0 and s1["breaklines"]["faces"] > 0


def test_boann_autocrest_sub_grid_holds_a_fill_inside_a_cell():
    """What still passes is the pool's share of the cells the fill cuts: a cell keeps one level."""
    need_cpu_build()
    for r in (2, 4):
        extra = ("subgrid {}".format(r),)
        off, _s, _w = _run(es, 2, False, extra=extra)
        on, s1, _w = _run(es, 2, True, extra=extra)
        assert s1["breaklines"]["faces"] > 0
        assert off > 50.0 and on < 0.03 * r * off, (r, off, on)


def _bridge_run(engine, col, wide, how, extra=()):
    """Water (m3) past a road fill 4 m high right across a 64 m valley of flat 4 m cells, 4 min
    after a 2.5 m pool above it is let go. The fill is `wide` fine cells from column `col` and is
    in the fine DEM only. how: 'dam' no bridge; 'deck' a bridge 32 m long, its deck still in the
    fine DEM; 'cut' the same bridge with its opening cut out of the fine DEM."""
    d = tempfile.mkdtemp(prefix="atb_")
    try:
        fine = np.zeros((2 * NY, 2 * NX))
        fine[:, col:col + wide] = 4.0
        if how == "cut":
            fine[16:48, col:col + wide] = 0.0
        z = np.zeros((2 * NY // 4, 2 * NX // 4))
        h = np.where(np.arange(z.shape[1]) < 13, 2.5, 0.0) * np.ones_like(z)
        _asc(os.path.join(d, "dem.asc"), z, 4)
        _asc(os.path.join(d, "h0.asc"), h, 4)
        _asc(os.path.join(d, "fine.asc"), fine, 1.0)
        open(os.path.join(d, "run.bci"), "w").write("\n")
        open(os.path.join(d, "b.bridge"), "w").write(
            "br {0} 16 {0} 48 deck_top=4 low_chord=3\n".format(col + 0.5))
        par = os.path.join(d, "run.par")
        with open(par, "w") as f:
            f.write("DEMfile dem.asc\nstartfile h0.asc\nresroot run\ndirroot res\nsim_time 240\n"
                    "initial_tstep 0.5\nmassint 240\nsaveint 240\nbcifile run.bci\nfpfric 0.03\n"
                    "autocrest fine.asc\n" + "\n".join(extra)
                    + ("\n" if how == "dam" else "\nbridgefile b.bridge\n"))
        s = engine.run_par(par, backend="cpu", log=_quiet)
        w = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
        return float(w[:, (col + wide) // 4 + 2:].sum() * 16.0), s
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_autocrest_stops_or_warns_on_a_deck_at_a_bridge():
    """17.1.7: a deck in the fine DEM put a crest on the bridge's face, or the one beside it, and
    the solver took it for the opening's bed: no water passed, on any solver, with no warning. A
    crest at the low chord on every face of the bridge stops the run now (the deck 10 m wide); one
    on the faces beside them is warned of (column 61), for it may be levees that are there. With
    the opening cut out of the fine DEM the run says nothing and the water passes."""
    need_cpu_build()
    for eng, extra in ((e9, ()), (ef, ()), (e2, ()), (ed, ()), (es, ("subgrid 2",))):
        for col, wide in ((61, 1), (58, 10)):
            what = (eng.__name__, col, wide)
            cut, s0 = _bridge_run(eng, col, wide, "cut", extra)
            assert cut > 500.0 and "warnings" not in s0["breaklines"], (what, cut, s0["breaklines"])
            try:
                deck, s = _bridge_run(eng, col, wide, "deck", extra)
            except EngineError as e:
                assert "every face of the bridge br" in str(e), (what, e)
                deck = None
            else:
                said = [m for m in s["breaklines"].get("warnings", ()) if m.startswith("bridge br:")]
                assert deck < 1.0 and len(said) == 1 and re.search(
                    r" (\d+) of its \1 faces", said[0]), (what, deck, said)
            # on the 8 m cells of sub-grid FV the two decks fall the other way round
            assert (deck is None) == ((wide == 10) != (eng is es)), (what, deck)


def test_boann_autocrest_smooth_slope_gives_no_crest():
    y, x = np.mgrid[0:NY, 0:NX] + 0.5

    class Fine:
        dx, xll, ytop, ny, nx = 1.0, 0.0, float(NY), NY, NX
        z = 0.02 * x + 0.01 * y

    class Grid:
        dx, xll, ytop, ny, nx = 4.0, 0.0, float(NY), NY // 4, NX // 4
        valid = np.ones((NY // 4, NX // 4), bool)

    assert not ac.faces(Fine, Grid, *ac.cell_base(_mean(Fine.z, 4)))


def test_boann_autocrest_stops():
    """A DEM no finer than the model, a bad rise and a solver without the option stop."""
    need_cpu_build()
    for eng, dx, extra, word in ((ef, 1, (), "whole number"),
                                 (ef, 4, ("autocrest_rise -1",), "autocrest_rise"),
                                 (en, 2, ("subgrid 2",), "automatic crests")):
        try:
            _run(eng, dx, True, extra=extra)
        except EngineError as e:
            assert word in str(e), e
        else:
            raise AssertionError((eng.__name__, "ran"))


def test_boann_autocrest_origin_must_fit_on_a_grid_of_any_size():
    """The fine DEM's edges must fall on the model's however wide the model is: the allowance once
    grew with the grid, and on 500 cells or more a DEM half a cell off was taken."""
    from boann.hydro import autocrest as atc
    from boann.hydro import bc9
    from boann.hydro.breakline import BreaklineError

    class Fine:
        def __init__(self, nx, ny, dx, xll, yll):
            self.nx, self.ny, self.dx, self.xll, self.yll = nx, ny, dx, xll, yll
            self.ytop = yll + ny * dx
            self.z = np.arange(ny * nx, dtype=float).reshape(ny, nx)

    for nx in (8, 2000):
        grid = bc9.Grid(nx, 3, 4.0, 1000.0, 500.0)
        t = atc._tiles(Fine(4 * nx, 12, 1.0, 1000.0, 500.0), grid, "f")
        assert t.shape == (3, nx, 4, 4) and t[0, 0, 0, 0] == 0.0 and t[0, 1, 0, 0] == 4.0
        # a whole fine cell further west and north is the same ground, one cell on
        t = atc._tiles(Fine(4 * nx + 1, 13, 1.0, 999.0, 500.0), grid, "f")
        assert t[0, 0, 0, 0] == 4.0 * nx + 2.0
        # a rounding's worth off passes; a part of a fine cell off does not, in x or in y
        atc._tiles(Fine(4 * nx, 12, 1.0, 1000.0 + 1e-7, 500.0), grid, "f")
        for xll, yll, dx in ((1000.4, 500.0, 1.0), (1000.0, 500.3, 1.0), (1000.01, 500.0, 1.0),
                             (1000.0, 500.0, 1.0 + 0.2 / (4 * nx))):
            try:
                atc._tiles(Fine(4 * nx, 12, dx, xll, yll), grid, "f")
            except BreaklineError as e:
                # (a cell size that far out on a narrow grid is stopped as no whole number)
                assert "do not fall on the model's" in str(e) or (
                    dx != 1.0 and nx == 8 and "whole number" in str(e)), e
            else:
                raise AssertionError((nx, xll, yll, dx, "taken"))

