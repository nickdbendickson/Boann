"""The rows of a dispatch on the CPU build: mf_plan and mf_rows in mf_shim.h (Boann 17.1.3).

With the dry-tile skip on, FV1, FV2, fv2h and DG2 call the threads of the marked tiles and of the
tiles whose faces touch them, and ACC those of the tiles it marked for the step. Up to 17.1.2
every row of every dispatch looked that up tile by tile inside one OpenMP loop over the rows. A
plan now holds, for one drawing of the marks, the runs of cells of every row and the rows each
core begins with, and a core that is through takes rows from the others. The result must not
know: the same threads are called, each once, whatever the cores do.

- boann_cpu_rows_call_what_the_tile_marks_allow_once_each: the finite-volume solvers' marks.
  Random tile marks (none, few, many, all) on windows whose sides are and are not whole tiles, on
  1, 2, 3, 4 and 7 cores, on the cell grid and on the face grid, which has one more row and
  column. The threads called are those the rule allows, worked out here on its own in numpy, each
  exactly once; the library's own check against mf_tile_runs agrees; and a dispatch without a
  plan, or over a larger grid than the plan's, calls every thread once.
- boann_cpu_rows_acc_calls_the_marked_tiles_of_the_grid_once_each: the same for ACC's marks,
  whose tiles are aligned to the grid and not to the window: windows that begin and end inside a
  tile, on a tile's edge and at the grid's far edges.
- boann_cpu_rows_blocks_cover_the_rows_with_about_equal_shares: a plan's blocks begin at row 0,
  end after the face grid's closing row, never go back, and none holds more called cells than its
  share plus one row's. Both kinds of marks.

That the result files are the same on 1, 3 and 4 cores is test_boann_pcores.py; that the dry-tile
skip changes no result is test_boann_fv_tiles.py and, for ACC, test_boann_acc9.py.
"""
import ctypes

import numpy as np

from boann.hydro import backends as mfb
from common import Skip

TS = 8          # the tile size the test gives the plan; the plan takes any


def _lib():
    if not mfb.prebuilt_available() and not mfb.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")
    lib = ctypes.CDLL(mfb.build_cpu_library(mfb.FV_SPEC))
    if not hasattr(lib, "mf_rows_selftest"):
        raise Skip("this CPU library has no mf_rows_selftest")
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u32 = ctypes.c_uint32
    lib.mf_rows_selftest.argtypes = [ctypes.c_int, u32p, u32, u32, u32, u32, u32, u32, u32, u32,
                                     ctypes.c_int, u32p, u32p, ctypes.c_int]
    lib.mf_rows_selftest.restype = ctypes.c_longlong
    lib.mf_threads.argtypes = [ctypes.c_int]
    lib.mf_threads.restype = ctypes.c_int
    return lib


def _p(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32))


def _allowed(ton, w, hgt):
    """The threads of a w x hgt dispatch that the marks allow: a thread's own tile, or the tile
    west, north or north-west of it, is marked. The closing row and column of the face grid go
    with the last tile."""
    nty, ntx = ton.shape
    y = np.arange(hgt)
    x = np.arange(w)
    ty = np.minimum(y // TS, nty - 1)
    tn = np.where(y > 0, np.minimum((y - 1) // TS, nty - 1), ty)
    tx = np.minimum(x // TS, ntx - 1)
    tw = np.where(tx > 0, tx - 1, tx)
    m = ton != 0
    return m[ty][:, tx] | m[ty][:, tw] | m[tn][:, tx] | m[tn][:, tw]


def _marks(rng, wc, wr, share):
    ntx, nty = -(-wc // TS), -(-wr // TS)
    ton = (rng.random_sample((nty, ntx)) < share).astype(np.uint32)
    # a mark is any non-zero word (the kernels set bits of it)
    return ton * rng.randint(1, 4, size=ton.shape).astype(np.uint32)


def _run(lib, ton, wc, wr, w, hgt, plan, cuts=None, grid=None):
    """The calls of one dispatch of w x hgt threads, and the library's count of threads that
    differ from the marks. grid (c0, r0, tiles to a row): ton is ACC's marks of the whole grid."""
    calls = np.zeros((hgt, w), dtype=np.uint32)
    ton = np.ascontiguousarray(ton, dtype=np.uint32)
    c0, r0, nc = grid if grid is not None else (0, 0, 0)
    bad = lib.mf_rows_selftest(0 if grid is None else 1, _p(ton), wc, wr, TS, c0, r0, nc, w, hgt,
                               plan, _p(calls), _p(cuts) if cuts is not None else None,
                               0 if cuts is None else cuts.size)
    return calls, bad


def _grid_allowed(run, c0, r0, w, hgt):
    """ACC: a thread is called when the tile of the grid it lies in is marked."""
    y = (r0 + np.arange(hgt)) // TS
    x = (c0 + np.arange(w)) // TS
    return (run != 0)[y][:, x]


def test_boann_cpu_rows_call_what_the_tile_marks_allow_once_each():
    lib = _lib()
    was = lib.mf_threads(0)
    rng = np.random.RandomState(11)
    seen_parallel = False
    try:
        for cores in (1, 2, 3, 4, 7):
            got = lib.mf_threads(cores)
            for wc, wr in ((160, 96), (203, 131), (64, 201), (97, 8), (33, 40)):
                for share in (0.0, 0.04, 0.3, 1.0):
                    ton = _marks(rng, wc, wr, share)
                    for w, hgt in ((wc, wr), (wc + 1, wr + 1)):
                        want = _allowed(ton, w, hgt)
                        calls, bad = _run(lib, ton, wc, wr, w, hgt, 1)
                        what = "{} cores, window {} x {}, marks {:.0%}, grid {} x {}".format(
                            got, wc, wr, share, w, hgt)
                        assert bad == 0, what + ": {} cells differ from mf_tile_runs".format(bad)
                        assert calls.max() <= 1, what + ": a cell was called twice"
                        assert np.array_equal(calls != 0, want), what + ": not the cells the rule allows"
                        if share == 0.0:
                            assert calls.sum() == 0, what
                        if share == 1.0:
                            assert calls.min() == 1, what + ": with every tile marked, every cell"
                        seen_parallel = seen_parallel or (got > 1 and int(want[:wr, :wc].sum()) >= 1024)
                    calls, _bad = _run(lib, ton, wc, wr, wc, wr, 0)
                    assert calls.min() == 1 and calls.max() == 1, \
                        "{} cores, {} x {}: a dispatch with no plan calls every cell once".format(got, wc, wr)
                    # a grid the plan was not made for (more rows, or more columns, than the
                    # window's face grid) is not cut by it: every thread, once
                    for w, hgt in ((wc + 1, wr + 5), (wc + 3, wr)):
                        calls, _bad = _run(lib, ton, wc, wr, w, hgt, 1)
                        assert calls.min() == 1 and calls.max() == 1, \
                            "{} cores, {} x {}: a plan must not cut a {} x {} dispatch".format(
                                got, wc, wr, w, hgt)
        multi = lib.mf_threads(2) > 1        # a one-core build answers 1 whatever is asked
    finally:
        lib.mf_threads(was)
    assert seen_parallel or not multi, "no case went over more than one core"


def test_boann_cpu_rows_acc_calls_the_marked_tiles_of_the_grid_once_each():
    lib = _lib()
    was = lib.mf_threads(0)
    rng = np.random.RandomState(23)
    nx, ny = 240, 171                       # the grid; its tiles: (ny // TS + 1) x (nx // TS + 1)
    nc, nr = nx // TS + 1, ny // TS + 1
    windows = ((0, 0, nx, ny),              # c0, r0, wc, wr: the whole grid
               (0, 0, 64, 40),              # whole tiles
               (13, 5, 100, 77),            # begins and ends inside a tile
               (16, 24, 49, 33),            # begins on a tile's edge
               (139, 90, nx - 139, ny - 90),    # to the grid's far edges
               (8, 8, 1, 150),              # one column
               (5, 163, 230, 8))            # eight rows across two tile rows
    try:
        for cores in (1, 2, 3, 4, 7):
            got = lib.mf_threads(cores)
            for c0, r0, wc, wr in windows:
                for share in (0.0, 0.05, 0.4, 1.0):
                    run = (rng.random_sample((nr, nc)) < share).astype(np.uint32)
                    for w, hgt in ((wc, wr), (wc + 1, wr + 1)):
                        want = _grid_allowed(run, c0, r0, w, hgt)
                        calls, bad = _run(lib, run, wc, wr, w, hgt, 1, grid=(c0, r0, nc))
                        what = "{} cores, window {} x {} at ({}, {}), marks {:.0%}, grid {} x {}".format(
                            got, wc, wr, c0, r0, share, w, hgt)
                        assert bad == 0, what + ": {} threads differ from the marks".format(bad)
                        assert calls.max() <= 1, what + ": a thread was called twice"
                        assert np.array_equal(calls != 0, want), what + ": not the threads of the marked tiles"
                        if share == 1.0:
                            assert calls.min() == 1, what + ": with every tile marked, every thread"
    finally:
        lib.mf_threads(was)


def test_boann_cpu_rows_blocks_cover_the_rows_with_about_equal_shares():
    lib = _lib()
    was = lib.mf_threads(0)
    rng = np.random.RandomState(5)
    try:
        for cores in (2, 3, 4, 7):
            got = lib.mf_threads(cores)
            if got < 2:
                raise Skip("the CPU build here runs on one core (no OpenMP)")
            for wc, wr in ((160, 96), (203, 131), (64, 201)):
                for share in (0.04, 0.3, 1.0):
                    ton = _marks(rng, wc, wr, share)
                    if share == 0.04:           # a thin flood: a band of marked tile rows
                        ton[:] = 0
                        ton[3:6, :] = 1
                    cuts = np.zeros(got + 1, dtype=np.uint32)
                    _calls, bad = _run(lib, ton, wc, wr, wc + 1, wr + 1, 1, cuts)
                    assert bad == 0
                    what = "{} cores, window {} x {}, marks {:.0%}: blocks {}".format(
                        got, wc, wr, share, cuts.tolist())
                    assert cuts[0] == 0 and cuts[-1] == wr + 1, what
                    assert np.all(np.diff(cuts.astype(np.int64)) >= 0), what
                    # called cells of each row of the cell grid (the closing face row counts as
                    # a row of the last tile row, as the plan counts it)
                    per_row = _allowed(ton, wc, wr + 1).sum(axis=1)
                    _shares(cuts, per_row, got, what)
            # ACC's marks: a band of marked tile rows in a window that begins inside a tile
            nx, ny = 240, 171
            nc, nr = nx // TS + 1, ny // TS + 1
            c0, r0, wc, wr = 13, 5, 200, 160
            for rows in ((6, 9), (0, nr), (2, 3)):
                run = np.zeros((nr, nc), dtype=np.uint32)
                run[rows[0]:rows[1], 3:20] = 1
                cuts = np.zeros(got + 1, dtype=np.uint32)
                _calls, bad = _run(lib, run, wc, wr, wc + 1, wr + 1, 1, cuts, grid=(c0, r0, nc))
                assert bad == 0
                what = "{} cores, ACC marks in tile rows {} to {}: blocks {}".format(
                    got, rows[0], rows[1] - 1, cuts.tolist())
                assert cuts[0] == 0 and cuts[-1] == wr + 1, what
                assert np.all(np.diff(cuts.astype(np.int64)) >= 0), what
                _shares(cuts, _grid_allowed(run, c0, r0, wc, wr + 1).sum(axis=1), got, what)
    finally:
        lib.mf_threads(was)


def _shares(cuts, per_row, blocks, what):
    """No block holds more called cells than its share plus one row's."""
    total = int(per_row.sum())
    assert total > 0, what
    for k in range(blocks):
        part = int(per_row[cuts[k]:cuts[k + 1]].sum())
        assert part <= total / blocks + per_row.max() + 1, \
            what + ": block {} holds {} of {} called cells".format(k, part, total)
