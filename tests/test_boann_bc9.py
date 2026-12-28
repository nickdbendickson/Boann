"""Boann 9 boundary loader (boann/hydro/bc9.py), written fresh from the Boann 9.0
clean-engine spec: which edge cells a .bci line opens (centre in range, valid cells only, last
line wins, a line covering nothing is an error), point lines, .bdy / .rain series with midpoint
sampling and their event times, .gauge sections and the face each direction measures (west/north face, as Boann 8.4 does), and the
breach file (notch law, bed updates, .bed and .pool outputs). Loader only: no solver runs here."""

# boann9_bc_pool_log_volume_and_outflow is ported with the .pool file's first row
# checked in place of the Runner's core/terrain_breach.read_pool.
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import bc9


def _write(folder, name, text):
    p = os.path.join(folder, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)
    return p


def _raises(fn, *words):
    try:
        fn()
    except bc9.DeckError as e:
        for w in words:
            assert w in str(e), (w, str(e))
        return str(e)
    raise AssertionError("no DeckError (wanted {})".format(words))


def _grid(nx=5, ny=8, dx=10.0, valid=None):
    return bc9.Grid(nx, ny, dx, 0.0, 0.0, valid)


BDY = ("series for a test\n"
       "tide\n3 minutes\n1.0 0\n2.0 1\n1.5 2\n"
       "inflow\n2 seconds\n0.0 0\n4.0 100\n")


def test_boann9_bc_reads_bdy_and_rain():
    d = tempfile.mkdtemp()
    try:
        s = bc9.read_bdy(_write(d, "a.bdy", BDY))
        assert sorted(s) == ["inflow", "tide"]
        assert np.allclose(s["tide"].t, [0.0, 60.0, 120.0]) and np.allclose(s["tide"].v,
                                                                            [1.0, 2.0, 1.5])
        assert np.allclose(s["inflow"].t, [0.0, 100.0])
        hrs = bc9.read_bdy(_write(d, "h.bdy", "c\nq\n2 hours\n1 0\n1 2\n"))
        assert np.allclose(hrs["q"].t, [0.0, 7200.0])
        _raises(lambda: bc9.read_bdy(_write(d, "b.bdy", "c\nq\n3 seconds\n1 0\n2 1\n")),
                "promises 3")
        _raises(lambda: bc9.read_bdy(_write(d, "b.bdy", "c\nq\n1 fortnights\n1 0\n")),
                "unknown time unit")
        _raises(lambda: bc9.read_bdy(_write(d, "b.bdy", "c\nq\n1 s\n1 0\nq\n1 s\n1 0\n")),
                "twice")
        _raises(lambda: bc9.read_bdy(_write(d, "b.bdy", "c\nq\n2 s\n1 10\n1 5\n")), "backwards")
        _raises(lambda: bc9.read_bdy(_write(d, "b.bdy", "c\nq\n1 s\nx 0\n")), "line 4")
        r = bc9.read_rain(_write(d, "a.rain", "rain\n3 minutes\n36 0\n72 30\n0 60\n"))
        assert np.allclose(r.t, [0.0, 1800.0, 3600.0]) and np.allclose(r.v, [1e-5, 2e-5, 0.0])
        _raises(lambda: bc9.read_rain(_write(d, "b.rain", "rain\n2 hours\n5 0\n-1 1\n")),
                "negative")
    finally:
        shutil.rmtree(d, True)


def test_boann9_bc_series_midpoint_is_exact_volume():
    s = bc9.Series("q", [0.0, 60.0, 90.0], [0.0, 6.0, 0.0])
    # a step that lies between knots: midpoint value x dt == the trapezoid integral
    for t, dt in ((0.0, 60.0), (10.0, 20.0), (60.0, 30.0), (75.0, 5.0)):
        tt = np.linspace(t, t + dt, 2001)
        exact = np.trapezoid(np.interp(tt, s.t, s.v), tt) if hasattr(np, "trapezoid") else \
            np.trapz(np.interp(tt, s.t, s.v), tt)
        assert abs(s.sample_mid(t, dt) * dt - exact) < 1e-9, (t, dt)
    # held at the end values outside the knots
    assert s.sample(-5.0) == 0.0 and s.sample(500.0) == 0.0
    assert bc9.Series("c", [5.0], [2.5]).sample_mid(0.0, 100.0) == 2.5


def test_boann9_bc_edge_lines_cover_centres_in_range_last_line_wins():
    d = tempfile.mkdtemp()
    try:
        valid = np.ones((8, 5), bool)
        valid[7, 4] = False                       # a no-data cell on the south edge
        g = _grid(valid=valid)                    # x centres 5..45, y centres 75..5 (row 0 = 75)
        bdy = _write(d, "a.bdy", BDY)
        bci = _write(d, "a.bci",
                     "# a comment\n"
                     "W 0 100 HFIX 2.5\n"         # every west cell
                     "N 15 35 HVAR tide\n"        # centres 15, 25, 35 inclusive -> i = 1, 2, 3
                     "S 0 50 HFIX 1.0\n"          # i = 0..3 (i = 4 is no-data)
                     "S 30 20 FREE\n"             # reversed range; i = 2 only, replaces HFIX
                     "E 30.1 54.9 FREE\n"         # y centres 35, 45 -> j = 4, 3
                     "P 12 71 QVAR inflow\n"
                     "P 1 1 HFIX 3\n")
        b = bc9.load_boundaries(bci, bdy, g)
        assert list(b.edge_kind["W"]) == [bc9.HFIX] * 8
        assert np.all(b.edge_level["W"] == 2.5)
        assert list(b.edge_kind["N"]) == [0, bc9.HVAR, bc9.HVAR, bc9.HVAR, 0]
        ti = b.series_index["tide"]
        assert list(b.edge_series["N"]) == [-1, ti, ti, ti, -1]
        assert np.all(np.isnan(b.edge_level["N"]))
        assert list(b.edge_kind["S"]) == [bc9.HFIX, bc9.HFIX, bc9.FREE, bc9.HFIX, 0]
        assert np.isnan(b.edge_level["S"][2]) and b.edge_series["S"][2] == -1
        assert list(np.nonzero(b.edge_kind["E"])[0]) == [3, 4]
        cells = {(e.side, e.j, e.i, e.kind) for e in b.edges}
        assert ("N", 0, 2, "HVAR") in cells and ("S", 7, 2, "FREE") in cells
        assert ("E", 3, 4, "FREE") in cells and ("W", 7, 0, "HFIX") in cells
        assert len(b.edges) == 8 + 3 + 4 + 2
        # points in deck order, in the cell holding (x, y)
        assert [(p.order, p.j, p.i, p.kind) for p in b.points] == [
            (0, 0, 1, "QVAR"), (1, 7, 0, "HFIX")]
        assert b.points[0].series == "inflow" and b.points[1].value == 3.0
        # midpoint sampling of edges and points
        lv = b.edge_levels_mid(30.0, 60.0)        # tide at t = 60 s -> 2.0
        assert np.allclose(lv["N"][1:4], 2.0) and np.isnan(lv["N"][0])
        assert np.allclose(lv["W"], 2.5) and np.isnan(lv["S"][2])
        assert np.allclose(b.point_values_mid(0.0, 50.0), [1.0, 3.0])
        assert np.allclose(b.event_times(), [0.0, 60.0, 100.0, 120.0])
        assert b.any_open()
        # CLOSED is a wall, and takes the cells back from the lines before it
        b = bc9.load_boundaries(_write(d, "b.bci", "W 0 100 HFIX 2.5\nN 15 35 HVAR tide\nS 0 50 FREE\n"
                                                   "W 0 40 closed\nN 0 90 CLOSED\nE 0 90 CLOSED\n"
                                                   "S 0 50 CLOSED\nS 30 20 FREE\n"), bdy, g)
        assert list(b.edge_kind["W"]) == [bc9.HFIX] * 4 + [bc9.CLOSED] * 4
        assert np.isnan(b.edge_level["W"][4:]).all() and list(b.edge_series["N"]) == [-1] * 5
        assert not b.edge_kind["N"].any() and not b.edge_kind["E"].any()
        assert list(b.edge_kind["S"]) == [0, 0, bc9.FREE, 0, 0] and len(b.edges) == 4 + 1
    finally:
        shutil.rmtree(d, True)


def test_boann9_bc_refuses_lines_that_cannot_run():
    d = tempfile.mkdtemp()
    try:
        valid = np.ones((8, 5), bool)
        valid[0, :2] = False
        g = _grid(valid=valid)
        bdy = _write(d, "a.bdy", BDY)

        def load(text):
            return lambda: bc9.load_boundaries(_write(d, "x.bci", text), bdy, g)

        _raises(load("N 0 18 FREE\n"), "line 1", "covers no valid edge cell")  # no-data only
        _raises(load("N 46 90 FREE\n"), "covers no valid")                     # past the edge
        _raises(load("W 0 80 FREE\nE 0 80 HFIX\n"), "line 2", "HFIX needs one level")
        _raises(load("W 0 80 HVAR nope\n"), "'nope' is not in the .bdy")
        _raises(load("W 0 80 QVAR inflow\n"), "QVAR edge is not supported")
        _raises(load("W 0 80 QFIX 2\n"), "QFIX is not supported")
        _raises(load("W 0 80 FREE 1\n"), "FREE takes no value")
        _raises(load("W 0 80 WALL\n"), "unknown boundary kind")
        _raises(load("W 0 80 CLOSED 1\n"), "CLOSED takes no value")
        _raises(load("P 25 25 CLOSED\n"), "CLOSED is an edge kind, not a point kind")
        _raises(load("P 60 10 QVAR inflow\n"), "off the grid")
        _raises(load("P 5 75 QVAR inflow\n"), "no-data cell")
        _raises(load("P 25 25 FREE\n"), "not a point kind")
        _raises(load("bad line\n"), "line 1", "is not an edge")
        assert not bc9.load_boundaries(None, None, g).any_open()
        assert bc9.load_boundaries(_write(d, "e.bci", "# only a comment\n"), None, g).edges == []
    finally:
        shutil.rmtree(d, True)


def test_boann9_bc_point_on_cell_boundaries_maps_by_floor():
    g = _grid()                                    # ytop = 80
    assert g.cell_of(0.0, 80.0) == (0, 0)
    assert g.cell_of(10.0, 70.0) == (1, 1)         # x on a west edge -> that cell; y on a north
    assert g.cell_of(49.999, 0.001) == (7, 4)      # edge -> the cell below
    assert not g.inside(*g.cell_of(50.0, 40.0))


def test_boann9_bc_gauges_measure_the_named_face():
    d = tempfile.mkdtemp()
    try:
        g = _grid(nx=6, ny=6, dx=10.0)             # y from lower-left: row j = floor((60-y)/10)
        p = _write(d, "a.gauge", "4\n"
                                 "15 55 E 30\n"     # (0,1) south 3 cells, west faces +qx[j, 1]
                                 "15 55 W 25\n"     # same cells (ceil 2.5 = 3), -qx[j, 1]
                                 "5 25 S 20\n"      # (3,0) east 2 cells, north faces +qy[3, i]
                                 "45 25 N 100\n")   # (3,4) east, clipped to 2 cells, -qy[3, i]
        gs = bc9.load_gauges(p, g)
        e, w, s, n = gs
        assert list(e.rows) == [0, 1, 2] and list(e.cols) == [1, 1, 1]
        assert list(e.fj) == [0, 1, 2] and list(e.fi) == [1, 1, 1] and e.sign == 1.0
        assert list(w.fi) == [1, 1, 1] and w.sign == -1.0 and len(w.rows) == 3
        assert list(s.cols) == [0, 1] and list(s.fj) == [3, 3] and s.sign == 1.0
        assert list(n.cols) == [4, 5] and list(n.fj) == [3, 3] and n.sign == -1.0
        qx = np.zeros((6, 7))
        qy = np.zeros((7, 6))
        qx[:, 2] = 7.0                             # column 2's west faces: not measured
        qx[:, 1] = -0.5                            # westward through column 1's west faces
        qy[4, :] = 9.0                             # row 3's south faces: not measured
        qy[3, :] = 2.0                             # southward through row 3's north faces
        assert abs(e.discharge(qx, qy, 10.0) + 3 * 0.5 * 10.0) < 1e-12
        assert abs(w.discharge(qx, qy, 10.0) - 3 * 0.5 * 10.0) < 1e-12
        assert abs(s.discharge(qx, qy, 10.0) - 2 * 2.0 * 10.0) < 1e-12
        assert abs(n.discharge(qx, qy, 10.0) + 2 * 2.0 * 10.0) < 1e-12
        # an exact multiple of dx does not round up a cell; zero length measures one cell
        z = bc9.load_gauges(_write(d, "b.gauge", "2\n5 55 E 20.000000001\n5 55 S 0\n"), g)
        assert len(z[0].rows) == 2 and len(z[1].rows) == 1
        _raises(lambda: bc9.load_gauges(_write(d, "c.gauge", "2\n5 55 E 10\n"), g),
                "says 2 gauges")
        _raises(lambda: bc9.load_gauges(_write(d, "c.gauge", "1\n5 55 Q 10\n"), g),
                "not N, S, E or W")
        _raises(lambda: bc9.load_gauges(_write(d, "c.gauge", "1\n65 55 E 10\n"), g),
                "off the grid")
    finally:
        shutil.rmtree(d, True)


def _breach_files(d, g, **over):
    spec = {"version": 1, "start_s": 100.0, "formation_s": 1000.0, "invert_start_m": 10.0,
            "invert_final_m": 4.0, "bottom_width_final_m": 20.0, "side_slope_h": 2.0,
            "update_s": 10.0,
            "cells": [[2, 0, -30.0], [2, 1, -10.0], [2, 2, 0.0], [2, 3, 12.0], [2, 4, 40.0]],
            "pool_mask": "run.pool.asc"}
    spec.update(over)
    mask = np.zeros((g.ny, g.nx))
    mask[:2, :] = 1.0
    bc9.write_asc(os.path.join(d, "run.pool.asc"), mask, g, fmt="%.0f")
    return _write(d, "run.breach.json", json.dumps(spec))


def test_boann9_bc_breach_notch_law_and_bed_updates():
    d = tempfile.mkdtemp()
    try:
        g = _grid(nx=5, ny=5, dx=10.0)
        b = bc9.load_breach(_breach_files(d, g), g, solver="acc")
        assert b.pool_mask[:2].all() and not b.pool_mask[2:].any()
        assert b.frac(0.0) == 0.0 and b.frac(600.0) == 0.5 and b.frac(5000.0) == 1.0
        # half way: invert 7, half-width 5; |offset| 30, 10, 0, 12, 40
        assert np.allclose(b.notch(600.0), [7 + 25 / 2.0, 7 + 5 / 2.0, 7, 7 + 7 / 2.0,
                                            7 + 35 / 2.0])
        # done: invert 4, half-width 10
        assert np.allclose(b.notch(1100.0), [4 + 10, 4, 4, 4 + 1, 4 + 15])
        # the bed only falls, in place; depth is the solver's to keep
        z = np.full((5, 5), 12.0)
        z[2, 0] = 9.0
        assert b.apply(z, 600.0) == 3             # (2,0) stays at 9 < 19.5, (2,4) at 12 < 24.5
        assert z[2, 0] == 9.0 and z[2, 2] == 7.0 and z[2, 4] == 12.0
        assert b.apply(z, 1100.0) == 3 and z[2, 1] == 4.0 and z[2, 3] == 5.0
        assert b.apply(z, 600.0) == 0 and z[2, 1] == 4.0   # never rises back
        t = b.update_times(150.0)
        assert np.allclose(t, [100.0, 110.0, 120.0, 130.0, 140.0, 150.0])
        assert b.update_times(50.0).size == 0
        ev = bc9.event_times(None, None, b, t_end=125.0)
        assert np.allclose(ev, [100.0, 110.0, 120.0])
        # instant formation, which never uses the start invert (here below the final one); no side
        # slope cuts only the bottom; never below the final invert
        b0 = bc9.load_breach(_breach_files(d, g, formation_s=0.0, side_slope_h=0.0,
                                           invert_start_m=3.0), g)
        assert b0.frac(99.0) == 0.0 and b0.frac(100.0) == 1.0
        n0 = b0.notch(100.0)
        assert np.allclose(n0[1:3], 4.0) and np.isnan(n0[[0, 3, 4]]).all()   # |12| > 10: no cut
        # .bed round trip
        b.write_bed(os.path.join(d, "run.bed"), z)
        _h, back = bc9.read_asc(os.path.join(d, "run.bed"))
        assert np.allclose(back, z)
    finally:
        shutil.rmtree(d, True)


def test_boann9_bc_breach_refusals():
    d = tempfile.mkdtemp()
    try:
        g = _grid(nx=5, ny=5, dx=10.0)
        p = _breach_files(d, g)
        for sol in ("nit", "subli", "sgc", "subfv"):
            _raises(lambda: bc9.load_breach(p, g, solver=sol), "refuses a breach file")
        _raises(lambda: bc9.load_breach(_breach_files(d, g, version=2), g), "version 2")
        _raises(lambda: bc9.load_breach(_breach_files(d, g, update_s=0), g), "update_s")
        _raises(lambda: bc9.load_breach(_breach_files(d, g, cells=[[9, 0, 0.0]]), g),
                "off the")
        _raises(lambda: bc9.load_breach(_breach_files(d, g, cells=[[1, 0]]), g), "triples")
        # the FV reader's two checks: inverts the wrong way round, a cell given twice
        _raises(lambda: bc9.load_breach(_breach_files(d, g, invert_start_m=95.0,
                                                      invert_final_m=106.0), g),
                "invert_final_m is above invert_start_m (106 m above 95 m)")
        _raises(lambda: bc9.load_breach(_breach_files(
            d, g, cells=[[2, 1, 0.0], [2, 2, 10.0], [2, 1, 20.0]]), g),
            "breach cell (2, 1) is listed twice, with offset_m 0 and 20")
        # the same entry again changes nothing
        cells = [[2, 2, 10.0], [2, 1, 0.0], [2, 2, 10.0], [2, 1, 0.0]]
        b = bc9.load_breach(_breach_files(d, g, cells=cells), g)
        assert (b.rows.tolist(), b.cols.tolist(), b.offset.tolist()) == ([2, 2], [2, 1], [10.0, 0.0])
        with open(_breach_files(d, g), encoding="utf-8") as f:
            spec = json.load(f)
        del spec["side_slope_h"]
        _raises(lambda: bc9.load_breach(_write(d, "m.breach.json", json.dumps(spec)), g),
                "side_slope_h")
        p = _breach_files(d, g)
        _raises(lambda: bc9.load_breach(p, _grid(nx=6, ny=5, dx=10.0)), "pool mask is")
        v = np.ones((5, 5), bool)
        v[2, 2] = False
        _raises(lambda: bc9.load_breach(p, _grid(nx=5, ny=5, dx=10.0, valid=v)), "no-data")
    finally:
        shutil.rmtree(d, True)


def test_boann9_bc_pool_log_volume_and_outflow():
    g = _grid(nx=5, ny=5, dx=10.0)
    mask = np.zeros((5, 5), bool)
    mask[1:3, 1:3] = True                          # a 2 x 2 block
    log = bc9.PoolLog(mask, g.dx)
    h = np.full((5, 5), 0.5)
    qx = np.zeros((5, 6))
    qy = np.zeros((6, 5))
    qx[1:3, 3] = 0.2                               # out through the block's east faces
    qx[1:3, 1] = 0.1                               # in through its west faces
    qx[1:3, 2] = 7.0                               # inside the block: does not count
    qy[3, 1:3] = 0.05                              # out through its south faces
    t, v, q = log.record(10.0, h, qx, qy)
    assert abs(v - 4 * 0.5 * 100.0) < 1e-12
    assert abs(q - (2 * 0.2 - 2 * 0.1 + 2 * 0.05) * 10.0) < 1e-12
    # a pool on the grid edge: its edge faces count as the region's boundary
    edge = bc9.PoolLog(np.pad(np.ones((1, 1), bool), ((0, 4), (0, 4))), g.dx)
    qx = np.zeros((5, 6))
    qx[0, 0] = -0.3                                # west out of the grid from cell (0, 0)
    assert abs(edge.outflow(qx, np.zeros((6, 5))) - 3.0) < 1e-12
    d = tempfile.mkdtemp()
    try:
        log.record(20.0, h * 0.01, qx * 0, qy * 0)
        path = os.path.join(d, "run.pool")
        log.write(path)
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
        assert lines[0] == "t_s,volume_m3,outflow_m3s" and len(lines) == 3
        t0, v0, q0 = (float(x) for x in lines[1].split(","))
        assert t0 == 10.0 and abs(v0 - v) < 1e-6 and abs(q0 - q) < 1e-6, lines[1]
    finally:
        shutil.rmtree(d, True)


def test_boann9_bc_reads_a_runner_written_deck():
    """A .bci/.bdy in the layout the Runner writes (P QVAR breach cells + FREE on all four edges,
    'value time' pairs in seconds) loads with every edge open and the points in order."""
    d = tempfile.mkdtemp()
    try:
        g = _grid(nx=6, ny=4, dx=10.0)
        bci = _write(d, "run.bci", "P 25.000 15.000 QVAR breach\nP 35.000 15.000 QVAR breach\n"
                                   "N 0.000 60.000 FREE\nS 0.000 60.000 FREE\n"
                                   "E 0.000 40.000 FREE\nW 0.000 40.000 FREE\n")
        bdy = _write(d, "run.bdy", "breach hydrograph: m3/s / (cell size x 2 inflow cells)\n"
                                   "breach\n3 seconds\n0.000000 0.0000\n5.000000 30.0000\n"
                                   "0.000000 60.0000\n")
        b = bc9.load_boundaries(bci, bdy, g)
        for s in bc9.SIDES:
            assert np.all(b.edge_kind[s] == bc9.FREE), s
        assert [(p.j, p.i) for p in b.points] == [(2, 2), (2, 3)]
        assert np.allclose(b.point_values_mid(0.0, 30.0), [2.5, 2.5])
        assert np.allclose(b.event_times(), [0.0, 30.0, 60.0])
    finally:
        shutil.rmtree(d, True)
