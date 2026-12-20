"""A gauge line that reaches past the grid's edge measures each face it crosses once (Boann
audit #41, 2026-12-19): engine_fv built the section's rows with np.clip(np.arange(r, r + k), 0,
ny - 1), so every section cell beyond the far edge became another copy of the last in-grid row,
and the fancy-indexed sum in gauge_q() added that edge face's flux once per copy -- up to k
times the true discharge in the .discharge file, with no message. qtmesh.gauge_faces had the
same clip, so on the quadtree a face's overlap count n rose past its length. fvdeck now refuses
a gauge whose own cell is off the grid, as bc9.load_gauges does for the ACC family."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import backends as mfb
from boann.hydro import engine_fv as ef
from boann.hydro import fvdeck
from boann.hydro import qtmesh
from boann.hydro.fvdeck import EngineError
from common import Skip
from test_boann_fvq import _deck


def test_boann_gauge_sections_drop_cells_past_the_edge():
    ny, nx, dx = 20, 30, 5.0
    # an E gauge four rows from the south edge, ten cells long: the four in-grid rows, once each
    (kind, rows, col, sign), = ef.gauge_sections([(12.5, 4 * dx - 1.0, "E", 10 * dx)],
                                                 ny, nx, dx, 0.0, 0.0)
    assert kind == "x" and col == 2 and sign == 1.0, (kind, col, sign)
    assert rows.tolist() == [16, 17, 18, 19], rows.tolist()     # was [16..19] + [19] x 6
    # its flux is the sum over those faces, not k times the edge face
    fx = np.zeros((ny, nx + 1))
    fx[16:, 2] = 1.0
    assert float(fx[rows, col].sum()) == 4.0
    # an S gauge anchored two cells from the east edge, six cells long
    (kind, row, cols, sign), = ef.gauge_sections([(28 * dx + 1.0, 20 * dx - 10 * dx - 1.0, "S",
                                                   6 * dx)], ny, nx, dx, 0.0, 0.0)
    assert kind == "y" and row == 10 and sign == 1.0 and cols.tolist() == [28, 29], cols.tolist()
    # a gauge whose line starts above the grid reads only the rows it crosses
    (_k, rows, _c, _s), = ef.gauge_sections([(12.5, 20 * dx + 2 * dx - 1.0, "W", 5 * dx)],
                                            ny, nx, dx, 0.0, 0.0)
    assert rows.tolist() == [0, 1, 2], rows.tolist()            # was [0, 0, 0, 1, 2]
    # a gauge that fits is unchanged
    (_k, rows, col, _s), = ef.gauge_sections([(12.5, 10 * dx + 1.0, "E", 4 * dx)],
                                             ny, nx, dx, 0.0, 0.0)
    assert rows.tolist() == [9, 10, 11, 12] and col == 2, (rows.tolist(), col)


def test_boann_qt_gauge_faces_count_each_face_once():
    # a fine mesh: an E gauge four rows from the south edge, ten cells long, hits four faces once
    ny, nx, dx = 32, 32, 5.0
    z = np.zeros((ny, nx))
    m = qtmesh.Mesh(z, z == 0, z + 0.03, z, dx, np.zeros((2, 2), np.int64))
    (sign, hits), = qtmesh.gauge_faces(m, [(8 * dx + 1.0, 4 * dx - 1.0, "E", 10 * dx)], 0.0, 0.0)
    assert sign == 1.0 and len(hits) == 4 and all(n == 1 for _f, n in hits), hits
    assert sorted(int(m.fr[f]) for f, _n in hits) == [28, 29, 30, 31]
    # a coarse mesh (leaves of 2 x 2 cells): the two in-grid rows share one face of length 2, so
    # n is 2, not the six cells of the line
    ny, nx = 16, 16
    z = np.zeros((ny, nx))
    m = qtmesh.Mesh(z, z == 0, z + 0.03, z, dx, np.ones((1, 1), np.int64))
    (sign, hits), = qtmesh.gauge_faces(m, [(8 * dx + 1.0, 2 * dx - 1.0, "E", 6 * dx)], 0.0, 0.0)
    assert len(hits) == 1 and hits[0][1] == 2, hits
    f = hits[0][0]
    assert int(m.fr[f]) == 14 and int(m.flen[f]) == 2 and int(m.fc[f]) == 8, (m.fr[f], m.flen[f])


def test_boann_gauge_off_the_grid_is_refused():
    ny, nx, dx = 24, 32, 5.0
    z = 0.02 * np.arange(nx)[None, :] * np.ones((ny, 1))
    h = np.zeros_like(z)
    d = tempfile.mkdtemp(prefix="boann_gauge_edge_")
    try:
        # a cell past the east edge: refused with the gauge named (x in [nx*dx, (nx+1)*dx)
        # falls in face column nx, the east boundary face, and is accepted: see the boundary
        # face test below)
        par = _deck(d, z, h, dx=dx, gauge=((nx + 1) * dx + 1.0, 10 * dx, "E", 2 * dx))
        try:
            fvdeck.Deck(par)
        except EngineError as e:
            assert "gauge 1" in str(e) and "off the grid" in str(e), e
        else:
            raise AssertionError("a gauge anchored off the grid was accepted")
        # a cell below the south edge: refused too
        par = _deck(d, z, h, dx=dx, gauge=(10 * dx, -dx - 1.0, "N", 2 * dx))
        try:
            fvdeck.Deck(par)
        except EngineError as e:
            assert "off the grid" in str(e), e
        else:
            raise AssertionError("a gauge anchored below the grid was accepted")
        # anchored on the grid with a line reaching past the edge: accepted (clipped at the edge)
        par = _deck(d, z, h, dx=dx, gauge=(10 * dx, 2 * dx + 1.0, "E", 10 * dx))
        assert len(fvdeck.Deck(par).gauges) == 1
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_gauge_past_the_edge_reports_the_edge_flux_once():
    """FV1 end to end: a gauge four rows from the south edge reports the same discharge whether
    its width is four cells or twelve (reaching past the edge); used to be ~3x on the wide one."""
    if not (mfb.prebuilt_available(mfb.FV_SPEC) or mfb.find_compiler()):
        raise Skip("no C++ compiler for the engine's CPU build")
    ny, nx, dx = 32, 48, 5.0
    xx = np.arange(nx)[None, :] * np.ones((ny, 1))
    z = 0.5 - 0.01 * xx                       # falls to the east (FREE edge), flat across rows
    h = np.where(xx < 16, 1.0, 0.0)           # a pond over every row in the west third
    tmp = tempfile.mkdtemp(prefix="boann_gauge_edge_run_")
    try:
        rows = []
        for name, width in (("fits", 4 * dx), ("wide", 12 * dx)):
            d = os.path.join(tmp, name)
            os.makedirs(d)
            par = _deck(d, z, h, dx=dx, sim=300.0, free="E",
                        gauge=(24 * dx + 1.0, 4 * dx - 1.0, "E", width))
            ef.run_par(par, backend="cpu")
            with open(os.path.join(d, "res", "run.discharge")) as f:
                rows.append(f.read())
        assert rows[0] == rows[1], (rows[0][-200:], rows[1][-200:])
        q = [float(ln.split()[1]) for ln in rows[0].splitlines()[1:] if ln.split()]
        assert max(q) > 0.0, q                # water did cross the gauge
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_gauge_on_the_boundary_face_is_accepted():
    """A gauge anchored on the grid's east boundary (x == xll + nx*dx, so c == nx) or south
    boundary (y == yll, r == ny) reads that boundary face -- the FREE outflow face; the grid has
    nx + 1 x faces and ny + 1 y faces. Such decks ran before the audit and must keep running
    (the #41 refusal first rejected them). The other axis must still start on the grid."""
    ny, nx, dx = 24, 32, 5.0
    z = 0.02 * np.arange(nx)[None, :] * np.ones((ny, 1))
    h = np.zeros_like(z)
    d = tempfile.mkdtemp(prefix="boann_gauge_bface_")
    try:
        # the east boundary face: accepted, and the section reads face column nx
        par = _deck(d, z, h, dx=dx, gauge=(nx * dx, 16 * dx, "E", 8 * dx))
        dk = fvdeck.Deck(par)
        (kind, rows, col, sign), = ef.gauge_sections(dk.gauges, ny, nx, dx, dk.xll, dk.yll)
        assert kind == "x" and col == nx and sign == 1.0, (kind, col, sign)
        assert rows.tolist() == list(range(8, 16)), rows.tolist()
        # the south boundary face: accepted, and the section reads face row ny
        par = _deck(d, z, h, dx=dx, gauge=(10 * dx, 0.0, "S", 6 * dx))
        dk = fvdeck.Deck(par)
        (kind, row, cols, sign), = ef.gauge_sections(dk.gauges, ny, nx, dx, dk.xll, dk.yll)
        assert kind == "y" and row == ny and sign == 1.0, (kind, row, sign)
        assert cols.tolist() == list(range(10, 16)), cols.tolist()
        # an E gauge on the south boundary line has no row to read: refused, as is an S gauge
        # on the east boundary line
        for gauge in ((10 * dx, 0.0, "E", 2 * dx), (nx * dx, 10 * dx, "S", 2 * dx)):
            try:
                fvdeck.Deck(_deck(d, z, h, dx=dx, gauge=gauge))
            except EngineError as e:
                assert "off the grid" in str(e), e
            else:
                raise AssertionError("a gauge with no face to read was accepted: {}".format(gauge))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    # the quadtree twin: the east boundary faces of the easternmost leaves have fc == nx
    ny, nx = 16, 16
    z = np.zeros((ny, nx))
    m = qtmesh.Mesh(z, z == 0, z + 0.03, z, dx, np.ones((1, 1), np.int64))
    (sign, hits), = qtmesh.gauge_faces(m, [(nx * dx, 8 * dx, "E", 4 * dx)], 0.0, 0.0)
    assert sign == 1.0 and hits, hits
    assert all(int(m.fc[f]) == nx for f, _n in hits), [int(m.fc[f]) for f, _n in hits]
    assert sum(n for _f, n in hits) == 4, hits


def test_boann_gauge_on_the_free_edge_measures_the_outflow():
    """FV1 end to end: an E gauge on the east FREE boundary of a pond that drains east runs and
    reports the outflow (used to run before the audit; the first #41 refusal stopped it)."""
    if not (mfb.prebuilt_available(mfb.FV_SPEC) or mfb.find_compiler()):
        raise Skip("no C++ compiler for the engine's CPU build")
    ny, nx, dx = 32, 48, 5.0
    xx = np.arange(nx)[None, :] * np.ones((ny, 1))
    z = 0.5 - 0.01 * xx
    h = np.where(xx < 16, 1.0, 0.0)
    d = tempfile.mkdtemp(prefix="boann_gauge_bface_run_")
    try:
        par = _deck(d, z, h, dx=dx, sim=300.0, free="E", gauge=(nx * dx, 16 * dx, "E", 8 * dx))
        ef.run_par(par, backend="cpu")
        with open(os.path.join(d, "res", "run.discharge")) as f:
            q = [float(ln.split()[1]) for ln in f.read().splitlines()[1:] if ln.split()]
        assert q and max(q) > 0.0, q
    finally:
        shutil.rmtree(d, ignore_errors=True)
