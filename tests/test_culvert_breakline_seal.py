"""Absaraka ND00199, 35TH ST SE (NBI 9123230): a culvert the link could not seat was cut into the
DEM, and the road breakline crest (sampled from the uncut terrain) sealed the cut. The engine
half of that fix, Boann 14.11.2 and 14.11.3:

* The culvert patch search looked only along the barrel. On a 10 m grid a 0.9 m culvert's on-axis
  cells are the road fill, above the soffit, and the level cells one cell further out are the
  bank above the crown, so the link was refused ("no valid cell with bed below the soffit within
  3 cells") even when a channel cell beside the fill was below the soffit. The patch now takes
  that off-axis channel cell (14.11.2), the level layer reads from the inlet when the layer
  beyond it is above the soffit, and a side pit is not the gauge (14.11.3).
* A breakline face whose crest stands above both of its cells is kept, and on sub-grid FV the
  crest is also written onto every sub-edge sill of that face. A crest left at the uncut road
  keeps a notch cut through the road dry; a crest lowered to the notch bed lets the face drop
  and the water through, while the faces on the intact road keep theirs.

The Runner's half (core/boann_breaklines.open_for_cuts and crest_seals lowering the crest samples,
the notch conditioner, the blocked-crossing check, structures.boann_culverts) is not here: the
cut DEMs and the lowered crests below are written by hand, as that code leaves them."""
import glob
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import bc9
from boann.hydro import breakline as bl
from boann.hydro import culvert as cv
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_subfv as es
from boann.hydro.cases import read_asc
from boann.hydro.culvert_cases import _asc
import test_boann_breakline as tbl
from common import need_cpu_build

DX = 10.0
RISE = 0.9
SOFFIT = RISE          # invert 0


def _quiet(*_a, **_k):
    pass


def _boann(z, dx=DX):
    ny, nx = z.shape
    return bc9.Grid(nx, ny, dx, 0.0, 0.0, np.ones((ny, nx), bool))


def _culvert(name, up, dn, rise=RISE, span=3.4, barrels=3):
    return cv.Culvert(name, up[0], up[1], dn[0], dn[1], "box", span, rise, 0.0, 0.0,
                      barrels=barrels)


def _fill(ny, nx, low):
    """Every cell above the soffit, except the (j, i) pairs in `low` (the channel)."""
    z = np.full((ny, nx), 2.0)
    for j, i in low:
        z[j, i] = 0.0
    return z


def test_culvert_soffit_off_axis_channel_cell_is_the_patch():
    """A 3 x 3.4 x 0.9 m culvert on a 10 m grid: the barrel strip is road fill above the
    soffit, and the only cell below the soffit is one cell beside the end (the channel the
    invert was taken from). The link is placed on that cell. Before 14.11.1 the strip search
    raised 'no valid cell with bed below the soffit within 3 cells'."""
    ny, nx = 12, 16
    # ends on cell centres, six cells apart; the channel is the cell to the south of each end
    up, dn = (45.0, 65.0), (105.0, 65.0)     # cells (5, 4) and (5, 10); ytop = 120
    z = _fill(ny, nx, [(6, 4), (6, 10)])
    g = _boann(z)
    c = _culvert("35TH", up, dn)
    pin, pout, sin, sout = cv.patches(c, g, z, "patch", 0.0, c.rise)
    assert (6, 4) in pin, pin
    assert (6, 10) in pout, pout
    assert set(pin).isdisjoint(pout)
    # the level cells are either that channel cell or another cell below the soffit
    assert all(z[j, i] < SOFFIT for j, i in sin + sout)


def test_culvert_soffit_bank_above_the_crown_senses_from_the_inlet():
    """The inlet cell is the ditch (below the soffit) and every cell further out is the bank
    above the 0.9 m crown. The link is placed, and it reads its level from the inlet cell.
    The old search refused the culvert because the level layer, one cell out, failed the
    soffit test."""
    ny, nx = 12, 16
    up, dn = (45.0, 65.0), (105.0, 65.0)
    z = _fill(ny, nx, [(5, 4), (5, 10)])
    g = _boann(z)
    c = _culvert("ditch", up, dn, span=1.2, barrels=1)
    pin, pout, sin, sout = cv.patches(c, g, z, "patch", 0.0, c.rise)
    assert pin == [(5, 4)], pin
    assert pout == [(5, 10)], pout
    assert sin == pin and sout == pout, (sin, sout)


def test_culvert_soffit_sense_ignores_a_side_pit_and_reads_the_inlet():
    """The on-axis bank past the ditch is above the crown, and a pit sits beside that outward
    cell, also below the soffit. The level search is centred a cell out and drops anything
    back toward the barrel, so the pit used to become the gauge and the inlet was skipped.
    The link still reads its level from the inlet cell."""
    ny, nx = 12, 16
    up, dn = (45.0, 65.0), (105.0, 65.0)
    z = _fill(ny, nx, [(5, 4), (5, 10), (6, 2)])   # ditch ends, plus a pit west and south
    g = _boann(z)
    c = _culvert("ditch", up, dn, span=1.2, barrels=1)
    pin, pout, sin, sout = cv.patches(c, g, z, "patch", 0.0, c.rise)
    assert pin == [(5, 4)], pin
    assert pout == [(5, 10)], pout
    assert sin == pin and sout == pout, (sin, sout)
    assert (6, 2) not in sin and (6, 2) not in sout


def test_culvert_soffit_still_refuses_when_every_cell_is_above_the_crown():
    """No cell within 3 of either end is below the soffit: the link is still refused, with the
    same error, and a caller falls back to cutting the culvert into the DEM."""
    ny, nx = 12, 16
    z = np.full((ny, nx), 2.0)
    g = _boann(z)
    c = _culvert("buried", (45.0, 65.0), (105.0, 65.0))
    try:
        cv.patches(c, g, z, "patch", 0.0, c.rise)
    except cv.CulvertError as e:
        assert "soffit" in str(e) and "3" in str(e), str(e)
    else:
        raise AssertionError("a buried culvert was placed")


def _road_case():
    """10 m grid, a road two cells wide at 4 m (columns 9 and 10), a pool on the west at 2.5 m
    (below the road), and a notch cut through the road on the centre row (y = 35) to bed 0.2, as
    the Runner's notch leaves the DEM. Returns (cut DEM, uncut DEM)."""
    ny, nx = 8, 20
    before = np.zeros((ny, nx))
    before[:, 9:11] = 4.0
    cut = before.copy()
    cut[4, 9:11] = 0.2
    return cut, before


def _crest_line(low=None, ny=8):
    """The road crest down the x = 100 edge between the two road cells, a sample every 2 m at
    4.5 m. `low`: (y0, y1, bed), the samples inside that span go to the notch bed, as the
    Runner's open_for_cuts leaves a face the notch opened (the rim of the face keeps the crest,
    so the neighbouring face is not pulled down by the lowest-sample rule)."""
    ys = np.arange(-5.0, ny * DX + 5.0, 2.0)
    zs = np.full(len(ys), 4.5)
    if low is not None:
        y0, y1, bed = low
        zs[(ys >= y0) & (ys <= y1)] = bed
    return np.column_stack([np.full(len(ys), 100.0), ys, zs])


def _face_xy(key, nx, dx, ytop):
    ax, f = key
    if ax == 0:
        r, c = divmod(f, nx + 1)
        return c * dx, ytop - (r + 0.5) * dx
    r, c = divmod(f, nx)
    return (c + 0.5) * dx, ytop - r * dx


def _faces_at(crest, g, x, y, tol):
    return [k for k in crest if abs(_face_xy(k, g.nx, DX, g.ytop)[0] - x) < 1.0
            and abs(_face_xy(k, g.nx, DX, g.ytop)[1] - y) < tol]


def test_breakline_lowered_crest_drops_the_face_through_a_notch():
    """The crest samples on the notch go to its bed (0.2 m); the rest of the road stays at
    4.5 m. Boann drops the face through the opening (the crest is not above the cut cells) and
    keeps the faces on the intact road, including the ones a cell either side of the notch. The
    uncut crest, left over the same cut DEM, places a face across the notch."""
    cut, _before = _road_case()
    g = _boann(cut)
    sealed = _crest_line()
    open_ = _crest_line(low=(32.5, 37.5, 0.2))
    mid = np.abs(open_[:, 1] - 35.0) <= 2.5
    assert mid.any() and np.allclose(open_[mid, 2], 0.2), open_[mid]
    assert np.allclose(open_[np.abs(open_[:, 1] - 35.0) > 5.0, 2], 4.5)

    def faces(arr):
        ln = bl.Line("35TH", arr[:, :2], z=arr[:, 2])
        return bl.place([ln], g, cut)

    sealed_faces, open_faces = faces(sealed), faces(open_)
    near = _faces_at(sealed_faces, g, 100.0, 35.0, 8.0)
    assert near, "the uncut crest must place a face across the notch"
    assert all(sealed_faces[k] > 4.0 for k in near)
    assert _faces_at(open_faces, g, 100.0, 35.0, 8.0) == [], \
        "the lowered crest must drop the face through the notch"
    off = _faces_at(open_faces, g, 100.0, 5.0, 8.0) + _faces_at(open_faces, g, 100.0, 65.0, 8.0)
    assert off and all(open_faces[k] > 4.0 for k in off), "the road off the notch keeps a crest"
    # the face one cell along the road (Boann keeps the lowest interpolated sample on a face)
    # stays at the road crest: a low sample on the notch boundary used to drop it too
    for y in (25.0, 45.0):
        got = _faces_at(open_faces, g, 100.0, y, 3.0)
        assert got, (y, sorted(_face_xy(k, g.nx, DX, g.ytop)[1] for k in open_faces))
        assert all(open_faces[k] > 4.0 for k in got), (y, [open_faces[k] for k in got])


def test_breakline_crest_opens_between_a_cut_road_and_a_channel_below_the_invert():
    """The channel cell beside the road is already below the invert, so the notch lowers only
    the road cell. The breakline face between them used to keep the road crest (only a face
    whose two cells were both lowered was opened), and Boann held that crest above both beds.
    With the crest at the cut bed the face drops; the next road face, against a cell that still
    stands above the cut, keeps its crest."""
    ny, nx = 8, 20
    z = np.zeros((ny, nx))
    z[:, 10] = 4.0                                 # road on the east side of the x = 100 edge
    cut = z.copy()
    cut[4, 10] = 0.2                               # the notch lowers only the road cell
    g = _boann(cut)
    road = _crest_line(low=(32.5, 37.5, 0.2))
    faces = bl.place([bl.Line("35TH", road[:, :2], z=road[:, 2])], g, cut)
    assert _faces_at(faces, g, 100.0, 35.0, 3.0) == [], \
        "the face between the cut road and the low channel must drop"
    for y in (25.0, 45.0):
        got = _faces_at(faces, g, 100.0, y, 3.0)
        assert got and all(faces[k] > 4.0 for k in got), (y, [faces[k] for k in got])
    sealed = bl.place([bl.Line("35TH", _crest_line()[:, :2], z=_crest_line()[:, 2])], g, cut)
    assert _faces_at(sealed, g, 100.0, 35.0, 3.0), "the uncut crest holds the face over the cut"


def _deck(folder, dem, h, road, extra=()):
    _asc(os.path.join(folder, "dem.asc"), dem, DX)
    _asc(os.path.join(folder, "start.asc"), h, DX)
    tbl._geojson(os.path.join(folder, "bl.geojson"), [tuple(p) for p in road[:, :2]],
                 z=list(road[:, 2]))
    lines = ["DEMfile dem.asc", "startfile start.asc", "sim_time 600", "saveint 600",
             "massint 60", "fpfric 0.03", "dirroot res", "resroot run", "breaklinefile bl.geojson"]
    path = os.path.join(folder, "run.par")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines + list(extra)) + "\n")
    return path


def _depth(folder):
    return read_asc(sorted(glob.glob(os.path.join(folder, "res", "run-*.wd")))[-1])


def test_breakline_fallback_cut_lets_the_pool_through_on_acc_and_subfv():
    """The pool (2.5 m) is below the road (4 m) and below the breakline crest (4.5 m). With the
    crest left at 4.5 the notch is sealed: nothing reaches the east side, on ACC and on
    sub-grid FV (r = 1 and r = 2; at r > 1 the crest raises every sub-edge sill). With the
    crest lowered to the notch bed the same decks pass water through the opening and still
    hold it on the intact road."""
    need_cpu_build()
    cut, _before = _road_case()
    h = np.zeros_like(cut)
    h[:, :9] = 2.5
    runs = (("acc", e9.run_par, ()),
            ("subfv-r1", es.run_par, ("subgrid 1",)),
            ("subfv-r2", es.run_par, ("subgrid 2",)))
    root = tempfile.mkdtemp(prefix="seal_")
    try:
        for name, run, extra in runs:
            for kind, road in (("sealed", _crest_line()),
                               ("open", _crest_line(low=(32.5, 37.5, 0.2)))):
                d = os.path.join(root, name + "-" + kind)
                os.makedirs(d)
                par = _deck(d, cut, h, road, extra)
                run(par, backend="cpu", log=_quiet)
                east = _depth(d)[:, 12:]
                west = _depth(d)[:, :8]
                if kind == "sealed":
                    assert float(np.nanmax(east)) < 1e-3, (name, float(np.nanmax(east)))
                    assert float(np.nanmean(west)) > 2.0, name
                else:
                    assert float(np.nanmax(east)) > 0.2, (name, float(np.nanmax(east)))
                    # the road off the opening stays dry: its cells are the 4 m fill and the
                    # crest there is still 4.5, so the pool cannot top them
                    assert float(_depth(d)[1, 9]) < 1e-3, (name, float(_depth(d)[1, 9]))
    finally:
        shutil.rmtree(root, ignore_errors=True)
