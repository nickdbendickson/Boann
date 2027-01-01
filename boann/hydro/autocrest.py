"""Automatic crests for Boann: a sill on every cell face where finer ground holds water back.

A breakline (breakline.py) needs a line somebody drew. This reads the crests from a fine DEM (1 m
lidar) alone, with no line. Off unless the deck names the DEM:

    autocrest <dem.asc>       a DEM of finer cells than the model's, in its CRS, in metres
    autocrest_rise <m>        least rise that makes a crest (default 0.1)

For each face between two cells it takes the lowest pass: of all the ways over the fine ground from
the lowest point of one cell to the lowest point of the other, inside those two cells, the one whose
highest point is lowest. Water cannot cross that face below it. Steps go to the four neighbours, so a
fill one fine cell wide that runs at a slant to the grid still holds. A low spot in the fill sets the
pass, so a creek or a gap stays open. Each fill is found on one face, whether it lies on the cell
edge or inside a cell. The face gets a crest where the pass stands more than autocrest_rise over the
ground the solver already has there: the higher of the two cells (ACC, FV1, FV2, DG2), or the lowest
sub-edge of the coarse face (sub-grid FV). From there on it is a breakline's crest, and where a drawn
line gives the same face a crest the higher one holds.

A bare-earth DEM shows a road over a culvert, or a bridge's approach fill, as a dam. Give the
culverts (culvertfile) or cut the openings in the DEM named here; otherwise the crest shuts them.
A bridge (bridgefile) needs its opening cut too: the run stops or warns at one (at_bridges).

A cell keeps one water level. On sub-grid FV a large cell cut by a fill therefore still joins the
water on its two sides, and only its faces hold: cells near the fill's own width hold best.

The fine cells must fit the model's: a whole number of them a side (at least 2), edges on edges."""
import os

import numpy as np

from . import breakline as brk

RISE = 0.1              # m
FIT = 1e-3              # of a fine cell: how far the two grids' edges may be apart at the origin
DRIFT = 0.1             # of a fine cell: and at the far edge of the model's grid
BATCH = 4_000_000       # fine cells worked on at once


def asked(par):
    return par.get("autocrest") not in (None, True)


def refuse(par, engine):
    """The engines that do not run automatic crests stop rather than run the deck without them."""
    if "autocrest" in par:
        return ("the deck asks for automatic crests (autocrest), which Boann's {} engine does not "
                "run. Use ACC, FV1, FV2, DG2 or sub-grid FV, or leave the word out.".format(engine))
    return None


def lowest(z):
    """True at the lowest fine cell of each (..., n, n) cell, the first of equals. A cell keeps one
    lowest point for all four of its faces: with another one per face, a fill inside a flat cell
    could lie on neither side and leak."""
    a = z.reshape(-1, z.shape[-2] * z.shape[-1])
    s = np.zeros(a.shape, bool)
    s[np.arange(len(a)), a.argmin(axis=1)] = True
    return s.reshape(z.shape)


def lowest_pass(left, right, low_left, low_right):
    """The lowest pass between the lowest points (lowest()) of left and right, (faces, n, n) each,
    side by side along the last axis. inf where the two do not meet (no ground)."""
    z = np.concatenate([left, right], axis=2)
    nf, ny, nx = z.shape
    goal = np.concatenate([np.zeros_like(left, bool), low_right], axis=2)
    m = np.where(np.concatenate([low_left, np.zeros_like(right, bool)], axis=2), z, np.inf)
    out = np.full(nf, np.inf)
    live = np.arange(nf)
    while len(live):
        old = m.copy()
        for i in range(1, nx):
            m[:, :, i] = np.minimum(m[:, :, i], np.maximum(z[:, :, i], m[:, :, i - 1]))
        for j in range(1, ny):
            m[:, j] = np.minimum(m[:, j], np.maximum(z[:, j], m[:, j - 1]))
        for i in range(nx - 2, -1, -1):
            m[:, :, i] = np.minimum(m[:, :, i], np.maximum(z[:, :, i], m[:, :, i + 1]))
        for j in range(ny - 2, -1, -1):
            m[:, j] = np.minimum(m[:, j], np.maximum(z[:, j], m[:, j + 1]))
        moved = (m != old).any(axis=(1, 2))
        done = ~moved
        out[live[done]] = m[done][goal[done]]
        live, m, z, goal = live[moved], m[moved], z[moved], goal[moved]
    return out


def _tiles(fine, grid, name):
    """The fine ground cut into the model's cells: (ny, nx, n, n), inf where there is none."""
    n = int(round(grid.dx / fine.dx))
    if n < 2 or abs(grid.dx - n * fine.dx) > FIT * fine.dx:
        raise brk.BreaklineError(
            "the autocrest DEM {} has {:g} m cells: a whole number of them, 2 or more, must fit the "
            "model's {:g} m cells".format(name, fine.dx, grid.dx))
    x0, _y0, _x1, y1 = brk._extent(grid)
    c, r = (x0 - fine.xll) / fine.dx, (fine.ytop - y1) / fine.dx
    c0, r0 = int(round(c)), int(round(r))
    # the origin within FIT of a fine cell's edge, whatever the size of the grid (up to 17.1.0 the
    # allowance grew with the grid's width, and from 500 cells on any origin passed), and the far
    # edge within DRIFT of one: the cell sizes may differ in their last printed digit
    drift = abs(grid.dx - n * fine.dx) / fine.dx * max(grid.nx, grid.ny)
    if abs(c - c0) > FIT or abs(r - r0) > FIT or drift > DRIFT:
        raise brk.BreaklineError(
            "the cell edges of the autocrest DEM {} do not fall on the model's: resample it to the "
            "model's origin".format(name))
    a = np.full((grid.ny * n, grid.nx * n), np.inf)
    rs, cs = max(r0, 0), max(c0, 0)
    re, ce = min(r0 + a.shape[0], fine.ny), min(c0 + a.shape[1], fine.nx)
    if re > rs and ce > cs:
        got = fine.z[rs:re, cs:ce]
        a[rs - r0:re - r0, cs - c0:ce - c0] = np.where(np.isfinite(got), got, np.inf)
    return a.reshape(grid.ny, n, grid.nx, n).swapaxes(1, 2)


def faces(fine, grid, base_x, base_y, rise=RISE, name="given"):
    """CrestFaces of the grid's inner faces whose lowest pass stands more than rise over the ground
    the solver has there: base_x (ny, nx + 1) and base_y (ny + 1, nx), by the kernels' face index."""
    t = _tiles(fine, grid, name)
    n = t.shape[2]
    ok = np.asarray(grid.valid, bool).reshape(grid.ny, grid.nx) & np.isfinite(t).any(axis=(2, 3))
    low = lowest(t)
    crest = brk.CrestFaces()
    step = max(1, BATCH // (2 * n * n))
    for ax, base in ((0, base_x), (1, base_y)):
        two = ok[:, :-1] & ok[:, 1:] if ax == 0 else ok[:-1] & ok[1:]
        R, C = np.nonzero(two)
        for k in range(0, len(R), step):
            r, c = R[k:k + step], C[k:k + step]
            if ax == 0:
                q, fr, fc, wide = (r, c + 1), r, c + 1, grid.nx + 1
            else:
                q, fr, fc, wide = (r + 1, c), r + 1, c, grid.nx
            a = [t[r, c], t[q], low[r, c], low[q]]
            p = lowest_pass(*(a if ax == 0 else [v.swapaxes(1, 2) for v in a]))
            up = np.isfinite(p) & (p > base[fr, fc] + rise)
            for f, zc in zip((fr * wide + fc)[up].tolist(), p[up].tolist()):
                crest[(ax, f)] = zc
    return crest


def cell_base(z):
    """(base_x, base_y) of a grid of flat cells: the higher of a face's two cells."""
    ny, nx = z.shape
    bx, by = np.full((ny, nx + 1), np.inf), np.full((ny + 1, nx), np.inf)
    bx[:, 1:-1] = np.maximum(z[:, :-1], z[:, 1:])
    by[1:-1] = np.maximum(z[:-1], z[1:])
    return bx, by


def at_bridges(auto, bridges, grid, name):
    """(shut, notes) of the automatic crests `auto` {(axis, f): crest} at the bridges. The solvers
    take a crest on a bridge's face for the opening's bed. shut: the names of the bridges with a
    crest at or over the low chord on every face that has an opening, so nothing passes under the
    deck. notes: a line for each other bridge where two faces in three or more have a crest over
    the middle of the opening (half way from the face's bed to the low chord) on them or on the
    next face along the flow. That may be the deck or a fill beside the bridge's faces, or a sill
    or levees that are really there, so it only warns. (Two in three: on 720 layouts at ten
    angles every deck right across had as many, and 2 of the 360 sound openings had; 48 of 360
    with a levee at each end, at bridges two or three cells long.)"""
    shut, notes = [], []
    for pb in bridges:
        faces = [(ax, f, bed) for (ax, f, _, _), bed in zip(pb.faces, pb.face_bed)
                 if pb.low_chord > bed]
        on = near = 0
        for ax, f, bed in faces:
            step = 1 if ax == 0 else grid.nx
            c = [auto.get((ax, f + k * step), -np.inf) for k in (-1, 0, 1)]
            on += c[1] >= pb.low_chord
            near += max(c) > 0.5 * (bed + pb.low_chord)
        if faces and on == len(faces):
            shut.append(pb.b.name)
        elif 3 * near >= 2 * len(faces) > 0:
            notes.append("bridge {}: an automatic crest stands over the middle of the opening on, "
                         "or next to, {} of its {} faces, and a crest on a bridge's face is the "
                         "opening's bed. If {} has the deck or a fill in the opening, cut it out of "
                         "that DEM".format(pb.b.name, near, len(faces), name))
    return shut, notes


def load(par, wd, grid, z, crest, base=None, notes=None, bridges=()):
    """crest (the drawn lines' CrestFaces) with the automatic crests put in, the higher one of a
    face kept. z: the model's ground, for the height checks; base: (base_x, base_y), else from z.
    bridges: the deck's placed bridges (bridge.Placed), for at_bridges' stop and warnings."""
    from . import deckio as dio
    name = str(par["autocrest"])
    try:
        rise = float(par.get("autocrest_rise", RISE))
    except (TypeError, ValueError):
        rise = float("nan")
    if not (np.isfinite(rise) and rise >= 0.0):
        raise brk.BreaklineError("autocrest_rise ({!r}) must be a height in metres, 0 or more".format(
            par.get("autocrest_rise")))
    fine = brk.FineDEM(os.path.join(wd, name), dio._read_asc)
    said = [s.replace("breaklinedem", "autocrest DEM")
            for s in _checked(fine, grid, z, name, brk.heights_checked(par))]
    if notes is not None:
        notes.extend(s for s in said if s not in notes)
    out = brk.CrestFaces(crest or {})
    for a in ("unread", "open", "carried"):
        setattr(out, a, list(getattr(crest, a, [])))
    auto = faces(fine, grid, *(base or cell_base(z)), rise=rise, name=name)
    shut, said = at_bridges(auto, bridges, grid, name)
    if shut:
        raise brk.BreaklineError(
            "the automatic crests from {0} stand at or over the low chord on every face of the "
            "bridge{1} {2}: nothing would pass under the deck. That DEM has the deck, or a fill, "
            "in the opening. Cut the opening out of {0}, down to the ground under the deck".format(
                name, "s" if len(shut) > 1 else "", ", ".join(shut)))
    if notes is not None:
        notes.extend(said)
    for key, zc in auto.items():
        out.put(key, zc)
    return out


def _checked(fine, grid, z, name, feet):
    try:
        return brk.check_fine_dem(fine, grid, z, name, feet)
    except brk.BreaklineError as e:
        raise brk.BreaklineError(str(e).replace("breaklinedem", "autocrest DEM"))
