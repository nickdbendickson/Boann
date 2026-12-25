"""Boann breaklines under the DEM unit contract (Boann 14.1.0, breakline.load's unit checks):

breakline heights (vertex z, crest_z, the breaklinedem) are metres on the DEM's datum and the
coordinates are in the DEM's CRS. A crest face that reads as feet stops: as metres it stands
more than 100 m above the ground under it, and the same heights in feet would put it between 50
m below and 300 m above that ground. Each line's own faces are tested, so a high fill, one
vertex in feet or a breaklinedem only partly in feet stops too. Each vertex height that shapes
the crest on the grid is tested as well, however far off it lies: on a valid cell against the
ground there, off the grid or on NoData against the median ground under the line, a neighbouring
vertex, and the walls it raises on the grid, both ends off the grid on a slope included; a
vertex in metres climbing gently, a level crest high above a valley, a bridge over a coulee at
the grid's edge and a vertex on a high cell run. `breakline_heights metres` keeps a wall that
reads as feet, and a crest far higher (9999) runs. A file with no line on the grid and some far
off it (50 km, or twice the grid's size up to 100 km) stops, with a hint when the lines fit the
grid as feet or look like longitude and latitude; lines within that reach warn when none meets
the grid, and lines far off beside lines on it are named in a warning. A breaklinedem whose
extent misses the grid stops; one clipped to a strip runs, and so does a line inside the grid
that gives no face. A coordinate or height that is not a finite number, and a geometry that
cannot be read or is missing, stop naming the feature; a crest_z written as text, and a file
with a byte-order mark, are read, and a file that is not UTF-8 stops. A breaklinedem more than
15 m from the model DEM over nine tenths of their overlap warns (another datum), past 350 m it
stops (another unit); one clipped to a dam's footprint does not warn. A crest face from the
breaklinedem more than 350 m above the ground stops, so a band in decimetres or centimetres under
the line, or a strip of fewer than 100 cells, stops where the overlap's percentiles miss it; a
crest from crest_z or vertex z that high warns unless it is 9999, which never reads as feet
either, whatever the ground; every feet stop names decimetres, centimetres and millimetres,
which can read as feet too, and a model DEM in feet against a breaklinedem in metres is named
(14.1.0 review). A line whose crest lies
more than 15 m below the ground in the median warns, whatever its source and whether or not it
gives faces; through every engine that runs the deck the warnings are in the run's stats and
run.json, and `boann mesh` prints them. Through cli.run a feet breakline stops with the message."""
import json
import os
import shutil
import tempfile
import warnings

import numpy as np

from boann.hydro import bc9
from boann.hydro import breakline as bl
from boann.hydro import cases
from boann.hydro import cli
from boann.hydro import deckio
from boann.hydro import qtbuild
from boann.hydro.culvert_cases import _asc
from common import need_cpu_build

FT = 0.3048
NX, NY, DX = 40, 40, 10.0
XLL, YLL = 500000.0, 5200000.0           # UTM zone 14N metres, as cases.valley_deck
X_LINE = XLL + 200.0                     # a north-south line on the column line 20
SMALLER = "If they are in decimetres, centimetres or millimetres, divide them by 10, 100 or 1000 "
SMALLER_V = "If its vertex z are in decimetres, centimetres or millimetres, divide them by 10, 100 "


def _terrain():
    yy, xx = np.mgrid[0:NY, 0:NX].astype(float)
    return 300.0 + 0.02 * xx * DX + 0.01 * yy * DX


def _grid():
    return bc9.Grid(NX, NY, DX, XLL, YLL, np.ones((NY, NX), bool))


def _geojson(path, feats):
    """feats: [(coords, props)]; coords [[x, y] or [x, y, z], ...]."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": dict(props, name="line{}".format(k + 1)),
             "geometry": {"type": "LineString", "coordinates": cs}}
            for k, (cs, props) in enumerate(feats)]}, f)


def _line(x=X_LINE, y0=YLL + 20.0, y1=YLL + NY * DX - 20.0, z=None):
    cs = [[x, y0], [x, y1]]
    if z is not None:
        cs = [c + [v] for c, v in zip(cs, z)]
    return cs


def _load(d, feats, par=None):
    path = os.path.join(d, "bl.geojson")
    _geojson(path, feats)
    return bl.load(path, _grid(), _terrain(), par or {}, d)


def _quiet(fn):
    """fn()'s result and the breakline warnings it gave."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        out = fn()
    return out, [str(x.message) for x in w if "breakline" in str(x.message)]


FDX = 2.0
FNY, FNX = int(NY * DX / FDX), int(NX * DX / FDX)
C_LINE = int(200.0 / FDX)                # the breaklinedem column of the line X_LINE


def _fine():
    """The model terrain on 2 m cells with a 4 m wide, 2 m high fill under the line."""
    yy, xx = np.mgrid[0:FNY, 0:FNX].astype(float)
    a = 300.0 + 0.02 * xx * FDX + 0.01 * yy * FDX
    a[:, C_LINE - 1:C_LINE + 1] += 2.0
    return a


def _with_dem(d, a, feats=None, par=None, xll=XLL):
    _asc(os.path.join(d, "lidar.asc"), a, FDX, xll, YLL)
    return _load(d, feats or [(_line(), {})], dict(par or {}, breaklinedem="lidar.asc"))


def _stops(fn, words):
    try:
        fn()
    except bl.BreaklineError as e:
        for w in words:
            assert w in str(e), (w, str(e))
        return str(e)
    raise AssertionError("expected a BreaklineError with {}".format(words))


def _ground_on_line():
    z = _terrain()
    return float(np.median(np.maximum(z[:, 19], z[:, 20])))


def test_boann_breakline_crest_in_feet_stops_and_in_metres_runs():
    d = tempfile.mkdtemp(prefix="boann_bl_units_")
    try:
        g = _ground_on_line()
        crest = _load(d, [(_line(), {"crest_z": g + 2.0})])
        assert len(crest) > 30, len(crest)                       # metres: a crest on every face
        _stops(lambda: _load(d, [(_line(), {"crest_z": (g + 2.0) / FT})]),
               ["line1", "crest_z", "read as feet", "0.3048", "704 m above the model ground",
                "would be 2.0 m above it"])
        zf = [(g + 2.0) / FT, (g + 2.5) / FT]
        _stops(lambda: _load(d, [(_line(z=zf), {})]), ["line1", "vertex z", "read as feet"])
        # a synthetic crest about 3.28 times a ground near 1 m is no unit error (rise 2.3 m)
        low = bc9.Grid(NX, NY, DX, XLL, YLL, np.ones((NY, NX), bool))
        path = os.path.join(d, "low.geojson")
        _geojson(path, [(_line(), {"crest_z": 3.3})])
        crest = bl.load(path, low, np.ones((NY, NX)), {}, d)
        assert len(crest) > 30, len(crest)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_file_off_the_grid_stops():
    d = tempfile.mkdtemp(prefix="boann_bl_offgrid_")
    try:
        g = _ground_on_line()
        # the same line in ND North State Plane feet: nowhere near the UTM grid
        sp = [[1900000.0, 500000.0], [1900000.0, 501200.0]]
        msg = _stops(lambda: _load(d, [(sp, {"crest_z": g + 2.0})]),
                     ["no line in the breakline file", "reaches the model grid", "Reproject"])
        assert "x 1900000 to 1900000" in msg and "x 500000 to 500400" in msg, msg
        # far off beside a line on the grid: runs, and the warning names the far line
        crest, said = _quiet(lambda: _load(d, [(sp, {"crest_z": g + 2.0}),
                                               (_line(), {"crest_z": g + 2.0})]))
        assert len(crest) > 30 and len(said) == 1, (len(crest), said)
        assert "1 line(s)" in said[0] and "far off" in said[0] and ": line1." in said[0], said
        assert "far off the model grid at x 500000 to 500400" in said[0], said
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breaklinedem_in_feet_off_the_grid_or_on_another_datum():
    d = tempfile.mkdtemp(prefix="boann_bl_dem_")
    try:
        fdx = 2.0
        fy, fx = int(NY * DX / fdx), int(NX * DX / fdx)
        yy, xx = np.mgrid[0:fy, 0:fx].astype(float)
        fine = 300.0 + 0.02 * xx * fdx + 0.01 * yy * fdx     # the model terrain, 2 m cells
        fine[:, int(200.0 / fdx) - 1:int(200.0 / fdx) + 1] += 2.0   # a 4 m wide, 2 m high fill
        feats = [(_line(), {})]

        def with_dem(a, xll=XLL, warn=False):
            _asc(os.path.join(d, "lidar.asc"), a, fdx, XLL if xll is None else xll, YLL)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                crest = _load(d, feats, {"breaklinedem": "lidar.asc"})
            got = [str(x.message) for x in w if "breaklinedem" in str(x.message)]
            assert bool(got) == warn, got
            return crest
        assert len(with_dem(fine)) > 30                         # metres: crests on the fill
        _stops(lambda: with_dem(fine / FT), ["lidar.asc", "read as feet", "--type=Float32",
                                             "m above it"])
        # in feet on the ellipsoid (27 m low): the message gives the distance unsigned, below
        msg = _stops(lambda: with_dem((fine - 27.0) / FT), ["lidar.asc", "read as feet",
                                                             "m below it"])
        assert "-2" not in msg.split("would be", 1)[1][:8], msg
        _stops(lambda: with_dem(fine, xll=1900000.0), ["lidar.asc", "covers none of the model "
                                                       "grid", "Reproject"])
        # 25 m low (ellipsoidal heights in North Dakota): warns; its crests fall below the ground
        assert len(with_dem(fine - 25.0, warn=True)) == 0
        assert len(with_dem(fine + 25.0, warn=True)) > 30       # 25 m high: warns, walls
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_feet_on_a_high_fill_or_one_vertex_stops():
    d = tempfile.mkdtemp(prefix="boann_bl_high_")
    try:
        g = _ground_on_line()
        # a crest in feet 18 to 250 m above the ground (a dam cut out of the DEM, or proposed)
        for h in (18.0, 25.0, 40.0, 250.0):
            msg = _stops(lambda: _load(d, [(_line(), {"crest_z": (g + h) / FT})]),
                         ["line1", "crest_z", "read as feet", "0.3048"])
            # every feet stop names the smaller units too, which a mixed line can read as
            assert SMALLER + "instead." in msg, (h, msg)
        # one vertex from a survey in feet, the others in metres: the faces near it stop
        cs = [[X_LINE, YLL + 20.0, (g + 2.0) / FT], [X_LINE, YLL + 200.0, g + 2.0],
              [X_LINE, YLL + 380.0, g + 2.0]]
        msg = _stops(lambda: _load(d, [(cs, {})]), ["line1", "vertex z", "read as feet"])
        assert "4 of its 36 crest faces" in msg, msg
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_heights_metres_keeps_a_wall_that_reads_as_feet():
    d = tempfile.mkdtemp(prefix="boann_bl_wall_")
    try:
        wall = [(_line(), {"crest_z": 1000.0})]                 # 694 m above ground near 306 m
        _stops(lambda: _load(d, wall), ["read as feet", "breakline_heights metres", "9999"])
        assert len(_load(d, wall, {"breakline_heights": "metres"})) == 36
        assert len(_load(d, [(_line(), {"crest_z": 9999.0})])) == 36    # far higher: a wall
        for v in ("feet", True):
            _stops(lambda: _load(d, wall, {"breakline_heights": v}), ["takes only metres"])
        # it keeps a breaklinedem's crests too, and changes nothing for metre heights
        hi = _fine()
        hi[:, C_LINE - 1:C_LINE + 1] = 1000.0
        _stops(lambda: _with_dem(d, hi), ["the breaklinedem lidar.asc", "read as feet"])
        assert len(_with_dem(d, hi, par={"breakline_heights": "metres"})) == 36
        g = _ground_on_line()
        assert _load(d, [(_line(), {"crest_z": g + 2.0})], {"breakline_heights": "m"}) == \
            _load(d, [(_line(), {"crest_z": g + 2.0})])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breaklinedem_partly_in_feet_stops_under_the_line():
    d = tempfile.mkdtemp(prefix="boann_bl_mosaic_")
    try:
        # a band of tiles in feet (a fifth of the grid) under the line: the medians are metres
        m = _fine()
        m[:, C_LINE - 20:C_LINE + 20] /= FT
        msg = _stops(lambda: _with_dem(d, m), ["line1", "the breaklinedem lidar.asc",
                                               "read as feet", "partly in feet"])
        assert "36 of its 36 crest faces" in msg, msg
        assert SMALLER + "instead." in msg, msg       # on North Dakota ground too (14.1.0 review)
        # an east-west line across the seam of a grid half in feet: half its faces
        m = _fine()
        m[:, C_LINE:] /= FT
        ew = [([[XLL + 20.0, YLL + 200.0], [XLL + 380.0, YLL + 200.0]], {})]
        msg = _stops(lambda: _with_dem(d, m, ew), ["line1", "read as feet"])
        assert "18 of its 36 crest faces" in msg, msg
        # the same line on the metre half runs
        ok = [([[XLL + 20.0, YLL + 200.0], [XLL + 180.0, YLL + 200.0]], {})]
        _with_dem(d, m, ok)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breaklinedem_clipped_to_a_strip_or_a_dam_footprint_runs_quietly():
    d = tempfile.mkdtemp(prefix="boann_bl_clip_")
    old = bl.SAMPLE_CAP
    try:
        full = _with_dem(d, _fine())
        # lidar clipped to a 16 m strip along the line, NoData elsewhere: the same crests
        s = np.full((FNY, FNX), -9999.0)
        s[:, C_LINE - 4:C_LINE + 4] = _fine()[:, C_LINE - 4:C_LINE + 4]
        assert _quiet(lambda: _with_dem(d, s)) == (full, [])
        bl.SAMPLE_CAP = 50                  # a lattice that misses the strip: every valid cell
        assert _quiet(lambda: _with_dem(d, s)) == (full, [])
        fine = bl.FineDEM(os.path.join(d, "lidar.asc"), deckio._read_asc)
        assert len(bl._fine_pairs(fine, _grid(), _terrain())[0]) >= bl.MIN_PAIRS
        hi = np.where(s > -9000.0, s + 25.0, s)    # the same strip 25 m high warns: compared
        crest, said = _quiet(lambda: _with_dem(d, hi))
        assert any("lidar.asc is 25" in m for m in said), said
        bl.SAMPLE_CAP = old
        # a 45 m earth dam (10 m crest, 2.5:1 sides) the model DEM leaves out, its lidar clipped
        # to the footprint on the same datum: its median is the dam, its toes meet the ground
        yy, xx = np.mgrid[0:FNY, 0:FNX].astype(float)
        off = np.abs((xx + 0.5) * FDX - 200.0)
        h = np.clip(45.0 - np.maximum(off - 5.0, 0.0) / 2.5, 0.0, None)
        dam = np.where(h > 0.0, 300.0 + 0.02 * xx * FDX + 0.01 * yy * FDX + h, -9999.0)
        crest, said = _quiet(lambda: _with_dem(d, dam))
        assert len(crest) == 36 and said == [], (len(crest), said)
    finally:
        bl.SAMPLE_CAP = old
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breaklinedem_in_decimetres_or_centimetres_under_the_line_stops():
    d = tempfile.mkdtemp(prefix="boann_bl_cm_")
    try:
        fine_path = os.path.join(d, "lidar.asc")
        for k, unit in ((100.0, "centimetres"), (10.0, "decimetres")):
            # a band a fifth of the grid wide under the line: nine tenths of the overlap still
            # meets the model DEM, so the overlap's check passes it
            m = _fine()
            m[:, C_LINE - 20:C_LINE + 20] *= k
            _asc(fine_path, m, FDX, XLL, YLL)
            fine = bl.FineDEM(fine_path, deckio._read_asc)
            assert bl.check_fine_dem(fine, _grid(), _terrain(), "lidar.asc") == [], unit
            msg = _stops(lambda: _with_dem(d, m), [
                "line1", "the breaklinedem lidar.asc", "stand more than 350 m above the model "
                "ground", "decimetres or centimetres", "no-data value", "breakline_heights metres"])
            assert "36 of its 36 crest faces" in msg, msg
            # the override keeps it, as it keeps heights that read as feet
            assert len(_with_dem(d, m, par={"breakline_heights": "metres"})) == 36
        # a strip clipped to fewer than MIN_PAIRS cells: no overlap check at all
        s = np.full((FNY, FNX), -9999.0)
        s[10:55, C_LINE - 1:C_LINE + 1] = _fine()[10:55, C_LINE - 1:C_LINE + 1]
        _asc(fine_path, s, FDX, XLL, YLL)
        fine = bl.FineDEM(fine_path, deckio._read_asc)
        assert len(bl._fine_pairs(fine, _grid(), _terrain())[0]) < bl.MIN_PAIRS
        crest, said = _quiet(lambda: _with_dem(d, s))
        # metres: runs; the 26 faces before the strip have no crest, and the one next to it takes
        # the strip's
        assert len(crest) == 10 and len(said) == 1, (len(crest), said)
        assert "line1 (26 faces open at ground level" in said[0], said
        cm = np.where(s > -9000.0, s * 100.0, s)
        _stops(lambda: _with_dem(d, cm), ["line1", "lidar.asc", "more than 350 m", "up to 30"])
        # a no-data value the header does not declare, under part of the line
        nd = _fine()
        nd[60:70, C_LINE - 2:C_LINE + 2] = 32767.0
        _stops(lambda: _with_dem(d, nd), ["line1", "lidar.asc", "no-data value"])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_crest_over_350_m_warns_unless_it_is_9999():
    d = tempfile.mkdtemp(prefix="boann_bl_tall_")
    try:
        g = _ground_on_line()
        for feats, src in (([(_line(), {"crest_z": (g + 2.0) * 10.0})], "crest_z"),
                           ([(_line(z=[(g + 2.0) * 10.0] * 2), {})], "vertex z"),
                           ([(_line(), {"crest_z": 3000.0})], "crest_z")):
            crest, said = _quiet(lambda: _load(d, feats))
            assert len(crest) == 36, len(crest)                      # it runs
            # the note names the line's own source (the closing text names crest_z 9999 anyway)
            assert len(said) == 1 and "line1 (36 of 36 faces" in said[0] \
                and "; {})".format(src) in said[0] \
                and "decimetres or centimetres" in said[0] and "crest_z 9999" in said[0], said
            notes = []
            path = os.path.join(d, "bl.geojson")
            bl.load(path, _grid(), _terrain(), {}, d, notes)
            assert notes == said, (notes, said)                       # into the run's record
            # metres declared for the breaklines: no warning
            assert _quiet(lambda: _load(d, feats, {"breakline_heights": "metres"}))[1] == []
        for v in (9999.0, g + 2.0, g + 340.0):
            crest, said = _quiet(lambda: _load(d, [(_line(), {"crest_z": v})]))
            assert len(crest) == 36 and said == [], (v, said)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _load_on(d, z, feats, par=None):
    """breakline.load on the model grid with ground z: (crest, notes)."""
    path = os.path.join(d, "bl.geojson")
    _geojson(path, feats)
    notes = []
    return bl.load(path, _grid(), z, par or {}, d, notes), notes


def test_boann_breakline_9999_never_reads_as_feet_and_every_feet_stop_names_smaller_units():
    d = tempfile.mkdtemp(prefix="boann_bl_9999_")
    try:
        # on 2900 m ground 9999 as feet would be 148 m above it: the wall value never reads as
        # feet, from crest_z or vertex z, and does not warn (14.1.0 review)
        hi = np.full((NY, NX), 2900.0)
        for feats in ([(_line(), {"crest_z": 9999.0})], [(_line(z=[9999.0, 9999.0]), {})]):
            crest, notes = _load_on(d, hi, feats)
            assert len(crest) == 36 and notes == [], (feats, notes)
        _stops(lambda: _load_on(d, hi, [(_line(), {"crest_z": 2905.0 / FT})]),
               ["line1", "read as feet", "crest_z 9999", SMALLER])         # feet still stop
        crest, notes = _load_on(d, hi, [(_line(), {"crest_z": 12000.0})])
        assert len(crest) == 36 and len(notes) == 1 and "crest_z 9999" in notes[0], notes
        # heights in decimetres, centimetres or millimetres read as metres can read as feet too:
        # a line wholly in one of them on low ground (decimetres on about 11 to 146 m of ground),
        # a vertex in one among vertices in metres on any ground. Every feet stop names them all
        # and guesses none: faces, a vertex off the grid, the breaklinedem's faces and its
        # overlap, on low ground and on North Dakota's
        low = ["read as feet", SMALLER + "instead."]
        lo = np.full((NY, NX), 100.0)
        _stops(lambda: _load_on(d, lo, [(_line(), {"crest_z": 1020.0})]),
               ["line1"] + low)                                           # decimetres
        _stops(lambda: _load_on(d, lo, [(_line(), {"crest_z": 102.0 / FT})]),
               ["line1", "would be 2.0 m above it"] + low)                # feet: the same words
        _stops(lambda: _load_on(d, np.full((NY, NX), 5.0), [(_line(), {"crest_z": 700.0})]),
               low)                                                       # centimetres
        # a decimetre crest 1 m high on 140 m ground reads as feet; 2 m high on 147 m ground a
        # line wholly in decimetres no longer does (it warns over 350 m)
        _stops(lambda: _load_on(d, np.full((NY, NX), 140.0), [(_line(), {"crest_z": 1410.0})]),
               low)
        crest, notes = _load_on(d, np.full((NY, NX), 147.0), [(_line(), {"crest_z": 1490.0})])
        assert len(crest) == 36 and len(notes) == 1 and "350 m" in notes[0], notes
        nd = np.full((NY, NX), 300.0)
        _stops(lambda: _load_on(d, np.full((NY, NX), 306.0),
                                [(_line(), {"crest_z": 308.0 / FT})]),
               ["line1"] + low)                                           # North Dakota ground
        # one vertex in decimetres or centimetres among vertices in metres on North Dakota ground:
        # the crest between them climbs through heights that read as feet
        for k in (10.0, 100.0):
            mixed = [[X_LINE, YLL + 20.0, 302.0], [X_LINE, YLL + 200.0, 302.0 * k],
                     [X_LINE, YLL + 380.0, 302.0]]
            _stops(lambda: _load_on(d, nd, [(mixed, {})]), ["line1", "vertex z"] + low)
        # a vertex in decimetres 10 km off the grid, on low ground (the faces on the grid climb
        # only 37 m) and on North Dakota ground (the walls toward it)
        far = [[X_LINE, YLL + 20.0, 102.0], [X_LINE, YLL + 10000.0, 1020.0]]
        _stops(lambda: _load_on(d, lo, [(far, {})]),
               ["vertex z", "read as feet", SMALLER_V])
        far = [[X_LINE, YLL + 380.0, 302.0], [X_LINE, YLL - 10000.0, 3020.0]]
        _stops(lambda: _load_on(d, nd, [(far, {})]),
               ["1 of its 2 vertices", "has z 3020.0", "climbs to", SMALLER_V])
        f = np.full((FNY, FNX), 100.0)
        f[:, C_LINE - 1:C_LINE + 1] += 2.0
        band = f.copy()
        band[:, C_LINE - 20:C_LINE + 20] *= 10.0
        _asc(os.path.join(d, "lidar.asc"), band, FDX, XLL, YLL)
        _stops(lambda: _load_on(d, lo, [(_line(), {})], {"breaklinedem": "lidar.asc"}),
               ["the breaklinedem lidar.asc"] + low)
        _asc(os.path.join(d, "lidar.asc"), (f - 0.3) * 10.0, FDX, XLL, YLL)   # all of it
        _stops(lambda: _load_on(d, lo, [(_line(), {})], {"breaklinedem": "lidar.asc"}),
               ["the breaklinedem lidar.asc's heights"] + low)
        # in decimetres on a datum 30 m below the model's, on 185 m ground; in feet on 300 m
        _asc(os.path.join(d, "lidar.asc"), (f + 55.0) * 10.0, FDX, XLL, YLL)
        _stops(lambda: _load_on(d, np.full((NY, NX), 185.0), [(_line(), {})],
                                {"breaklinedem": "lidar.asc"}),
               ["the breaklinedem lidar.asc's heights"] + low)
        _asc(os.path.join(d, "lidar.asc"), (f + 200.0) / FT, FDX, XLL, YLL)
        _stops(lambda: _load_on(d, nd, [(_line(), {})], {"breaklinedem": "lidar.asc"}),
               ["the breaklinedem lidar.asc's heights"] + low)
        _asc(os.path.join(d, "lidar.asc"), f, FDX, XLL, YLL)           # metres: runs quietly
        crest, notes = _load_on(d, lo, [(_line(), {})], {"breaklinedem": "lidar.asc"})
        assert len(crest) == 36 and notes == [], notes
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_model_dem_in_feet_against_a_metre_breaklinedem_is_named():
    d = tempfile.mkdtemp(prefix="boann_bl_demft_")
    try:
        # a model DEM in feet, declared metres: no unit check reads it, but a breaklinedem in
        # metres meets it about 700 m low (stops) on 306 m ground and 240 m low (warns) on 106 m
        _asc(os.path.join(d, "lidar.asc"), _fine(), FDX, XLL, YLL)
        _stops(lambda: _load_on(d, _terrain() / FT, [(_line(), {})],
                                {"breaklinedem": "lidar.asc"}),
               ["lidar.asc", "below the model DEM", "The model DEM reads as feet against it",
                "convert it to metres", "not the breaklinedem"])
        _asc(os.path.join(d, "lidar.asc"), _fine() - 200.0, FDX, XLL, YLL)
        crest, notes = _load_on(d, (_terrain() - 200.0) / FT, [(_line(), {})],
                                {"breaklinedem": "lidar.asc"})
        said = [m for m in notes if "lidar.asc is" in m]
        assert len(said) == 1 and "The model DEM reads as feet against it" in said[0], notes
        # both in metres on another datum (25 m apart): the warning names no feet
        crest, notes = _load_on(d, _terrain() - 175.0, [(_line(), {})],
                                {"breaklinedem": "lidar.asc"})
        assert notes and not any("reads as feet" in m for m in notes), notes
        # a metre DEM, and lidar clipped to a strip with 0 (undeclared no-data) outside it: far
        # below the DEM, but not where a DEM in feet would put it (93 m off once converted)
        z0 = np.zeros((FNY, FNX))
        z0[:, C_LINE - 8:C_LINE + 8] = _fine()[:, C_LINE - 8:C_LINE + 8]
        _asc(os.path.join(d, "lidar.asc"), z0, FDX, XLL, YLL)
        crest, notes = _load_on(d, _terrain(), [(_line(), {})], {"breaklinedem": "lidar.asc"})
        said = [m for m in notes if "lidar.asc is" in m]
        assert len(said) == 1 and "reads as feet" not in said[0], notes
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breaklinedem_far_off_stops_and_a_low_crest_warns():
    d = tempfile.mkdtemp(prefix="boann_bl_far_")
    try:
        # ellipsoidal heights (27 m low) in feet: read as feet
        _stops(lambda: _with_dem(d, (_fine() - 27.0) / FT), ["lidar.asc", "read as feet"])
        # centimetres: 30 km above the model DEM, no datum
        _stops(lambda: _with_dem(d, _fine() * 100.0), ["lidar.asc", "no vertical datum",
                                                         "centimetres"])
        # a crest_z on ellipsoidal heights in metres lies 27 m below the ground: no face, warns
        g = _ground_on_line()
        crest, said = _quiet(lambda: _load(d, [(_line(), {"crest_z": g - 27.0})]))
        assert crest == {} and len(said) == 1 and "line1 (27" in said[0], said
        assert "crest from crest_z" in said[0] and "placeholders" not in said[0], said
        # a crest just under the ground (a line along a cut) gives no face and no warning
        assert _quiet(lambda: _load(d, [(_line(), {"crest_z": g - 3.0})])) == ({}, [])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_inside_the_grid_without_a_face_runs():
    d = tempfile.mkdtemp(prefix="boann_bl_inside_")
    try:
        g = _ground_on_line()
        # a 2 m weir inside a cell, and a levee along the west border: no face, no CRS stop
        weir = [([[XLL + 202.0, YLL + 202.0], [XLL + 204.0, YLL + 202.0]], {"crest_z": g + 2.0})]
        assert _quiet(lambda: _load(d, weir)) == ({}, [])
        edge = [([[XLL, YLL + 20.0], [XLL, YLL + 380.0]], {"crest_z": g + 2.0})]
        assert _quiet(lambda: _load(d, edge)) == ({}, [])
        # a line that only crosses the grid's corner between two vertices outside it meets it
        corner = [([[XLL - 50.0, YLL + 60.0], [XLL + 60.0, YLL - 50.0]], {"crest_z": g + 2.0})]
        _load(d, corner)
        miss = [([[XLL - 50.0, YLL + 30.0], [XLL + 30.0, YLL - 50.0]], {"crest_z": g + 2.0})]
        crest, said = _quiet(lambda: _load(d, miss))       # passes 14 m outside it: warns, runs
        assert crest == {} and len(said) == 1 and "lies 14 m from it" in said[0], said
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_warnings_reach_the_run_record_on_acc_fv1_fvq_and_accq():
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="boann_bl_record_")
    try:
        # load() with a notes list keeps its warnings there instead of Python's warnings
        notes = []
        path = os.path.join(d, "low.geojson")
        _geojson(path, [(_line(), {"crest_z": _ground_on_line() - 27.0})])
        crest, said = _quiet(lambda: bl.load(path, _grid(), _terrain(), {}, d, notes=notes))
        assert crest == {} and said == [] and len(notes) == 1 and "line1 (27" in notes[0], notes
        # a deck whose breaklinedem is 25 m high (another datum): the warning is in the run's
        # stats and its run.json warnings, on ACC and FV1, uniform and on the quadtree
        for solver in ("acc", "fv", "fvq", "accq"):
            w = os.path.join(d, solver)
            par = cases.valley_deck(w, ny=30, nx=45, dx=20.0, sim_s=60.0, hole=False,
                                    extra=("z_units metres", "xy_units metres",
                                           "breaklinefile bl.geojson", "breaklinedem lidar.asc"))
            z, xll, yll, dx, _nod = deckio._read_asc(os.path.join(w, "run.dem.asc"))
            _asc(os.path.join(w, "lidar.asc"), np.asarray(z, float) + 25.0, dx, xll, yll)
            x = xll + 20.0 * 20
            _geojson(os.path.join(w, "bl.geojson"), [([[x, yll + 40.0], [x, yll + 560.0]], {})])
            stats, said = _quiet(lambda: cli.run(par, solver=solver, backend="cpu", quiet=True))
            got = stats["breaklines"].get("warnings") or []
            assert len(got) == 1 and "lidar.asc is 25" in got[0], (solver, got)
            with open(stats["run_json"], encoding="utf-8") as f:
                run = json.load(f)
            assert got[0] in run["warnings"], (solver, run["warnings"])
            assert not [m for m in said if "lidar.asc" in m], (solver, said)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_warnings_reach_boann_mesh_and_the_engines_that_run_a_line_with_no_face():
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="boann_bl_noface_")
    try:
        # a crest 40 m below the ground gives no crest face, so FV2, DG2 and sub-grid FV run the
        # deck (they stop only on crest faces); the low-crest warning is in their stats and run.json
        for solver in ("fv2", "dg2", "subfv"):
            w = os.path.join(d, solver)
            par = cases.valley_deck(w, ny=30, nx=45, dx=20.0, sim_s=60.0, hole=False,
                                    extra=("z_units metres", "xy_units metres",
                                           "breaklinefile bl.geojson"))
            z, xll, yll, _dx, _nod = deckio._read_asc(os.path.join(w, "run.dem.asc"))
            x = xll + 20.0 * 20
            g = float(np.median(np.asarray(z, float)[:, 19:21]))
            _geojson(os.path.join(w, "bl.geojson"),
                     [([[x, yll + 40.0], [x, yll + 560.0]], {"crest_z": g - 40.0})])
            stats, said = _quiet(lambda: cli.run(par, solver=solver, backend="cpu", quiet=True))
            got = (stats.get("breaklines") or {}).get("warnings") or []
            assert len(got) == 1 and "below the model ground" in got[0], (solver, got)
            with open(stats["run_json"], encoding="utf-8") as f:
                assert got[0] in json.load(f)["warnings"], solver
            assert not said, (solver, said)
        # `boann mesh` reads the same deck and prints the warning as `boann run` does
        out = []
        st = qtbuild.mesh_command(par, log=out.append)
        assert st.get("breakline_warnings") == got, st.get("breakline_warnings")
        assert ["warning: " + got[0]] == [m for m in out if m.startswith("warning:")], out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_in_feet_stops_a_run_and_the_feet_messages_name_breaklines():
    d = tempfile.mkdtemp(prefix="boann_bl_cli_")
    try:
        par = cases.valley_deck(os.path.join(d, "v"), ny=30, nx=45, dx=20.0, sim_s=60.0,
                                extra=("z_units metres", "xy_units metres",
                                       "breaklinefile bl.geojson"))
        x = 500000.0 + 20.0 * 20
        _geojson(os.path.join(d, "v", "bl.geojson"),
                 [([[x, 5200000.0 + 40.0], [x, 5200000.0 + 560.0]], {"crest_z": 1010.0})])
        try:
            cli.run(par, solver="acc", backend="cpu", quiet=True)
            raise AssertionError("a breakline in feet should stop the run")
        except (cli.CliError, deckio.EngineError) as e:     # `boann run` prints either
            assert "read as feet" in str(e) and "0.3048" in str(e), str(e)
        for axis, words in (("z_units", "breaklinedem and breakline heights"),
                            ("xy_units", "breakline file and a breaklinedem")):
            try:
                deckio.resolve_units({axis: "US survey feet"})
                raise AssertionError("feet should be refused")
            except deckio.EngineError as e:
                assert words in str(e), (axis, str(e))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_file_near_the_grid_warns_and_far_off_stops():
    d = tempfile.mkdtemp(prefix="boann_bl_near_")
    try:
        g = _ground_on_line()
        # the lines of a roads file in the DEM's CRS that only miss this model: warn and run
        for off, words in ((5.0, "lies 5 m"), (2000.0, "lies 2000 m")):
            x = XLL + NX * DX + off
            crest, said = _quiet(lambda: _load(d, [([[x, YLL + 20.0], [x, YLL + 380.0]],
                                                    {"crest_z": g + 2.0})]))
            assert crest == {} and len(said) == 1, said
            assert "no line of the breakline file" in said[0] and words in said[0], said
            assert "more than 50 km" not in said[0], said
        # the farther line first in the file: the warning still names the nearest
        e = XLL + NX * DX
        two = [([[x, YLL + 20.0], [x, YLL + 380.0]], {"crest_z": g + 2.0})
               for x in (e + 2000.0, e + 5.0)]
        crest, said = _quiet(lambda: _load(d, two))
        assert crest == {} and "the nearest, line2, lies 5 m" in said[0], said
        line = _line()
        # the same line in the DEM's CRS but in feet, or in longitude and latitude: stops
        feet = [[c[0] / FT, c[1] / FT] for c in line]
        _stops(lambda: _load(d, [(feet, {"crest_z": g + 2.0})]), ["reaches the model grid",
                                                                 "in feet", "Reproject"])
        lonlat = [[-97.1, 47.9], [-97.1, 47.91]]
        _stops(lambda: _load(d, [(lonlat, {"crest_z": g + 2.0})]), ["longitude and latitude"])
        # in longitude and latitude beside a line on the grid: runs and names it
        crest, said = _quiet(lambda: _load(d, [(line, {"crest_z": g + 2.0}),
                                               (lonlat, {"crest_z": g + 2.0})]))
        assert len(crest) == 36 and len(said) == 1 and ": line2." in said[0], said
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_one_vertex_in_feet_off_the_grid_or_on_nodata_stops():
    d = tempfile.mkdtemp(prefix="boann_bl_vertex_")
    try:
        g = _ground_on_line()
        top, bottom = YLL + NY * DX, YLL
        # the vertex in feet 150 m south of the grid, the other in metres on it
        cs = [[X_LINE, bottom - 150.0, (g + 2.0) / FT], [X_LINE, top - 20.0, g + 2.0]]
        msg = _stops(lambda: _load(d, [(cs, {})]),
                     ["line1", "vertices (vertex z) read as feet", "off the grid or on NoData",
                      "0.3048", "breakline_heights metres",
                      "704 m above the model ground (306.1 m", "would be 1.9 m above it"])
        assert "1 of its 2 vertices" in msg and "nan" not in msg, msg
        assert len(_load(d, [(cs, {})], {"breakline_heights": "metres"})) > 0
        # vertices every 20 m, one in feet: every vertex is tested, wherever the faces fall
        ys = np.arange(bottom + 20.0, top - 10.0, 20.0)
        cs = [[X_LINE + 3.0, y, g + 2.0] for y in ys]
        cs[9][2] = (g + 2.0) / FT
        _stops(lambda: _load(d, [(cs, {})]), ["line1", "read as feet"])
        # the vertex in feet on NoData (a DEM clipped to the watershed), too far into it for
        # the faces near it to fall on valid cells
        valid = np.ones((NY, NX), bool)
        valid[NY - 15:, :] = False
        path = os.path.join(d, "nod.geojson")
        _geojson(path, [([[X_LINE, bottom + 5.0, (g + 2.0) / FT], [X_LINE, top - 20.0, g + 2.0]],
                         {})])
        _stops(lambda: bl.load(path, bc9.Grid(NX, NY, DX, XLL, YLL, valid), _terrain(), {}, d),
               ["vertices (vertex z) read as feet", "on NoData"])
        # a vertex in metres 5 km off on a hill 300 m higher runs: as feet it would be 120 m
        # below the ground and it is 2 times its neighbour, outside the ratio's 2.5 to 4.5
        cs = [[X_LINE, top - 20.0, g + 2.0], [X_LINE, top - 380.0, g + 2.0],
              [X_LINE, bottom - 5000.0, g + 300.0]]
        assert len(_load(d, [(cs, {})])) > 30
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_feet_vertex_far_off_or_in_a_valley_stops():
    d = tempfile.mkdtemp(prefix="boann_bl_vfar_")
    try:
        g = _ground_on_line()
        top, bottom = YLL + NY * DX, YLL
        # the vertex in feet 2.1 km and 5 km south of the grid, its segment crossing it: the
        # faces on the grid fall between the face test's bands, the vertex test still stops
        for off in (2100.0, 5000.0):
            cs = [[X_LINE, top - 20.0, g + 2.0], [X_LINE, bottom - off, (g + 2.0) / FT]]
            msg = _stops(lambda: _load(d, [(cs, {})]), [
                "1 of its 2 vertices (vertex z) read as feet", "the median under the line"])
            assert "nan" not in msg and "times the height of its neighbour" not in msg, msg
        # both ends more than 2 km off, the line crossing the grid, the south end in feet
        cs = [[X_LINE, bottom - 2100.0, (g + 2.0) / FT], [X_LINE, top + 2100.0, g + 2.0]]
        _stops(lambda: _load(d, [(cs, {})]), ["1 of its 2 vertices (vertex z) read as feet"])
        # a vertex in feet on a segment that misses the grid shapes no crest on it: runs
        cs = [[X_LINE, top - 20.0, g + 2.0], [X_LINE, bottom + 20.0, g + 2.0],
              [X_LINE, bottom - 1000.0, g + 2.0], [X_LINE, bottom - 3000.0, (g + 2.0) / FT]]
        assert len(_quiet(lambda: _load(d, [(cs, {})]))[0]) > 30
        # in a valley 58 m below the line's ground, south of the grid: against the median it
        # would be 58 m below, so it is its neighbour (in metres, on the ground) that tells
        cs = [[X_LINE, top - 20.0, g + 2.0], [X_LINE, bottom - 150.0, (g - 56.0) / FT]]
        msg = _stops(lambda: _load(d, [(cs, {})]), ["vertices (vertex z) read as feet",
                                                     "times the height of its neighbour", "3.28",
                                                     "would be 56.1 m below it; it is"])
        # the same valley in metres runs, and so does the line above in metres
        cs = [[X_LINE, top - 20.0, g + 2.0], [X_LINE, bottom - 150.0, g - 56.0]]
        _quiet(lambda: _load(d, [(cs, {})]))
        assert len(_load(d, [(_line(z=[g + 2.0, g + 2.0]), {})])) > 30
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_file_in_another_crs_or_zone_stops():
    d = tempfile.mkdtemp(prefix="boann_bl_crs_")
    try:
        g = _ground_on_line()
        path = os.path.join(d, "bl.geojson")
        sxll, syll = 577000.0, 125500.0          # ND South State Plane, metres (EPSG:32121)
        sp = bc9.Grid(NX, NY, DX, sxll, syll, np.ones((NY, NX), bool))
        on = [[sxll + 200.0, syll + 20.0], [sxll + 200.0, syll + 380.0]]

        def load(feats, grid=sp):
            _geojson(path, feats)
            return bl.load(path, grid, _terrain(), {}, d)
        assert len(load([(on, {"crest_z": g + 2.0})])) > 30
        # the same file in longitude and latitude, or in the same system in US survey feet: stops
        _stops(lambda: load([([[-100.6, 46.81], [-100.6, 46.82]], {"crest_z": g + 2.0})]),
               ["no line in the breakline file", "look like longitude and latitude"])
        feet = [[x / FT, y / FT] for x, y in on]
        _stops(lambda: load([(feet, {"crest_z": g + 2.0})]),
               ["no line in the breakline file", "read as feet", "Reproject"])
        # one line of a feet file lands within 50 km of the grid: the far ones still stop it
        nearish = [[sxll - 30000.0, syll], [sxll - 30000.0, syll + 400.0]]
        _stops(lambda: load([(nearish, {"crest_z": g + 2.0}), (feet, {"crest_z": g + 2.0})]),
               ["1 of its 2 lines lie far off"])
        # a file in UTM zone 15N beside a zone 14N grid (about 450 km off): stops
        z15 = [[XLL - 454000.0, YLL + 20.0], [XLL - 454000.0, YLL + 380.0]]
        _stops(lambda: _load(d, [(z15, {"crest_z": g + 2.0})]), ["the next UTM zone"])
        # the Runner's local grid frame (corner at 0, 0): lines of the same frame a few km off
        # are another area, not another CRS: they warn and run; beside a line on it, nothing
        loc = bc9.Grid(NX, NY, DX, 0.0, 0.0, np.ones((NY, NX), bool))
        near = [[NX * DX + 3000.0, 20.0], [NX * DX + 3000.0, 380.0]]
        crest, said = _quiet(lambda: load([(near, {"crest_z": g + 2.0})], loc))
        assert crest == {} and len(said) == 1 and "lies 3000 m" in said[0], said
        crest, said = _quiet(lambda: load([([[200.0, 20.0], [200.0, 380.0]], {"crest_z": g + 2.0}),
                                           (near, {"crest_z": g + 2.0})], loc))
        assert len(crest) > 30 and said == [], said
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_coordinates_must_be_finite_numbers():
    d = tempfile.mkdtemp(prefix="boann_bl_nan_")
    try:
        path = os.path.join(d, "bl.geojson")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"type": "Feature", "properties": {"name": "levee"}, "geometry": '
                    '{"type": "LineString", "coordinates": [[500200, NaN], [500200, 5200380]]}}')
        _stops(lambda: bl.load(path, _grid(), _terrain(), {}, d),
               ["levee", "not a finite number"])
        # a vertex height or crest_z that is NaN or Infinity (as Python's json writes them)
        for z, cz in (([308.0, float("nan")], None), ([308.0, float("inf")], None),
                      (None, float("nan")), (None, float("-inf"))):
            _stops(lambda: _load(d, [(_line(z=z), {} if cz is None else {"crest_z": cz})]),
                   ["line1", "not a finite number"])
        # a number too large for a float
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"type": "Feature", "properties": {"name": "levee", "crest_z": 1' + "0" * 400
                    + '}, "geometry": {"type": "LineString", "coordinates": '
                    '[[500200, 5200020], [500200, 5200380]]}}')
        _stops(lambda: bl.load(path, _grid(), _terrain(), {}, d), ["levee", "cannot be read"])
        _stops(lambda: _load(d, [(_line(), {"crest_z": "high"})]),
               ["feature 1 (line1)", "crest_z that cannot be read"])
        # [x, y, z, m] positions (a measure, numeric or null): m is ignored
        zl = _line(z=[308.0, 309.0])
        assert _load(d, [([c + [m] for c, m in zip(zl, (5.0, None))], {})]) == \
            _load(d, [(zl, {})]) != {}
        # crest_z as text (ogr2ogr writes a text field so) is read; true and false are not numbers
        assert _load(d, [(_line(), {"crest_z": "308.0"})]) == \
            _load(d, [(_line(), {"crest_z": 308.0})]) != {}
        for z, cz in ((None, True), ([True, True], None), ([308.0, 308.0], False)):
            _stops(lambda: _load(d, [(_line(z=z), {} if cz is None else {"crest_z": cz})]),
                   ["feature 1 (line1)", "cannot be read"])
        # a byte-order mark before the GeoJSON (as some Windows writers add): read as GeoJSON
        _geojson(path, [(_line(), {"crest_z": 308.0})])
        with open(path, encoding="utf-8") as f:
            text = f.read()
        with open(path, "w", encoding="utf-8-sig") as f:
            f.write(text)
        assert len(bl.load(path, _grid(), _terrain(), {}, d)) == 36
        # UTF-16 (PowerShell 5's default): stops, naming the file
        with open(path, "w", encoding="utf-16") as f:
            f.write(text)
        _stops(lambda: bl.load(path, _grid(), _terrain(), {}, d), ["bl.geojson", "not UTF-8 text"])
        # a row with no geometry (QGIS writes geometry null): named, not 'a None'
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": {"name": "note"}, "geometry": None}]}, f)
        _stops(lambda: bl.load(path, _grid(), _terrain(), {}, d),
               ["feature 1 (note) has no geometry"])
        # over-nested, null or object coordinates, numbers as strings: stop, naming the feature
        good = [[500200, 5200020], [500200, 5200380]]
        for geom in ({"type": "MultiLineString", "coordinates": [[good]]},
                     {"type": "LineString", "coordinates": [good]},
                     {"type": "MultiLineString", "coordinates": [None, good]},
                     {"type": "LineString", "coordinates": None},
                     {"type": "MultiLineString", "coordinates": 5},
                     {"type": "LineString", "coordinates": [{"x": 500200, "y": 5200020}, good[1]]},
                     {"type": "LineString", "coordinates": [["500200", "5200020"], good[1]]},
                     {"type": "LineString", "coordinates": [[500200, 5200020, None], good[1]]}):
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"type": "FeatureCollection", "features": [
                    {"type": "Feature", "properties": {"name": "road"},
                     "geometry": {"type": "LineString", "coordinates": good}},
                    {"type": "Feature", "properties": {"name": "levee", "crest_z": 310.0},
                     "geometry": geom}]}, f)
            _stops(lambda: bl.load(path, _grid(), _terrain(), {}, d),
                   ["feature 2 (levee)", "cannot be read"])
        txt = os.path.join(d, "bl.txt")
        with open(txt, "w", encoding="utf-8") as f:
            f.write("road 500200 5200020 500200 inf\n")
        _stops(lambda: bl.load(txt, _grid(), _terrain(), {}, d), ["road", "not a finite number"])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_feet_vertex_raising_walls_on_the_grid_stops():
    d = tempfile.mkdtemp(prefix="boann_bl_climb_")
    try:
        g = _ground_on_line()
        top, bottom = YLL + NY * DX, YLL
        # a valley 90 m below the line, 2.1 km south, written in feet: against the median it would
        # be 90 m below and against its neighbour 2.3 times, but toward it the crest on the grid
        # climbs about 60 m above the ground, and with it in feet would not
        cs = [[X_LINE, top - 20.0, g + 2.0], [X_LINE, bottom - 2100.0, (g - 90.0) / FT]]
        _stops(lambda: _load(d, [(cs, {})]), ["1 of its 2 vertices (vertex z) read as feet",
                                               "toward it the crest on the grid climbs to",
                                               "vertices that follow the ground"])
        # the same valley in metres runs, and so does a vertex in metres 200 m above its
        # neighbour 3 km off (a road climbing out of the valley: 22 m above the ground at most)
        cs = [[X_LINE, top - 20.0, g + 2.0], [X_LINE, bottom - 2100.0, g - 90.0]]
        assert len(_quiet(lambda: _load(d, [(cs, {})]))[0]) > 0
        cs = [[X_LINE, top - 20.0, g + 2.0], [X_LINE, bottom - 3000.0, g + 202.0]]
        assert len(_load(d, [(cs, {})])) > 30
        # a level crest standing 60 m above a valley (a dam crest on a breached DEM) runs
        z = np.full((NY, NX), 300.0)
        path = os.path.join(d, "dam.geojson")
        _geojson(path, [([[X_LINE, top - 20.0, 360.0], [X_LINE, bottom - 2100.0, 360.0]], {})])
        assert len(bl.load(path, _grid(), z, {}, d)) > 30
        # a vertex on a valid cell is tested against the ground there, not the line's median: a
        # vertex of 832 on an 830 m ridge across a 300 m grid runs
        z[20, :] = 830.0
        _geojson(path, [([[X_LINE, top - 20.0, 302.0], [X_LINE, top - 205.0, 832.0],
                          [X_LINE, bottom + 20.0, 302.0]], {})])
        assert len(bl.load(path, _grid(), z, {}, d)) > 30
        # a road on a bridge over a 60 m coulee at the grid's south edge, its far end 20 m
        # higher, 30 m off: the crest stands 80 m above the coulee, but the far end is less than
        # 100 m above its neighbour, so it is no climb to a vertex in feet: runs
        z = np.full((NY, NX), 300.0)
        z[30:, :] = 240.0
        _geojson(path, [([[X_LINE, top - 20.0, 302.0], [X_LINE, bottom - 30.0, 322.0]], {})])
        assert len(bl.load(path, _grid(), z, {}, d)) > 30
        # a vertex 20 m below the line's median ground, in feet past a 150 m valley: the message
        # says below, unsigned
        z = np.full((NY, NX), 400.0)
        z[30:, :] = 250.0
        _geojson(path, [([[X_LINE, top - 20.0, 402.0], [X_LINE, bottom + 20.0, 252.0],
                          [X_LINE, bottom - 5.0, 380.0]], {})])
        _stops(lambda: bl.load(path, _grid(), z, {}, d),
               ["has z 380.0, 20 m below the model ground", "would be 284.2 m below it",
                "toward it the crest on the grid climbs to 79 m",
                "with it in feet would stand at most 2 m above it"])
        # a road whose middle vertex is on NoData and whose last, 5 km off, is 150 m higher: the
        # segment between them meets the grid only on NoData, so it raises no wall there: runs
        valid = np.ones((NY, NX), bool)
        valid[NY - 15:, :] = False
        _geojson(path, [([[X_LINE, top - 20.0, 308.0], [X_LINE, bottom + 50.0, 308.0],
                          [X_LINE, bottom - 5000.0, 458.0]], {})])
        assert len(bl.load(path, bc9.Grid(NX, NY, DX, XLL, YLL, valid), _terrain(), {}, d)) > 0
        # both ends off a 3 km grid on an escarpment face (430 m falling to 325 m eastward): the
        # upland end 2 km west in metres (ground 500 m), the valley end 1 km east in feet (ground
        # 290 m). The upland end does not fit the median ground, but the crest on the grid climbs
        # 554 m above it toward the valley end, and would not with it in feet: stops
        ex, ey, en, em = 640000.0, 5420000.0, 300, 100
        xs = ex + (np.arange(en) + 0.5) * DX
        slope = np.tile(430.0 - 105.0 * (xs - ex) / (en * DX), (em, 1))
        esc = bc9.Grid(en, em, DX, ex, ey, np.ones((em, en), bool))
        for zv, stops in ((291.0 / FT, True), (291.0, False)):
            _geojson(path, [([[ex - 2000.0, ey + 505.0, 501.0], [ex + 4000.0, ey + 505.0, zv]],
                             {})])
            if stops:
                _stops(lambda: bl.load(path, esc, slope, {}, d),
                       ["1 of its 2 vertices (vertex z) read as feet", "toward it the crest"])
            else:
                assert len(bl.load(path, esc, slope, {}, d)) > 250
        # a road in metres across a 2 km bench at 420 m, from an upland vertex 1 km west (560 m)
        # to a valley vertex 1 km east (300 m): it stands a 65 m wall on the bench, so it stops,
        # and the message gives the feet reading as a depth below the ground, unsigned
        bx, by_, bn, bm = 600000.0, 5250000.0, 200, 50
        bxs = bx + (np.arange(bn) + 0.5) * DX
        bench = np.tile(np.where(bxs < bx + 150.0, 420.0 + (bx + 150.0 - bxs) * 0.6, 420.0),
                        (bm, 1))
        _geojson(path, [([[bx - 1000.0, by_ + 255.0, 560.0], [bx + 3000.0, by_ + 255.0, 300.0]],
                         {})])
        msg = _stops(lambda: bl.load(path, bc9.Grid(bn, bm, DX, bx, by_, np.ones((bm, bn), bool)),
                                     bench, {}, d),
                     ["toward it the crest on the grid climbs to 65 m", "m below it (if it is in "
                      "metres, the line needs vertices that follow the ground there)"])
        assert "with it in feet would stay at least 152 m below it" in msg, msg
        assert "-1" not in msg.split("would stay", 1)[1][:30], msg
        # a road draped from a lidar with 0 where it has no data: its west end 0 (no height), 500 m
        # off the grid, its east end 421 m, 150 m past the grid. It climbs 61 m above the 300 m
        # ground from that 0, which is no vertex in metres to climb from: runs (with the low-crest
        # warning)
        z = np.full((NY, NX), 300.0)
        _geojson(path, [([[XLL - 500.0, YLL + 205.0, 0.0], [XLL + NX * DX + 150.0, YLL + 205.0,
                                                           421.0]], {})])
        assert len(_quiet(lambda: bl.load(path, _grid(), z, {}, d))[0]) > 0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_reach_grows_with_the_grid_up_to_100_km():
    d = tempfile.mkdtemp(prefix="boann_bl_reach_")
    try:
        path = os.path.join(d, "bl.geojson")

        def load(grid, xs):
            _geojson(path, [([[x, grid.ytop - 100.0], [x, grid.ytop - 300.0]], {"crest_z": 302.0})
                            for x in xs])
            return _quiet(lambda: bl.load(path, grid, np.full((grid.ny, grid.nx), 300.0), {}, d))

        def grid(n, dx, xll=XLL, yll=YLL):
            return bc9.Grid(n, n, dx, xll, yll, np.ones((n, n), bool))
        # a 30 km grid: near within twice its size (60 km), far beyond
        g30 = grid(300, 100.0)
        east = XLL + 30000.0
        crest, said = load(g30, [east + 55000.0])
        assert crest == {} and len(said) == 1 and "lies 55000 m" in said[0], said
        assert "more than 50 km off" in said[0], said
        _stops(lambda: load(g30, [east + 65000.0]), ["1 of its 1 lines lie far off", "65 km"])
        # a 190 km grid: twice its size is capped at 100 km, so a file in the next zone stops
        g190 = grid(190, 1000.0)
        east = XLL + 190000.0
        crest, said = load(g190, [east + 90000.0])
        assert crest == {} and len(said) == 1 and "lies 90000 m" in said[0], said
        _stops(lambda: load(g190, [east + 120000.0]), ["1 of its 1 lines lie far off",
                                                        "the next UTM zone"])
        # with none on the grid, a near line 50 m off beside a far one: the distance in metres
        _stops(lambda: load(grid(40, 10.0), [XLL + 450.0, 1900000.0]),
               ["1 of its 2 lines lie far off", "the nearest 50 m from the grid"])
        _stops(lambda: load(grid(40, 10.0), [XLL + 2400.0, 1900000.0]),
               ["the nearest 2000 m from the grid"])
        # far lines 80 km and 60 km off, the farther first: the nearest is 60 km
        _stops(lambda: load(grid(40, 10.0), [XLL + 80400.0, XLL + 60400.0]),
               ["2 of its 2 lines lie far off", "the nearest 60 km"])
        # a 40 km grid in ND South State Plane metres by the southern border (its corner 30 km
        # from the system's origin in y), the file in feet: not a local frame, so the feet hint
        spm = grid(400, 100.0, 577000.0, 30000.0)
        _geojson(path, [([[x / FT, y / FT] for x, y in ((597000.0, 50000.0), (597000.0, 52000.0))],
                         {"crest_z": 302.0})])
        _stops(lambda: bl.load(path, spm, np.full((400, 400), 300.0), {}, d),
               ["1 of its 1 lines lie far off", "read as feet"])
        # a lon/lat file beside a State Plane grid in south-west North Dakota (about 340 km)
        sp = grid(40, 10.0, 336600.0, 76130.0)
        _geojson(path, [([[-103.92, 46.30], [-103.92, 46.31]], {"crest_z": 302.0})])
        _stops(lambda: bl.load(path, sp, np.full((40, 40), 300.0), {}, d),
               ["look like longitude and latitude"])
        # a local grid frame at the origin, 40 x 10 km: a line 85 km off is far, but gets no
        # feet hint (any line within 3.28 times the grid's size would fit it as feet)
        loc = bc9.Grid(2000, 500, 20.0, 0.0, 0.0, np.ones((500, 2000), bool))
        _geojson(path, [([[125000.0, 5000.0], [127000.0, 5000.0]], {"crest_z": 302.0})])
        msg = _stops(lambda: bl.load(path, loc, np.full((500, 2000), 300.0), {}, d),
                     ["1 of its 1 lines lie far off"])
        assert "read as feet" not in msg, msg
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_breakline_low_lines_warn_with_their_source():
    d = tempfile.mkdtemp(prefix="boann_bl_low_")
    try:
        g = _ground_on_line()
        # one tile of the breaklinedem 27 m low (ellipsoidal heights) under a short line: the
        # breaklinedem as a whole is on the datum, the line's crest is not
        m = _fine()
        m[: FNY // 4, C_LINE - 25:C_LINE + 25] -= 27.0
        short = ([[X_LINE, YLL + NY * DX - 20.0], [X_LINE, YLL + NY * DX - 80.0]], {})
        crest, said = _quiet(lambda: _with_dem(d, m, [short]))
        assert crest == {} and len(said) == 1, said
        assert "line1 (2" in said[0] and "crest from the breaklinedem" in said[0], said
        assert "or the breaklinedem may be where they cross it" in said[0], said
        # a line with its own heights that still gives faces where it rises: warns too
        cs = [[X_LINE, YLL + 20.0, g - 40.0], [X_LINE, YLL + 320.0, g - 40.0],
              [X_LINE, YLL + 330.0, g + 3.0], [X_LINE, YLL + 380.0, g + 3.0]]
        crest, said = _quiet(lambda: _load(d, [(cs, {})]))
        assert len(crest) > 0 and len(said) == 1 and "crest from vertex z" in said[0], said
        assert "; {} crest faces)".format(len(crest)) in said[0], said
        # the same line on a breaklinedem deck: its crest is its own, so the breaklinedem is not
        # named as a cause
        crest, said = _quiet(lambda: _with_dem(d, _fine(), [(cs, {})]))
        assert len(said) == 1 and "crest from vertex z" in said[0], said
        assert "breaklinedem may be" not in said[0], said
        # vertex z all 0 (a 3-D export with no heights) beside crest_z: the warning says so
        cs = [[X_LINE, YLL + 20.0, 0.0], [X_LINE, YLL + 380.0, 0.0]]
        crest, said = _quiet(lambda: _load(d, [(cs, {"crest_z": g + 2.0})]))
        assert crest == {} and len(said) == 1, said
        assert "every vertex z 0" in said[0] and "drop the third coordinate" in said[0], said
        # a crest in feet just under the ground: the message says below, not a negative above
        msg = _stops(lambda: _load(d, [(_line(), {"crest_z": (g - 27.0) / FT})]),
                     ["read as feet"])
        assert "would be 27.0 m below it" in msg, msg
    finally:
        shutil.rmtree(d, ignore_errors=True)
