"""`boann prep` (Boann 10.10.0, boann/grid/crest.py, crossings.py, prep.py): a
valley with a road fill across it. The crest burn raises the coarse cells the road crosses to
the fine DEM's crest and leaves the channel guard open; the culvert finder traces the valley's
drainage line from the DEM, puts one guessed culvert where the road crosses it (inverts at the
channel bed, upstream end first) and none where a known culvert already is; the shared GeoJSON
becomes a deck culvert file the engine reads; the check passes it and flags a culvert whose
end is off the grid. The Runner's names are Boann's objects (one copy)."""

# Not ported (checks the Runner's core/crestburn.py and culvert_guess.py are Boann's objects):
#   boann_prep_runner_uses_boanns_one_copy
import json
import math
import os
import shutil
import tempfile

import numpy as np
from common import need_osgeo


X0, Y0 = 500000.0, 5200400.0      # top-left of the valley DEM (EPSG:26914)


def _valley(dx):
    """z of a valley 400 x 400 m falling east (3 %), with a V across y, and a road fill along
    x = 200 m (8 m crest, 3 m over the valley floor, sagging 0.5 % toward the floor). Returns
    (z, the crest along the road at each y)."""
    n = int(round(400.0 / dx))
    xc = (np.arange(n) + 0.5) * dx
    yc = 400.0 - (np.arange(n) + 0.5) * dx
    X, Y = np.meshgrid(xc, yc)
    z = 30.0 - 0.03 * X + 0.02 * np.abs(Y - 200.0)
    crest = 30.0 - 0.03 * 200.0 + 3.0 + 0.005 * np.abs(Y - 200.0)
    fill = crest - np.maximum(np.abs(X - 200.0) - 4.0, 0.0) * 0.5
    return np.maximum(z, fill), crest[:, 0]


def _tif(path, z, dx, x0=X0, y0=Y0, epsg=26914):
    from osgeo import gdal, osr
    gdal.UseExceptions()
    ds = gdal.GetDriverByName("GTiff").Create(path, z.shape[1], z.shape[0], 1, gdal.GDT_Float32)
    ds.SetGeoTransform((x0, dx, 0, y0, 0, -dx))
    s = osr.SpatialReference()
    s.ImportFromEPSG(epsg)
    ds.SetProjection(s.ExportToWkt())
    ds.GetRasterBand(1).SetNoDataValue(-9999.0)
    ds.GetRasterBand(1).WriteArray(z.astype(np.float32))
    ds = None


def _lines_geojson(path, lines):
    with open(path, "w") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": {},
             "geometry": {"type": "LineString", "coordinates": [list(p) for p in ln]}}
            for ln in lines]}, f)


def _road():
    return [(X0 + 200.0, Y0 - 5.0), (X0 + 200.0, Y0 - 395.0)]


def _prep(argv):
    from boann.grid import prep
    said = []
    rc = prep.main(argv, say=said.append)
    return rc, said




def test_boann_prep_crest_burn_raises_the_road_cells_to_the_fine_crest():
    need_osgeo()
    d = tempfile.mkdtemp()
    try:
        zf, _crest = _valley(1.0)
        _tif(os.path.join(d, "fine.tif"), zf, 1.0)
        # the coarse DEM is the 10 m cell AVERAGE of the fine one (what a resample gives)
        avg = zf.reshape(40, 10, 40, 10).mean(axis=(1, 3))
        _tif(os.path.join(d, "dem.tif"), avg, 10.0)
        _lines_geojson(os.path.join(d, "road.geojson"), [_road()])
        _lines_geojson(os.path.join(d, "chan.geojson"),
                       [[(X0, Y0 - 200.0), (X0 + 400.0, Y0 - 200.0)]])
        rc, said = _prep(["crest", os.path.join(d, "dem.tif"), os.path.join(d, "out.tif"),
                          "--lines", os.path.join(d, "road.geojson"), "--fine",
                          os.path.join(d, "fine.tif"), "--keep-open",
                          os.path.join(d, "chan.geojson")])
        assert rc == 0, said
        from osgeo import gdal
        out = gdal.Open(os.path.join(d, "out.tif")).ReadAsArray().astype(float)
        col = 20                               # x 200-210 m: the cells the road line sits on
        far = [j for j in range(40) if abs((j + 0.5) * 10.0 - 200.0) > 30.0]
        top = zf.reshape(40, 10, 40, 10).max(axis=(1, 3))     # the fine crest in each cell
        assert np.allclose(out[far, col], top[far, col], atol=1e-3), out[far, col]
        assert (avg[far, col] < top[far, col] - 0.05).all()   # the average had lost the crest
        near = [j for j in range(40) if abs((j + 0.5) * 10.0 - 200.0) < 10.0]
        assert np.allclose(out[near, col], avg[near, col], atol=1e-4)   # channel kept open
        other = np.delete(np.arange(40), [col - 1, col])
        assert np.allclose(out[:, other], avg[:, other], atol=1e-4)     # nothing else moves
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_prep_culverts_guess_the_crossing_and_feed_the_deck():
    need_osgeo()
    from boann.grid import crossings as X
    from boann.hydro import culvert as CV
    d = tempfile.mkdtemp()
    try:
        z, _crest = _valley(2.0)
        _tif(os.path.join(d, "dem.tif"), z, 2.0)
        _lines_geojson(os.path.join(d, "road.geojson"), [_road()])
        gj = os.path.join(d, "culverts.geojson")
        rc, said = _prep(["culverts", os.path.join(d, "dem.tif"), gj, "--roads",
                          os.path.join(d, "road.geojson"), "--min-area", "0.0077"])
        assert rc == 0, said
        with open(gj) as f:
            p0 = json.load(f)["features"][0]["properties"]
        assert p0["units"] == "feet" and abs(p0["span_ft"] - 1.2 / 0.3048) < 1e-3, p0
        assert "span_m" not in p0 and any("sq" in s or "mi2" in s for s in said), said
        rows = X.read_geojson(gj)
        assert len(rows) == 1, said        # side-by-side floor lines are one crossing
        r = rows[0]
        assert r["name"].startswith("guess:") and r["surveyed"] is False
        assert abs(r["span_m"] - 1.2) < 1e-4 and abs(r["rise_m"] - 0.9) < 1e-4, r
        assert r["barrels"] == 1
        mx, my = X.mid(r["line"])
        assert abs(mx - (X0 + 200.0)) < 3.0 and abs(my - (Y0 - 200.0)) < 6.0, (mx, my)
        assert r["line"][0][0] < r["line"][-1][0]          # upstream (west) end first
        bed_up = 30.0 - 0.03 * (r["line"][0][0] - X0)
        assert abs(r["invert_up_m"] - bed_up) < 0.2, (r["invert_up_m"], bed_up)
        assert r["invert_dn_m"] < r["invert_up_m"]
        with open(gj) as f:
            assert json.load(f)["crs"]["properties"]["name"] == "EPSG:26914"
        # a known culvert at the same crossing: no guess there, the known one written first
        known = os.path.join(d, "known.geojson")
        X.write_geojson(known, [{"name": "CR 12 box", "shape": "box", "width_m": 2.4,
                                 "height_m": 1.8, "barrels": 2, "source": "county",
                                 "surveyed": True, "invert_up_m": 18.1, "invert_dn_m": 17.9,
                                 "barrel_line": r["line"]}])
        gj2 = os.path.join(d, "culverts2.geojson")
        rc, said = _prep(["culverts", os.path.join(d, "dem.tif"), gj2, "--roads",
                          os.path.join(d, "road.geojson"), "--min-area-km2", "0.02",
                          "--known", known])
        assert rc == 0, said
        rows2 = X.read_geojson(gj2)
        assert [q["name"] for q in rows2] == ["CR 12 box"], said
        assert rows2[0]["surveyed"] is True and rows2[0]["barrels"] == 2
        # the deck's culvert file, in the deck's coordinates, reads back as the same culvert
        cf = os.path.join(d, "run.culvert")
        rc, said = _prep(["deck", gj, cf, "--origin", str(X0), str(Y0 - 400.0)])
        assert rc == 0, said
        c = CV.read_culverts(cf)[0]
        assert abs(c.up[0] - (r["line"][0][0] - X0)) < 1e-3
        assert abs(c.inv_up - r["invert_up_m"]) < 1e-4 and c.width > 1.19
        # check: the deck file on its DEM passes; a culvert moved off the grid is an error
        rc, said = _prep(["check", cf, os.path.join(d, "dem.tif"), "--origin", str(X0),
                          str(Y0 - 400.0)])
        assert rc == 0, said
        with open(cf) as f:
            txt = f.read()
        bad = os.path.join(d, "bad.culvert")
        with open(bad, "w") as f:
            f.write(txt.replace(txt.splitlines()[1].split()[1], "-500.000", 1))
        rc, said = _prep(["check", bad, os.path.join(d, "dem.tif"), "--origin", str(X0),
                          str(Y0 - 400.0)])
        assert rc == 1 and any("off the grid" in s for s in said), said
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_prep_a_pipe_with_one_size_is_written_round():
    """The shared file's writer gives a pipe with one size that size as its diameter, not the
    box guess for the other, so the deck file made from it is one the engine reads. Two sizes are
    written as given, and a box still gets the guess for a size it lacks."""
    from boann.grid import crossings as X
    from boann.hydro import culvert as CV
    base = {"name": "c", "barrel_line": [(0.0, 0.0), (10.0, 0.0)], "invert_up_m": 1.0,
            "invert_dn_m": 0.9}
    d = tempfile.mkdtemp()
    try:
        gj, cf = os.path.join(d, "c.geojson"), os.path.join(d, "c.culvert")
        for units in ("us", "si"):
            for shape, sizes, want in (
                    ("pipe", {"height_m": 0.6}, (0.6, 0.6)),
                    ("pipe", {"width_m": 1.5}, (1.5, 1.5)),
                    ("pipe", {}, (0.9, 0.9)),
                    ("pipe", {"width_m": 1.5, "height_m": 1.5}, (1.5, 1.5)),
                    ("box", {"height_m": 0.6}, (1.2, 0.6)),
                    ("box", {"width_m": 1.5}, (1.5, 0.9)),
                    ("box", {}, (1.2, 0.9))):
                X.write_geojson(gj, [dict(base, shape=shape, **sizes)], units=units)
                X.write_culvert_file(cf, X.specs(X.read_geojson(gj)))
                c = CV.read_culverts(cf)[0]
                assert c.shape == shape and abs(c.span - want[0]) < 1e-3 and \
                    abs(c.rise - want[1]) < 1e-3, (units, shape, sizes, c.span, c.rise)
        X.write_geojson(gj, [dict(base, shape="pipe", width_m=3.0, height_m=1.0)])
        X.write_culvert_file(cf, X.specs(X.read_geojson(gj)))
        try:
            CV.read_culverts(cf)
        except CV.CulvertError as e:
            assert "c.culvert line 2: c: a pipe is round" in str(e), str(e)
        else:
            raise AssertionError("an unequal pipe was accepted")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_prep_deck_does_not_write_a_culvert_the_run_refuses():
    """`boann prep deck` stops with the shared file's name and the engine's reason, and writes
    nothing, for an unequal pipe or a rise of 0; the same pipe made round is written."""
    import contextlib
    import io

    from boann.grid import crossings as X
    from boann.grid import prep
    from boann.hydro import culvert as CV
    base = {"name": "c1", "barrel_line": [(0.0, 0.0), (10.0, 0.0)], "invert_up_m": 1.0,
            "invert_dn_m": 0.9, "shape": "pipe", "width_m": 1.2192, "height_m": 0.9144}
    d = tempfile.mkdtemp()
    try:
        gj, cf = os.path.join(d, "c.geojson"), os.path.join(d, "c.culvert")

        def deck(rise_ft=None, **sizes):
            X.write_geojson(gj, [dict(base, **sizes)])
            if rise_ft is not None:                              # as a hand edit leaves it
                with open(gj, encoding="utf-8") as f:
                    fc = json.load(f)
                fc["features"][0]["properties"]["rise_ft"] = rise_ft
                with open(gj, "w", encoding="utf-8") as f:
                    json.dump(fc, f)
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = prep.main(["deck", gj, cf], say=lambda s: None)
            return rc, err.getvalue()
        rc, err = deck()
        assert rc == 1 and err.startswith("ERROR: c.geojson: c1: a pipe is round"), (rc, err)
        assert "not span 1.2192 m and rise 0.9144 m" in err, err
        rc, err = deck(rise_ft=0.0)
        assert rc == 1 and err.startswith("ERROR: c.geojson: c1: "), (rc, err)
        # the sizes are checked as the file rounds them: 1 % apart in the GeoJSON, more in the file
        rc, err = deck(width_m=0.909 * 0.3048, height_m=0.9 * 0.3048)
        assert rc == 1 and "a pipe is round" in err, (rc, err)
        assert not os.path.exists(cf), "a refused deck was written"
        rc, err = deck(width_m=0.9092 * 0.3048, height_m=0.9001 * 0.3048)     # and the other way
        assert (rc, err) == (0, ""), (rc, err)
        CV.read_culverts(cf)
        rc, err = deck(width_m=0.9144)
        assert (rc, err) == (0, ""), (rc, err)
        c = CV.read_culverts(cf)[0]
        assert c.shape == "pipe" and c.span == c.rise == 0.9144, (c.span, c.rise)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _hand_edited(path, **props):
    """A shared culvert file of one 10 m culvert with these properties, as a hand edit leaves it."""
    p = dict({"name": "c1", "barrels": 1, "invert_up_ft": 3.0, "invert_dn_ft": 2.9}, **props)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": p, "geometry": {
                "type": "LineString", "coordinates": [[15.0, 20.5], [25.0, 20.5]]}}]}, f)


def _prep_rc(argv):
    """(exit code, stderr, what it said) of `boann prep` with these words."""
    import contextlib
    import io

    from boann.grid import prep
    err, said = io.StringIO(), []
    with contextlib.redirect_stderr(err):
        rc = prep.main(argv, say=said.append)
    return rc, err.getvalue(), said


def test_boann_prep_reads_the_shape_whatever_its_case_and_refuses_an_unknown_one():
    """"Pipe" is a pipe, as it is in a .culvert file: it was written as a box without a word. A
    shape that is neither is refused by name, not made a box; a row without one is still a box."""
    from boann.grid import crossings as X
    from boann.hydro import culvert as CV
    row = {"name": "c1", "barrel_line": [(0.0, 0.0), (10.0, 0.0)], "width_m": 0.9, "height_m": 0.9}
    d = tempfile.mkdtemp()
    try:
        gj, cf = os.path.join(d, "c.geojson"), os.path.join(d, "c.culvert")
        for word, want in (("Pipe", "pipe"), ("PIPE", "pipe"), (" pipe ", "pipe"),
                           ("pipe", "pipe"), ("Box", "box"), ("box", "box"), (None, "box"),
                           ("", "box")):
            _hand_edited(gj, shape=word, span_ft=3.0, rise_ft=3.0)
            rc, err, _ = _prep_rc(["deck", gj, cf])
            assert (rc, err) == (0, ""), (word, rc, err)
            assert CV.read_culverts(cf)[0].shape == want, word
            assert X.to_feature(dict(row, shape=word))["properties"]["shape"] == want, word
            os.remove(cf)
        for word in ("arch", "Round", "pipe-arch", 3, 0, False):
            want = "culvert c1: shape must be box or pipe, not {!r}".format(word)
            _hand_edited(gj, shape=word, span_ft=3.0, rise_ft=3.0)
            rc, err, _ = _prep_rc(["deck", gj, cf])
            assert rc == 1 and err.startswith("ERROR: " + want), (word, rc, err)
            assert not os.path.exists(cf), word
            try:
                X.to_feature(dict(row, shape=word))
            except ValueError as e:
                assert str(e).startswith(want), e
            else:
                raise AssertionError("to_feature took shape {!r}".format(word))
        # the key in another case counts too; "shape" itself goes first unless it is blank
        for props, want in (({"Shape": "pipe"}, "pipe"), ({"SHAPE": "Pipe"}, "pipe"),
                            ({"shape": None, "Shape": "pipe"}, "pipe"),
                            ({"shape": " ", "Shape": "pipe"}, "pipe"),
                            ({"shape": "box", "Shape": "Polyline"}, "box"),
                            ({"Shape": "Polyline"}, "box"), ({"Shape": "LineString Z"}, "box"),
                            ({"shape": "  "}, "box"), ({"shape": float("nan")}, "box"),
                            ({"Shape_Length": 32.8}, "box")):
            _hand_edited(gj, span_ft=3.0, rise_ft=3.0, **props)
            rc, err, _ = _prep_rc(["deck", gj, cf])
            assert (rc, err) == (0, ""), (props, rc, err)
            assert CV.read_culverts(cf)[0].shape == want, props
            os.remove(cf)
        _hand_edited(gj, SHAPE="arch", span_ft=3.0, rise_ft=3.0)
        rc, err, _ = _prep_rc(["deck", gj, cf])
        assert rc == 1 and "not 'arch' (a round culvert is a pipe" in err, (rc, err)
        # barrels and sizes in another case are read too: three barrels ran as one
        _hand_edited(gj, barrels=None, Shape="Pipe", Barrels=3, Span_FT=3.0)
        rc, err, _ = _prep_rc(["deck", gj, cf])
        c = CV.read_culverts(cf)[0]
        assert (rc, err, c.shape, c.barrels, c.rise) == (0, "", "pipe", 3, 0.9144), (rc, err)
        os.remove(cf)
        _hand_edited(gj, shape="pipe", span_ft="3 ft")
        rc, err, _ = _prep_rc(["deck", gj, cf])
        assert (rc, err) == (1, "ERROR: culvert c1: span_ft is not a number: '3 ft'\n"), (rc, err)
        # with one size the word still decides: a "Pipe" 3 ft high is not a 3.9 x 3 ft box
        got = X.to_feature(dict(row, shape="Pipe", width_m=None))["properties"]
        assert (got["shape"], got["span_ft"]) == ("pipe", got["rise_ft"]), got
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_prep_culverts_and_check_stop_on_a_dem_in_degrees():
    """17.1.7: on a DEM in degrees a degree was taken for a metre: crossings 800 m apart were
    merged into one and the guessed culvert was 12 degrees long. Both stop, as conditioning does."""
    need_osgeo()
    d = tempfile.mkdtemp()
    try:
        p = lambda name: os.path.join(d, name)                   # noqa: E731
        _tif(p("dem.tif"), _valley(2.0)[0], 2e-5, x0=-97.0, y0=47.0, epsg=4326)
        _lines_geojson(p("road.geojson"), [[(-96.998, 46.9999), (-96.998, 46.9961)]])
        _hand_edited(p("known.geojson"), span_ft=4.0, rise_ft=3.0)
        for words in (["culverts", p("dem.tif"), p("out.geojson"), "--roads", p("road.geojson"),
                       "--min-area", "0.0077"], ["check", p("known.geojson"), p("dem.tif")]):
            rc, err, said = _prep_rc(words)
            assert rc == 1 and "degrees" in err, (words[0], rc, err, said)
        assert not os.path.exists(p("out.geojson"))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_prep_deck_and_check_read_a_culvert_with_one_size():
    """A pipe's one size is its diameter, in feet or metres, absent or null. A box needs both, and
    a row without the sizes it needs stops with its name; both ended in a KeyError traceback."""
    from boann.grid import prep
    from boann.hydro import culvert as CV
    d = tempfile.mkdtemp()
    real = prep._read_dem, prep._heights
    try:
        gj, cf = os.path.join(d, "c.geojson"), os.path.join(d, "c.culvert")
        # 40 x 40 m of flat ground at 0.8 m in 1 m cells, without a file (so without GDAL)
        prep._read_dem = lambda path: (np.full((40, 40), 0.8), 0.0, 40.0, 1.0, "")
        prep._heights = lambda *a, **k: (1.0, "", "")
        for sizes, want in (({"rise_ft": 3.0}, 0.9144), ({"span_ft": 3.0}, 0.9144),
                            ({"span_ft": None, "rise_ft": 3.0}, 0.9144),
                            ({"span_m": 0.6, "rise_m": None}, 0.6), ({"rise_m": 0.6}, 0.6),
                            ({"span_ft": "", "rise_ft": "3"}, 0.9144),
                            ({"span_m": " ", "rise_m": "0.6"}, 0.6)):
            _hand_edited(gj, shape="pipe", **sizes)
            rc, err, _ = _prep_rc(["deck", gj, cf])
            assert (rc, err) == (0, ""), (sizes, rc, err)
            c = CV.read_culverts(cf)[0]
            assert c.shape == "pipe" and c.span == c.rise == want, (sizes, c.span, c.rise)
            rc, err, said = _prep_rc(["check", gj, "dem.tif"])
            assert (rc, err) == (0, ""), (sizes, rc, err, said)
            os.remove(cf)
        for shape, sizes, miss in (("box", {"rise_ft": 3.0}, "span is"),
                                   ("box", {"span_ft": 3.0, "rise_ft": None}, "rise is"),
                                   ("box", {}, "span and rise are"),
                                   ("pipe", {}, "span or rise (its diameter) is")):
            _hand_edited(gj, shape=shape, **sizes)
            for argv in (["deck", gj, cf], ["check", gj, "dem.tif"]):
                rc, err, _ = _prep_rc(argv)
                assert rc == 1 and err == "ERROR: culvert c1: {} needed for a {}\n".format(
                    miss, shape), (argv[0], shape, sizes, rc, err)
            assert not os.path.exists(cf), (shape, sizes)
    finally:
        prep._read_dem, prep._heights = real
        shutil.rmtree(d, ignore_errors=True)


def test_boann_prep_culverts_says_when_it_guesses_a_known_culverts_size():
    """A known culvert without a size it needs got the guess and stayed "surveyed" without a
    word. It is named, marked as not surveyed and noted; one with its sizes is left as given."""
    from boann.grid import crossings as X
    from boann.grid import prep
    d = tempfile.mkdtemp()
    real = prep._read_dem, prep._lines, prep._heights
    try:
        gj, out = os.path.join(d, "known.geojson"), os.path.join(d, "out.geojson")
        prep._read_dem = lambda path: (np.full((40, 40), 0.8), 0.0, 40.0, 1.0, "")
        prep._lines = lambda path: []
        prep._heights = lambda *a, **k: (1.0, "", "")
        for props, sizes, guessed in (
                ({"shape": "box", "span_ft": 10.0}, (3.048, 0.9), "rise 2.95 ft"),
                ({"shape": "box", "rise_ft": 8.0, "note": "by phone"}, (1.2, 2.4384),
                 "span 3.94 ft"),
                ({"span_ft": 10.0, "rise_ft": 0}, (3.048, 0.9), "rise 2.95 ft"),
                ({"span_m": 3.0, "rise_m": ""}, (3.0, 0.9), "rise 2.95 ft"),
                ({"span_m": "3", "rise_m": "0"}, (3.0, 0.9), "rise 2.95 ft"),
                ({"span_m": 3.0, "rise_ft": float("nan")}, (3.0, 0.9), "rise 2.95 ft"),
                ({"shape": "box"}, (1.2, 0.9), "span 3.94 ft and rise 2.95 ft"),
                ({"Shape": "Pipe"}, (0.9, 0.9), "span 2.95 ft and rise 2.95 ft"),
                ({"shape": "box", "span_ft": 10.0, "rise_ft": 5.0, "note": "ok"},
                 (3.048, 1.524), None),
                ({"SHAPE": "pipe", "rise_ft": 3.0}, (0.9144, 0.9144), None)):
            _hand_edited(gj, name="Mill Rd", source="county", surveyed=True, **props)
            rc, err, said = _prep_rc(["culverts", "dem.tif", out, "--roads", "r", "--channels",
                                      "c", "--known", gj])
            assert (rc, err) == (0, ""), (props, rc, err)
            r, = X.read_geojson(out)
            assert abs(r["span_m"] - sizes[0]) < 1e-4 and abs(r["rise_m"] - sizes[1]) < 1e-4, r
            assert r["shape"] == ("pipe" if sizes[0] == sizes[1] else "box"), r
            warned = [s for s in said if s.startswith("WARNING: known culvert Mill Rd has no ")]
            old = props.get("note") or ""
            if guessed is None:
                assert not warned and r["surveyed"] is True and r["note"] == old, (props, said, r)
            else:
                assert len(warned) == 1 and "guessed " + guessed in warned[0], (props, said)
                assert r["surveyed"] is False, r
                assert r["note"] == (old + "; " if old else "") + "guessed " + guessed, r
        for word, want in (("false", False), ("No", False), ("0", False), ("true", True),
                           ("2019 survey", True), (1, True), (None, False)):
            row = {"barrel_line": [(0.0, 0.0), (1.0, 0.0)], "surveyed": word}
            assert X.to_feature(row)["properties"]["surveyed"] is want, word
    finally:
        prep._read_dem, prep._lines, prep._heights = real
        shutil.rmtree(d, ignore_errors=True)


def test_boann_prep_guess_crossings_bbox_skip_finds_the_same_rows():
    from boann.grid import crossings as X
    rng = np.random.default_rng(3)
    roads = [rng.uniform(0, 1000, (5, 2)).tolist() for _ in range(20)]
    chans = [rng.uniform(0, 1000, (6, 2)).tolist() for _ in range(20)]
    rows = X.guess_crossings(roads, chans)
    # the same pairs as a scan with no bounding-box skip, before any further crossing of a pair
    want = []
    for ri, rd in enumerate(roads):
        for ci, ch in enumerate(chans):
            if X.first_cross(rd, ch):
                want.append("guess: road {} crosses channel {}".format(ri + 1, ci + 1))
    assert [r["name"] for r in rows[:len(want)]] == want and len(want) > 10
    assert all("(crossing " in r["name"] for r in rows[len(want):])


def test_boann_prep_every_crossing_of_a_channel_gets_a_guess_and_a_roadside_ditch_does_not():
    """A road that crossed one stream twice got a culvert at the first crossing only."""
    from boann.grid import crossings as X

    def at(road, chan):
        rows = X.guess_crossings([road], [chan])
        assert len({r["name"] for r in rows}) == len(rows), rows
        return [(round(r["xy"][0]), round(r["xy"][1])) for r in rows]
    road = [(0.0, 0.0), (1000.0, 0.0)]
    twice = [(200.0, -100.0), (200.0, 100.0), (600.0, 100.0), (600.0, -100.0)]
    rows = X.guess_crossings([road], [twice, [(210.0, -50.0), (210.0, 50.0)]])
    # the first crossings first, as before, so merge_close keeps the ones it kept
    assert [r["name"][7:] for r in rows] == [
        "road 1 crosses channel 1", "road 1 crosses channel 2",
        "road 1 crosses channel 1 (crossing 2)"], rows
    assert rows[0]["xy"] == (200.0, 0.0) and rows[0]["line"] == [(200.0, -6.0), (200.0, 6.0)]
    assert math.dist(rows[2]["xy"], (600.0, 0.0)) < 1e-3
    both = [(200, 0), (600, 0)]
    # corners of either line exactly on the other; a second end close to the road
    assert at([(0.0, 0.0), (200.0, 0.0), (600.0, 0.0), (1000.0, 0.0)], twice) == both
    assert at(road, twice[:1] + [(200.0, 0.0)] + twice[1:3] + [(600.0, 0.0), (600.0, -5.0)]) == both
    # down to the road, along it and off on the other side: one more; back on its own side, or a
    # touch: none
    along = twice[:3] + [(600.0, 0.0), (800.0, 0.0)]
    assert len(at(road, along + [(800.0, -100.0)])) == 2
    assert at(road, along + [(800.0, 100.0)]) == at(road, twice[:3] + [(700.0, 0.0),
                                                                       (800.0, 100.0)]) == both[:1]
    # the road may be the one that bends, at any vertex spacing of the channel
    assert at([(0.0, -50.0), (100.0, 50.0), (300.0, 50.0), (400.0, -50.0)],
              [(-500.0, 0.0), (900.0, 0.0)]) == [(50, 0), (350, 0)]
    # a line traced on 30 m cells along the roadside ditch, over the road and back every 4 cells;
    # then it leaves through the road and comes back 240 m on
    road = [(0.0, 0.0), (3000.0, 0.0)]
    ditch = [(15.0 + 30.0 * (k - k // 5), 15.0 - 30.0 * (k // 5 % 2)) for k in range(80)]
    assert len(list(X._hits(road, ditch))) == 15 and len(at(road, ditch)) == 1
    x, y = ditch[-1]
    assert y == -15.0
    off = [(x, y - 30.0 * k) for k in range(1, 9)]
    off += [(x + 30.0 * k, y - 240.0) for k in range(1, 9)]
    off += [(x + 240.0, y - 240.0 + 30.0 * k) for k in range(1, 17)]
    assert len(at(road, ditch + off)) == 2
    # a straight canal with even points is not a trace
    bent = [(0.0, -150.0), (300.0, 150.0), (900.0, 150.0), (1200.0, -150.0)]
    assert at(bent, [(-200.0 + 100.0 * k, 0.0) for k in range(18)]) == [(150, 0), (1050, 0)]


def _beside(cells, off=-15.0):
    """A line traced on 10 m cells: through the road y = 0, beside it for so many cells, back."""
    up = [(205.0, 45.0 - 10.0 * k) for k in range(int((45.0 - off) / 10.0) + 1)]
    return up + [(205.0 + 10.0 * k, off) for k in range(1, cells + 1)] + [
        (205.0 + 10.0 * cells, y) for _x, y in up[-2::-1]]


def test_boann_prep_a_stream_that_stays_beside_the_road_gets_its_second_guess_under_the_road():
    """Two cells from the road at most, a stream crossed back 1.5 km on with no guess. A further
    guess at a cell step that ran along a slanted road had its barrel on the road, not under it."""
    from boann.grid import crossings as X
    rows = X.guess_crossings([[(0.0, 0.0), (3000.0, 0.0)]], [_beside(150)])
    assert [r["xy"][0] for r in rows] == [205.0, 1705.0001], rows
    assert len(X.guess_crossings([[(0.0, 0.0), (3000.0, 0.0)]], [_beside(10)])) == 1
    # over the road y = x / 10 going up at x = 205, back down through it on a step along x
    road = [(0.0, 0.0), (600.0, 60.0), (3000.0, 300.0)]
    chan = [(205.0, -95.0 + 10.0 * k) for k in range(21)]
    chan += [(205.0 + 10.0 * k, 105.0) for k in range(1, 101)]
    chan += [(1205.0, 105.0 - 10.0 * k) for k in range(1, 11)]
    for line, down in ((chan, -1.0), (chan[::-1], 1.0)):
        row = X.guess_crossings([road], [line])[1]
        a, b = X.burn_line(row)
        assert math.dist(row["xy"], (1050.0, 105.0)) < 0.01, row
        assert min(X.dist_to_line(*p, road) for p in (a, b)) > 5.9, (a, b)
        assert (b[1] - a[1]) * down > 11.0, (a, b)               # upstream end first


def test_boann_prep_culverts_warns_of_the_places_it_gives_no_guess():
    """A road and a channel that met again with no guess: nothing said so, and the road is a dam
    there if it is a crossing."""
    from boann.grid import prep
    d = tempfile.mkdtemp()
    real = prep._read_dem, prep._lines, prep._heights
    try:
        prep._read_dem = lambda path: (np.zeros((30, 300)), 0.0, 150.0, 10.0, "")
        prep._heights = lambda *a, **k: (1.0, "", "")
        for cells, want in ((10, "1 more places"), (150, None)):
            prep._lines = lambda paths, c=cells: ([[(0.0, 0.0), (3000.0, 0.0)]]
                                                  if paths == ["r"] else [_beside(c)])
            rc, err, said = _prep_rc(["culverts", "dem.tif", os.path.join(d, "o.geojson"),
                                      "--roads", "r", "--channels", "c"])
            warned = [s for s in said if s.startswith("WARNING")]
            assert (rc, err) == (0, "") and len(warned) == (want is not None), (rc, err, said)
            if want:
                assert want in warned[0] and "road 1 crosses channel 1: 1, the first at 305, 0" \
                    in warned[0], warned
    finally:
        prep._read_dem, prep._lines, prep._heights = real
        shutil.rmtree(d, ignore_errors=True)


def test_boann_prep_culverts_on_a_us_foot_dem_and_in_metres():
    """The same valley on a US-foot CRS (EPSG:2266, x / y / z in feet): the guess is found at
    the same place, its sizes are the same in metres, and its inverts are read as metres from
    the foot elevations; --units si writes metres keys."""
    need_osgeo()
    from boann.grid import crossings as X
    ft = 0.3048
    x0, y0 = 2800000.0, 470000.0
    d = tempfile.mkdtemp()
    try:
        z, _crest = _valley(2.0)
        _tif(os.path.join(d, "dem.tif"), z / ft, 2.0 / ft, x0, y0, 2266)
        _lines_geojson(os.path.join(d, "road.geojson"),
                       [[(x0 + 200.0 / ft, y0 - 5.0 / ft), (x0 + 200.0 / ft, y0 - 395.0 / ft)]])
        for units, key in (("us", "span_ft"), ("si", "span_m")):
            gj = os.path.join(d, units + ".geojson")
            rc, said = _prep(["culverts", os.path.join(d, "dem.tif"), gj, "--roads",
                              os.path.join(d, "road.geojson"), "--min-area-km2", "0.02",
                              "--units", units])
            assert rc == 0, said
            with open(gj) as f:
                assert key in json.load(f)["features"][0]["properties"]
            rows = X.read_geojson(gj)
            assert len(rows) == 1, said
            r = rows[0]
            assert abs(r["span_m"] - 1.2) < 1e-4, r
            mx, my = X.mid(r["line"])
            assert abs(mx - (x0 + 200.0 / ft)) < 10.0 and abs(my - (y0 - 200.0 / ft)) < 20.0
            line_m = (r["line"][-1][0] - r["line"][0][0]) * ft
            assert abs(line_m - 12.0) < 0.01, line_m   # the 12 m guess line, drawn in feet
            bed_up = 30.0 - 0.03 * (r["line"][0][0] - x0) * ft
            assert abs(r["invert_up_m"] - bed_up) < 0.2, (r["invert_up_m"], bed_up)
            rc, said = _prep(["check", gj, os.path.join(d, "dem.tif"), "--units", units])
            assert rc == 0, said
    finally:
        shutil.rmtree(d, ignore_errors=True)
