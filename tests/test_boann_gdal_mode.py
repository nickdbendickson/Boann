"""Boann never switches GDAL's Python exceptions on or off for the whole process (Boann 14.1.0).

`gdal.UseExceptions()` switches GDAL for the whole process; in QGIS that is QGIS and every
plugin. `boann prep`'s code (grid/crest.py's pixel_size, fine_max and burn_file, and prep.py's
readers) called it on every read, so any caller in the same process then met exceptions where it
expected GDAL's default mode. (The Runner's crest burn uses only crest.py's numpy functions and
reads through its own gdal_io, so Runner runs were not switched.) damit, which vendors Boann,
has a guard test against the switch. A static guard here keeps every UseExceptions /
DontUseExceptions call and every direct gdal.Open / ogr.Open out of Boann's own files (opens go
through grid/gdalsafe.py), and the crest burn, the prep readers, the edit-class export and the
conditioner (its DEM reader and writer and its keep-out mask) run in both modes: they leave the
mode they started in, give the same result, and a missing, band-less or unwritable file, a DEM with
no coordinate system, or a keep-out layer that cannot be read to its end or moved onto the DEM's
coordinate system raises RuntimeError naming it either way. `boann prep` in a fresh process sets no
mode and shows no GDAL FutureWarning about it."""
import ast
import contextlib
import io
import json
import os
import shutil
import tempfile

import numpy as np
from common import Skip, need_osgeo


X0, Y0 = 500000.0, 5200400.0      # top-left (EPSG:26914), as test_boann_prep
SWITCHES = ("UseExceptions", "DontUseExceptions")


def _boann_dir():
    import boann as B
    return os.path.dirname(os.path.abspath(B.__file__))


def test_boann_gdal_mode_no_process_wide_switch_or_direct_open_in_boann():
    root = _boann_dir()
    switches, opens, seen = [], [], 0
    for top, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in ("tests", "__pycache__"))
        for fn in sorted(files):
            if not fn.endswith(".py"):
                continue
            p = os.path.join(top, fn)
            rel = os.path.relpath(p, root)
            with open(p, encoding="utf-8") as f:
                tree = ast.parse(f.read(), p)
            seen += 1
            for n in ast.walk(tree):
                if not isinstance(n, ast.Call):
                    continue
                f_ = n.func
                name = f_.attr if isinstance(f_, ast.Attribute) else getattr(f_, "id", None)
                if name in SWITCHES:
                    switches.append("{}:{}".format(rel, n.lineno))
                if (isinstance(f_, ast.Attribute) and f_.attr in ("Open", "OpenEx")
                        and isinstance(f_.value, ast.Name) and f_.value.id in ("gdal", "ogr")
                        and rel != os.path.join("grid", "gdalsafe.py")):
                    opens.append("{}:{}".format(rel, n.lineno))
    assert seen > 50, "the walk found {} files under {}".format(seen, root)
    assert not switches, "process-wide GDAL mode switches in Boann: " + ", ".join(switches)
    assert not opens, "GDAL opens outside grid/gdalsafe.py: " + ", ".join(opens)


def _modes():
    from osgeo import gdal, ogr, osr
    return (gdal.GetUseExceptions(), ogr.GetUseExceptions(), osr.GetUseExceptions())


def _set(flags):
    """Set gdal, ogr and osr (each: GDAL before 3.7 keeps a mode per module). There a module
    turns its exceptions off only while it was the last one turned on, and raises otherwise, so
    all are turned off first, head of that chain first, then the wanted ones on in order."""
    from osgeo import gdal, ogr, osr
    mods = (gdal, ogr, osr)
    for _ in range(len(mods) + 1):
        for m in reversed(mods):
            if m.GetUseExceptions():
                try:
                    m.DontUseExceptions()
                except RuntimeError:
                    pass                        # not the head yet: the next pass
    for m, on in zip(mods, flags):
        if on:
            m.UseExceptions()
    assert _modes() == tuple(int(bool(f)) for f in flags), (flags, _modes())


def _tif(path, z, dx, epsg=26914):
    from osgeo import gdal, osr
    ds = gdal.GetDriverByName("GTiff").Create(path, z.shape[1], z.shape[0], 1, gdal.GDT_Float32)
    assert ds is not None, path
    ds.SetGeoTransform((X0, dx, 0, Y0, 0, -dx))
    if epsg:
        s = osr.SpatialReference()
        s.ImportFromEPSG(epsg)
        ds.SetProjection(s.ExportToWkt())
    ds.GetRasterBand(1).SetNoDataValue(-9999.0)
    ds.GetRasterBand(1).WriteArray(z.astype(np.float32))
    ds = None


def _ground(dx):
    """200 x 200 m falling east, with a road fill 2 m high along x = 100 m (8 m wide)."""
    n = int(round(200.0 / dx))
    xc = (np.arange(n) + 0.5) * dx
    X = np.tile(xc, (n, 1))
    z = 30.0 - 0.02 * X
    return np.maximum(z, 30.0 - 0.02 * 100.0 + 2.0 - np.maximum(np.abs(X - 100.0) - 4.0, 0.0))


def _two_raster_gpkg(path, src):
    """A GeoPackage holding two raster tables (GDAL opens it with no bands, two subdatasets),
    or None when this GDAL has no GeoPackage driver."""
    from osgeo import gdal
    if gdal.GetDriverByName("GPKG") is None:
        return None
    for i, table in enumerate(("elevation", "mask")):
        co = ["RASTER_TABLE=" + table] + (["APPEND_SUBDATASET=YES"] if i else [])
        out = gdal.Translate(path, src, format="GPKG", creationOptions=co)
        assert out is not None, (path, table)
        out = None
    ds = gdal.Open(path)
    assert ds.RasterCount == 0 and len(ds.GetSubDatasets()) == 2, (ds.RasterCount,
                                                                   ds.GetSubDatasets())
    return path


def _expect_runtime_error(fn, args, names, mode):
    try:
        fn(*args)
    except RuntimeError as e:
        assert names in str(e), (fn.__name__, mode, str(e))
    else:
        raise AssertionError("{} {}: no error (mode {})".format(fn.__name__, args[0], mode))
    assert _modes() == mode, (fn.__name__, "on a failure", mode, _modes())


def test_boann_gdal_mode_crest_burn_and_prep_readers_keep_the_mode_and_raise_runtimeerror():
    need_osgeo()
    from osgeo import gdal
    from boann.grid import crest, prep
    before = _modes()
    d = tempfile.mkdtemp(prefix="boann_gdal_mode_")
    gdal.PushErrorHandler("CPLQuietErrorHandler")      # the default mode's failures print
    try:
        _set((1, 1, 1))
        fine, dem = os.path.join(d, "fine.tif"), os.path.join(d, "dem.tif")
        zf = _ground(1.0)
        _tif(fine, zf, 1.0)
        _tif(dem, zf.reshape(20, 10, 20, 10).mean(axis=(1, 3)), 10.0)   # 10 m averages
        road = [(X0 + 100.0, Y0 - 5.0), (X0 + 100.0, Y0 - 195.0)]
        with open(os.path.join(d, "road.geojson"), "w") as f:
            json.dump({"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": {},
                 "geometry": {"type": "LineString", "coordinates": [list(p) for p in road]}}]}, f)
        missing = os.path.join(d, "missing.tif")
        unwritable = os.path.join(d, "no_such_folder", "out.tif")
        bounds, shape = (X0, Y0 - 200.0, X0 + 200.0, Y0), (20, 20)
        nocrs = os.path.join(d, "dem_nocrs.tif")        # a DEM with no coordinate system
        _tif(nocrs, zf.reshape(20, 10, 20, 10).mean(axis=(1, 3)), 10.0, epsg=None)
        gpkg = _two_raster_gpkg(os.path.join(d, "two.gpkg"), dem)    # opens with no bands
        masked = os.path.join(d, "masked", "fine.tif")  # the fine DEM, and a mask sidecar cut short
        os.makedirs(os.path.dirname(masked))
        shutil.copyfile(fine, masked)
        with open(masked + ".msk", "wb") as f:          # a TIFF header and no directory: GDAL
            f.write(b"II*\x00\x08\x00\x00\x00")         # warps without it, and succeeds
        burnt = {}
        for mode in ((0, 0, 0), (1, 1, 1)):
            _set(mode)
            assert _modes() == mode, (mode, _modes())

            assert abs(crest.pixel_size(dem) - 10.0) < 1e-9
            assert _modes() == mode, ("pixel_size", mode, _modes())
            wkt = prep._raster_wkt(dem)
            assert "26914" in wkt or "UTM zone 14N" in wkt, wkt[:80]
            assert _modes() == mode, ("_raster_wkt", mode, _modes())
            z, x0, y0, dx, _w = prep._read_dem(dem)
            assert z.shape == shape and (x0, y0, dx) == (X0, Y0, 10.0)
            assert _modes() == mode, ("_read_dem", mode, _modes())
            fm = crest.fine_max(fine, bounds, shape, wkt)
            assert np.allclose(fm, zf.reshape(20, 10, 20, 10).max(axis=(1, 3)), atol=1e-4)
            assert _modes() == mode, ("fine_max", mode, _modes())
            out = os.path.join(d, "burnt_{}.tif".format(mode[0]))
            st = crest.burn_file(dem, out, [road], fine)
            assert st.get("raised", 0) > 0, st
            assert _modes() == mode, ("burn_file", mode, _modes())
            burnt[mode] = gdal.Open(out).ReadAsArray()
            # gdal.Warp recovers from the broken sidecar: exception mode clears that failure, and
            # the default mode, which leaves it in GDAL's error state, must not stop on it
            out_m = os.path.join(d, "burnt_masked_{}.tif".format(mode[0]))
            assert crest.burn_file(dem, out_m, [road], masked).get("raised", 0) > 0
            assert np.array_equal(gdal.Open(out_m).ReadAsArray(), burnt[mode]), mode
            said, err = [], io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = prep.main(["crest", dem, os.path.join(d, "cli_{}.tif".format(mode[0])),
                                "--lines", os.path.join(d, "road.geojson"), "--fine", fine],
                               say=said.append)
            assert rc == 0, (mode, said, err.getvalue())
            assert _modes() == mode, ("boann prep crest", mode, _modes())

            _expect_runtime_error(crest.pixel_size, (missing,), missing, mode)
            _expect_runtime_error(crest.fine_max, (missing, bounds, shape, wkt), missing, mode)
            _expect_runtime_error(crest.burn_file, (missing, out, [road], fine), missing, mode)
            _expect_runtime_error(crest.burn_file, (dem, out, [road], missing), missing, mode)
            _expect_runtime_error(crest.burn_file, (dem, unwritable, [road], fine), unwritable,
                                  mode)
            _expect_runtime_error(prep._raster_wkt, (missing,), missing, mode)
            _expect_runtime_error(prep._read_dem, (missing,), missing, mode)
            # a target the warp cannot use: RuntimeError naming the fine DEM, not TypeError
            _expect_runtime_error(crest.fine_max, (fine, bounds, shape, ""), fine, mode)
            _expect_runtime_error(crest.fine_max, (fine, bounds, shape, "EPSG:999999"), fine,
                                  mode)
            _expect_runtime_error(crest.burn_file, (nocrs, out, [road], fine), fine, mode)
            if gpkg:                                    # GetRasterBand(1) is None there
                _expect_runtime_error(prep._read_dem, (gpkg,), gpkg, mode)
                _expect_runtime_error(crest.burn_file, (gpkg, out, [road], fine), gpkg, mode)
            said, err = [], io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = prep.main(["crest", missing, os.path.join(d, "x.tif"), "--lines",
                                os.path.join(d, "road.geojson"), "--fine", fine],
                               say=said.append)
            assert rc == 1 and "ERROR:" in err.getvalue() and missing in err.getvalue(), (
                mode, rc, err.getvalue())
            assert _modes() == mode, ("boann prep crest, a missing DEM", mode, _modes())
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = prep.main(["crest", nocrs, os.path.join(d, "x.tif"), "--lines",
                                os.path.join(d, "road.geojson"), "--fine", fine],
                               say=said.append)
            assert rc == 1 and "ERROR:" in err.getvalue() and fine in err.getvalue(), (
                mode, rc, err.getvalue())
            assert _modes() == mode, ("boann prep crest, a DEM with no CRS", mode, _modes())
        assert np.array_equal(burnt[(0, 0, 0)], burnt[(1, 1, 1)])   # the same burn either way
    finally:
        shutil.rmtree(d, ignore_errors=True)
        gdal.PopErrorHandler()
        _set(before)


def test_boann_gdal_mode_delta_log_raster_export_raises_in_both_modes():
    need_osgeo()
    from osgeo import gdal
    from boann.grid import delta_log
    before = _modes()
    d = tempfile.mkdtemp(prefix="boann_gdal_mode_")
    gdal.PushErrorHandler("CPLQuietErrorHandler")
    try:
        for mode in ((0, 0, 0), (1, 1, 1)):
            _set(mode)
            log = delta_log.DeltaLog(run_id="GDAL-MODE")
            ok = os.path.join(d, "edit_{}.tif".format(mode[0]))
            assert log.export_edit_class_raster(np.ones((2, 2), np.int16), ok,
                                                (0, 1, 0, 0, 0, -1)) is True
            assert gdal.Open(ok).ReadAsArray().sum() == 4
            import pathlib                      # a path-like path (GDAL before 3.8 takes str)
            assert log.export_edit_class_raster(np.ones((2, 2), np.int16), pathlib.Path(ok),
                                                (0, 1, 0, 0, 0, -1)) is True
            bad = os.path.join(d, "no_such_folder", "edit.tif")
            _expect_runtime_error(
                lambda p: log.export_edit_class_raster(np.ones((2, 2), np.int16), p,
                                                       (0, 1, 0, 0, 0, -1)),
                (bad,), bad, mode)
            assert _modes() == mode
    finally:
        shutil.rmtree(d, ignore_errors=True)
        gdal.PopErrorHandler()
        _set(before)


def _shapefile(folder, polys, epsg=26914, prj=True, local=False):
    """buildings.shp in `folder`: one polygon a (x0, y0, x1, y1) box, in EPSG `epsg`, or a local
    (site) system, or with no .prj."""
    from osgeo import ogr, osr
    os.makedirs(folder)
    s = None
    if local:
        s = osr.SpatialReference()
        s.ImportFromWkt('LOCAL_CS["site",UNIT["metre",1],AXIS["X",EAST],AXIS["Y",NORTH]]')
    elif prj:
        s = osr.SpatialReference()
        s.ImportFromEPSG(epsg)
    p = os.path.join(folder, "buildings.shp")
    ds = ogr.GetDriverByName("ESRI Shapefile").CreateDataSource(p)
    lyr = ds.CreateLayer("buildings", s, ogr.wkbPolygon)
    for a, b, c, e in polys:
        f = ogr.Feature(lyr.GetLayerDefn())
        f.SetGeometry(ogr.CreateGeometryFromWkt(
            "POLYGON(({0} {1},{2} {1},{2} {3},{0} {3},{0} {1}))".format(a, b, c, e)))
        lyr.CreateFeature(f)
    ds = None
    if not prj and os.path.exists(p[:-4] + ".prj"):
        os.remove(p[:-4] + ".prj")
    return p


def test_boann_gdal_mode_conditioner_raises_runtimeerror_in_both_modes():
    """grid/condition.py: its DEM reader and writer, and its keep-out mask, keep the mode and
    give the same mask in both. A missing, band-less or cut-short DEM, an unwritable output, and
    a keep-out layer that is cut short (in the default mode GDAL 3.8 read 1 of a shapefile's 10
    footprints, printed an error and went on), holds a point at 0, 0 (outside UTM 14N's area) or
    a footprint whose ring is not closed (GEOS refuses it; the default mode went on there too),
    is in a local system, has a coordinate system when the DEM has none, or fails to burn: each
    raises RuntimeError naming the file or layer. A layer with no coordinate system is taken to be
    in the DEM's, now also on a DEM with none in exception mode (it raised there). Curved and
    triangulated footprints burn as their polygons (GDAL's rasterizer leaves them out)."""
    need_osgeo()
    import pathlib
    from osgeo import gdal, ogr, osr
    from boann.grid import condition as C
    before = _modes()
    d = tempfile.mkdtemp(prefix="boann_gdal_mode_")
    gdal.PushErrorHandler("CPLQuietErrorHandler")
    real_burn = gdal.RasterizeLayer
    try:
        _set((1, 1, 1))
        z = _ground(10.0)
        dem, nocrs = os.path.join(d, "dem.tif"), os.path.join(d, "dem_nocrs.tif")
        _tif(dem, z, 10.0)
        _tif(nocrs, z, 10.0, epsg=None)
        gpkg = _two_raster_gpkg(os.path.join(d, "two.gpkg"), dem)
        missing = os.path.join(d, "missing.tif")
        unwritable = os.path.join(d, "no_such_folder", "out.tif")
        rough, cut_dem = os.path.join(d, "rough.tif"), os.path.join(d, "dem_cut.tif")
        _tif(rough, np.random.default_rng(3).uniform(200.0, 300.0, (400, 400)), 10.0)
        assert gdal.Translate(cut_dem, rough, creationOptions=["COMPRESS=DEFLATE",
                                                                "TILED=YES"]) is not None
        with open(cut_dem, "r+b") as f:                 # opens, and its tiles do not all read
            f.truncate(os.path.getsize(cut_dem) * 6 // 10)
        lot = (X0 + 50.0, Y0 - 60.0, X0 + 70.0, Y0 - 40.0)           # a 20 m footprint
        ten = [(X0 + 15.0 * i, Y0 - 30.0, X0 + 15.0 * i + 10.0, Y0 - 20.0) for i in range(10)]
        good = _shapefile(os.path.join(d, "good"), [lot])
        lots = [(lot[0] + dx, lot[1], lot[2] + dx, lot[3]) for dx in (0.0, 50.0, 100.0)]
        flat = _shapefile(os.path.join(d, "flat"), lots)        # the lots as plain polygons
        noprj = _shapefile(os.path.join(d, "noprj"), [lot], prj=False)
        local = _shapefile(os.path.join(d, "local"), [lot], local=True)
        whole = _shapefile(os.path.join(d, "whole"), ten)
        cut = os.path.join(d, "cut")
        os.makedirs(cut)
        for ext in (".shp", ".shx", ".dbf", ".prj"):
            with open(whole[:-4] + ext, "rb") as f:
                data = f.read()
            with open(os.path.join(cut, "buildings" + ext), "wb") as f:
                f.write(data[:300] if ext == ".shp" else data)     # 1 of 10 records whole
        cut = os.path.join(cut, "buildings.shp")
        null_island = os.path.join(d, "e911_points.geojson")
        with open(null_island, "w") as f:
            json.dump({"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": {}, "geometry": {"type": "Point",
                                                                   "coordinates": [0.0, 0.0]}}]}, f)
        open_ring = os.path.join(d, "buildings_open.geojson")
        ring = [[lot[0], lot[1]], [lot[2], lot[1]], [lot[2], lot[3]], [lot[0], lot[3]]]  # not closed
        with open(open_ring, "w") as f:
            json.dump({"type": "FeatureCollection", "crs": {"type": "name", "properties": {
                "name": "urn:ogc:def:crs:EPSG::26914"}}, "features": [{
                    "type": "Feature", "properties": {},
                    "geometry": {"type": "Polygon", "coordinates": [ring]}}]}, f)
        curves = None              # three lots: a curve polygon, a multisurface and a TIN
        if ogr.GetDriverByName("GPKG") is not None:
            curves = os.path.join(d, "town_limits.gpkg")
            s = osr.SpatialReference()
            s.ImportFromEPSG(26914)
            ds = ogr.GetDriverByName("GPKG").CreateDataSource(curves)
            lyr = ds.CreateLayer("town_limits", s, ogr.wkbUnknown)
            box = "({0} {1},{2} {1},{2} {3},{0} {3},{0} {1})"
            tin = "TIN((({0} {1},{2} {1},{2} {3},{0} {1})),(({0} {1},{2} {3},{0} {3},{0} {1})))"
            for w in ("CURVEPOLYGON(COMPOUNDCURVE({}))".format(box.format(*lots[0])),
                      "MULTISURFACE(({}))".format(box.format(*lots[1])), tin.format(*lots[2])):
                f = ogr.Feature(lyr.GetLayerDefn())
                f.SetGeometry(ogr.CreateGeometryFromWkt(w))
                lyr.CreateFeature(f)
            ds = None
        masks = {}
        for mode in ((0, 0, 0), (1, 1, 1)):
            _set(mode)
            a, gt, wkt = C._read_raster(dem)
            assert a.shape == (20, 20) and gt[0] == X0 and "UTM zone 14N" in wkt, (gt, wkt[:60])
            out = pathlib.Path(d, "written_{}.tif".format(mode[0]))      # path-like
            assert C._write_geotiff(out, a, gt, wkt) == out
            assert np.array_equal(C._read_raster(str(out))[0], a)
            m, n, per = C.keepout_mask(a.shape, gt, wkt, [good, whole])
            assert n == 11 and per == {good: 1, whole: 10} and m[4:7, 4:8].all(), (n, per)
            masks[mode] = m
            if curves:
                for buf in (0.0, 25.0):
                    mc, nc, _p = C.keepout_mask(a.shape, gt, wkt, [curves], buffer_m=buf)
                    mg, _n, _p = C.keepout_mask(a.shape, gt, wkt, [flat], buffer_m=buf)
                    near = mg.copy()                # the lots' cells, and one more around them
                    for i in (-1, 1):
                        near |= np.roll(mg, i, 0) | np.roll(mg, i, 1)
                    near |= np.roll(near, 1, 0) | np.roll(near, -1, 0)
                    assert nc == 3 and (mc >= mg).all() and not (mc & ~near).any(), (
                        mode, buf, nc, int(mc.sum()), int(mg.sum()))
            _a, gt0, wkt0 = C._read_raster(nocrs)
            assert wkt0 == ""
            m0, n0, _p = C.keepout_mask(a.shape, gt0, wkt0, [noprj], buffer_m=0.0)
            assert n0 == 1 and m0[4:6, 5:7].all() and m0.sum() <= 16, (n0, int(m0.sum()))
            assert _modes() == mode, ("the conditioner", mode, _modes())

            _expect_runtime_error(C._read_raster, (missing,), missing, mode)
            _expect_runtime_error(C._read_raster, (cut_dem,), cut_dem, mode)
            if gpkg:
                _expect_runtime_error(C._read_raster, (gpkg,), gpkg, mode)
            _expect_runtime_error(C._write_geotiff, (unwritable, a, gt, wkt), unwritable, mode)
            for layer, dem_wkt in ((cut, wkt), (null_island, wkt), (open_ring, wkt), (local, wkt),
                                   (good, wkt0)):
                _expect_runtime_error(lambda p, w: C.keepout_mask(a.shape, gt, w, [p]),
                                      (layer, dem_wkt), layer, mode)
            gdal.RasterizeLayer = lambda ds, bands, lyr, **kw: real_burn(ds, [2], lyr, **kw)
            try:                                # a band the mask has not: a GDAL failure
                _expect_runtime_error(lambda p: C.keepout_mask(a.shape, gt, wkt, [p]), (good,),
                                      good, mode)
            finally:
                gdal.RasterizeLayer = real_burn
        assert np.array_equal(masks[(0, 0, 0)], masks[(1, 1, 1)])
    finally:
        gdal.RasterizeLayer = real_burn
        shutil.rmtree(d, ignore_errors=True)
        gdal.PopErrorHandler()
        _set(before)


class _Written(object):
    """Stands for a dataset that was written to: Close gives `result` (GDAL 3.8+), or raises it."""
    def __init__(self, result):
        self.result = result

    def Close(self):
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


class _WrittenOld(object):
    """A dataset on GDAL before 3.8 (no Close): FlushCache reports a failure in GDAL's error
    state, as a failed write does."""
    def FlushCache(self):
        from osgeo import gdal
        gdal.Error(gdal.CE_Failure, gdal.CPLE_FileIO, "No space left on device")


def test_boann_gdal_mode_a_failed_final_flush_raises_in_both_modes():
    need_osgeo()
    from osgeo import gdal
    from boann.grid import gdalsafe as GS
    before = _modes()
    gdal.PushErrorHandler("CPLQuietErrorHandler")
    try:
        for mode in ((0, 0, 0), (1, 1, 1)):
            _set(mode)
            GS.close(_Written(0), "writing ok.tif")                   # CE_None: no error
            for ds in (_Written(3), _Written(RuntimeError("No space left on device")),
                       _WrittenOld()):
                try:
                    GS.close(ds, "writing full.tif")
                except RuntimeError as e:
                    assert str(e).startswith("writing full.tif failed"), (mode, str(e))
                else:
                    raise AssertionError("{}: a failed close passed (mode {})".format(
                        type(ds).__name__, mode))
            assert _modes() == mode
    finally:
        gdal.ErrorReset()
        gdal.PopErrorHandler()
        _set(before)


def _repo_root():
    import boann
    return os.path.dirname(os.path.dirname(os.path.abspath(boann.__file__)))


def _prep_case(d):
    """`boann prep crest` arguments for a road fill burnt into a 10 m DEM from a 1 m one."""
    fine, dem = os.path.join(d, "fine.tif"), os.path.join(d, "dem.tif")
    zf = _ground(1.0)
    _tif(fine, zf, 1.0)
    _tif(dem, zf.reshape(20, 10, 20, 10).mean(axis=(1, 3)), 10.0)
    road = os.path.join(d, "road.geojson")
    with open(road, "w") as f:
        json.dump({"type": "Feature", "properties": {}, "geometry": {
            "type": "LineString", "coordinates": [[X0 + 100.0, Y0 - 5.0],
                                                  [X0 + 100.0, Y0 - 195.0]]}}, f)
    return ["crest", dem, os.path.join(d, "out.tif"), "--lines", road, "--fine", fine]


def test_boann_gdal_mode_boann_prep_sets_no_mode_and_gives_no_gdal_warning():
    """In a fresh process (no mode chosen), `boann prep crest` runs with GDAL's FutureWarning
    about the unchosen mode made an error (GDAL 3.7+ gives it on the first open), and leaves the
    mode unchosen."""
    need_osgeo()
    import subprocess
    import sys
    from osgeo import gdal
    before = _modes()
    d = tempfile.mkdtemp(prefix="boann_gdal_mode_")
    try:
        _set((1, 1, 1))
        args = _prep_case(d)
        code = ("import sys\n"
                "from osgeo import gdal\n"
                "from boann.grid import prep\n"
                "rc = prep.main(sys.argv[1:], say=lambda s: None)\n"
                "print('mode after', gdal.GetUseExceptions())\n"
                "sys.exit(rc)\n")
        r = subprocess.run([sys.executable, "-W", "error:Neither:FutureWarning", "-c", code] + args,
                           cwd=_repo_root(), capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, (r.returncode, r.stdout[-500:], r.stderr[-2000:])
        assert "mode after 0" in r.stdout, r.stdout
        assert "UseExceptions" not in r.stderr, r.stderr[-2000:]      # not even shown
        assert os.path.isfile(args[2])
    finally:
        shutil.rmtree(d, ignore_errors=True)
        _set(before)
        gdal.ErrorReset()


def test_boann_gdal_mode_boann_prep_leaves_gdals_warning_to_its_host():
    """GDAL gives its FutureWarning about the unchosen mode once per process. `boann prep`
    hides it while it runs, and a host that calls prep.main and then opens a file itself still
    gets it, as a host that never called it does."""
    need_osgeo()
    import subprocess
    import sys
    from osgeo import gdal
    before = _modes()
    d = tempfile.mkdtemp(prefix="boann_gdal_mode_")
    try:
        _set((1, 1, 1))
        args = _prep_case(d)
        code = ("import sys, warnings\n"
                "from osgeo import gdal\n"
                "if sys.argv[1] == 'prep':\n"
                "    from boann.grid import prep\n"
                "    assert prep.main(sys.argv[3:], say=lambda s: None) == 0\n"
                "with warnings.catch_warnings(record=True) as w:\n"
                "    warnings.simplefilter('always')\n"
                "    assert gdal.Open(sys.argv[2]) is not None\n"
                "print('host warned', any('UseExceptions' in str(x.message) for x in w))\n"
                "print('mode', gdal.GetUseExceptions())\n")
        seen = {}
        for how in ("control", "prep"):
            r = subprocess.run([sys.executable, "-c", code, how, args[1]] + args,
                               cwd=_repo_root(), capture_output=True, text=True, timeout=600)
            assert r.returncode == 0, (how, r.returncode, r.stdout[-500:], r.stderr[-2000:])
            assert "mode 0" in r.stdout, (how, r.stdout)
            seen[how] = [ln for ln in r.stdout.splitlines() if ln.startswith("host warned")]
        # GDAL 3.7+ warns the control; older GDAL warns neither
        assert seen["prep"] == seen["control"], seen
        if int(gdal.VersionInfo("VERSION_NUM")) >= 3070000:
            assert seen["control"] == ["host warned True"], seen
    finally:
        shutil.rmtree(d, ignore_errors=True)
        _set(before)
        gdal.ErrorReset()


_FULL_DISK = r"""
import gc, os, resource, sys
from osgeo import gdal, ogr, osr
mode, d, dem = int(sys.argv[1]), sys.argv[2], sys.argv[3]
for m in (gdal, ogr, osr):
    (m.UseExceptions if mode else m.DontUseExceptions)()
gdal.PushErrorHandler("CPLQuietErrorHandler")
if os.path.isdir("/proc/self/fd"):          # Windows' rule: a file open in GDAL cannot be removed
    def _open_on(path):
        fds = []
        for fd in os.listdir("/proc/self/fd"):
            try:
                fds.append(os.readlink("/proc/self/fd/" + fd))
            except OSError:
                pass
        return os.path.abspath(path) in fds
    _remove = os.remove
    def _windows_remove(path):
        if _open_on(path):
            raise PermissionError(13, "in use (Windows)", path)
        _remove(path)
    os.remove = _windows_remove
import numpy as np
from boann.grid import condition, crest, delta_log
a = (np.arange(400 * 400, dtype=np.int64).reshape(400, 400) * 7919 % 32000).astype(np.int16)
log = delta_log.DeltaLog(run_id="FULL-DISK")
z, gt, wkt = condition._read_raster(dem)
writers = (("export", lambda p: log.export_edit_class_raster(a, p, (0, 1, 0, 0, 0, -1))),
           ("burn", lambda p: crest.burn_file(dem, p, [], "unused")),
           ("condition", lambda p: condition._write_geotiff(p, z, gt, wkt)))
soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
for name, write in writers:
    full = os.path.join(d, name + "_full.tif")
    write(full)
    size = os.path.getsize(full)
    for lim in (size // 10, size // 2, size - 4096, size - 1):
        p = os.path.join(d, "{}_{}.tif".format(name, lim))
        resource.setrlimit(resource.RLIMIT_FSIZE, (lim, hard))
        try:
            print(name, lim, "returned", write(p))
        except RuntimeError as e:
            print(name, lim, "raised", str(e).startswith("writing {} failed".format(p)), str(e)[-60:])
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
        gc.collect()
        print(name, lim, "mode", gdal.GetUseExceptions(), ogr.GetUseExceptions(), osr.GetUseExceptions())
        write(p)                    # once there is room, over the file the full disk cut short
        print(name, lim, "rewritten", os.path.getsize(p) == size)
print("alive")
"""


def test_boann_gdal_mode_a_full_disk_raises_and_the_process_lives_on():
    """A disk that fills while BoannGrid writes a GeoTIFF (the edit-class export, the crest burn,
    the conditioned DEM), early, in the final flush, or in a last tile GDAL does not report (GDAL
    3.8: the file is read back): RuntimeError "writing <file> failed" in both modes, the mode
    unchanged, no second error printed as Python drops the dataset, and no crash (GDAL 3.8 to
    3.10 freed a dataset twice
    when its Close raised). Then, with room again, the same write over the file cut short works
    (GDAL 3.8's Create raised there in exception mode, and in the default mode gave a dataset and
    an error, which must be closed before the file is removed: where /proc/self/fd shows open
    files, removing an open one fails here, as it does on Windows). A file-size limit stands for
    the full disk (POSIX). Without Dataset.Close (GDAL before 3.8) only the process's survival, the mode
    and the rewrite are checked; the raise and the no-second-error checks need 3.8+."""
    need_osgeo()
    try:
        import resource  # noqa: F401
    except ImportError:
        raise Skip("no file-size limit (resource) on this platform")
    import subprocess
    import sys
    from osgeo import gdal
    before = _modes()
    d = tempfile.mkdtemp(prefix="boann_gdal_mode_")
    try:
        _set((1, 1, 1))
        dem = os.path.join(d, "dem.tif")
        _tif(dem, np.random.default_rng(7).uniform(200.0, 300.0, (400, 400)), 10.0)
        for mode in (0, 1):
            here = os.path.join(d, "mode{}".format(mode))
            os.mkdir(here)
            r = subprocess.run([sys.executable, "-c", _FULL_DISK, str(mode), here, dem],
                               cwd=_repo_root(), capture_output=True, text=True, timeout=600)
            where = "mode {}: rc {}\n{}\n{}".format(mode, r.returncode, r.stdout[-1500:],
                                                   r.stderr[-1500:])
            assert r.returncode == 0, where                         # -11: a crash
            assert r.stdout.rstrip().endswith("alive"), where
            lines = r.stdout.splitlines()
            modes = [ln.split(" mode ")[1] for ln in lines if " mode " in ln]
            assert modes == [" ".join([str(mode)] * 3)] * 12, where
            assert [ln.split()[-1] for ln in lines if " rewritten " in ln] == ["True"] * 12, where
            if hasattr(gdal.Dataset, "Close"):
                outcome = [ln.split()[:4] for ln in lines if " raised " in ln or " returned " in ln]
                assert len(outcome) == 12 and all(o[2:] == ["raised", "True"] for o in outcome), where
                assert "Exception ignored" not in r.stderr, where
    finally:
        shutil.rmtree(d, ignore_errors=True)
        _set(before)
        gdal.ErrorReset()
