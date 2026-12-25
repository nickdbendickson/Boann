"""Regression tests for four findings of the 2026-12-24 review, on what Boann writes and conditions.

- downscale (#5): pixels of the fine DEM outside the coarse grid are no data, not the edge cell's level;
  those inside come out as if the DEM ended at the coarse grid's edge.
- tracker (#10): the water surface in _points.csv and _results.nc stands on the bed as an in-terrain
  breach has cut it, in real runs of ACC, FV1, FV2 and DG2, also on a GPU with copied grids.
- condition freeze (#11): a freeze raster that is offset from the DEM, or in another coordinate system,
  is refused; one a rounded header number off, or in the same system under another name, is not.
- condition units (#12): a DEM in feet gives the carves, refusals and margins of the same ground in
  metres, and is written back in feet; one in degrees is refused; one in metres is untouched."""
import contextlib
import io
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import cli
from boann.hydro import downscale as ds
from boann.hydro.cases import read_asc, write_asc
from boann.hydro.deckio import NODATA
from common import Skip, need_cpu_build, need_osgeo

FT = 0.3048


# --- #5: downscale ---------------------------------------------------------------------------

def _coarse_and_fine():
    """A 6 x 8 coarse surface of 30 m cells, half of them dry, inside a rough fine DEM of 10 m pixels
    that runs 12 pixels past it on every side."""
    rng = np.random.default_rng(5)
    w = 100.0 + rng.uniform(0.0, 2.0, (6, 8))
    w[rng.uniform(size=w.shape) < 0.5] = np.nan
    w[0, 0] = w[5, 7] = 101.0                    # wet corners: their level ran off the grid
    z = 100.0 + rng.uniform(-2.0, 3.0, (6 * 3 + 24, 8 * 3 + 24))
    return w, z


def test_boann_downscale_gives_no_level_outside_the_coarse_grid():
    w, z = _coarse_and_fine()
    inside = np.zeros(z.shape, bool)
    inside[12:-12, 12:-12] = True
    for method in ds.METHODS:
        kw = dict(xll_c=1000.0, ytop_c=2000.0, dxc=30.0, dxf=10.0, method=method, grow_cells=3.0)
        h, wse, _i = ds.downscale(w, z, xll_f=880.0, ytop_f=2120.0, **kw)
        assert not np.isfinite(wse[~inside]).any() and not h[~inside].any(), (
            "{}: {} pixels outside the coarse grid were given water".format(
                method, int((h[~inside] > 0).sum())))
        # inside: what the DEM cut at the coarse grid's edge gives, to the bit
        hc, wc, _i = ds.downscale(w, z[12:-12, 12:-12], xll_f=1000.0, ytop_f=2000.0, **kw)
        assert np.array_equal(h[12:-12, 12:-12], hc) and hc.max() > 0.1, method
        assert np.array_equal(wse[12:-12, 12:-12], wc, equal_nan=True), method


def test_boann_downscale_keeps_the_rim_half_cell():
    """The outer half of the edge cells lies past the outermost centres and has their level."""
    lev = ds.bilinear(np.array([[2.0, 4.0]]), 0.0, 4.0, 4.0, (6, 10), -1.0, 5.0, 1.0)
    row = [np.nan, 2.0, 2.0, 2.25, 2.75, 3.25, 3.75, 4.0, 4.0, np.nan]
    want = np.full((6, 10), np.nan)
    want[1:5] = row
    assert np.array_equal(lev, want, equal_nan=True), lev


def test_boann_downscale_command_writes_no_data_outside_and_says_so():
    d = tempfile.mkdtemp(prefix="boann_ds_out_")
    try:
        p = lambda n: os.path.join(d, n)                                         # noqa: E731
        write_asc(p("wse.asc"), np.full((3, 3), 5.0), 0.0, 0.0, 30.0)
        write_asc(p("dem.asc"), np.full((9, 21), 1.0), 0.0, 0.0, 10.0)           # 120 m past it
        for method in ds.METHODS:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                assert ds.main([p("wse.asc"), p("dem.asc"), p("h.asc"), "--method", method,
                                "--wse-out", p("w.asc")]) == 0
            h, w = read_asc(p("h.asc")), read_asc(p("w.asc"))
            assert np.all(h[:, :9] == 4.0) and np.all(w[:, :9] == 5.0), method
            assert np.all(h[:, 9:] == NODATA) and np.all(w[:, 9:] == NODATA), (method, h[0])
            assert "108 pixels" in out.getvalue() and "outside" in out.getvalue(), out.getvalue()
        write_asc(p("far.asc"), np.full((9, 9), 1.0), 5000.0, 0.0, 10.0)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            assert ds.main([p("wse.asc"), p("far.asc"), p("no.asc")]) == 1
        assert "does not lie on the coarse grid" in err.getvalue() and not os.path.exists(p("no.asc"))
    finally:
        shutil.rmtree(d, ignore_errors=True)


# --- #10: the bed under the sampled water surface ----------------------------------------------

def _breach_run(solver, backend):
    """A pool behind a 2 m ridge that is cut to the ground in 20 s; the ridge's middle is a gauge."""
    from test_boann_terrain_breach import _ridge_deck, _spec, _write_breach
    d = tempfile.mkdtemp(prefix="boann_trk_bed_")
    try:
        z, cells, pool = _ridge_deck(d, sim_s=90.0, h0=1.5)
        par = _write_breach(d, _spec(cells), pool)
        with open(os.path.join(d, "pts.csv"), "w") as f:
            f.write("crest,85,55\npool,55,55\n")                 # cells (6, 8) and (6, 5)
        with open(par, "a") as f:
            f.write("pointfile pts.csv\nsampleint 5\nncint 5\n")
        cli.run(par, solver=solver, backend=backend, quiet=True, products="csv,nc")
        r = os.path.join(d, "results")
        pt = np.genfromtxt(os.path.join(r, "run_points.csv"), delimiter=",", names=True)
        bed = read_asc(os.path.join(r, "run.bed"))
        with open(os.path.join(r, "run_results.nc"), "rb") as f:
            nc = f.read()
        return z, pt, bed, nc
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _bed_under(solver, backend):
    z, pt, bed, nc = _breach_run(solver, backend)
    who = (solver, backend)
    assert z[6, 8] == 12.0 and abs(bed[6, 8] - 10.0) < 1e-3, who
    wet = np.isfinite(pt["crest_wse_m"])
    assert wet.sum() >= 5 and pt["crest_depth_m"][-1] > 0.1, (who, pt["crest_depth_m"])
    under = (pt["crest_wse_m"] - pt["crest_depth_m"])
    late = wet & (pt["time_s"] > 21.0)                      # the notch is done at 20 s
    assert late.sum() >= 4 and np.abs(under[late] - 10.0).max() < 2e-3, (
        "{}: the water surface at the cut crest stands on a bed of {:.3f} m, and it is 10 m".format(
            who, under[late][np.abs(under[late] - 10.0).argmax()]))
    # downstream of a pool that never held 12 m the surface cannot be over it
    assert np.nanmax(pt["crest_wse_m"]) < 11.6, (who, np.nanmax(pt["crest_wse_m"]))
    ok = np.isfinite(pt["pool_wse_m"])
    assert np.abs((pt["pool_wse_m"] - pt["pool_depth_m"])[ok] - 10.0).max() < 2e-3, who
    try:
        from scipy.io import netcdf_file
    except Exception:                                                        # noqa: BLE001
        return
    with netcdf_file(io.BytesIO(nc), "r", mmap=False) as f:
        t = f.variables["time"][:].copy()
        h = f.variables["depth"][:].astype(np.float64)
        w = f.variables["wse"][:].astype(np.float64)
        n = 0
        for k in np.flatnonzero(t * (3600.0 if t.max() < 1.0 else 1.0) > 21.0):
            m = (h[k] > 0.01) & (w[k] > -9000.0)
            n += int(m[:, 8].sum())
            assert np.abs(w[k] - h[k] - bed)[m].max() < 2e-3, (who, float(t[k]))
        assert n >= 20, (who, n)
        m0 = (h[0] > 0.01)
        assert m0.any() and np.abs(w[0] - h[0] - z)[m0].max() < 2e-3, who


def test_boann_sampled_water_surface_stands_on_the_breached_bed():
    need_cpu_build()
    for solver, backend in (("acc", "cpu"), ("acc", "cpu32"), ("fv", "cpu"), ("fv2", "cpu"),
                            ("dg2", "cpu")):
        _bed_under(solver, backend)


def test_boann_sampled_water_surface_stands_on_the_breached_bed_through_opencl():
    from test_boann_acc9 import _need_opencl
    from test_boann_terrain_breach import _env
    need_cpu_build()
    _need_opencl()
    for zero_copy in ("0", None):
        with _env(DAMSAFETY_MF_CL_ZEROCOPY=zero_copy):
            for solver in ("acc", "fv", "fv2", "dg2"):
                _bed_under(solver, "opencl")


def test_boann_breached_bed_samples_send_no_grid_to_the_gpu():
    """Looking the bed up in the engine's arrays would copy it back up before the next batch on a GPU
    with its own memory: the samples read the host's copy instead."""
    from boann.hydro import acc9_backend as ab
    from boann.hydro import tracker as tk
    need_cpu_build()
    seen, real_make, real_sample = [], ab.make, tk.Tracker.sample

    class Spy(dict):
        def __getitem__(self, k):
            seen.append(k)
            return dict.__getitem__(self, k)

    def make(*a, **k):
        bk = real_make(*a, **k)
        inner, alloc = bk.inner, bk.inner.allocate
        inner.allocate = lambda lay: _spied(inner, alloc(lay))
        return bk

    def _spied(inner, arrays):
        inner.arrays = Spy(arrays)
        return inner.arrays

    def sample(self, t, *a, **k):
        # the engine looks up what a sample takes just before it: h, qx and qy
        assert sorted(seen[-3:]) == ["h", "qx", "qy"], seen[-6:]
        return real_sample(self, t, *a, **k)
    try:
        ab.make, tk.Tracker.sample = make, sample
        _bed_under("acc", "cpu")
    finally:
        ab.make, tk.Tracker.sample = real_make, real_sample
    assert "z" in seen and seen.count("h") > 5


# --- #11 and #12: the terrain conditioner -------------------------------------------------------

NY, NX, DX = 41, 80, 10.0                       # metres
X0, Y0 = 600000.0, 5200000.0                    # UTM 14N
FX0, FY0 = 2000000.0, 400000.0                  # North Dakota South, feet
ROAD = 60


def _valley(fill=4.0):
    """A V valley falling 0.5 % east with a road fill `fill` m high over its channel at column 60: the
    channel ponds behind it, long and thin, and the conditioner carves the fill."""
    r, c = np.mgrid[0:NY, 0:NX].astype(float)
    z = 300.0 - 0.005 * DX * c + 0.1 * DX * np.abs(r - NY // 2)
    bank = 300.0 - 0.005 * DX * ROAD + fill
    z[:, ROAD] = np.maximum(z[:, ROAD], bank)
    return z


def _tif(path, a, gt, epsg, unit=None):
    from osgeo import gdal, osr
    t = gdal.GetDriverByName("GTiff").Create(path, a.shape[1], a.shape[0], 1, gdal.GDT_Float32)
    t.SetGeoTransform(gt)
    if epsg:
        s = osr.SpatialReference()
        s.SetFromUserInput(epsg if isinstance(epsg, str) else "EPSG:{}".format(epsg))
        t.SetProjection(s.ExportToWkt())
    b = t.GetRasterBand(1)
    b.SetNoDataValue(-9999.0)
    if unit:
        b.SetUnitType(unit)
    b.WriteArray(a.astype(np.float32))
    b = t = None
    return path


def _read(path):
    from osgeo import gdal
    t = gdal.Open(path)
    return t.GetRasterBand(1).ReadAsArray()


def _points(path, xy, epsg):
    with open(path, "w") as f:
        json.dump({"type": "FeatureCollection", "crs": {"type": "name", "properties": {
            "name": "urn:ogc:def:crs:EPSG::{}".format(epsg)}}, "features": [
                {"type": "Feature", "properties": {},
                 "geometry": {"type": "Point", "coordinates": list(xy)}}]}, f)
    return path


@contextlib.contextmanager
def _folder():
    need_osgeo()
    d = tempfile.mkdtemp(prefix="boann_cond_")
    try:
        yield lambda n: os.path.join(d, n)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _refused(what, fn, *a, **k):
    try:
        fn(*a, **k)
    except ValueError as e:
        for w in what:
            assert w in str(e), (w, str(e))
        return str(e)
    raise AssertionError("not refused: {}".format(what))


GT = (X0, DX, 0.0, Y0, 0.0, -DX)


def test_boann_condition_refuses_a_freeze_raster_off_the_dem_grid():
    """The mask is read by row and column: shifted, it froze other ground, and the crest was cut."""
    from boann.grid import condition as C
    with _folder() as p:
        z = _valley()
        dem = _tif(p("dem.tif"), z, GT, 26914)
        crest = np.zeros((NY, NX))
        crest[:, ROAD] = 1.0
        run = lambda f, **k: C.condition_file(dem, p("out.tif"), freeze_path=f,    # noqa: E731
                                              backend="cpu", **k)
        assert C.condition_file(dem, p("free.tif"), backend="cpu")["carved"] == 1
        bad = {"shifted": (crest, (X0 + 5 * DX, DX, 0.0, Y0, 0.0, -DX), 26914, "cells"),
               "half_a_cell": (crest, (X0, DX, 0.0, Y0 + DX / 2, 0.0, -DX), 26914, "cells"),
               "coarser": (crest, (X0, 2 * DX, 0.0, Y0, 0.0, -2 * DX), 26914, "cells"),
               "upside_down": (crest, (X0, DX, 0.0, Y0 - NY * DX, 0.0, DX), 26914, "cells"),
               "no_place": (crest, (0.0, 1.0, 0.0, 0.0, 0.0, 1.0), None, "cells"),
               "zone_13": (crest, GT, 26913, "another coordinate system"),
               "feet": (crest, GT, 2265, "another coordinate system"),
               "nad27": (crest, GT, 26714, "another coordinate system"),
               "smaller": (crest[:-1], GT, 26914, "is (40, 80) cells")}
        for name, (a, gt, epsg, why) in bad.items():
            _refused((name + ".tif", why), run, _tif(p(name + ".tif"), a, gt, epsg),
                     acknowledge="a test")
            assert not os.path.exists(p("out.tif")), name
        ok = {"same": (crest, GT, 26914),
              "rounded": (crest, (X0 + 0.4, DX + 1e-6, 0.0, Y0 - 0.4, 0.0, -DX), 26914),
              "nocrs": (crest, GT, None),
              "wgs84": (crest, GT, 32614)}                # NAD83 to GDAL, a hair apart
        for name, (a, gt, epsg) in ok.items():
            lines = []
            info = run(_tif(p(name + ".tif"), a, gt, epsg), acknowledge="a test", log=lines.append)
            assert info["refused_freeze"] == 1 and info["carved"] == 0, (name, info)
            assert np.array_equal(_read(p("out.tif")), z.astype(np.float32)), name
            assert any("no coordinate system" in s for s in lines) == (name == "nocrs"), (name, lines)


def test_boann_condition_limits_are_metres_on_a_dem_in_feet():
    """The same ground in metres and in feet (State Plane), with a fill 4 m high (13 ft, under the
    6 m cap) and with one 8 m high (over it), and with a house 15 m from the carve (49 ft, inside
    the 25 m margin): the same carves, refusals and counts. In feet the cap was 6 ft and the margin
    25 ft, so a sound carve was refused and one through a house lot was not."""
    from boann.grid import condition as C
    fgt = (FX0, DX / FT, 0.0, FY0, 0.0, -DX / FT)
    house = ((ROAD + 0.5) * DX, (NY // 2 + 0.5) * DX + 15.0)         # m east and south of the corner
    with _folder() as p:
        layers = (_points(p("e911_m.geojson"), (X0 + house[0], Y0 - house[1]), 26914),
                  _points(p("e911_ft.geojson"), (FX0 + house[0] / FT, FY0 - house[1] / FT), 2265))
        for fill, keep, want in ((4.0, False, "carved"), (8.0, False, "refused_max_cut"),
                                 (4.0, True, "refused_keepout")):
            z = _valley(fill)
            m = _tif(p("m.tif"), z, GT, 26914)
            f = _tif(p("f.tif"), z / FT, fgt, 2265)
            got, lines = [], []
            for dem, out, lay in ((m, "mo.tif", layers[0]), (f, "fo.tif", layers[1])):
                got.append(C.condition_file(dem, p(out), keepout_layers=[lay] if keep else (),
                                            backend="cpu", log=lines.append))
            a, b = got
            for k in ("carved", "refused_max_cut", "refused_keepout", "cells_lowered",
                      "keepout_cells", "depressions", "classes", "max_accum_cells"):
                assert a[k] == b[k], (want, k, a[k], b[k])
            assert a[want] == 1 and a["carved"] == (want == "carved"), (want, a)
            assert abs(a["max_cut_m"] - b["max_cut_m"]) < 1e-3, (want, a["max_cut_m"], b["max_cut_m"])
            assert b["dem_xy_unit_m"] == b["dem_z_unit_m"] == FT and "dem_z_unit_m" not in a, b
            assert sum("converted for the limits" in s for s in lines) == 1, lines
            zf, of, om = _read(f), _read(p("fo.tif")), _read(p("mo.tif"))
            cut = om < _read(m)
            assert np.array_equal(of < zf, cut) and np.array_equal(of[~cut], zf[~cut]), want
            assert np.abs(of * FT - om).max() < 1e-3, want                 # written in feet
            assert cut.any() == (want == "carved")


def test_boann_condition_takes_the_elevation_unit_apart_from_the_horizontal_one():
    from boann.grid import condition as C
    with _folder() as p:
        z = _valley()
        fgt = (FX0, DX / FT, 0.0, FY0, 0.0, -DX / FT)
        base = C.condition_file(_tif(p("m.tif"), z, GT, 26914), p("mo.tif"), backend="cpu")
        assert base["carved"] == 1 and 3.0 < base["max_cut_m"] < 6.0, base
        for name, a, gt, epsg, unit, flag, zu in (
                ("metre heights, foot grid, by the band", z, fgt, 2265, "metre", None, 1.0),
                ("metre heights, foot grid, by --z-unit", z, fgt, 2265, None, "m", 1.0),
                ("foot heights, metre grid, by the band", z / FT, GT, 26914, "US survey foot", None,
                 FT),
                ("foot heights, metre grid, by --z-unit", z / FT, GT, 26914, None, "ft", FT),
                ("foot heights, no coordinate system", z / FT, GT, None, None, "ft", FT),
                ("survey feet", z / FT, fgt, "ESRI:102720", None, None, 1200.0 / 3937.0),
                ("a vertical system in feet", z / FT, GT, "EPSG:26914+6360", None, None,
                 1200.0 / 3937.0)):
            info = C.condition_file(_tif(p("x.tif"), a, gt, epsg, unit), p("xo.tif"), backend="cpu",
                                    z_unit=flag)
            assert info["carved"] == 1 and abs(info["max_cut_m"] - base["max_cut_m"]) < 1e-3, (
                name, info["carved"], info["max_cut_m"])
            assert abs(info.get("dem_z_unit_m", 1.0) - zu) < 1e-9, (name, info.get("dem_z_unit_m"))
        _refused(("x.tif", "fathom", "--z-unit"), C.condition_file,
                 _tif(p("x.tif"), z, GT, 26914, "fathom"), p("no.tif"), backend="cpu")
        _refused(("x.tif", "metre", "foot", "--z-unit"), C.condition_file,
                 _tif(p("x.tif"), z, GT, "EPSG:26914+6360", "metre"), p("no.tif"), backend="cpu")


def test_boann_condition_refuses_a_dem_in_degrees():
    from boann.grid import condition as C
    with _folder() as p:
        gt = (-97.0, 1.0e-4, 0.0, 47.0, 0.0, -1.0e-4)
        dem = _tif(p("deg.tif"), _valley(), gt, 4326)
        _refused(("deg.tif", "WGS 84", "degrees", "gdalwarp"), C.condition_file, dem, p("no.tif"),
                 backend="cpu")
        assert not os.path.exists(p("no.tif"))
        lay = _points(p("e911.geojson"), (-96.995, 46.998), 4326)
        a, g, wkt = C._read_raster(dem)
        _refused(("degrees",), C.keepout_mask, a.shape, g, wkt, [lay])
        assert C.keepout_mask(a.shape, g, wkt, [lay], buffer_m=0.0)[0].sum() == 1


def test_boann_condition_takes_a_dem_with_no_coordinate_system_as_metres_and_says_so():
    from boann.grid import condition as C
    with _folder() as p:
        z = _valley()
        a = C.condition_file(_tif(p("m.tif"), z, GT, 26914), p("mo.tif"), backend="cpu")
        lines = []
        b = C.condition_file(_tif(p("n.tif"), z, GT, None), p("no.tif"), backend="cpu",
                             log=lines.append)
        assert a["carved"] == b["carved"] == 1 and a["max_cut_m"] == b["max_cut_m"]
        assert np.array_equal(_read(p("mo.tif")), _read(p("no.tif")))
        assert sum("no coordinate system" in s for s in lines) == 1, lines
