"""Regression tests for four findings of the 2026-12-24 review, on what Boann writes and conditions.

- downscale (#5): pixels of the fine DEM outside the coarse grid are no data, not the edge cell's level;
  those inside come out as if the DEM ended at the coarse grid's edge.
- tracker (#10): the water surface in _points.csv and _results.nc stands on the bed as an in-terrain
  breach has cut it, in real runs of ACC, FV1, FV2 and DG2, also on a GPU with copied grids.
- condition freeze (#11): a freeze raster that is offset from the DEM, or in another coordinate system,
  is refused; one a rounded header number off, or in the same system under another name, is not.
- condition units (#12): a DEM in feet gives the carves, refusals and margins of the same ground in
  metres, and is written back in feet; one in degrees is refused; one in metres is untouched.
- its second round: heights of an unstated unit in a foot CRS pass the limits both ways, with a warning;
  the output's band names its unit, so conditioning it again gives the same; a unit text with a datum in
  it is read; a freeze raster is compared by its horizontal system.
- its third: a vertical system that a GeoTIFF would misstate is left out; a freeze raster a metre off by
  the datum's realisation is taken, with a warning; `boann prep` reads and keeps the height unit too."""
import contextlib
import io
import json
import os
import shutil
import sys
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
    for solver, backend in (("acc", "cpu"), ("acc", "cpu32"), ("fv", "cpu"), ("fv2", "cpu"), ("fv2h", "cpu"),
                            ("dg2", "cpu")):
        _bed_under(solver, backend)


def test_boann_sampled_water_surface_stands_on_the_breached_bed_through_opencl():
    from test_boann_acc9 import _need_opencl
    from test_boann_terrain_breach import _env
    need_cpu_build()
    _need_opencl()
    for zero_copy in ("0", None):
        with _env(DAMSAFETY_MF_CL_ZEROCOPY=zero_copy):
            for solver in ("acc", "fv", "fv2", "fv2h", "dg2"):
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
        # the engine looks up what a sample takes just before it: qx, qy and h, not the bed
        last = seen[len(seen) - 1 - seen[::-1].index("qx"):]
        assert set(last) == {"h", "qx", "qy"}, seen[-6:]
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
            f = _tif(p("f.tif"), z / FT, fgt, 2265, "foot")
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
                ("foot heights, survey foot grid, by --z-unit", z / FT, fgt, "ESRI:102720", None,
                 "ft", FT),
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


FGT = (FX0, DX / FT, 0.0, FY0, 0.0, -DX / FT)          # the same cells in a foot CRS


def test_boann_condition_holds_the_limits_both_ways_when_the_height_unit_is_not_stated():
    """A foot CRS and nothing that names the height unit (a metre DEM reprojected to State Plane): a
    fill 8 m high was taken as 8 ft and carved. Read as metres the cap is the stricter; read as feet
    the least depth of a crossing is, so a pond of 0.6 (m, or 0.18 m if feet) is left."""
    from boann.grid import condition as C
    with _folder() as p:
        def run(a, epsg=2265, gt=FGT, unit=None, **k):
            lines = []
            info = C.condition_file(_tif(p("x.tif"), a, gt, epsg, unit), p("xo.tif"), backend="cpu",
                                    log=lines.append, **k)
            with open(p("xo.tif.json")) as f:
                js = json.load(f)
            with open(p("xo.tif.deltalog.md")) as f:
                md = f.read()
            return info, js, md, [s for s in lines if "WARNING" in s and "--z-unit" in s]

        # an 8 m embankment, in metres: refused, as before the units were converted
        info, js, md, warn = run(_valley(8.0))
        assert info["carved"] == 0 and info["refused_max_cut"] == 1, info
        assert np.array_equal(_read(p("xo.tif")), _valley(8.0).astype(np.float32))
        # said, once, with the remedy, and recorded
        assert len(warn) == 1 and "--z-unit ft or --z-unit m" in warn[0] and "x.tif" in warn[0], warn
        assert js["dem_z_unit_stated"] is False and js["dem_z_unit_m"] is None, js
        assert abs(js["dem_xy_unit_m"] - FT) < 1e-12 and "--z-unit ft" in js["warnings"][0], js
        assert "--z-unit ft" in md, md
        import sqlite3
        db = sqlite3.connect(p("xo.tif.deltalog.sqlite"))
        got = [r[0] for r in db.execute("select params_json from delta_log")]
        db.close()
        assert got and all("height unit not stated" in g for g in got), got
        # the same ground in feet, 13 ft high: 4 m, but nobody knows
        info, js, md, warn = run(_valley(4.0) / FT)
        assert info["carved"] == 0 and info["refused_max_cut"] == 1 and len(warn) == 1, info
        info, js, md, warn = run(_valley(4.0) / FT, z_unit="ft")
        assert info["carved"] == 1 and not warn and js["dem_z_unit_stated"] is True, (info, warn)
        # what both readings allow is carved
        info, js, md, warn = run(_valley(4.0))
        assert info["carved"] == 1 and abs(info["max_cut_m"] - 4.0) < 0.3 and len(warn) == 1, info
        # a pond 0.6 deep is a crossing in metres and too shallow for one in feet
        low = _valley(0.6)
        assert run(low, z_unit="m")[0]["carved"] == 1 and run(low, z_unit="ft")[0]["carved"] == 0
        info, js, md, warn = run(low)
        assert info["carved"] == 0 and info["left_by_z_unit"] == 1 and len(warn) == 1, info
        assert run(low, classes=None)[0]["carved"] == 1          # every class: depth decides nothing
        # a metre CRS is not in doubt
        info, js, md, warn = run(low, 26914, GT)
        assert info["carved"] == 1 and not warn and "dem_z_unit_stated" not in js, (info, warn)
        assert "warnings" not in js and "left_by_z_unit" not in js, js


def test_boann_condition_command_warns_of_an_unstated_height_unit():
    from boann.grid.__main__ import condition_cli
    with _folder() as p:
        dem = _tif(p("x.tif"), _valley(8.0), FGT, 2265)
        for flag, said in (([], True), (["--z-unit", "m"], False)):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                assert condition_cli([dem, p("o.tif"), "--backend", "cpu"] + flag) == 0
            t = out.getvalue()
            assert ("--z-unit ft or --z-unit m" in t) == said and "0 carved" in t, t
            assert ("does not say" in t.splitlines()[-1]) == said, t


def test_boann_condition_gives_the_same_limits_on_its_own_output():
    """The output did not name its height unit, so a second pass read another one: a DEM of metre
    heights in a foot CRS, refused at first, was carved, and a foot DEM in UTM was read as metres."""
    need_osgeo()
    from osgeo import gdal, osr
    from boann.grid import condition as C

    def about(path):
        t = gdal.Open(path)
        s = osr.SpatialReference(t.GetProjection())
        return t.GetRasterBand(1).GetUnitType(), s.GetAttrValue("VERT_CS")
    with _folder() as p:
        for fill, want in ((4.0, "carved"), (8.0, "refused_max_cut")):
            z = _valley(fill)
            for name, a, gt, epsg, unit, flag, out_unit, vert in (
                    ("metre band, foot grid", z, FGT, 2265, "metre", None, "metre", None),
                    ("foot band, metre grid", z / FT, GT, 26914, "foot", None, "foot", None),
                    ("the band's own words", z / FT, GT, 26914, "feet (US survey) NAVD88", None,
                     "feet (US survey) NAVD88", None),
                    ("flag m, foot grid", z, FGT, 2265, None, "m", "metre", None),
                    ("flag ft, metre grid", z / FT, GT, 26914, None, "ft", "foot", None),
                    ("flag ft, foot grid", z / FT, FGT, 2265, None, "ft", "foot", None),
                    ("flag against the band", z / FT, GT, 26914, "metre", "ft", "foot", None),
                    ("flag against the vertical system", z / FT, GT, "EPSG:26914+5703", None, "ft",
                     "foot", None),
                    ("flag against a unit that is neither", z, GT, 26914, "fathom", "m", "metre", None),
                    ("vertical system in feet", z / FT, GT, "EPSG:26914+6360", None, None,
                     "US survey foot", "NAVD88 height (ftUS)"),
                    ("flag ft, survey feet", z / FT, GT, "EPSG:26914+6360", None, "ft",
                     "US survey foot", "NAVD88 height (ftUS)"),
                    ("vertical system in metres", z, FGT, "EPSG:2265+5703", None, None, "metre",
                     "NAVD88 height"),
                    ("nothing known, foot grid", z, FGT, 2265, None, None, "", None),
                    ("plain metres", z, GT, 26914, None, None, "", None)):
                lines = []
                one = C.condition_file(_tif(p("x.tif"), a, gt, epsg, unit), p("o1.tif"), z_unit=flag,
                                       backend="cpu", log=lines.append)
                assert one[want] == 1 and one["carved"] == (want == "carved"), (name, one)
                assert about(p("o1.tif")) == (out_unit, vert), (name, about(p("o1.tif")))
                assert any("written without that vertical" in s for s in lines) == (
                    name == "flag against the vertical system"), (name, lines)
                # the same barrier in the output's place: its unit is read as the first pass read it
                assert C._z_unit(p("o1.tif"), C._read_raster(p("o1.tif"))[2])[0] == (
                    one.get("dem_z_unit_m", 1.0)), name
                two = C.condition_file(p("o1.tif"), p("o2.tif"), backend="cpu")
                assert two["refused_max_cut"] == one["refused_max_cut"] and two["carved"] == 0, (
                    name, two)
                assert np.array_equal(_read(p("o2.tif")), _read(p("o1.tif"))), name
                assert about(p("o2.tif")) == about(p("o1.tif")), name


def test_boann_condition_reads_a_unit_text_with_a_datum_or_a_qualifier():
    from boann.grid import condition as C
    with _folder() as p:
        z = _valley()
        for text, a, gt, epsg, warned in (
                ("meters above NAVD88", z, GT, 26914, False), ("m NAVD88", z, FGT, 2265, False),
                ("feet (US survey)", z / FT, GT, 26914, False), ("NAVD88", z, GT, 26914, True),
                ("NAVD88", z, FGT, 2265, True)):
            lines = []
            info = C.condition_file(_tif(p("x.tif"), a, gt, epsg, text), p("xo.tif"), backend="cpu",
                                    log=lines.append)
            assert info["carved"] == 1 and abs(info["max_cut_m"] - 4.0) < 0.3, (text, epsg, info)
            assert sum("WARNING" in s and "--z-unit" in s for s in lines) == warned, (text, lines)
            assert bool(info.get("warnings")) == warned, (text, info)
        _refused(("x.tif", "both metres and feet", "--z-unit"), C.condition_file,
                 _tif(p("x.tif"), z, GT, 26914, "foot (0.3048 m)"), p("no.tif"), backend="cpu")
    for text, unit in (
            ("meters above NAVD88", 1.0), ("m NAVD88", 1.0), ("Meter (m)", 1.0), ("NAVD88_metres", 1.0),
            ("m a.s.l.", 1.0), ("m.a.s.l.", 1.0), ("foot (International)", FT), ("feet (US survey)", FT),
            ("US survey foot", FT), ("us-ft", FT), ("ftUS", FT), ("ft a.m.s.l.", FT),
            ("feet above m.s.l.", FT), ("NAVD88", None), ("elevation", None), ("unknown", None)):
        assert C._unit_in(text) == unit, (text, C._unit_in(text))
    for text in ("fathom", "cm", "centimetres above datum", "US survey foot (0.3048 m)",
                 "feet and inches"):
        _refused(("which ",), C._unit_in, text)


def test_boann_condition_compares_a_freeze_raster_by_its_horizontal_system():
    """One grid, and only the vertical datum differs, or one datum is not named: the crest is frozen,
    as it was. A system GDAL cannot relate to the DEM's is refused for that, not as somewhere else,
    and GDAL does not print both systems."""
    need_osgeo()
    import subprocess
    import sys
    from osgeo import osr
    from boann.grid import condition as C
    none = "+proj=utm +zone={} +ellps=GRS80 +units=m +no_defs"
    ok = (("EPSG:26914+5702", "EPSG:26914+5703", False), ("EPSG:26914+5703", 26914, False),
          (26914, "EPSG:26914+6360", False), (none.format(14), 26914, True),
          (26914, none.format(14), True))
    bad = ((26914, none.format(13), "somewhere else"), ("EPSG:26914+5703", "EPSG:26713+5703",
                                                        "somewhere else"),
           (26914, "+proj=utm +zone=14 +ellps=clrk66 +units=m +no_defs", "somewhere else"),
           (26914, "IAU_2015:49910", "cannot be shown"))
    with _folder() as p:
        z = _valley()
        crest = np.zeros((NY, NX))
        crest[:, ROAD] = 1.0
        for dem, frz, warned in ok:
            lines = []
            d = _tif(p("dem.tif"), z, GT, dem)
            info = C.condition_file(d, p("out.tif"), freeze_path=_tif(p("f.tif"), crest, GT, frz),
                                    backend="cpu", acknowledge="a test", log=lines.append)
            assert info["refused_freeze"] == 1 and info["carved"] == 0, (dem, frz, info)
            assert sum("names no datum" in s for s in lines) == warned, (dem, frz, lines)
        for dem, frz, why in bad:
            if isinstance(frz, str) and frz.startswith("IAU"):
                try:
                    osr.SpatialReference().SetFromUserInput(frz)
                except RuntimeError:
                    continue
            _refused(("f.tif", "another coordinate system", why), C.condition_file,
                     _tif(p("dem.tif"), z, GT, dem), p("no.tif"), backend="cpu",
                     freeze_path=_tif(p("f.tif"), crest, GT, frz))
        # GDAL prints from C, past sys.stderr: look at a process of its own
        code = ("import sys; from boann.grid import condition as C; from osgeo import osr\n"
                "w = []\n"
                "for c in sys.argv[1:]:\n"
                "    s = osr.SpatialReference(); s.SetFromUserInput(c); w.append(s.ExportToWkt())\n"
                "print(C._same_place(w[0], w[1], [(6e5, 5.2e6)], 1.0))")
        for mode in ("NO", "YES"):
            r = subprocess.run(
                [sys.executable, "-c", code, "EPSG:26914", none.format(14)], capture_output=True,
                text=True, env=dict(os.environ, OGR_USE_EXCEPTIONS=mode, OSR_USE_EXCEPTIONS=mode),
                cwd=os.path.abspath(os.path.join(os.path.dirname(C.__file__), "..", "..")))
            assert r.stdout.strip() == "alike" and "ERROR" not in r.stderr, (r.stdout, r.stderr[-800:])


def test_boann_condition_output_keeps_a_foot_height_unit_whose_system_has_no_epsg_codes():
    """GDAL wrote such a vertical system into the GeoTIFF as one in metres. The heights stayed in feet,
    so a second pass read them as metres and carved a 0.25 m fill (0.82 ft) that the first had left; with
    the unit called Foot_US the output was refused as one that contradicts itself."""
    need_osgeo()
    import re
    from osgeo import gdal, osr
    from boann.grid import condition as C
    s = osr.SpatialReference()
    s.SetFromUserInput("EPSG:26914+6360")
    bare = re.sub(r',AUTHORITY\["[^"]*","[^"]*"\]', "", s.ExportToWkt())
    assert "AUTHORITY" not in bare and "US survey foot" in bare
    other = bare.replace('UNIT["US survey foot"', 'UNIT["Foot_US"')
    with _folder() as p:
        for wkt in (bare, other):
            for fill, carved in ((0.25, 0), (4.0, 1)):
                write_asc(p("x.asc"), _valley(fill) / FT, X0, Y0 - NY * DX, DX, fmt="%.4f")
                with open(p("x.prj"), "w") as f:
                    f.write(wkt)
                lines = []
                one = C.condition_file(p("x.asc"), p("o1.tif"), backend="cpu", log=lines.append)
                assert one["carved"] == carved and abs(one["dem_z_unit_m"] - FT) < 1e-5, (fill, one)
                two = C.condition_file(p("o1.tif"), p("o2.tif"), backend="cpu")
                assert two["carved"] == 0 and abs(two.get("dem_z_unit_m", 1.0) - FT) < 1e-5, (
                    "the output of a DEM in feet reads as {} m a unit, and {} carved".format(
                        two.get("dem_z_unit_m", 1.0), two["carved"]))
                assert np.array_equal(_read(p("o1.tif")), _read(p("o2.tif")))
                t = gdal.Open(p("o1.tif"))
                assert t.GetRasterBand(1).GetUnitType() == "US survey foot"
                assert osr.SpatialReference(t.GetProjection()).GetName() == "NAD83 / UTM zone 14N"
                t = None
                said = [w for w in lines if "WARNING" in w and "no EPSG codes" in w]
                with open(p("o1.tif.json")) as f:
                    js = json.load(f)
                assert len(said) == 1 and "o1.tif" in said[0] and "US survey foot" in said[0], lines
                assert any("no EPSG codes" in w for w in js["warnings"]), js


def test_boann_grid_cells_are_sized_by_the_coordinates_unit_not_the_heights():
    """17.0.4: GDAL 3.4 (QGIS 3.34 on Ubuntu 22.04) gives the unit of the heights as that of a system with
    both: 10 m cells under heights in feet were 10 ft, and `boann prep crest` raised nothing."""
    need_osgeo()
    from osgeo import osr
    from boann.grid import condition as C
    from boann.grid import crest, prep
    for epsg, unit in ((26914, 1.0), ("EPSG:26914+6360", 1.0), ("EPSG:26914+5703", 1.0),
                       (2265, FT), ("EPSG:2265+5703", FT), ("EPSG:2265+6360", FT)):
        s = osr.SpatialReference()
        s.SetFromUserInput(epsg if isinstance(epsg, str) else "EPSG:{}".format(epsg))
        wkt = s.ExportToWkt()
        with _folder() as p:
            got = (C.horizontal_unit(s), C._crs_unit_m(wkt, "it"), prep._crs_unit_m(wkt),
                   crest.pixel_size(_tif(p("a.tif"), _valley(), GT, epsg)) / DX)
        assert np.allclose(got, unit, rtol=1e-9), (epsg, got)


def test_boann_condition_takes_a_freeze_raster_in_another_realisation_of_the_datum():
    """NAD83 and NAD83(HARN) are about a metre apart without the HARN grid files: the raster froze the
    crest until it was refused as 'somewhere else'. The offset is said; one of 2 m or a cell is refused."""
    need_osgeo()
    from osgeo import osr
    from boann.grid import condition as C
    with _folder() as p:
        z = _valley()
        crest = np.zeros((NY, NX))
        crest[:, ROAD] = 1.0
        wgt = (550000.0, DX, 0.0, 5200000.0, 0.0, -DX)
        cgt = (6000000.0, DX / FT, 0.0, 2100000.0, 0.0, -DX / FT)
        for dem, frz, gt, a in ((26910, 3740, wgt, z), ("EPSG:2227+6360", 2872, cgt, z / FT)):
            lines = []
            info = C.condition_file(_tif(p("dem.tif"), a, gt, dem), p("out.tif"), backend="cpu",
                                    freeze_path=_tif(p("f.tif"), crest, gt, frz),
                                    acknowledge="a test", log=lines.append)
            assert info["refused_freeze"] == 1 and info["carved"] == 0, (dem, frz, info)
            said = [s for s in lines if "WARNING" in s and "f.tif" in s]
            assert len(said) <= 1, lines            # none when PROJ has the grid files
            assert not said or ("HARN" in said[0] and " m from where" in said[0]), said
    # the sizes, whatever PROJ has: a transformation of a known offset
    real = C._same_place
    say = []
    try:
        for off, cell, ok in ((1.28, 10.0, True), (1.28, 1.0, False), (2.5, 10.0, False),
                              (1.99, 2.0, True), (float("inf"), 10.0, False),
                              (float("nan"), 10.0, False)):
            def fake(a, b, points, near, shifts=None):
                if shifts is not None:
                    shifts.extend([(0.0, off)] * len(points))
                return "elsewhere"
            C._same_place = fake
            gt = (X0, cell, 0.0, Y0, 0.0, -cell)
            w = []
            for c in ("EPSG:26914", "EPSG:3745"):
                s = osr.SpatialReference()
                s.SetFromUserInput(c)
                w.append(s.ExportToWkt())
            args = ("f.tif", (4, 5), gt, w[1], "dem.tif", (4, 5), gt, w[0], say.append)
            del say[:]
            if ok:
                C._check_freeze_grid(*args)
                assert len(say) == 1 and "{:.3f}".format(off) in say[0], (off, cell, say)
            else:
                _refused(("f.tif", "somewhere else on the DEM"), C._check_freeze_grid, *args)
                assert not say, say
    finally:
        C._same_place = real


# --- `boann prep` on heights in another unit than the coordinates ------------------------------

def _road_and_channel(p, gt):
    """GeoJSON lines on the grid `gt`: the road along column ROAD, and the valley's channel."""
    x = gt[0] + (ROAD + 0.5) * gt[1]
    y = gt[3] + (NY // 2 + 0.5) * gt[5]
    out = []
    for name, ln in (("road.geojson", [(x, gt[3]), (x, gt[3] + NY * gt[5])]),
                     ("chan.geojson", [(gt[0], y), (gt[0] + NX * gt[1], y)])):
        with open(p(name), "w") as f:
            json.dump({"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {},
                       "geometry": {"type": "LineString", "coordinates": ln}}]}, f)
        out.append(p(name))
    return out


def _prep(*argv):
    from boann.grid import prep
    said, err = [], io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = prep.main(list(argv), say=said.append)
    return rc, said + [err.getvalue()]


# heights in feet on a metre grid and in metres on a foot grid, as the band or the vertical system says;
# feet that nothing states; metres
_UNITS = (("vertical system in feet", True, GT, "EPSG:26914+6360", None, "feet", False),
          ("band in feet", True, GT, 26914, "foot", "feet", False),
          ("vertical system in metres", False, FGT, "EPSG:2265+5703", None, "metres", False),
          ("band in metres", False, FGT, 2265, "metre", "metres", False),
          ("feet, not stated", True, FGT, 2265, None, "feet", True),
          ("metres", False, GT, 26914, None, "metres", False))


def test_boann_prep_culverts_and_check_read_the_height_unit_the_dem_names():
    """The inverts were 3.28 times too high (or low), and check, which read the DEM the same way, passed
    them."""
    from boann.grid import crossings as X
    with _folder() as p:
        z, want, told, fine = _valley(), None, [], []
        for name, feet, gt, epsg, unit, word, warned in _UNITS[::-1]:
            dem = _tif(p("dem.tif"), z / FT if feet else z, gt, epsg, unit)
            road, chan = _road_and_channel(p, gt)
            rc, said = _prep("culverts", dem, p("c.geojson"), "--roads", road, "--channels", chan,
                             "--units", "si")
            assert rc == 0, (name, said)
            r, = X.read_geojson(p("c.geojson"))
            inv = np.array([r["invert_up_m"], r["invert_dn_m"]])
            want = inv if want is None else want                           # the plain metre DEM's
            assert abs(want[0] - 297.05) < 0.11, want
            assert np.abs(inv - want).max() < 2e-3, "{}: inverts {} m, and they are {}".format(
                name, inv, want)
            rc, checked = _prep("check", p("c.geojson"), dem)
            assert rc == 0 and not any("culvert guess" in s for s in checked), (name, checked)
            told += [(name, word, warned, said), (name, word, warned, checked)]
            # the fine DEM has its own unit, and its own option
            rc, said = _prep("culverts", dem, p("c2.geojson"), "--roads", road,
                             "--channels", chan, "--fine", dem)
            fine += [(name, warned, said)]
            assert abs(X.read_geojson(p("c2.geojson"))[0]["invert_up_m"] - want[0]) < 2e-3, name
        for name, word, warned, s in told:
            assert sum("dem.tif: read in " + word in t for t in s) == 1, (name, s)
            assert sum("WARNING" in t and "--z-unit m" in t for t in s) == warned, (name, s)
        for name, warned, s in fine:
            assert sum("WARNING" in t and "--fine-z-unit m" in t for t in s) == warned, (name, s)
        # a file made from the DEM in feet read as metres does not pass
        dem = _tif(p("dem.tif"), z / FT, GT, "EPSG:26914+6360")
        road, chan = _road_and_channel(p, GT)
        for flag, kind in (("m", "WARNING: culvert"), ("ft", None)):
            assert _prep("culverts", dem, p("c.geojson"), "--roads", road, "--channels", chan,
                         "--z-unit", flag)[0] == 0
            said = _prep("check", p("c.geojson"), dem)[1]
            assert any("WARNING: culvert" in t and "above the lowest ground" in t for t in said) == (
                kind is not None), (flag, said)
        # what condition refuses for its unit is refused here too, by name
        for epsg, unit, why in ((26914, "fathom", "fathom"), ("EPSG:26914+6360", "metre", "but")):
            rc, said = _prep("check", p("c.geojson"), _tif(p("dem.tif"), z, GT, epsg, unit))
            assert rc == 1 and "dem.tif" in said[-1] and why in said[-1] and "--z-unit" in said[-1], said


def test_boann_prep_culverts_of_a_foot_dem_pass_the_flood():
    """End to end: the culvert guessed on the DEM in feet, in a run on the same ground in metres."""
    need_cpu_build()
    with _folder() as p:
        z = _valley()
        road, chan = _road_and_channel(p, GT)
        assert _prep("culverts", _tif(p("ft.tif"), z / FT, GT, "EPSG:26914+6360"), p("c.geojson"),
                     "--roads", road, "--channels", chan)[0] == 0
        assert _prep("deck", p("c.geojson"), p("run.culvert"), "--origin", str(X0),
                     str(Y0 - NY * DX))[0] == 0
        write_asc(p("dem.asc"), z, 0.0, 0.0, DX, fmt="%.4f")
        c = np.arange(NX)
        h = np.where((c > ROAD - 40) & (c < ROAD), np.maximum(299.5 - z, 0.0), 0.0)
        write_asc(p("run.start"), h, 0.0, 0.0, DX, fmt="%.4f")
        for solver, key in (("acc", "acceleration"), ("fv", "")):
            with open(p("run.par"), "w") as f:
                f.write("DEMfile dem.asc\nresroot run\ndirroot {}\nsim_time 600\ninitial_tstep 1\n"
                        "massint 60\nsaveint 600\nfpfric 0.05\nstartfile run.start\n"
                        "culvertfile run.culvert\nz_units metres\nxy_units metres\n{}\n".format(
                            solver, key))
            for precision in ("single", "double"):
                cli.run(p("run.par"), solver=solver, backend="cpu", quiet=True, precision=precision)
                mx = read_asc(os.path.join(p(solver), "run.max"))
                past = float(np.maximum(mx[:, ROAD + 1:], 0.0).sum()) * DX * DX
                assert past > 1000.0, "{} {}: {:.1f} m3 past the road".format(solver, precision, past)


def test_boann_prep_crest_reads_the_height_unit_the_dem_names():
    """A 2 m embankment in feet was over the 5 m raise limit."""
    with _folder() as p:
        flat = _valley(0.25)
        flat[:, ROAD] = _valley(-99.0)[:, ROAD]
        fine = np.repeat(np.repeat(np.maximum(flat, _valley(2.0)), 5, 0), 5, 1)
        for name, feet, gt, epsg, unit, word, warned in _UNITS:
            k = FT if feet else 1.0
            fgt = (gt[0], gt[1] / 5, 0.0, gt[3], 0.0, gt[5] / 5)
            road, _chan = _road_and_channel(p, gt)
            dem = _tif(p("dem.tif"), flat / k, gt, epsg, unit)
            rc, said = _prep("crest", dem, p("up.tif"), "--lines", road, "--fine",
                             _tif(p("fine.tif"), fine / k, fgt, epsg, unit))
            assert rc == 0, (name, said)
            mid = (_read(p("up.tif")) * k)[NY // 2, ROAD] - flat[NY // 2, ROAD]
            assert abs(mid - 2.0) < 1e-2, "{}: the road is raised {:.2f} m, and it is 2".format(name, mid)
            assert sum(": read in " + word in t for t in said) == 2, (name, said)
            assert sum("WARNING" in t for t in said) == 2 * warned, (name, said)


def _ngvd29_to_navd88(x, y):
    """Metres to add to an NGVD 29 height here, as PROJ has it; 0.0 where it has no VERTCON grid (none
    installed, and PROJ_NETWORK off or its server out of reach). About 0.36 m in North Dakota."""
    from osgeo import osr
    a, b = osr.SpatialReference(), osr.SpatialReference()
    a.SetFromUserInput("EPSG:26914+7968")                          # NGVD 29 height in metres
    b.SetFromUserInput("EPSG:26914+5703")
    try:
        z = osr.CoordinateTransformation(a, b).TransformPoint(x, y, 300.0)[2]
    except RuntimeError:
        return 0.0
    return z - 300.0 if np.isfinite(z) else 0.0


def test_boann_prep_crest_converts_the_lidars_heights_once():
    """gdal.Warp converts heights too, between two vertical systems in different units: a 2 m embankment
    in lidar on NAVD88 feet over a DEM in metres was raised 0.00 m, and lidar in metres over a DEM on
    NAVD88 feet stood 3.28 times too high. Two vertical datums are shifted where PROJ knows the shift,
    and else compared as they are, with a warning."""
    need_osgeo()
    shift = _ngvd29_to_navd88(GT[0] + (ROAD + 0.5) * DX, GT[3] - (NY // 2 + 0.5) * DX)
    with _folder() as p:
        flat = _valley(0.25)
        flat[:, ROAD] = _valley(-99.0)[:, ROAD]
        fine = np.repeat(np.repeat(np.maximum(flat, _valley(2.0)), 5, 0), 5, 1)
        for gt, dems, lidars in (
                (GT, ((26914, 1.0), ("EPSG:26914+5703", 1.0), ("EPSG:26914+6360", FT)),
                 ((26914, 1.0), ("EPSG:26914+5703", 1.0), ("EPSG:26914+6360", FT), ("EPSG:26914+8228", FT),
                  ("EPSG:26914+5702", FT))),
                (FGT, (("EPSG:2265+6360", FT), ("EPSG:2265+5703", 1.0)),
                 (("EPSG:2265+6360", FT), ("EPSG:2265+5703", 1.0)))):
            fgt = (gt[0], gt[1] / 5, 0.0, gt[3], 0.0, gt[5] / 5)
            road, _chan = _road_and_channel(p, gt)
            for epsg, k in dems:
                dem = _tif(p("dem.tif"), flat / k, gt, epsg)
                for lidar, fk in lidars:
                    src = _tif(p("fine.tif"), fine / fk, fgt, lidar)
                    for more in ((), ("--fine-z-unit", "m" if fk == 1.0 else "ft")):
                        rc, said = _prep("crest", dem, p("up.tif"), "--lines", road, "--fine", src, *more)
                        assert rc == 0, (epsg, lidar, said)
                        mid = (_read(p("up.tif")) * k)[NY // 2, ROAD] - flat[NY // 2, ROAD]
                        unshifted = any("no shift between the two" in t for t in said)
                        two = lidar == "EPSG:26914+5702" and epsg != 26914      # two vertical datums
                        want = 2.0 + (shift if two and not unshifted else 0.0)
                        assert abs(mid - want) < 1e-2, "DEM {}, lidar {}: raised {:.2f} m, and it is {:.2f}".format(
                            epsg, lidar, mid, want)
                        assert two or not unshifted, (epsg, lidar, said)
                        if two and (shift == 0.0 or epsg == "EPSG:26914+5703"):
                            assert unshifted == (shift == 0.0), (epsg, lidar, shift, said)


_GEOID = """
import json, os, struct, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
d = sys.argv[2]
with open(os.path.join(d, "egm96_15.gtx"), "wb") as f:                # a geoid 25 m below the ellipsoid
    n, south = (8, 46.9526 - 7) if sys.argv[3] == "part" else (181, -90)      # "part": it ends on the DEM
    f.write(struct.pack(">4d2i", south, -180, 1, 1, n, 360) + np.full((n, 360), -25.0, ">f4").tobytes())
from osgeo import gdal, osr
if sys.argv[3] != "none":
    osr.SetPROJSearchPaths([d] + list(osr.GetPROJSearchPaths() or []))
from boann.grid import prep
def tif(name, a, gt, epsg):
    s = osr.SpatialReference()
    s.SetFromUserInput(epsg.replace(" 3D", ""))
    if "3D" in epsg:
        s.PromoteTo3D()
    t = gdal.GetDriverByName("GTiff").Create(os.path.join(d, name), a.shape[1], a.shape[0], 1, gdal.GDT_Float32)
    t.SetGeoTransform(gt)
    t.SetProjection(s.ExportToWkt(["FORMAT=WKT2_2019"]) if "3D" in epsg else s.ExportToWkt())
    t.GetRasterBand(1).WriteArray(a)
    return os.path.join(d, name)
def lidar(name, a, gt, epsg, unit):
    path = tif(name, a, gt, epsg)
    t = gdal.Open(path, gdal.GA_Update)
    t.GetRasterBand(1).SetUnitType(unit)
    return path
dem = tif("dem.tif", np.full((20, 20), 300.0), (500000, 10, 0, 5200000, 0, -10), "EPSG:26914+5773")
fine = tif("fine.tif", np.full((60, 60), 302.0 - 25.0), (-99.001, 1e-4, 0, 46.957, 0, -1e-4), "EPSG:4979")
with open(os.path.join(d, "r.geojson"), "w") as f:
    json.dump({"type": "LineString", "coordinates": [[500105, 5199995], [500105, 5199805]]}, f)
def crest(name, dem, fine, k, *more):
    said = []
    assert prep.main(["crest", dem, os.path.join(d, "o.tif"), "--lines", os.path.join(d, "r.geojson"),
                      "--fine", fine, *more], say=said.append) == 0
    up = float(gdal.Open(os.path.join(d, "o.tif")).ReadAsArray()[10, 10]) * k - 300.0
    print(name, round(up, 2) + 0.0, any("no shift between the two" in t for t in said))
if sys.argv[3] == "part":
    for use in (gdal.DontUseExceptions, osr.DontUseExceptions, gdal.UseExceptions, osr.UseExceptions):
        use()
        if use in (osr.DontUseExceptions, osr.UseExceptions):
            crest("PART", dem, fine, 1.0)
            up = gdal.Open(os.path.join(d, "o.tif")).ReadAsArray()[:, 10] - 300.0
            print("CELLS", int((abs(up - 2.0) < 0.01).sum()), int((up == 0.0).sum()))
    sys.exit()
crest("RAISE", dem, fine, 1.0)
# the band says feet and the option metres: GDAL would convert by the band
crest("BAND", dem, lidar("ft.tif", np.full((60, 60), 302.0 - 25.0), (-99.001, 1e-4, 0, 46.957, 0, -1e-4),
                         "EPSG:4979", "ft"), 1.0, "--fine-z-unit", "m")
# a DEM in feet
ft = 1200 / 3937
crest("FEET", tif("demft.tif", np.full((20, 20), 300.0 / ft), (500000, 10, 0, 5200000, 0, -10),
                  "EPSG:26914+5773"), fine, ft, "--z-unit", "ft")
# another realisation of the ellipsoid's frame: its 0.8 m are not the geoid's 25
crest("FRAME", dem, tif("itrf.tif", np.full((60, 60), 302.0), (-99.001, 1e-4, 0, 46.957, 0, -1e-4),
                        "EPSG:7912"), 1.0)
# and against a DEM above the ellipsoid of the other frame
crest("FRAMES", tif("dem3.tif", np.full((20, 20), 300.0), (500000, 10, 0, 5200000, 0, -10), "EPSG:6343 3D"),
      tif("itrf.tif", np.full((60, 60), 302.0 - 0.789), (-99.001, 1e-4, 0, 46.957, 0, -1e-4), "EPSG:7912"), 1.0)
crest("SAME", tif("dem3.tif", np.full((20, 20), 300.0), (500000, 10, 0, 5200000, 0, -10), "EPSG:26914 3D"),
      tif("wgs.tif", np.full((60, 60), 302.0), (-99.001, 1e-4, 0, 46.957, 0, -1e-4), "EPSG:4979"), 1.0)
# a system in feet has its ellipsoidal heights in feet too
a, b = osr.SpatialReference(), osr.SpatialReference()
a.ImportFromEPSG(26914)
b.ImportFromEPSG(2265)
for s in (a, b):
    s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
u, v = osr.CoordinateTransformation(a, b).TransformPoint(500100, 5199900)[:2]
crest("FEET3D", dem, tif("ft3.tif", np.full((100, 100), (302.0 - 25.0) / 0.3048), (u - 500, 10, 0, v + 500, 0, -10),
                         "EPSG:2265 3D"), 1.0, "--fine-z-unit", "ft")
# ... unless its height axis says metre, or a vertical system in metres that has no name
def named(name, wkt):
    t = gdal.GetDriverByName("GTiff").Create(os.path.join(d, name), 100, 100, 1, gdal.GDT_Float32)
    t.SetGeoTransform((u - 500, 10, 0, v + 500, 0, -10))
    t.SetProjection(wkt)
    t.GetRasterBand(1).WriteArray(np.full((100, 100), 302.0 - 25.0))
    return os.path.join(d, name)
b.PromoteTo3D()
w = b.ExportToWkt(["FORMAT=WKT2_2019"])
i = w.rindex("AXIS[")
w = (w[:i] + 'AXIS["ellipsoidal height (h)",up,ORDER[3],LENGTHUNIT["metre",1]],' + w[w.index("USAGE", i):]
     if "USAGE" in w[i:] else w[:i] + 'AXIS["ellipsoidal height (h)",up,ORDER[3],LENGTHUNIT["metre",1]]]')
crest("METRE3D", dem, named("mix.tif", w), 1.0, "--fine-z-unit", "m")
b.ImportFromEPSG(2265)
w = 'COMPD_CS["both",{},VERT_CS["",VERT_DATUM["unknown",2005],UNIT["metre",1],AXIS["Up",UP]]]'
from boann.grid import crest as C
assert a.ImportFromWkt(w.format(b.ExportToWkt())) == 0 and a.GetAttrValue("VERT_CS") == ""
print("UNNAMED", C._height_unit(a), C._height_unit(b))
if hasattr(osr.CoordinateTransformation, "GetInverse"):             # some GDAL has none
    del osr.CoordinateTransformation.GetInverse
crest("NOINVERSE", dem, fine, 1.0)
"""


def test_boann_prep_crest_takes_ellipsoidal_lidar_to_the_dems_datum():
    """Lidar heights above the ellipsoid, 25 m off the DEM's: shifted where PROJ has the geoid grid, and
    where it has none nothing is raised and a warning says why. In a process of its own, as the grid is
    found on a search path that GDAL keeps."""
    import subprocess
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for how, want in (("grid", ("RAISE 2.0 False", "BAND 2.0 False", "FEET 2.0 False", "FEET3D 2.0 False",
                                "METRE3D 2.0 False", "UNNAMED 1.0 0.3048", "NOINVERSE 2.0 False")),
                      ("part", ("True", "CELLS")),
                      ("none", ("RAISE 0.0 True", "BAND 0.0 True", "FEET 0.0 True", "FRAME 2.0 True",
                                "FRAMES 2.0 False", "SAME 2.0 False", "FEET3D 0.0 True"))):
        with _folder() as p:
            r = subprocess.run([sys.executable, "-W", "ignore", "-c", _GEOID, root, os.path.dirname(p("x")), how],
                               capture_output=True, text=True, env=dict(os.environ, PROJ_NETWORK="OFF"))
            if how == "none" and "RAISE" in r.stdout and "RAISE 0.0 True" not in r.stdout and not r.returncode:
                continue                                    # this machine's PROJ has a geoid grid of its own
            assert all(w in r.stdout for w in want), (how, r.stdout[-500:], r.stderr[-800:])
            if how == "part":                               # the same with GDAL's exceptions off and on
                n = [tuple(int(v) for v in t.split()[1:]) for t in r.stdout.splitlines() if "CELLS" in t]
                assert len(n) == 2 and n[0] == n[1] and min(n[0]) > 2 and sum(n[0]) == 20, r.stdout


def test_boann_a_vertical_system_named_in_feet_that_says_metre_is_refused():
    """What GDAL writes of a foot system with no EPSG codes: its heights are feet, and prep read them as
    metres (inverts 3.28 times too high, which check passed)."""
    need_osgeo()
    from osgeo import gdal, osr
    from boann.grid import condition as C
    s = osr.SpatialReference()
    s.SetFromUserInput("EPSG:26914")
    v = 'VERT_CS["NAVD88 height (ftUS)",VERT_DATUM["North American Vertical Datum 1988",2005],' \
        'UNIT["metre",1],AXIS["Gravity-related height",UP]]'
    wkt = 'COMPD_CS["both",{},{}]'.format(s.ExportToWkt(), v)
    with _folder() as p:
        road, chan = _road_and_channel(p, GT)
        dem = _tif(p("dem.tif"), _valley(0.25) / FT, GT, wkt)
        runs = [lambda: C._z_unit(dem, wkt)]
        if osr.SpatialReference(gdal.Open(dem).GetProjection()).GetAttrValue("VERT_CS"):
            runs.append(lambda: C.condition_file(dem, p("o.tif"), backend="cpu"))   # GDAL 3.4 drops it
        for run in runs:
            try:
                run()
            except ValueError as e:
                assert "NAVD88 height (ftUS)" in str(e) and "--z-unit" in str(e), e
            else:
                raise AssertionError("read in metres")
        assert abs(C._z_unit(dem, wkt, "ft")[0] - FT) < 1e-9


def test_boann_prep_crest_output_names_its_height_unit():
    """The output lost the band's unit, so conditioning it read feet as metres and carved a 0.25 m fill
    (0.82 ft) that it leaves on the DEM itself."""
    need_osgeo()
    from osgeo import gdal, osr
    from boann.grid import condition as C
    with _folder() as p:
        z = _valley(0.25)
        for name, feet, gt, epsg, unit, word, _warned in _UNITS:
            k = FT if feet else 1.0
            fgt = (gt[0], gt[1] / 5, 0.0, gt[3], 0.0, gt[5] / 5)
            road, _chan = _road_and_channel(p, gt)
            # nothing raised: the DEM as it was, unit and all
            dem = _tif(p("dem.tif"), z / k, gt, epsg, unit)
            assert _prep("crest", dem, p("same.tif"), "--lines", road, "--fine",
                         _tif(p("fine.tif"), np.repeat(np.repeat(z, 5, 0), 5, 1) / k, fgt, epsg, unit),
                         *(("--z-unit", word[0].replace("f", "ft"), "--fine-z-unit",
                            word[0].replace("f", "ft")) if unit else ()))[0] == 0
            assert np.array_equal(_read(p("same.tif")), _read(dem)), name
            a, b = (C.condition_file(f, p("o.tif"), backend="cpu") for f in (dem, p("same.tif")))
            for key in ("carved", "max_cut_m", "dem_z_unit_m"):
                assert a.get(key) == b.get(key), "{}: {} {} on the DEM, {} on the crest burn's".format(
                    name, key, a.get(key), b.get(key))
        # a unit given by the option is written, and a vertical system that contradicts it is not
        for epsg, flag, band, vert in ((26914, "ft", "foot", None), (2265, "m", "metre", None),
                                       ("EPSG:26914+5703", "ft", "foot", None),
                                       ("EPSG:26914+6360", "ft", "US survey foot", "NAVD88 height (ftUS)")):
            gt = FGT if epsg == 2265 else GT
            a = z / FT if flag == "ft" else z
            road, _chan = _road_and_channel(p, gt)
            dem = _tif(p("dem.tif"), a, gt, epsg)
            rc, said = _prep("crest", dem, p("up.tif"), "--lines", road, "--fine", dem, "--z-unit", flag,
                             "--fine-z-unit", flag)
            t = gdal.Open(p("up.tif"))
            got = t.GetRasterBand(1).GetUnitType(), osr.SpatialReference(
                t.GetProjection()).GetAttrValue("VERT_CS")
            t = None
            assert rc == 0 and got == (band, vert), (epsg, flag, got, said)
            assert any("The burned DEM is written without" in s for s in said) == (
                epsg == "EPSG:26914+5703"), said
