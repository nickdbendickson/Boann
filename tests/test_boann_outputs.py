"""Boann 10.2.0: the standalone products (boann/hydro/outputs.py) that `boann run`
writes beside the engine's own result grids. None of them changes a result number.

- boann_geotiff_reads_back: the tiled, deflate GeoTIFF holds the grid value for value (NaN as the
  nodata value), its corner and cell size, the EPSG code (projected and geographic) and, when GDAL's
  command-line tools are installed, gdalinfo agrees.
- boann_netcdf_frames_read_back: the NetCDF (classic, 64-bit offset) streams frames and fixed
  grids that scipy reads back exactly, with CF names and the CRS WKT for a UTM zone.
- boann_builtin_wkt_names_its_epsg: the WKT written for WGS 84 / NAD83 geographic and UTM codes
  carries that EPSG code (and gdalsrsinfo identifies it, where installed).
- boann_polygonize_is_exact_and_simple: on random masks the polygons cover exactly the masked
  area, every ring is simple (corner-touching cells are split into separate loops), outer rings
  run counter-clockwise and holes clockwise.
- boann_polygonize_gives_each_hole_to_its_polygon: the polygons, each with its own holes, cover
  each masked cell once (islands in lakes in islands too), for work in step with their number.
- boann_mass_csv_running_totals: the .mass log as CSV with headers, running totals and the
  cumulative error in per cent.
- boann_mass_csv_reads_the_rain_column_as_a_running_total: the rain column is a running total,
  read once (11.2.0, first numbered 11.0.1).
- boann_cli_writes_products_and_run_json: `boann run` on a valley deck writes the GeoTIFFs, the
  mass CSV, the extent and arrival GeoJSON and run.json (inputs with SHA-256, CRS, mass balance,
  warnings); the engine's own files are byte-identical to a run without the products; the CRS
  falls back to a .prj beside the DEM; --outputs none writes only run.json; a bad word stops."""
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zlib

import numpy as np

from boann.hydro import cli
from boann.hydro import outputs as o
from boann.hydro.cases import valley_deck
from common import Skip


def _read_tiff(path):
    """(grid float32, {tag: values}) of a little-endian tiled float32 TIFF / BigTIFF."""
    b = open(path, "rb").read()
    assert b[:2] == b"II"
    ver = struct.unpack_from("<H", b, 2)[0]
    big = ver == 43
    off = struct.unpack_from("<Q" if big else "<I", b, 8 if big else 4)[0]
    n = struct.unpack_from("<Q" if big else "<H", b, off)[0]
    pos = off + (8 if big else 2)
    fmt = {3: "H", 4: "I", 12: "d", 16: "Q", 2: "s"}
    size = {3: 2, 4: 4, 12: 8, 16: 8, 2: 1}
    tags = {}
    for _ in range(n):
        if big:
            tag, typ, cnt = struct.unpack_from("<HHQ", b, pos)
            vpos, inline, pos = pos + 12, 8, pos + 20
        else:
            tag, typ, cnt = struct.unpack_from("<HHI", b, pos)
            vpos, inline, pos = pos + 8, 4, pos + 12
        nbytes = cnt * size[typ]
        if nbytes > inline:
            vpos = struct.unpack_from("<Q" if big else "<I", b, vpos)[0]
        raw = b[vpos:vpos + nbytes]
        tags[tag] = raw[:-1].decode() if typ == 2 else list(struct.unpack("<" + fmt[typ] * cnt,
                                                                          raw))
    nx, ny, tw, th = tags[256][0], tags[257][0], tags[322][0], tags[323][0]
    assert tags[259] == [8] and tags[339] == [3] and tags[258] == [32]
    tx = -(-nx // tw)
    a = np.zeros((-(-ny // th) * th, tx * tw), np.float32)
    for k, (so, sc) in enumerate(zip(tags[324], tags[325])):
        tile = np.frombuffer(zlib.decompress(b[so:so + sc]), "<f4").reshape(th, tw)
        r, c = divmod(k, tx)
        a[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
    return a[:ny, :nx], tags


def _geokey(tags, key):
    k = tags[34735]
    for i in range(4, len(k), 4):
        if k[i] == key:
            return k[i + 3]
    return None


def _has(tool):
    return shutil.which(tool) is not None


def test_boann_geotiff_reads_back():
    tmp = tempfile.mkdtemp(prefix="boann_tif_")
    try:
        rng = np.random.default_rng(3)
        a = rng.random((300, 517)) * 10.0
        a[5:9, 7:11] = np.nan
        p = os.path.join(tmp, "a.tif")
        o.write_geotiff(p, a, 500000.0, 5200000.0, 2.0, o.parse_crs("EPSG:26914"), units="m",
                        description="peak depth")
        g, tags = _read_tiff(p)
        want = np.where(np.isfinite(a), a, o.NODATA).astype(np.float32)
        assert np.array_equal(g, want)
        assert tags[33550][:2] == [2.0, 2.0]
        assert tags[33922][3:5] == [500000.0, 5200000.0 + 300 * 2.0]
        assert _geokey(tags, 3072) == 26914 and _geokey(tags, 1024) == 1
        assert tags[42113] == "-9999" and "units" in tags[42112]
        q = os.path.join(tmp, "b.tif")
        o.write_geotiff(q, a[:20, :30], -97.0, 46.0, 0.001, o.parse_crs("4269"))
        _g, tags = _read_tiff(q)
        assert _geokey(tags, 2048) == 4269 and _geokey(tags, 1024) == 2
        if _has("gdalinfo"):
            out = subprocess.run(["gdalinfo", "-stats", p], capture_output=True, text=True).stdout
            assert 'ID["EPSG",26914]]' in out and "NoData Value=-9999" in out, out
            assert "Origin = (500000.000000000000000,5200600.000000000000000)" in out, out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_netcdf_frames_read_back():
    try:
        from scipy.io import netcdf_file
    except Exception:
        raise Skip("scipy is not installed")
    tmp = tempfile.mkdtemp(prefix="boann_nc_")
    try:
        rng = np.random.default_rng(4)
        ny, nx = 37, 53
        frames = [rng.random((ny, nx)) for _ in range(4)]
        frames[2][3, 4] = np.nan
        p = os.path.join(tmp, "r.nc")
        nc = o.NetcdfFrames(p, nx, ny, 500000.0, 5200000.0, 5.0, o.parse_crs("EPSG:26914"),
                            frame_vars=[("depth", "m", "water depth", None),
                                        ("u", "m/s", "x velocity", None)],
                            fixed_vars=[("peak_depth", "m", "peak water depth", None)])
        for k, f in enumerate(frames):
            nc.add(30.0 * k, {"depth": f, "u": -f})
        nc.close({"peak_depth": frames[1]})
        with netcdf_file(p, "r", mmap=False) as d:
            assert d.version_byte == 2
            assert list(d.variables["time"][:]) == [0.0, 30.0, 60.0, 90.0]
            dep = d.variables["depth"][:].copy()
            for k, f in enumerate(frames):
                want = np.where(np.isfinite(f), f, o.NODATA).astype(np.float32)
                assert np.array_equal(dep[k], want), k
                assert np.array_equal(d.variables["u"][k], np.where(np.isfinite(f), -f, o.NODATA)
                                      .astype(np.float32))
            assert np.array_equal(d.variables["peak_depth"][:], frames[1].astype(np.float32))
            assert abs(d.variables["x"][0] - 500002.5) < 1e-9
            assert abs(d.variables["y"][0] - (5200000.0 + ny * 5.0 - 2.5)) < 1e-9
            assert d.variables["depth"].grid_mapping == b"crs"
            assert b'AUTHORITY["EPSG","26914"]' in d.variables["crs"].crs_wkt
            assert d.Conventions == b"CF-1.8"
        if _has("gdalinfo"):
            out = subprocess.run(["gdalinfo", "NETCDF:{}:depth".format(p)], capture_output=True,
                                 text=True)
            assert 'ID["EPSG",26914]]' in out.stdout and "ERROR" not in out.stderr, out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_builtin_wkt_names_its_epsg():
    for code in (4326, 4269, 32614, 32714, 26914, 26901, 26923):
        w = o.builtin_wkt(code)
        assert w and o._wkt_epsg(w) == code, code
    assert o.builtin_wkt(2266) is None and o.builtin_wkt(None) is None
    if _has("gdalsrsinfo"):
        tmp = tempfile.mkdtemp(prefix="boann_wkt_")
        try:
            for code in (4326, 4269, 32614, 32714, 26914):
                p = os.path.join(tmp, "w.prj")
                open(p, "w").write(o.builtin_wkt(code))
                out = subprocess.run(["gdalsrsinfo", "-e", p], capture_output=True,
                                     text=True).stdout
                assert "EPSG:{}".format(code) in out, (code, out)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def _ring_area(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))


def test_boann_polygonize_is_exact_and_simple():
    rng = np.random.default_rng(1)
    for k in range(40):
        m = rng.random((30, 41)) < rng.uniform(0.15, 0.85)
        polys = o.polygonize(m, 1000.0, 2000.0, 2.0)
        area = 0.0
        for p in polys:
            assert _ring_area(p[0]) > 0
            for h in p[1:]:
                assert _ring_area(h) < 0
            for r in p:
                assert tuple(r[0]) == tuple(r[-1])
                v = [tuple(x) for x in r[:-1]]
                assert len(v) == len(set(v)), "a ring passes a vertex twice"
                area += _ring_area(r)
        assert abs(area - m.sum() * 4.0) < 1e-6, (k, area, m.sum() * 4.0)
    # a checkerboard touches only at corners: every cell is its own polygon
    cb = (np.add.outer(np.arange(4), np.arange(4)) % 2).astype(bool)
    assert len(o.polygonize(cb, 0.0, 0.0, 1.0)) == 8
    # a ring with a hole
    ring = np.ones((5, 5), bool)
    ring[2, 2] = False
    p = o.polygonize(ring, 0.0, 0.0, 1.0)
    assert len(p) == 1 and len(p[0]) == 2 and abs(_ring_area(p[0][1]) + 1.0) < 1e-12
    assert o.polygonize(np.zeros((3, 3), bool), 0.0, 0.0, 1.0) == []


def test_boann_polygonize_gives_each_hole_to_its_polygon():
    """18.0.0: every hole was tried against every polygon: hours on a flood of 100 million cells."""
    rng = np.random.default_rng(2)
    i, j = np.indices((40, 40))
    nested = np.maximum(abs(i - 20), abs(j - 20)) % 4 < 2
    for m in [nested, ~nested] + [rng.random((40, 40)) < p for p in (0.5, 0.6, 0.7, 0.8, 0.9)]:
        cover = np.zeros(m.shape, int)
        for p in o.polygonize(m, 0.0, 0.0, 1.0):
            side = np.zeros((40, 41), int)              # the upright sides, cell by cell
            for r in p:
                for (x, y), (x2, y2) in zip(r[:-1].astype(int), r[1:].astype(int)):
                    if x == x2:
                        side[40 - max(y, y2):40 - min(y, y2), x] += 1
            cover += np.cumsum(side, 1)[:, :-1] % 2
        assert (cover == m).all()

    ring = np.pad(np.ones((3, 3), bool), ((0, 1), (0, 1)))
    ring[1, 1] = False
    lines = [0]

    def count(frame, event, arg):
        lines[0] += event == "line"
        return count if frame.f_code is o.polygonize.__code__ else None
    was, work = sys.gettrace(), []
    for n in (10, 20):
        lines[0] = 0
        sys.settrace(count)
        try:
            polys = o.polygonize(np.tile(ring, (n, n)), 0.0, 0.0, 1.0)
        finally:
            sys.settrace(was)
        assert len(polys) == n * n and all(len(p) == 2 for p in polys)
        work.append(lines[0])
    assert work[1] < 5 * work[0], ("4 times the polygons", work)


def test_boann_mass_csv_running_totals():
    tmp = tempfile.mkdtemp(prefix="boann_mass_")
    try:
        m = os.path.join(tmp, "run.mass")
        with open(m, "w") as f:
            f.write("Time Tstep MinTstep NumTsteps Area Vol Qin Hds Qout Qerror Verror Rain\n")
            f.write("100.0 1.0 0.5 100 400.0 1000.0 10.0 0.0 0.0 0.0 0.0 0.0\n")
            f.write("200.0 1.0 0.5 200 800.0 1990.0 10.0 0.0 0.0 0.0 -10.0 0.0\n")
        c = os.path.join(tmp, "run.csv")
        pct = o.mass_csv(m, c, initial_volume=0.0)
        rows = open(c).read().splitlines()
        assert rows[0] == o.MASS_CSV_HEADER and len(rows) == 3
        last = rows[2].split(",")
        assert float(last[10]) == 2000.0 and float(last[13]) == -10.0
        assert abs(pct - (-0.5)) < 1e-9 and abs(float(last[14]) + 0.5) < 1e-9
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_mass_csv_reads_the_rain_column_as_a_running_total():
    """The .mass rain column (11) is the rain added so far (m3): rain_total_m3 is that column, the
    rate is its change over the interval, and the per cent error is over start + rain (Boann
    11.2.0, first numbered 11.0.1; it was summed again as a rate, 50 mm on 9 km2 read as 2.4e9 m3)."""
    tmp = tempfile.mkdtemp(prefix="boann_mass_rain_")
    try:
        m = os.path.join(tmp, "run.mass")
        with open(m, "w") as f:
            f.write("Time Tstep MinTstep NumTsteps Area Vol Qin Hds Qout Qerror Verror Rain\n")
            f.write("100.0 1.0 0.5 100 400.0 1500.0 0.0 0.0 0.0 0.0 0.0 500.0\n")
            f.write("200.0 1.0 0.5 200 800.0 1990.0 0.0 0.0 0.0 0.0 -10.0 1000.0\n")
            f.write("300.0 1.0 0.5 300 800.0 1990.0 0.0 0.0 0.0 0.0 0.0 1000.0\n")
        c = os.path.join(tmp, "run.csv")
        pct = o.mass_csv(m, c, initial_volume=1000.0)
        rows = [r.split(",") for r in open(c).read().splitlines()[1:]]
        assert [float(r[12]) for r in rows] == [500.0, 1000.0, 1000.0]       # rain_total_m3
        assert [float(r[9]) for r in rows] == [5.0, 5.0, 0.0]                # rain_m3s
        assert abs(pct - 100.0 * -10.0 / 2000.0) < 1e-12, pct
        # with no initial volume given it is read back from the first row: 1500 - 500 of rain
        assert abs(o.mass_csv(m, c) - 100.0 * -10.0 / 2000.0) < 1e-12
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_water_budget_does_not_count_the_rain_twice():
    """Boann 14.14.1. Every engine that takes rain folds it into injected_m3, so a budget that
    adds rain_m3 as well measures a rain-driven run against twice the water it held and halves
    every per-cent measured against it -- the understating direction. One helper (water_budget_m3)
    now serves the three sites that were doubled: the clipped-water gate, run.json's error_pct and
    the ensemble member-drop test. (The ">1 % volume error" warning was never one of them: it reads
    mass_pct from the .mass log, not this budget.) This pins the helper against a rain-only deck, a
    mixed deck and NIT's differently-named starting volume, then shows the clipped-water gate it
    feeds firing on the single budget where the old doubled one would have stayed silent."""
    rain_only = {"injected_m3": 8000.0, "rain_m3": 8000.0, "initial_volume_m3": 0.0}
    assert o.water_budget_m3(rain_only) == 8000.0                 # not 16000
    mixed = {"injected_m3": 1200.0, "rain_m3": 200.0, "initial_volume_m3": 300.0}
    assert o.water_budget_m3(mixed) == 1500.0                     # not 1700
    assert o.water_budget_m3({"start_volume_m3": 50.0, "injected_m3": 10.0}) == 60.0   # nit
    assert o.water_budget_m3({"injected_m3": 3e-13, "return_m3": 190.0}) > 189.0   # 16.0.0: return flow
    assert o.water_budget_m3({}) == 0.0 and o.water_budget_m3({"injected_m3": None}) == 0.0
    # a gate water_budget_m3 actually feeds: the clipped-water warning fires when the clipped
    # volume is over 0.1 % of the water held. 12 m3 is 0.15 % of the 8000 m3 the rain-only run
    # held, so it must fire; against the old doubled 16000 m3 budget it was 0.075 % and stayed
    # silent -- exactly the understating the single budget removes. mass_pct is passed 0 so only
    # the clipped-water branch can speak.
    st = dict(rain_only, clipped_m3=12.0)
    hit = [w for w in o.manifest_warnings(st, 0.0, None) if "was clipped" in w]
    assert hit and "0.15%" in hit[0], hit


def test_boann_a_volume_error_is_held_against_the_rain_too():
    """15.0.0: DG2 lost all of a 100 mm/h storm on a 90 m deep pool, and run.json gave an error of -0.056 %
    of the water with no warning. A volume error over 5 % of the rain is named, unless it is under 0.01 % of the
    water, or the rain is most of the water and the 1 % warning speaks. Where losses take most of the rain
    the error is held against all that fell: the rest is no measure of a dam break's ordinary error."""
    def named(err, rain, start, scheme="dg2", fell=None):
        st = {"initial_volume_m3": start, "injected_m3": rain, "rain_m3": rain, "mass_error_m3": err,
              "scheme": scheme}
        if fell is not None:
            st["rain_gross_m3"] = fell
        return [w for w in o.manifest_warnings(st, 100.0 * err / (start + rain), None) if "of rain" in w]
    lost = named(-720.0, 720.0, 1296000.0)
    assert len(lost) == 1 and "720 m3 less" in lost[0] and "100% of the 720 m3" in lost[0], lost
    assert "too low" in lost[0], lost
    made = named(300.0, 720.0, 1296000.0, scheme="nit")
    assert len(made) == 1 and "more" in made[0] and "too high" in made[0], made
    assert not named(-30.0, 720.0, 100000.0)                 # 4 % of the rain
    assert not named(-100.0, 720.0, 1296000.0)               # 0.008 % of the water
    assert not named(-0.8, 0.0, 1000.0) and not named(-60.0, 720.0, 0.0)
    # measured dam breaks of 1000 m3 on 1 m cells whose losses take all, or nearly all, of the rain
    assert not named(-0.1634, 5.624e-14, 999.6, fell=18.4)
    assert not named(-0.1681, 0.3653, 999.5, fell=46.1)
    assert not named(-0.1634, 0.05, 999.6, fell=1.2)
    assert named(-400.0, 420.0, 1296000.0, fell=720.0)       # what the losses left, lost in the pool
    assert not o.manifest_warnings({"initial_volume_m3": 5.0, "injected_m3": 0.0}, 0.0, "EPSG:26914")


def test_boann_a_volume_error_is_held_against_the_inflow_too():
    """16.0.0: FV1, FV2, DG2 and fvq lost 96 to 100 % of 3 m3/s into a lake 70 m deep with no warning, for it is
    0.05 % of the water. An error over 5 % of the inflow is named, under the rain's other conditions and where
    it is more than the rounding of the outflow's booking can explain."""
    def named(err, flow, start, **more):
        st = dict({"initial_volume_m3": start, "injected_m3": flow, "mass_error_m3": err, "scheme": "fv"}, **more)
        return [w for w in o.manifest_warnings(st, 100.0 * err / (start + flow), None) if "flowed in" in w]
    rained = dict(initial_volume_m3=1000.0, injected_m3=100.0, rain_m3=100.0, mass_error_m3=-9.0, scheme="acc")
    assert any("rain that fell" in w for w in o.manifest_warnings(rained, 0.8, None))
    assert not any("rain that fell" in w or "flowed in" in w for w in
                   o.manifest_warnings(dict(rained, outflow_rounding_m3=9.5), 0.8, None))
    lost = named(-123786.0, 129602.0, 226800000.0)
    assert len(lost) == 1 and "less" in lost[0] and "96% of the 1.296e+05 m3" in lost[0], lost
    assert "too low" in lost[0] and "use acc" in lost[0], lost
    made = named(9000.0, 129600.0, 64800000.0, scheme="nit")
    assert len(made) == 1 and "too high" in made[0] and "use acc" not in made[0], made
    assert not named(-3157.0, 129607.0, 64800000.0)              # 2 % of the inflow
    assert not named(-0.0435, 0.897, 896.0)                      # a dam break's ordinary error, 0.005 %
    assert not named(-0.45, 0.197, 93.3, outflow_rounding_m3=8.5)    # booked wrong at the edge, not lost
    assert not named(-60.0, 720.0, 0.0) and not named(-5.0, -20.0, 1000.0) and not named(-5.0, 0.0, 1000.0)
    # with rain the share is of both, and one loss is named once
    assert not named(-30.0, 820.0, 100000.0, rain_m3=720.0)
    both = named(-700.0, 820.0, 1296000.0, rain_m3=720.0)
    assert not both


def test_boann_run_json_names_an_inflow_a_solver_lost():
    """3 m3/s for three hours into a lake 70 m deep: FV1, FV2, DG2 and fvq round nearly all of it away (they compute
    in float32, and without rain as in 15.0.0) and run.json says so. ACC keeps it. FV2 in one stage (fv2h) loses
    about a tenth, 1 mm of level: under the 0.01 % of the water that is named."""
    _need_cpu_build()
    from boann.hydro import cli
    tmp = tempfile.mkdtemp(prefix="boann_inflow_lost_")
    try:
        for name, v in (("dem", 0.0), ("start", 70.0)):
            with open(os.path.join(tmp, name + ".asc"), "w") as f:
                f.write("ncols 20\nnrows 20\nxllcorner 0\nyllcorner 0\ncellsize 90\nNODATA_value -9999\n")
                np.savetxt(f, np.full((20, 20), v))
        for name, text in (("run.bci", "P 945 945 QVAR q\n"),
                           ("run.bdy", "c\nq\n2 seconds\n{0:.9g} 0\n{0:.9g} 1e6\n".format(3.0 / 90.0)),
                           ("run.par", "DEMfile dem.asc\nstartfile start.asc\nresroot run\ndirroot results\n"
                                       "sim_time 10800\ninitial_tstep 10\nmassint 600\nsaveint 10800\n"
                                       "fpfric 0.03\nbcifile run.bci\nbdyfile run.bdy\n")):
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        for solver in ("fv", "fv2", "fv2h", "dg2", "fvq", "acc"):
            s = cli.run(os.path.join(tmp, "run.par"), solver=solver, backend="cpu", quiet=True, products="none")
            with open(os.path.join(tmp, "results", "run_run.json")) as f:
                said = [w for w in json.load(f)["warnings"] if "flowed in" in w]
            off = s["mass_error_m3"] / s["injected_m3"]
            if solver == "acc":
                assert not said and abs(off) < 1e-6, (off, said)
            elif solver == "fv2h":
                assert not said and abs(off) < 0.5, (off, said)
            else:
                assert len(said) == 1 and off < -0.5, (solver, off, said)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _thin_spill(backend):
    """A pond spills 0.003 m3/s over an open edge 60 cells wide: too little a cell for the GPU's sum of the
    outflow (steps of 1e-4 m3/s). No water is lost, so nothing may be said of the inflow or the levels."""
    from boann.hydro import cli
    tmp = tempfile.mkdtemp(prefix="boann_thin_spill_")
    try:
        x = np.tile(np.arange(30.0), (60, 1))
        bed = np.where(x < 26, 9.0, 10.0 - 0.01 * (x - 26))
        for name, a in (("dem", bed), ("start", np.where(x < 26, 1.004, 0.004))):
            with open(os.path.join(tmp, name + ".asc"), "w") as f:
                f.write("ncols 30\nnrows 60\nxllcorner 0\nyllcorner 0\ncellsize 5\nNODATA_value -9999\n")
                np.savetxt(f, a)
        for name, text in (("run.bci", "E 0 1e9 FREE\nP 12.5 152.5 QVAR q\n"),
                           ("run.bdy", "c\nq\n2 seconds\n0.0006 0\n0.0006 1e6\n"),
                           ("run.par", "DEMfile dem.asc\nstartfile start.asc\nresroot run\ndirroot results\n"
                                       "sim_time 28800\ninitial_tstep 10\nmassint 7200\nsaveint 28800\n"
                                       "fpfric 0.03\nbcifile run.bci\nbdyfile run.bdy\n")):
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        for solver in ("acc", "accq"):
            s = cli.run(os.path.join(tmp, "run.par"), solver=solver, backend=backend, quiet=True, products="none")
            with open(os.path.join(tmp, "results", "run_run.json")) as f:
                said = [w for w in json.load(f)["warnings"] if "flowed in" in w]
            off = abs(s["mass_error_m3"])
            assert s["injected_m3"] * 0.05 < off < s["outflow_rounding_m3"], (solver, off, s["outflow_rounding_m3"])
            assert not said, (solver, off, said)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_a_thin_spill_on_a_gpu_is_no_lost_inflow_opencl():
    _need_cpu_build()
    from test_boann_acc9 import _need_opencl
    _need_opencl()
    _thin_spill("opencl")


def test_boann_a_thin_spill_on_a_gpu_is_no_lost_inflow_metal():
    from test_boann_acc9 import _need_metal
    _need_metal()
    _thin_spill("metal")


def test_boann_run_json_names_no_storm_every_solver_keeps():
    """20 mm/h for half an hour on a pool 70 m deep: every solver gains it all (16.0.0; the finite-volume ones
    lost it whole in 15.0.0, and run.json said so), and run.json has nothing to say. That it speaks where rain
    is lost is the test above."""
    _need_cpu_build()
    from boann.hydro import cli
    for solver in ("fv", "fv2", "fv2h", "dg2", "fvq", "acc"):
        tmp = tempfile.mkdtemp(prefix="boann_rain_lost_")
        try:
            for name, v in (("dem", 0.0), ("start", 70.0)):
                with open(os.path.join(tmp, name + ".asc"), "w") as f:
                    f.write("ncols 12\nnrows 12\nxllcorner 0\nyllcorner 0\ncellsize 10\n"
                            "NODATA_value -9999\n")
                    np.savetxt(f, np.full((12, 12), v))
            with open(os.path.join(tmp, "run.rain"), "w") as f:
                f.write("c\n2 seconds\n20 0\n20 1e6\n")
            par = os.path.join(tmp, "run.par")
            with open(par, "w") as f:
                f.write("DEMfile dem.asc\nstartfile start.asc\nresroot run\ndirroot results\nsim_time 1800\n"
                        "initial_tstep 10\nmassint 600\nsaveint 1800\nfpfric 0.03\nrainfall run.rain\n")
            s = cli.run(par, solver=solver, backend="cpu", quiet=True, products="none")
            with open(os.path.join(tmp, "results", "run_run.json")) as f:
                said = [w for w in json.load(f)["warnings"] if "of rain" in w]
            off = abs(s["mass_error_m3"]) / s["rain_m3"]
            assert not said and off < 0.005, (solver, off, said)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def test_boann_run_json_carries_the_runon_subgrid_count():
    """Boann 14.14.1 (PR #39 review, finding 1). version.py promises the quadtree run-on leaf
    count is recorded in run.json, but post_run built the run dict from a fixed set of keys and the
    count reached run.json only inside a prose warning string, and only when varying_groups > 0. A
    run whose coarse leaves all soaked over uniform ground (varying_groups == 0, coarse_groups > 0)
    left no field and no warning at all -- the documented audit trail did not exist. post_run now
    copies it into run['losses']['runon_subgrid'], so it is a parseable field on every run that
    reports one, warning or no warning."""
    tmp = tempfile.mkdtemp(prefix="boann_runon_json_")
    try:
        with open(os.path.join(tmp, "run.dem.asc"), "w") as f:
            f.write("ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 1\n"
                    "NODATA_value -9999\n1 1\n1 1\n")
        os.makedirs(os.path.join(tmp, "results"))        # a real run's engine makes this
        par = os.path.join(tmp, "run.par")
        with open(par, "w") as f:
            f.write("DEMfile run.dem.asc\nresroot run\ndirroot results\ncrs EPSG:26914\n")
        rs = {"coarse_groups": 7, "varying_groups": 0, "cells_in_varying_groups": 0}
        stats = {"losses": {"runon_m3": 5.0}, "runon_subgrid": rs,
                 "injected_m3": 100.0, "initial_volume_m3": 0.0}
        run = o.post_run(par, stats, solver="accq")
        assert run["losses"].get("runon_subgrid") == rs, run["losses"]
        # it survives to the written run.json (the documented location)
        on_disk = json.load(open(os.path.join(tmp, "results", "run_run.json")))
        assert on_disk["losses"].get("runon_subgrid") == rs, on_disk["losses"]
        # varying_groups == 0 emits no prose warning, so the field is the only record there is
        assert not any("run-on did not soak uniformly" in w
                       for w in (on_disk.get("warnings") or [])), on_disk.get("warnings")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_mass_balance_never_infers_a_negative_starting_volume():
    """Boann 14.14.1. With no starting volume given, _mass_series infers one from the first row by
    an equation with no run-on or return-flow term, so a log that has them yields a NEGATIVE
    volume; `held` then collapsed to its 1e-9 floor and a run whose balance was exact reported a
    -100 % cumulative error (FV-family run-on runs, which reported no initial_volume_m3 at all).
    The inference is clamped at zero, so `held` falls back to the inflow and rain the log itself
    records. The clamp only ever shrinks the denominator, so it cannot quieten a real error."""
    tmp = tempfile.mkdtemp(prefix="boann_mass_runon_")
    try:
        m = os.path.join(tmp, "run.mass")
        # a run-on run: 1000 m3 of rain fell, 900 soaked away, the balance is off by 1 m3
        with open(m, "w") as f:
            f.write("Time Tstep MinTstep NumTsteps Area Vol Qin Hds Qout Qerror Verror Rain\n")
            f.write("100.0 1.0 0.5 100 400.0 99.0 0.0 0.0 0.0 0.0 -1.0 1000.0\n")
        pct = o.mass_balance_pct(m)
        assert abs(pct - 100.0 * -1.0 / 1000.0) < 1e-9, pct      # -0.1 %, not -100 %
        assert not o.manifest_warnings({}, pct, "EPSG:26914")
        # a real divergence on the same shape of log is still loud
        with open(m, "w") as f:
            f.write("Time Tstep MinTstep NumTsteps Area Vol Qin Hds Qout Qerror Verror Rain\n")
            f.write("100.0 1.0 0.5 100 400.0 500.0 0.0 0.0 0.0 0.0 -400.0 1000.0\n")
        bad = o.mass_balance_pct(m)
        assert abs(bad - (-40.0)) < 1e-9, bad
        assert any("over 1%" in w for w in o.manifest_warnings({}, bad, "EPSG:26914"))
        # an explicit starting volume is still used as given, clamp or no clamp
        assert abs(o.mass_balance_pct(m, initial_volume=1000.0) - 100.0 * -400.0 / 2000.0) < 1e-9
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _need_cpu_build():
    from boann.hydro import backends as mfb
    if mfb.prebuilt_available():
        return
    if not mfb.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")


def test_boann_cli_writes_products_and_run_json():
    _need_cpu_build()
    from boann.hydro import engine_fv
    tmp = tempfile.mkdtemp(prefix="boann_products_")
    try:
        a = valley_deck(os.path.join(tmp, "plain"), sim_s=1800.0)
        b = valley_deck(os.path.join(tmp, "cli"), sim_s=1800.0, extra=["crs EPSG:26914"])
        engine_fv.run_par(a, backend="cpu")
        st = cli.run(b, solver="fv", backend="cpu", quiet=True)
        ra, rb = os.path.join(tmp, "plain", "results"), os.path.join(tmp, "cli", "results")
        for n in os.listdir(ra):
            assert open(os.path.join(ra, n), "rb").read() == open(os.path.join(rb, n),
                                                                  "rb").read(), n
        names = set(os.listdir(rb))
        for n in ("run_peak_depth.tif", "run_peak_speed.tif", "run_arrival_time.tif",
                  "run_peak_wse.tif", "run_mass.csv", "run_extent.geojson",
                  "run_arrival.geojson", "run_run.json"):
            assert n in names, (n, sorted(names))
        g, tags = _read_tiff(os.path.join(rb, "run_peak_depth.tif"))
        mx, _x, _y, _d = o.read_grid(os.path.join(rb, "run.max"))
        assert np.array_equal(g, np.where(np.isfinite(mx), mx, o.NODATA).astype(np.float32))
        assert _geokey(tags, 3072) == 26914
        run = json.load(open(os.path.join(rb, "run_run.json")))
        assert run["solver"] == "fv" and run["crs"]["epsg"] == 26914
        keys = [e["key"] for e in run["inputs"]]
        assert keys[0] == "case" and "demfile" in keys and "bdyfile" in keys, keys
        assert all(len(e["sha256"]) == 64 for e in run["inputs"] + run["outputs"])
        assert abs(run["mass_balance"]["error_pct"]) < 1.0
        # the deck declares no units (Boann 14.1.0): run.json records the assumption and says so
        assumed = "metres (assumed; unverified)"
        assert run["units"] == {"z": assumed, "xy": assumed}, run["units"]
        assert len(run["warnings"]) == 1 and "declares no z_units or xy_units" in \
            run["warnings"][0] and "z_units metres and xy_units metres" in \
            run["warnings"][0], run["warnings"]
        assert run["min_time_step_s"] > 0
        assert st["run_json"].endswith("run_run.json")
        ext = json.load(open(os.path.join(rb, "run_extent.geojson")))
        tot = sum(f["properties"]["area_m2"] for f in ext["features"])
        wet = np.count_nonzero(np.nan_to_num(mx) >= 0.001) * 20.0 * 20.0
        assert abs(tot - wet) < 1e-6, (tot, wet)
        assert ext["crs"]["properties"]["name"].endswith("26914")
        # no crs key: the .prj beside the DEM; --outputs none: run.json only
        c = valley_deck(os.path.join(tmp, "prj"), sim_s=600.0,
                        extra=["z_units metres", "xy_units metres"])
        open(os.path.join(tmp, "prj", "run.dem.prj"), "w").write(o.builtin_wkt(32614))
        cli.run(c, solver="fv", backend="cpu", quiet=True, products="none")
        rc = os.path.join(tmp, "prj", "results")
        assert not [n for n in os.listdir(rc) if n.endswith((".tif", ".geojson", ".csv"))]
        run = json.load(open(os.path.join(rc, "run_run.json")))
        assert run["crs"]["epsg"] == 32614 and run["crs"]["source"].endswith("run.dem.prj")
        assert run["units"] == {"z": "metres (declared)", "xy": "metres (declared)"}
        assert run["warnings"] == [], run["warnings"]
        # no crs at all: a warning, and the products still come out
        d = valley_deck(os.path.join(tmp, "nocrs"), sim_s=600.0)
        cli.run(d, solver="fv", backend="cpu", quiet=True, products="tif,nc")
        run = json.load(open(os.path.join(tmp, "nocrs", "results", "run_run.json")))
        assert os.path.isfile(os.path.join(tmp, "nocrs", "results", "run_results.nc"))
        assert any("no coordinate system" in w for w in run["warnings"]), run["warnings"]
        try:
            cli.run(d, solver="fv", backend="cpu", quiet=True, products="tif,kmz")
        except cli.CliError as e:
            assert "kmz" in str(e)
        else:
            raise AssertionError("an unknown output kind ran")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
