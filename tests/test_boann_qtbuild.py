"""Boann quadtree mesh builder (boann/hydro/qtbuild.py, the TOML [mesh] table and
`boann mesh`; Boann quadtree design phase Q4, 2026-12-07):

the box dilation and the polygon fill agree with brute force; each refinement rule refines what
it says (main channel by flow accumulation, inflow points within their radius, area polygons to
their cell_m, the cells along a breakline) and leaves a flat floodplain coarse; the block map is
written as .asc / .tif / .geojson, never over a file the deck names, and read back gives the same
tiles, whatever the cell size; the [mesh] table writes the
qt_* words, runs the quadtree FV1 and refuses what it cannot run; `boann mesh` builds and writes
the block map without running."""
import contextlib
import hashlib
import io
import json
import os
import shutil
import tempfile
import types

import numpy as np

from boann.hydro import cli
from boann.hydro import qtbuild
from boann.hydro import qtmesh
from boann.hydro import tomldeck
from boann.hydro.culvert_cases import _asc
from test_boann_fvq import _need_cpu_build


def _quiet(*_a, **_k):
    pass


def test_boann_qtbuild_dilate_and_polygon_match_brute_force():
    rng = np.random.default_rng(3)
    m = rng.random((37, 53)) > 0.97
    for k in (0, 1, 3, 7):
        want = np.zeros_like(m)
        for r, c in zip(*np.nonzero(m)):
            want[max(0, r - k):r + k + 1, max(0, c - k):c + k + 1] = True
        if not np.array_equal(qtbuild.dilate(m, k), want):
            raise AssertionError("dilate by {} differs".format(k))
    # a 20 x 20 m square with a 6 x 6 m hole, on 1 m cells from (0, 0) (row 0 north, 40 rows)
    sq = [[[5, 5], [25, 5], [25, 25], [5, 25], [5, 5]],
          [[12, 12], [18, 12], [18, 18], [12, 18], [12, 12]]]
    got = qtbuild.polygon_cells(sq, 40, 40, 1.0, 0.0, 0.0)
    yy, xx = np.mgrid[0:40, 0:40]
    x, y = xx + 0.5, 40 - (yy + 0.5)
    want = (x > 5) & (x < 25) & (y > 5) & (y < 25) & ~((x > 12) & (x < 18) & (y > 12) & (y < 18))
    if not np.array_equal(got, want):
        raise AssertionError("polygon fill differs in {} cells".format(int((got != want).sum())))


def _deck_obj(z, dx=2.0, par=None, src=(), crest=None, h0=None):
    ny, nx = z.shape
    d = types.SimpleNamespace(z=z, valid=np.isfinite(z), ny=ny, nx=nx, dx=dx, xll=0.0, yll=0.0,
                              par=dict(par or {}), src_cells=list(src), gauges=[],
                              crest=crest or {}, h0=np.zeros_like(z) if h0 is None else h0,
                              boann_par_path=os.path.join(tempfile.gettempdir(), "x.par"),
                              root=os.path.join(tempfile.gettempdir(), "x"))
    d.z = np.where(d.valid, z, 0.0)
    return d


def _plain(ny=128, nx=192):
    """a gently tilted floodplain (coarse by relief) with a 3-cell channel along row 64"""
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 100.0 - 0.0005 * xx + 0.002 * np.abs(yy - 64)
    z[63:66, :] -= 0.05
    return z


def test_boann_qtbuild_rules_refine_what_they_say():
    _need_cpu_build()
    z = _plain()
    d = _deck_obj(z, par={"qt_tol": "0.2"})
    _t, lv0, _n = qtbuild.levels_for_deck(d)
    if lv0.max() != 3 or (lv0 == 3).mean() < 0.8:
        raise AssertionError("the plain floodplain is not coarse: {}".format(np.unique(lv0)))
    # channel: drainage over 0.01 km2 refines the channel row
    d = _deck_obj(z, par={"qt_tol": "0.2", "qt_channels": True, "qt_channel_km2": "0.01",
                          "qt_channel_buffer": "4"})
    _t, lv, notes = qtbuild.levels_for_deck(d)
    if notes.get("channel_cells", 0) < 100 or lv[64 // 16, 150 // 16] != 0:
        raise AssertionError("the channel was not refined: {} {}".format(notes, lv[4]))
    if not ((lv[0] == 3).all() and (lv[-1] == 3).all()):
        raise AssertionError("the channel rule refined the far floodplain too: {}".format(lv))
    # inflow point: tiles within 50 m (25 cells) of (20, 20) fine, the next tile out not
    d = _deck_obj(z, par={"qt_tol": "0.2", "qt_point_radius": "50"}, src=[(20, 20, 0)])
    _t, lv, _n = qtbuild.levels_for_deck(d)
    if lv[1, 1] != 0 or lv[0, 2] != 0 or lv[0, 3] == 0 or lv[0, 6] != 3:
        raise AssertionError("inflow radius: {}".format(lv[:3, :8]))
    # area polygon with cell_m 4 (level 1) over the east half; one with no cell_m, finest
    d0 = tempfile.mkdtemp(prefix="qtb_")
    try:
        p = os.path.join(d0, "areas.geojson")
        with open(p, "w") as f:
            json.dump({"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": {"cell_m": 4},
                 "geometry": {"type": "Polygon", "coordinates": [[[192, 0], [384, 0], [384, 256],
                                                                  [192, 256], [192, 0]]]}},
                {"type": "Feature", "properties": {},
                 "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [32, 0], [32, 32],
                                                                  [0, 32], [0, 0]]]}}]}, f)
        d = _deck_obj(z, par={"qt_tol": "0.2", "qt_areas": p})
        _t, lv, _n = qtbuild.levels_for_deck(d)
        east = lv[:, 7:]
        if east.max() > 1 or lv[7, 0] != 0 or lv[2, 3] != 3:
            raise AssertionError("areas: {}".format(lv))
    finally:
        shutil.rmtree(d0, ignore_errors=True)
    # breakline: cells along it and line_buffer metres each side fine
    crest = {(0, 40 * 193 + 100): 101.0}
    d = _deck_obj(z, par={"qt_tol": "0.2", "qt_line_buffer": "40"}, crest=crest)
    _t, lv, _n = qtbuild.levels_for_deck(d)
    if lv[40 // 16, 100 // 16] != 0 or lv[40 // 16, (100 + 18) // 16] != 0:
        raise AssertionError("breakline buffer: {}".format(lv[2]))


def test_boann_qtbuild_block_map_round_trip():
    """write_block_map's .asc read back as qt_levels gives the same tiles; .tif and .geojson
    are written beside it"""
    z = _plain()
    d = _deck_obj(z, par={"qt_tol": "0.2", "qt_point_radius": "60"}, src=[(70, 90, 0)])
    tile, lv, _n = qtbuild.levels_for_deck(d)
    d0 = tempfile.mkdtemp(prefix="qtbm_")
    try:
        paths = qtbuild.write_block_map(os.path.join(d0, "blocks"), lv, d, tile)
        for ext in (".asc", ".tif", ".geojson"):
            if not os.path.isfile(os.path.join(d0, "blocks" + ext)):
                raise AssertionError("no blocks" + ext)
        with open(paths[2]) as f:
            gj = json.load(f)
        if sorted(ft["properties"]["level"] for ft in gj["features"]) != sorted(
                int(k) for k in np.unique(lv)):
            raise AssertionError("geojson levels")
        d2 = _deck_obj(z, par={"qt_levels": paths[0]})
        _t, lv2, notes = qtbuild.levels_for_deck(d2)
        if not np.array_equal(lv, lv2) or notes.get("qt_levels") != "blocks.asc":
            raise AssertionError("the block map did not read back")
    finally:
        shutil.rmtree(d0, ignore_errors=True)


def test_boann_qtbuild_block_map_keeps_the_inflow_cell_fine():
    """A block map given back (qt_levels) that makes the inflow (breach) cell coarse: its own tile
    is made fine (review fix 2026-12-07), then the 2:1 rule; the point_radius neighbourhood is a
    rule of the generated map only, so tiles far from it keep the map's level."""
    z = _plain()
    d = _deck_obj(z, par={"qt_tol": "5", "qt_point_radius": "0"})
    tile, lv, _n = qtbuild.levels_for_deck(d)
    if lv.max() < 2:
        raise AssertionError("the plain should coarsen: {}".format(np.unique(lv)))
    d0 = tempfile.mkdtemp(prefix="qtpin_")
    try:
        paths = qtbuild.write_block_map(os.path.join(d0, "blocks"), lv, d, tile)
        d2 = _deck_obj(z, par={"qt_levels": paths[0], "qt_point_radius": "300"},
                       src=[(70, 90, 0)])
        _t, lv2, _n2 = qtbuild.levels_for_deck(d2)
        if lv2[70 // tile, 90 // tile] != 0:
            raise AssertionError("the inflow cell's tile is level {}".format(
                lv2[70 // tile, 90 // tile]))
        if lv2[0, 0] != lv[0, 0] or lv2[0, 0] == 0:
            raise AssertionError("a far tile changed: {} -> {}".format(lv[0, 0], lv2[0, 0]))
    finally:
        shutil.rmtree(d0, ignore_errors=True)


def test_boann_qtbuild_run_on_a_given_block_map():
    """`boann mesh`, then `boann run` on the block map it wrote, edited (levels = ...), with both
    quadtree solvers: the run finishes and run.json is written. It stopped after its last step
    with a TypeError, before the products and run.json: the map's own name came under the
    block_map of the files the run writes (review #78). block_map in the stats stays the list of
    files written; qt_levels names the map given."""
    _need_cpu_build()
    for solver in ("fvq", "accq"):
        d = tempfile.mkdtemp(prefix="qtlv_")
        try:
            acc = "acc" if solver == "accq" else None
            p = _toml_case(d, ['kind = "quadtree"', 'coarsest = 20.0', 'tol = 0.3',
                               'block_map = "mine"'], acc)
            if cli.main(["boann", "mesh", p]) != 0:
                raise AssertionError("boann mesh failed")
            mine = os.path.join(d, "mine.asc")
            with open(mine) as f:
                head, rows = [f.readline() for _ in range(6)], np.loadtxt(f, ndmin=2)
            if rows[1, -1] <= 5.0:
                raise AssertionError("the far tile is not coarse: {}".format(rows))
            rows[1, -1] = 5.0                              # the edit: a fine tile far downstream
            with open(mine, "w") as f:
                f.writelines(head + [" ".join("{:g}".format(v) for v in r) + "\n" for r in rows])
            p = _toml_case(d, ['kind = "quadtree"', 'coarsest = 20.0', 'levels = "mine.asc"',
                               'block_map = "results/blocks"'], acc)
            sj = os.path.join(d, "stats.json")
            if cli.main(["boann", "run", p, "--quiet", "--backend", "cpu",
                         "--stats-json", sj]) != 0:
                raise AssertionError("{}: boann run failed".format(solver))
            res = os.path.join(d, "results")
            runs = [n for n in os.listdir(res) if n.endswith("_run.json")]
            if len(runs) != 1:
                raise AssertionError("{}: run.json is not there: {}".format(solver, runs))
            with open(os.path.join(res, runs[0])) as f:
                run = json.load(f)
            with open(sj) as f:
                qt = json.load(f)["quadtree"]
            if run["solver"] != solver or run["steps"] < 1 or \
                    "mine.asc" not in [os.path.basename(e["path"]) for e in run["inputs"]]:
                raise AssertionError("{}: run.json: {}".format(solver, run))
            if [os.path.basename(q) for q in qt["block_map"]] != [
                    "blocks.asc", "blocks.tif", "blocks.geojson"] or qt["qt_levels"] != "mine.asc":
                raise AssertionError("{}: {}".format(solver, qt))
            with open(os.path.join(res, "blocks.asc")) as f:
                ran = np.loadtxt(f, skiprows=6, ndmin=2)
            if ran[1, -1] != 5.0 or ran.max() <= 5.0 or len(qt["cells_by_size"]) < 2:
                raise AssertionError("{}: the run is not on the map given: {}".format(solver, ran))
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_qtbuild_block_map_reads_back_at_any_cell_size():
    """The levels of a block map come back from its own file on cells that are no round number, and
    from one written with 3 decimals, as all were up to 16.0.1, also under a qt_coarsest typed
    that way. 13.333 on 10/3 m cells was read as the level below 13.3333: finer cells
    than asked for, silently. A round cell size is still written with 3 decimals."""
    d0 = tempfile.mkdtemp(prefix="qtdx_")
    try:
        lv = np.array([[0, 1, 2, 3], [3, 2, 1, 0]])
        z = np.zeros((32, 64))
        for dx in (0.9144, 10 / 3, 2 / 3, 9.2592593, 0.3048006, 0.0125, 1.0, 2.0, 3.048, 5.0, 30.922):
            d = _deck_obj(z, dx=dx)
            p = qtbuild.write_block_map(os.path.join(d0, "b"), lv, d, 16)[0]
            got = qtbuild.read_levels(p, d, 16, 3)
            if not np.array_equal(got, lv):
                raise AssertionError("dx {}: {} read back as {}".format(dx, lv[0], got[0]))
            if dx == 5.0:
                with open(p) as f:
                    if f.read().splitlines()[6] != "5.000 10.000 20.000 40.000":
                        raise AssertionError("the 5 m map is not written as it was")
            if dx > 0.1:
                np.savetxt(p, dx * 2.0 ** lv, fmt="%.3f", comments="", header=(
                    "ncols 4\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 1\nNODATA_value -9999"))
                got = qtbuild.read_levels(p, d, 16, 3)
                if not np.array_equal(got, lv):
                    raise AssertionError("dx {}, 3 decimals: {}".format(dx, got[0]))
                for k in (1, 2, 3):
                    o = qtbuild.options(_deck_obj(z, dx=dx, par={
                        "qt_coarsest": "{:.3f}".format(dx * 2 ** k), "qt_levels": p}))
                    if o["kmax"] != k:
                        raise AssertionError("dx {}: coarsest {:.3f} gives level {}".format(
                            dx, dx * 2 ** k, o["kmax"]))
        if [qtbuild.level_of(c, 5.0, 3) for c in (5, 9.99, 10, 19.9, 39.9, 40, 100)] != \
                [0, 0, 1, 1, 2, 3, 3]:
            raise AssertionError("a size between two levels takes the finer")
    finally:
        shutil.rmtree(d0, ignore_errors=True)


def test_boann_qtbuild_flags_off_words():
    """qt_channels and qt_dryskip are off for the words a NIT flag is: 0.0 (what a TOML case's 0
    was written as up to 16.0.1), no, off, False. 0.0 turned the channel rule on and left the
    dry-tile skip on."""
    _need_cpu_build()
    from boann.hydro import engine_accq
    from boann.hydro import engine_fvq
    z = np.zeros((32, 32))
    for w in ("0", "0.0", "no", "off", "False", "false"):
        if qtbuild.options(_deck_obj(z, par={"qt_channels": w}))["channels"]:
            raise AssertionError("qt_channels {} is on".format(w))
    for w in (True, "1", "yes"):
        if not qtbuild.options(_deck_obj(z, par={"qt_channels": w}))["channels"]:
            raise AssertionError("qt_channels {} is off".format(w))
    if qtbuild.options(_deck_obj(z))["channels"]:
        raise AssertionError("qt_channels is on without the word")
    for name, eng in (("fvq", engine_fvq), ("accq", engine_accq)):
        seen = []
        was = eng.Engine._skip_setup

        def setup(self, *a, **k):
            was(self, *a, **k)
            seen.append(int(self.p.skip))
        d = tempfile.mkdtemp(prefix="qtoff_")
        eng.Engine._skip_setup = setup
        try:
            p = os.path.join(d, "case.par")
            cli.main(["boann", "convert", _toml_case(d, ['kind = "quadtree"']), "-o", p])
            with open(p) as f:
                text = f.read().replace("300.0", "5.0")
            for w in ("", "qt_dryskip 1\n", "qt_dryskip 0\n", "qt_dryskip 0.0\n"):
                with open(p, "w") as f:
                    f.write(text + w)
                if cli.main(["boann", "run", p, "--solver", name, "--quiet", "--backend",
                             "cpu"]) != 0:
                    raise AssertionError("{} {!r}: the run failed".format(name, w))
        finally:
            eng.Engine._skip_setup = was
            shutil.rmtree(d, ignore_errors=True)
        if seen != [1, 1, 0, 0]:
            raise AssertionError("{}: dry-tile skip for none, 1, 0, 0.0: {}".format(name, seen))


def test_boann_qtbuild_block_map_never_over_the_decks_own_file():
    """An edited block map given back under the name the run writes its own to (by default
    <resroot>_blocks, or block_map): the file stays as the user left it, run.json holds its hash,
    and the run's map goes to STEM_run, which the log says; `boann mesh` does the same, and a
    qt_areas file is as safe. The run wrote over the edit without a word (review #78)."""
    _need_cpu_build()
    for solver, stem in (("fvq", "results/blocks"), ("accq", None)):
        d = tempfile.mkdtemp(prefix="qtown_")
        try:
            acc = "acc" if solver == "accq" else None
            name = os.path.basename(stem) if stem else "run_blocks"
            mesh = ['kind = "quadtree"', 'coarsest = 20.0', 'tol = 0.3'] + (
                ['block_map = "{}"'.format(stem)] if stem else [])
            if cli.main(["boann", "mesh", _toml_case(d, mesh, acc)]) != 0:
                raise AssertionError("boann mesh failed")
            mine = os.path.join(d, "results", name + ".asc")
            with open(mine) as f:
                head, rows = [f.readline() for _ in range(6)], np.loadtxt(f, ndmin=2)
            rows[:] = 20.0                    # the edit; the run makes tiles by the start water fine
            with open(mine, "w") as f:
                f.writelines(head + [" ".join("{:g}".format(v) for v in r) + "\n" for r in rows])
            with open(mine, "rb") as f:
                edited = f.read()
            p = _toml_case(d, mesh + ['levels = "results/{}.asc"'.format(name)], acc)
            for cmd in (["mesh", p], ["run", p, "--backend", "cpu"], ["run", p, "--backend", "cpu"]):
                said = io.StringIO()
                with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
                    code = cli.main(["boann"] + cmd)
                if code != 0:
                    raise AssertionError("{} {} failed: {}".format(solver, cmd[0], said.getvalue()))
                with open(mine, "rb") as f:
                    if f.read() != edited:
                        raise AssertionError("{}: boann {} wrote over the block map given".format(
                            solver, cmd[0]))
                if name + "_run.asc" not in said.getvalue() or "qt_levels" not in said.getvalue():
                    raise AssertionError("{} {}: not said: {}".format(solver, cmd[0], said.getvalue()))
            with open(os.path.join(d, "results", name + "_run.asc")) as f:
                ran = np.loadtxt(f, skiprows=6, ndmin=2)
            if ran.min() != 5.0 or ran.max() != 20.0:
                raise AssertionError("{}: the run's own map: {}".format(solver, ran))
            for n in os.listdir(os.path.join(d, "results")):
                if n.endswith("_run.json"):
                    with open(os.path.join(d, "results", n)) as f:
                        run = json.load(f)
            got = [e["sha256"] for e in run["inputs"] if e["key"] == "qt_levels"]
            if got != [hashlib.sha256(edited).hexdigest()]:
                raise AssertionError("{}: run.json's hash of the map: {}".format(solver, got))
        finally:
            shutil.rmtree(d, ignore_errors=True)
    # the .geojson beside it given back as areas; a name that is nobody's input stays
    d0 = tempfile.mkdtemp(prefix="qtownb_")
    try:
        stem = os.path.join(d0, "towns")
        with open(stem + ".geojson", "w") as f:
            f.write("{}")
        for areas, want in ((stem + ".geojson", stem + "_run"), (stem + "2.geojson", stem)):
            got = qtbuild.blockmap_stem(_deck_obj(_plain(), par={"qt_blockmap": stem,
                                                                 "qt_areas": areas}))
            if got != want:
                raise AssertionError("areas {}: {}".format(areas, got))
    finally:
        shutil.rmtree(d0, ignore_errors=True)


def _toml_case(d, mesh, solver=None):
    ny, nx, dx = 48, 96, 5.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.004 * (nx - xx) * dx + 0.01 * np.abs(yy - 24) * dx
    h = np.where(xx < 10, np.maximum(z[24, 0] + 2 - z, 0), 0.0)
    _asc(os.path.join(d, "dem.asc"), z, dx)
    _asc(os.path.join(d, "start.asc"), h, dx)
    lines = ['[domain]', 'dem = "dem.asc"', 'start = "start.asc"', 'roughness = 0.035',
             '[time]', 'sim_time = 300.0', '[output]', 'saveint = 300.0', 'outputs = "none"',
             '[mesh]'] + mesh
    if solver:
        lines += ['[solver]', 'name = "{}"'.format(solver)]
    p = os.path.join(d, "case.toml")
    with open(p, "w") as f:
        f.write("\n".join(lines) + "\n")
    return p


def test_boann_qtbuild_toml_mesh_table():
    d = tempfile.mkdtemp(prefix="qtbt_")
    try:
        p = _toml_case(d, ['kind = "quadtree"', 'finest = 5.0', 'coarsest = 20.0', 'tol = 0.3',
                           'refine_channels = false', 'point_radius = 100.0',
                           'block_map = "results/blocks"'])
        lines, name, _b, _n = tomldeck.read_case(p)
        kw = dict(lines)
        if name != "fvq" or kw.get("qt_coarsest") != "20.0" or "qt_channels" in kw \
                or not kw.get("qt_blockmap", "").endswith("blocks"):
            raise AssertionError("{} {}".format(name, kw))
        for mesh, solver, word, want in (([], "acc", None, "acc"),
                                         (['kind = "quadtree"'], "acc", None, "accq"),
                                         (['kind = "quadtree"'], "nit", "FV1 or the ACC", None),
                                         (['tol = 0.2'], None, "quadtree", None),
                                         (['kind = "octree"'], None, "kind", None)):
            p = _toml_case(d, mesh, solver)
            try:
                lines, name, _b, _n = tomldeck.read_case(p)
                if word is not None:
                    raise AssertionError("accepted {}".format(mesh))
                if name != want:
                    raise AssertionError(name)
            except tomldeck.TomlError as e:
                if word is None or word not in str(e):
                    raise AssertionError(str(e))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_qtbuild_mesh_command_and_run():
    """`boann mesh` writes the block map without running; `boann run` on the same case runs the
    quadtree FV1 and its stats name the block map; a finest that is not the DEM's cell stops"""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="qtbc_")
    try:
        p = _toml_case(d, ['kind = "quadtree"', 'finest = 5.0', 'coarsest = 20.0', 'tol = 0.3',
                           'block_map = "results/blocks"'])
        if cli.main(["boann", "mesh", p]) != 0:
            raise AssertionError("boann mesh failed")
        res = os.path.join(d, "results")
        for ext in (".asc", ".tif", ".geojson"):
            if not os.path.isfile(os.path.join(res, "blocks" + ext)):
                raise AssertionError("no blocks" + ext)
        if os.path.isfile(os.path.join(res, "run.max")):
            raise AssertionError("boann mesh ran the case")
        sj = os.path.join(d, "stats.json")
        if cli.main(["boann", "run", p, "--quiet", "--stats-json", sj]) != 0:
            raise AssertionError("boann run failed")
        with open(sj) as f:
            st = json.load(f)
        if st["solver"] != "fvq" or len(st["quadtree"]["cells_by_size"]) < 2:
            raise AssertionError("{} {}".format(st["solver"], st.get("quadtree")))
        p = _toml_case(d, ['kind = "quadtree"', 'finest = 2.0'])
        if cli.main(["boann", "mesh", p]) == 0:
            raise AssertionError("a finest that is not the DEM's cell was accepted")
    finally:
        shutil.rmtree(d, ignore_errors=True)
