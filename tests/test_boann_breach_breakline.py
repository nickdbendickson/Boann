"""An in-terrain breach through an embankment that is a breakline (breakline.NotchFaces).

The bed fell but the crest on the cell faces stayed, so the breach stayed shut on every engine while
the .bed showed it open. A crest face on an edge of a breach cell now falls with the notch. Checked on
real runs: a pool behind a wall that is a breakline on flat ground passes the water that the same wall
in the DEM passes; before the breach starts, and off the notch, the line holds; a weir on the notch
keeps its crest and the run says so."""
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import bc9
from boann.hydro import breakline as bl
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_accq as eaq
from boann.hydro import engine_fv as efv
from boann.hydro import engine_fvq as efq
from boann.hydro import outputs
from boann.hydro.cases import read_asc, write_asc
from test_boann_accq import _need_cpu_build
from common import Skip

NY, NX, DX = 20, 40, 10.0
WALL = 14                       # the breach cells' column; the line runs along its west side
RUN = {"acc": lambda p, b: e9.run_par(p, backend=b),
       "accq": lambda p, b: eaq.run_par(p, backend=b),
       "fv1": lambda p, b: efv.run_par(p, backend=b, order=1),
       "fv2": lambda p, b: efv.run_par(p, backend=b, order=2),
       "fv2h": lambda p, b: efv.run_par(p, backend=b, order=2, one_stage=True),
       "dg2": lambda p, b: efv.run_par(p, backend=b, order=3),
       "fvq": lambda p, b: efq.run_par(p, backend=b)}


def _run(kind, wall="line", sim=300.0, backend="cpu", weir_c=None, structure=None, col=WALL,
         lines=None, **spec):
    """(stats, final depths, bytes of the grids) of a walled flat basin, bed 10 m, with 4 m of water
    west of a wall 15 m high: a breakline ("line"; lines: the coordinates of others instead), the
    breach cells' own bed ("dem") or none."""
    d = tempfile.mkdtemp(prefix="brbl_{}_".format(kind))
    try:
        z = np.full((NY, NX), 10.0)
        z[0, :] = z[-1, :] = z[:, 0] = z[:, -1] = 20.0
        if wall == "dem":
            z[1:-1, WALL] = 15.0
        h = np.zeros_like(z)
        h[1:-1, 1:WALL] = 4.0
        for name, a in (("dem.asc", z), ("start.asc", h), ("pool.asc", (h > 0) * 1.0)):
            write_asc(os.path.join(d, name), a, 0.0, 0.0, DX, fmt="%.4f")
        words = ["DEMfile dem.asc", "resroot r", "dirroot out", "sim_time {}".format(sim),
                 "initial_tstep 1.0", "massint 50", "saveint {}".format(sim), "fpfric 0.04",
                 "startfile start.asc", "z_units metres", "xy_units metres", "qt_tol 0.05"]
        if wall == "line":
            x = WALL * DX
            _geojson(os.path.join(d, "l.geojson"), [[x, 0.0, 15.0], [x, NY * DX, 15.0]],
                     {"name": "levee"}, lines)
            words.append("breaklinefile l.geojson")
            if weir_c:
                words.append("breakline_weir_c {}".format(weir_c))
        if structure:
            _geojson(os.path.join(d, "s.geojson"), *structure)
            words.append("structurefile s.geojson")
        if spec.pop("breach", True):
            sp = dict(version=1, start_s=0.0, formation_s=60.0, invert_start_m=15.0,
                      invert_final_m=10.0, bottom_width_final_m=60.0, side_slope_h=0.5, update_s=5.0,
                      pool_mask="pool.asc",
                      cells=[[r, col, (r + 0.5 - NY / 2) * DX] for r in range(1, NY - 1)])
            with open(os.path.join(d, "b.json"), "w", encoding="utf-8") as f:
                json.dump(dict(sp, **spec), f)
            words.append("breachfile b.json")
        par = os.path.join(d, "run.par")
        with open(par, "w", encoding="utf-8") as f:
            f.write("\n".join(words) + "\n")
        s = RUN[kind](par, backend)
        assert s["backend"] == backend, s["backend"]
        out = {}
        for name in sorted(os.listdir(os.path.join(d, "out"))):
            if name.rsplit(".", 1)[-1] in ("max", "maxVc", "mxe", "wd", "mass", "bed", "pool"):
                with open(os.path.join(d, "out", name), "rb") as f:
                    out[name] = f.read()
        return s, read_asc(os.path.join(d, "out", "r-0001.wd")), out
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _geojson(path, xy, props, lines=None):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": props,
             "geometry": {"type": "LineString", "coordinates": c}} for c in lines or [xy]]}, f)


def _passed(h):
    """m3 of water east of the wall"""
    return float(h[1:-1, WALL + 1:-1].sum()) * DX * DX


def _opens_like_the_dem_wall(kind, backend="cpu"):
    s, h, _ = _run(kind, backend=backend)
    s0, h0, _ = _run(kind, wall="dem", backend=backend)
    q, q0 = _passed(h), _passed(h0)
    print("  {} on {}: {:.0f} m3 through the breakline, {:.0f} m3 through the DEM wall".format(
        kind, backend, q, q0))
    if not q > 0.0:
        raise AssertionError("{}: no water passed the breach: the breakline is still shut".format(kind))
    if abs(q - q0) > 0.15 * q0:
        raise AssertionError("{}: {:.0f} m3 passed the breakline, {:.0f} m3 the DEM wall".format(
            kind, q, q0))
    vol = s["initial_volume_m3"]
    if abs(s["mass_error_m3"]) > 1e-4 * vol:
        raise AssertionError("{}: volume error {} m3".format(kind, s["mass_error_m3"]))
    b = s["breaklines"]["breach"]
    # the bottom is 60 m wide, 6 cells; the sides climb 5 m over 2.5 m, so no more cells are cut
    if b["faces"] != 6 or b["lowest_crest_m"] != 10.0:
        raise AssertionError("{}: {}".format(kind, b))


def test_boann_breach_opens_a_breakline_acc():
    _need_cpu_build()
    _opens_like_the_dem_wall("acc")


def test_boann_breach_opens_a_breakline_accq():
    _need_cpu_build()
    _opens_like_the_dem_wall("accq")


def test_boann_breach_opens_a_breakline_fv1():
    _need_cpu_build()
    _opens_like_the_dem_wall("fv1")


def test_boann_breach_opens_a_breakline_fv2():
    _need_cpu_build()
    _opens_like_the_dem_wall("fv2")


def test_boann_breach_opens_a_breakline_fv2h():
    _need_cpu_build()
    _opens_like_the_dem_wall("fv2h")


def test_boann_breach_opens_a_breakline_dg2():
    _need_cpu_build()
    _opens_like_the_dem_wall("dg2")


def test_boann_breach_opens_a_breakline_fvq():
    _need_cpu_build()
    _opens_like_the_dem_wall("fvq")


def test_boann_breach_opens_a_breakline_opencl():
    """The cut reaches the GPU's crests, with zero-copy buffers and with copies (a discrete card)."""
    from boann.hydro import opencl_backend as ocl
    ok, why = ocl.opencl_available()
    if not ok:
        raise Skip("no OpenCL GPU here ({})".format(why))
    _need_cpu_build()
    was = os.environ.get("DAMSAFETY_MF_CL_ZEROCOPY")
    try:
        for zc in ("1", "0"):
            os.environ["DAMSAFETY_MF_CL_ZEROCOPY"] = zc
            for kind in RUN:
                q = _passed(_run(kind, backend="opencl")[1])
                q0 = _passed(_run(kind)[1])
                if not abs(q - q0) < 0.02 * q0:
                    raise AssertionError("{} zero-copy {}: {:.0f} m3, CPU {:.0f} m3".format(
                        kind, zc, q, q0))
    finally:
        os.environ.pop("DAMSAFETY_MF_CL_ZEROCOPY", None)
        if was is not None:
            os.environ["DAMSAFETY_MF_CL_ZEROCOPY"] = was


def test_boann_breach_that_takes_the_whole_line_leaves_the_run_without_it():
    """A notch that takes the whole line out at t = 0, the ground on both its sides with it: every
    grid is, byte for byte, the run's without the breakline (also of a line with its own weir_c,
    which the quadtree does not take)."""
    _need_cpu_build()
    k = dict(formation_s=0.0, bottom_width_final_m=1000.0, side_slope_h=0.0, sim=120.0,
             invert_final_m=9.3, cells=[[r, c, 0.0] for r in range(1, NY - 1)
                                        for c in (WALL - 1, WALL)])
    for kind in RUN:
        b = _run(kind, wall="none", **k)[2]
        for wc in (None,) if kind in ("accq", "fvq") else (None, 1.4):
            a = _run(kind, weir_c=wc, **k)[2]
            for name in a:
                if a[name] != b[name]:
                    raise AssertionError("{} weir_c {}: {} differs".format(kind, wc, name))


def test_boann_breach_leaves_the_breakline_alone_until_it_starts_and_off_the_notch():
    """Up to start_s, with a level trigger that never fires, and off the notch, the line holds: the
    run is the one with the line and no breach, byte for byte."""
    _need_cpu_build()
    for kind in RUN:
        none = _run(kind, sim=100.0, breach=False)[2]
        for spec in (dict(start_s=500.0), dict(trigger_level_m=14.9)):
            s, h, out = _run(kind, sim=100.0, **spec)
            if _passed(h) != 0.0:
                raise AssertionError("{} {}: the line leaked {} m3".format(kind, spec, _passed(h)))
            if s["breaklines"]["breach"] != {"faces": 0, "lowest_crest_m": None}:
                raise AssertionError((kind, s["breaklines"]))
            bad = [n for n in none if out[n] != none[n]]
            if bad:
                raise AssertionError("{} {}: {} differ".format(kind, spec, bad))
        # a level trigger met by the pool opens it from the time it fires
        s, h, _ = _run(kind, trigger_level_m=13.5, trigger_duration_s=20.0)
        if not _passed(h) > 0.0 or s["breaklines"]["breach"]["faces"] != 6:
            raise AssertionError("{}: the triggered breach stayed shut".format(kind))


def test_boann_breach_cuts_a_stepped_line():
    """A line at 45 degrees, a staircase of x and y faces: each face on an edge of a breach cell falls
    to the lower notch of its two cells, the others keep their crest; none ever rises."""
    nx = 12
    crest = {}
    for k in range(2, 9):                      # the staircase west and north of cells (k, k)
        crest[(0, k * (nx + 1) + k)] = 15.0
        crest[(1, k * nx + k)] = 15.0
    cells = [(k, k) for k in range(4, 7)] + [(4, 5)]
    f = bl.NotchFaces(crest, [r for r, _c in cells], [c for _r, c in cells], nx)
    if len(f) != 6:                             # (4, 5) has (5, 5)'s north face, and none of its own
        raise AssertionError(f.key)
    notch = np.array([13.0, 12.0, np.nan, 11.0])
    f.lower(notch)
    got = {(int(k) & 1, int(k) >> 1): v for k, v in zip(f.key, f.z)}
    want = {(0, 4 * (nx + 1) + 4): 13.0, (1, 4 * nx + 4): 13.0, (0, 5 * (nx + 1) + 5): 12.0,
            (1, 5 * nx + 5): 11.0,              # (4, 5) is lower there than (5, 5)
            (0, 6 * (nx + 1) + 6): 15.0, (1, 6 * nx + 6): 15.0}
    if {k: got[k] for k in want} != want:
        raise AssertionError(got)
    if f.lower(notch + 1.0).size or got != {(int(k) & 1, int(k) >> 1): v
                                            for k, v in zip(f.key, f.z)}:
        raise AssertionError("a crest rose again")


def _warned(stats, words):
    said = [w for w in outputs.manifest_warnings(stats, 0.0, None) if words in w]
    if len(said) != 1:
        raise AssertionError("{!r} warnings: {}".format(words, said or stats.get("breaklines")))
    return said[0]


def test_boann_breach_does_not_remove_a_weir_and_says_so():
    """A weir (or gate) of the structurefile on the notch keeps its crest; run.json warns."""
    _need_cpu_build()
    x = WALL * DX
    weir = ([[x, 0.0, 15.0], [x, NY * DX, 15.0]], {"type": "weir", "name": "spill"})
    for kind in ("acc", "fv1", "fv2", "fv2h", "dg2"):
        s, h, _ = _run(kind, sim=100.0, structure=weir)
        if _passed(h) != 0.0:
            raise AssertionError("{}: the weir was cut: {} m3".format(kind, _passed(h)))
        _warned(s, "keep their own crest and law")


def test_boann_breach_beside_a_breakline_it_does_not_touch_warns():
    _need_cpu_build()
    s, _h, _ = _run("acc", sim=50.0, col=WALL + 2)
    _warned(s, "cuts none")
    s, _h, _ = _run("acc", sim=50.0, col=WALL + 12)
    if (s["breaklines"].get("warnings") or []) != []:
        raise AssertionError(s["breaklines"])


def _notes(stats):
    return [w for w in stats["breaklines"].get("warnings") or [] if "hold the water back" in w]


def _shoulders(gap=2):
    """A road with a breakline on each shoulder, gap cells apart."""
    return [[[x * DX, 0.0, 15.0], [x * DX, NY * DX, 15.0]] for x in (WALL, WALL + gap)]


def test_boann_breach_behind_a_second_breakline_warns():
    """Breach cells along one shoulder of a road only: the other shoulder's breakline holds the water,
    and every engine says so, with the cells to list. With both listed the breach opens and there is
    no warning (before: no message in either)."""
    _need_cpu_build()
    both = [[r, c, (r + 0.5 - NY / 2) * DX] for r in range(1, NY - 1) for c in (WALL, WALL + 1)]
    for kind in RUN:
        s, h, _ = _run(kind, lines=_shoulders())
        if float(h[1:-1, WALL + 2:-1].sum()) * DX * DX > 0.02 * _passed(_run(kind, sim=300.0)[1]):
            raise AssertionError("{}: the second line did not hold the water".format(kind))
        said = _notes(s)
        if len(said) != 1 or "6 breakline face(s)" not in said[0] or "[7, 15] and [7, 16]" not in said[0]:
            raise AssertionError((kind, said))
        s, h, _ = _run(kind, lines=_shoulders(), cells=both)
        if not float(h[1:-1, WALL + 2:-1].sum()) * DX * DX > 1000.0 or _notes(s):
            raise AssertionError((kind, float(h[1:-1, WALL + 2:-1].sum()), _notes(s)))


class _FakeBreach:
    """What notch_faces reads of a breach: every listed cell cut to 10 m."""

    def __init__(self, cells, shape):
        self.rows = np.array([r for r, _c in cells])
        self.cols = np.array([c for _r, c in cells])
        self.valid = np.ones(shape, bool)

    def final_notch(self):
        return np.full(len(self.rows), 10.0)


def test_boann_breach_second_line_check_leaves_the_cut_line_alone():
    """The cut line carrying on past the ends of the notch does not warn, straight, at an angle, in
    steps or bent back round the notch, nor does a line that meets it end on or a second one out of
    reach; a second line across the way out does, at any angle and on either side."""
    n = 40
    g = bc9.Grid(n, n, 10.0, 0.0, 0.0)
    z = np.zeros((n, n))

    def said(cells, *lines):
        crest = bl.place([bl.Line("l", [(10.0 * x, 10.0 * (n - y)) for x, y in xy], None, 15.0)
                          for xy in lines], g, z)
        notes = []
        if bl.notch_faces(crest, _FakeBreach(cells, (n, n)), n, None, notes) is None:
            raise AssertionError("the breach cuts no line")
        return len(notes)

    col = [(r, 20) for r in range(17, 23)]
    diag = [(k, k) for k in range(17, 23)]
    apex = [(r, 20) for r in range(19, 21)]
    down = [(20, 0), (20, 40)]
    for cells, lines in ((col, [down]), (diag, [[(0, 0), (40, 40)]]),
                         (col, [[(18, 0), (20, 20), (23, 40)]]),        # steps through the notch
                         (diag, [[(13, 0), (27, 40)], [(0, 0), (40, 40)]][1:]),
                         (apex, [[(20, 0), (20, 21), (22, 21), (22, 0)][:3]]),   # turns off beside it
                         (apex, [[(30, 5), (20, 20), (30, 35)]]),       # a sharp bend at the notch
                         (apex, [[(20, 17), (22, 17), (22, 23), (20, 23), (20, 17)]]),   # a ring
                         (col, [down, [(20, 14), (40, 14)]]),           # another line meets it
                         (col, [down, [(25, 0), (25, 40)]])):           # 4 cells past the breach's
        if said(cells, *lines):
            raise AssertionError(("a false warning", lines))
    for cells, lines in ((col, [down, [(22, 0), (22, 40)]]), (col, [down, [(18, 0), (18, 40)]]),
                         (col, [down, [(24, 0), (24, 40)]]), (col, [down, [(24, 0), (20.6, 40)]]),
                         (diag, [[(0, 0), (40, 40)], [(3, 0), (40, 37)]])):
        if said(cells, *lines) != 1:
            raise AssertionError(("no warning", lines))


def _slanted(deg, listed, ny=60, nx=80, gap=20.0):
    """(two lines gap m apart at an angle to the grid, the breach cells within 8 m of the first `listed` of
    them along 100 m, the distance of each cell past the first line)."""
    t = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    n = np.array([-t[1], t[0]])
    r, c = np.mgrid[0:ny, 0:nx]
    x, y = (c + 0.5) * DX - 400.0, (ny - r - 0.5) * DX - 300.0
    s, d = x * t[0] + y * t[1], x * n[0] + y * n[1]
    lines = [[[400.0 + e * t[0] + o * n[0], 300.0 + e * t[1] + o * n[1], 15.0] for e in (-700.0, 700.0)]
             for o in (0.0, gap)]
    cells = [[int(j), int(i), float(s[j, i])] for j, i in np.argwhere(
        (abs(s) <= 50.0) & np.any([abs(d - o) <= 8.0 for o in (0.0, gap)[:listed]], axis=0))]
    return lines, cells, d


def test_boann_breach_through_both_shoulders_at_an_angle_does_not_warn():
    """The two shoulders of a road at an angle to the grid step past each other, so a few faces of one
    stand beside the opening in the other. With the cells along both listed the breach is open and
    nothing warns; with those along one the other holds the water, and the run says so (before: a
    warning in both at 20, 30 and 60 degrees)."""
    _need_cpu_build()
    ny, nx = 60, 80
    g = bc9.Grid(nx, ny, DX, 0.0, 0.0)
    z = np.full((ny, nx), 10.0)
    for deg in range(0, 180, 10):
        for listed in (1, 2):
            lines, cells, _d = _slanted(deg, listed)
            crest = bl.place([bl.Line("l", [p[:2] for p in c], None, 15.0) for c in lines], g, z)
            notes = []
            bl.notch_faces(crest, _FakeBreach([c[:2] for c in cells], (ny, nx)), nx, None, notes)
            if len(notes) != 2 - listed:
                raise AssertionError((deg, listed, notes))
    # the breach cuts the first of three lines and the second: the third still holds the water
    lines, cells, _d = _slanted(30, 2)
    third = [[p[0] - 0.5 * 40.0, p[1] + 0.75 ** 0.5 * 40.0] for p in lines[0]]
    crest = bl.place([bl.Line("l", [p[:2] for p in c], None, 15.0) for c in lines + [third]], g, z)
    notes = []
    bl.notch_faces(crest, _FakeBreach([c[:2] for c in cells], (ny, nx)), nx, None, notes)
    if len(notes) != 1:
        raise AssertionError(notes)
    # and in runs
    for listed in (1, 2):
        lines, cells, d = _slanted(20, listed)
        for kind in ("acc", "fv1"):
            q, said = _slanted_run(kind, z, lines, cells, d)
            if (q > 20000.0, len(said)) != ((False, 1) if listed == 1 else (True, 0)) or \
                    (listed == 1 and q > 100.0):
                raise AssertionError((kind, listed, q, said))


def _slanted_run(kind, z, lines, cells, d):
    """(m3 past the first line, the notes) with 4 m of water behind the second."""
    z = z.copy()
    z[0] = z[-1] = z[:, 0] = z[:, -1] = 20.0
    h = np.where((d > 25.0) & (z < 15.0), 4.0, 0.0)
    t = tempfile.mkdtemp(prefix="brsl_")
    try:
        for name, a in (("dem.asc", z), ("start.asc", h), ("pool.asc", (h > 0) * 1.0)):
            write_asc(os.path.join(t, name), a, 0.0, 0.0, DX, fmt="%.4f")
        _geojson(os.path.join(t, "l.geojson"), None, {"name": "shoulder"}, lines)
        with open(os.path.join(t, "b.json"), "w", encoding="utf-8") as f:
            json.dump(dict(version=1, start_s=0.0, formation_s=20.0, invert_start_m=15.0,
                           invert_final_m=10.0, bottom_width_final_m=60.0, side_slope_h=0.5,
                           update_s=5.0, pool_mask="pool.asc", cells=cells), f)
        par = os.path.join(t, "run.par")
        with open(par, "w", encoding="utf-8") as f:
            f.write("\n".join(["DEMfile dem.asc", "resroot r", "dirroot out", "sim_time 100",
                               "initial_tstep 1.0", "massint 50", "saveint 100", "fpfric 0.04",
                               "startfile start.asc", "z_units metres", "xy_units metres",
                               "breaklinefile l.geojson", "breachfile b.json"]) + "\n")
        s = RUN[kind](par, "cpu")
        return float(read_asc(os.path.join(t, "out", "r-0001.wd"))[d < -5.0].sum()) * DX * DX, _notes(s)
    finally:
        shutil.rmtree(t, ignore_errors=True)


def test_boann_breach_where_a_low_road_took_the_breakline_does_not_warn():
    """A road on the breakline's faces, its crest the ground, whether along the whole line or only at
    the notch: the breach is open and nothing warns that a line may hold the water (before: 'no
    breakline runs along an edge of a breach cell ... 12 face(s) ... may hold the water back')."""
    _need_cpu_build()
    x = WALL * DX
    for y0, y1 in ((0.0, NY * DX), (60.0, 140.0)):
        road = ([[x, y0], [x, y1]], {"type": "road", "name": "track"})
        for kind in ("acc", "fv1"):
            s, h, _ = _run(kind, sim=100.0, structure=road)
            if not _passed(h) > 1000.0 or _notes(s):
                raise AssertionError((kind, y0, _passed(h), _notes(s)))


def test_boann_breach_at_once_or_with_a_cell_given_twice_runs():
    """formation_s 0 never uses the start invert, so one below the final invert runs, and so does a
    breach cell given twice with one offset: each byte for byte the run of the plain file, on every
    engine (before: both stopped, the first saying the notch would not fall)."""
    _need_cpu_build()
    k = dict(formation_s=0.0, sim=50.0)
    cells = [[r, WALL, (r + 0.5 - NY / 2) * DX] for r in range(1, NY - 1)]
    for kind in RUN:
        a = _run(kind, **k)[2]
        for spec in (dict(invert_start_m=0.0), dict(cells=cells + cells[5:7])):
            b = _run(kind, **dict(k, **spec))[2]
            bad = [n for n in a if a[n] != b[n]]
            if bad:
                raise AssertionError((kind, spec, bad))
