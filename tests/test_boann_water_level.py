"""Boann water-level (stage) boundary (Boann 6.8.0): LISFLOOD-FP's HFIX / HVAR .bci edge lines,
"W <y1> <y2> HFIX <level>" and "W <y1> <y2> HVAR <series>" (likewise N / S / E), which hold the
edge cells they cover at a water-surface elevation that water flows across both ways. ACC uses
LISFLOOD-FP 8.3's acceleration boundary face (boundary.cpp); FV1 / FV2 / DG2 use a Riemann-invariant
water-level ghost cell (Boann 9 spec edge table, Toro 2001; Boann 8.5.0) and their own HLLC flux. Checked on the CPU build of the kernels:

- the .bci reader and LISFLOOD-FP's edge-cell selection (coordinate range, last line wins, a FREE
  line takes cells back, a point water level is refused);
- a lake at rest with a water-level edge at its still level stays at rest, on all four solvers,
  over an uneven bed (the single most important guard: the edge must not leak or inject);
- a dry basin fills through an HFIX edge to the level and holds it, with the water in through the
  edge equal to the water stored;
- an HVAR tide lets water in on the rise and back out on the fall, and the balance closes;
- the dry-cell / dry-tile skips give the same answer bit for bit as the whole window when the only
  water comes in at a water-level edge far from the start water;
- FV1 and DG2 take in no more than critical flow through a level along the side of a slope that drains
  out of an open edge, and stay shallow there (Boann 16.1.7);
- a level that rises above the conjugate depth of a supercritical outflow comes in against it, and one
  that stays below leaves the outflow alone (Boann 16.2.2);
- sub-grid FV refuses a deck with a water level instead of running the edge as a wall.

A deck without a water-level line is unchanged bit for bit (no buffer, Params word or kernel branch
of the water-level path runs when n_wl = 0); the golden baselines and the benchmark gate hold that.
On a Mac with a Metal GPU the GPU is checked against the CPU build."""

# Not ported (DWR @model_test; it needs the LISFLOOD-FP binary at NDBREACH_LISFLOOD, which only the Runner wires up):
#   boann_water_level_matches_lisflood_fp
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import backends as mfb
from boann.hydro import deckio
from boann.hydro import engine as mfe
from boann.hydro import bc9
from boann.hydro import engine_fv as fve
from boann.hydro import fvdeck
from boann.hydro import opencl_backend as ob
from common import Skip, need_cpu_build as _need_cpu_build

SOLVERS = ("acc", "fv1", "fv2", "fv2h", "dg2")


def _deck(folder, z, bci, bdy=None, h0=None, sim=600.0, dx=10.0, n=0.03, extra=()):
    """A deck with the given .bci text (and .bdy text), DEM z (NaN = NoData), start depth h0."""
    os.makedirs(folder, exist_ok=True)
    ny, nx = z.shape

    def asc(name, a):
        with open(os.path.join(folder, name), "w") as f:
            f.write("ncols {}\nnrows {}\nxllcorner 0\nyllcorner 0\ncellsize {}\nNODATA_value "
                    "-9999\n".format(nx, ny, dx))
            np.savetxt(f, np.where(np.isfinite(a), a, -9999.0), fmt="%.6f")
    asc("run.dem.asc", z)
    par = ["DEMfile run.dem.asc", "resroot run", "dirroot results", "sim_time {}".format(sim),
           "initial_tstep 5.0", "massint 60", "saveint {}".format(sim), "fpfric {}".format(n),
           "bcifile run.bci", "elevoff"]
    with open(os.path.join(folder, "run.bci"), "w") as f:
        f.write(bci)
    if bdy is not None:
        with open(os.path.join(folder, "run.bdy"), "w") as f:
            f.write(bdy)
        par.append("bdyfile run.bdy")
    if h0 is not None:
        asc("run.start", h0)
        par.append("startfile run.start")
    with open(os.path.join(folder, "run.par"), "w") as f:
        f.write("\n".join(par + list(extra)) + "\n")
    return os.path.join(folder, "run.par")


def _run(par, solver, **env):
    keep = {k: os.environ.get(k) for k in env}
    try:
        os.environ.update(env)
        if solver == "acc":
            return mfe.run_par(par, backend="cpu")
        return fve.run_par(par, backend="cpu", order={"fv1": 1, "dg2": 3}.get(solver, 2),
                           one_stage=solver == "fv2h")
    finally:
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _res(par, ext):
    return np.loadtxt(os.path.join(os.path.dirname(par), "results", "run." + ext), skiprows=6)


def _final_depth(par):
    """Depth at the end of the run: the last .wd snapshot (saveint = sim_time)."""
    res = os.path.join(os.path.dirname(par), "results")
    last = sorted(f for f in os.listdir(res) if f.endswith(".wd"))[-1]
    return np.loadtxt(os.path.join(res, last), skiprows=6)


def _bumpy(ny=10, nx=24):
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    return 0.4 + 0.3 * np.sin(xx / 3.0) * np.cos(yy / 2.0) + 0.01 * xx


def test_boann_water_level_reads_bci_and_picks_lisflood_cells():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "b.bci")
        with open(p, "w") as f:
            f.write("P 5 5 QVAR inflow\nW 0 100 HFIX 2.5\nN 10 40 HVAR tide\nE -1e9 1e9 FREE\n"
                    "S 0 50 HFIX 1.0\nS 20 30 FREE\nP 1 1 HFIX 3\nbad line\n")
        lv = deckio.read_bci_levels(p)
        assert lv[0] == ("W", 0.0, 100.0, "HFIX", 2.5), lv
        assert lv[1] == ("N", 10.0, 40.0, "HVAR", "tide"), lv
        assert [x[3] for x in lv] == ["HFIX", "HVAR", "FREE", "HFIX", "FREE", "HFIX"], lv
        # read_bci itself is unchanged: points, and a FREE line frees its whole edge (S too)
        pts, free = deckio.read_bci(p)
        assert pts == [(5.0, 5.0, "inflow")] and free == {"E", "S"}, (pts, free)

        # LISFLOOD-style index arithmetic (bc9): W 0 100 is clamped to the edge, all 8 rows;
        # N 10 40 is columns 1..3 (the end is exclusive); S 0 50 is columns 0..4 less the FREE
        # 20..30 (col 2). Read through the FV deck (fvdeck.wl_faces).
        z = np.zeros((8, 12))                             # 80 m tall, 120 m wide at 10 m
        bci = "W 0 100 HFIX 2.5\nN 10 40 HVAR tide\nE -1e9 1e9 FREE\nS 0 50 HFIX 1.0\nS 20 30 FREE\n"
        bdy = "# levels\ntide\n2 seconds\n1.0 0\n2.0 60\n"
        par = _deck(os.path.join(d, "sel"), z, bci, bdy=bdy)
        faces = fvdeck.wl_faces(fvdeck.Deck(par))
        got = {(f[1], f[2], f[0]) for f in faces}
        want = ({(r, 0, "W") for r in range(8)} | {(0, c, "N") for c in (1, 2, 3)}
                | {(7, c, "S") for c in (0, 1, 3, 4)})
        assert got == want, sorted(got ^ want)
        lev = {(f[1], f[2], f[0]): f[4] for f in faces if f[3] == bc9.HFIX}
        assert lev[(3, 0, "W")] == 2.5 and lev[(7, 4, "S")] == 1.0, lev
        # positions are unique per face (a corner cell has one on each of its two edges)
        ny, nx = z.shape
        assert len({fvdeck.wl_pos(f[0], f[1], f[2], ny, nx) for f in faces}) == len(faces)
        # the FV family refuses a point water level; every engine refuses an unknown HVAR series
        par = _deck(os.path.join(d, "pt"), z, "P 15 15 HFIX 3\n")
        try:
            fvdeck.Deck(par)
            raise AssertionError("a point water level was accepted")
        except mfe.EngineError as e:
            assert "point" in str(e)
        par = _deck(os.path.join(d, "nope"), z, "W 0 80 HVAR nope\n", bdy=bdy)
        for make in (fvdeck.Deck, mfe.Deck):
            try:
                make(par)
                raise AssertionError("a missing HVAR series was accepted")
            except mfe.EngineError as e:
                assert "nope" in str(e), str(e)
        # no water-level line: nothing at all (a FREE-only .bci stays on today's path)
        par = _deck(os.path.join(d, "free"), z, "E -1e9 1e9 FREE\n")
        assert fvdeck.wl_faces(fvdeck.Deck(par)) == []
        del z
    finally:
        shutil.rmtree(d, True)


def test_boann_water_level_lake_at_rest_stays_at_rest():
    """A lake at rest at 1.2 m over an uneven bed, with HFIX 1.2 on the whole west edge and part of
    the north edge: after 10 minutes every solver still holds it to 2 mm and 1 cm/s, and no water
    has come in or gone out."""
    _need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        z = _bumpy()
        level = 1.2
        bci = "W -1e9 1e9 HFIX {0}\nN 30 150 HFIX {0}\n".format(level)
        for sol in SOLVERS:
            par = _deck(os.path.join(d, sol), z, bci, h0=level - z, sim=600.0)
            st = _run(par, sol)
            h = _final_depth(par)
            assert np.abs(h - (level - z)).max() < 2e-3, (sol, np.abs(h - (level - z)).max())
            assert _res(par, "maxVc").max() < 1e-2, (sol, _res(par, "maxVc").max())
            vol0 = float((level - z).sum()) * 100.0
            assert abs(st["final_volume_m3"] - vol0) < 1e-4 * vol0, (sol, st["final_volume_m3"], vol0)
            assert st["injected_m3"] < 1e-3 * vol0 and st["outflow_m3"] < 1e-3 * vol0, (sol, st)
    finally:
        shutil.rmtree(d, True)


def test_boann_water_level_fills_a_basin_to_the_level():
    """A dry flat basin with HFIX 0.5 on its west edge fills to 0.5 m and holds it; what came in
    through the edge less what went back out is what is stored, and the balance closes."""
    _need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        z = np.zeros((6, 16))
        for sol in SOLVERS:
            par = _deck(os.path.join(d, sol), z, "W -1e9 1e9 HFIX 0.5\n", sim=4 * 3600.0, n=0.08)
            st = _run(par, sol)
            h = _final_depth(par)
            assert np.abs(h - 0.5).max() < 5e-3, (sol, h.min(), h.max())
            stored = float(h.sum()) * 100.0
            assert abs(st["final_volume_m3"] - 0.5 * z.size * 100.0) < 0.01 * stored, (sol, st)
            net = st["injected_m3"] - st["outflow_m3"]
            assert abs(net - st["final_volume_m3"]) < 1e-3 * stored, (sol, net, st["final_volume_m3"])
            assert abs(st["mass_error_m3"]) < 1e-3 * stored, (sol, st["mass_error_m3"])
            assert st["injected_m3"] > 0.9 * stored, (sol, st)
    finally:
        shutil.rmtree(d, True)


TIDE = ("water level for a test\ntide\n4 seconds\n0.3 0\n1.0 1800\n0.2 3600\n0.2 9000\n")


def test_boann_water_level_tide_flows_in_and_out():
    """HVAR on the east edge rising from 0.3 to 1.0 m over 30 min, then falling to 0.2 m: water
    comes in on the rise (the basin's peak level reaches most of the way to 1.0 m), goes back out on
    the fall (it ends near 0.2 m), and the balance closes."""
    _need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        z = np.zeros((6, 16))
        for sol in SOLVERS:
            par = _deck(os.path.join(d, sol), z, "E 0 60 HVAR tide\n", bdy=TIDE,
                        h0=np.full(z.shape, 0.3), sim=9000.0, n=0.05)
            st = _run(par, sol)
            hmax = _res(par, "max")
            h = _final_depth(par)
            assert hmax.min() > 0.8, (sol, hmax.min())
            assert np.abs(h - 0.2).max() < 0.01, (sol, h.min(), h.max())
            vol0 = 0.3 * z.size * 100.0
            assert st["injected_m3"] > 2.0 * vol0 and st["outflow_m3"] > 2.0 * vol0, (sol, st)
            thru = st["injected_m3"] + st["outflow_m3"]
            assert abs(st["mass_error_m3"]) < 1e-3 * thru, (sol, st["mass_error_m3"], thru)
    finally:
        shutil.rmtree(d, True)


def _far_edge_deck(folder):
    """A 32 x 64 dry valley sloping down to the east, a small pond at its west end, and a
    water level on part of the east edge above the bed: the only flood comes in from the
    water-level edge, about 60 cells (four tiles) from the start water."""
    ny, nx = 32, 64
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    z = 2.0 - 0.01 * xx + 0.002 * np.abs(yy - ny / 2.0)
    h0 = np.zeros((ny, nx))
    h0[14:18, 2:5] = 0.3
    return _deck(folder, z, "E 100 220 HFIX 1.8\n", h0=h0, sim=900.0, dx=10.0, n=0.04)


def test_boann_water_level_skips_give_the_same_answer():
    """The CPU dry-cell skip (ACC) and the dry-tile skip (all four solvers, the GPU's kernels run on
    the CPU build) seed the water-level edge cells like sources, so a flood that comes in only at a
    water-level edge far from the start water gives every result file and stat bit for bit what the
    whole window gives."""
    _need_cpu_build()
    from test_boann_dry_skip import _files
    d = tempfile.mkdtemp()
    try:
        # ACC's own switch (engine_acc9.py). Up to 16.2.0 these legs set DAMSAFETY_MF_SKIP and
        # DAMSAFETY_MF_TILES, which ACC has not read since 9.0.0, so they compared ACC with itself
        runs = [("acc", {"DAMSAFETY_ACC9_SKIP": "0"}, {"DAMSAFETY_ACC9_SKIP": "1"})]
        runs += [(s, {"DAMSAFETY_MF_TILES": "0"}, {"DAMSAFETY_MF_CPU_TILES": "1"})
                 for s in ("fv1", "fv2", "fv2h", "dg2")]
        for k, (sol, off, on) in enumerate(runs):
            pa = _far_edge_deck(os.path.join(d, "a%d" % k))
            pb = _far_edge_deck(os.path.join(d, "b%d" % k))
            sa = _run(pa, sol, **off)
            sb = _run(pb, sol, **on)
            assert _res(pa, "max").max() > 0.3, (sol, "the edge did not flood the valley")
            fa, fb = _files(os.path.dirname(pa)), _files(os.path.dirname(pb))
            for ext in fa:
                assert fa[ext] == fb[ext], (sol, on, "run.{} differs".format(ext))
            for key in ("steps", "injected_m3", "outflow_m3", "final_volume_m3", "mass_error_m3"):
                assert sa[key] == sb[key], (sol, on, key, sa[key], sb[key])
    finally:
        shutil.rmtree(d, True)


def test_boann_water_level_subgrid_engines_refuse_it():
    """Sub-grid FV has no water-level boundary yet: it stops with a message rather than run the
    edge as a closed wall. (NIT, which the sub-grid local-inertial words now run, has one.)"""
    from boann.hydro import engine_subfv
    d = tempfile.mkdtemp()
    try:
        z = np.zeros((8, 12))
        par = _deck(d, z, "W -1e9 1e9 HFIX 0.5\n", extra=("subgrid 2",))
        for run in (engine_subfv.run_par,):
            try:
                run(par, backend="cpu")
                raise AssertionError("a sub-grid engine ran a deck with a water level")
            except mfe.EngineError as e:
                assert "water-level" in str(e), str(e)
    finally:
        shutil.rmtree(d, True)


def _by_slope(d, side):
    """1 m of water held along the whole side of a 10 % slope, open where it falls to: turned so that the
    level is on `side`. Returns the deck and the depth of the lowest ground under the level."""
    z = np.tile(-0.2 * np.arange(16.0)[:, None], (1, 20))       # falls south, level on W
    z, low = {"W": (z, "S"), "E": (z[::-1], "N"), "N": (z.T, "E"), "S": (z.T[:, ::-1], "W")}[side]
    return _deck(d, z, "{} 0 1e6 HFIX 1\n{} 0 1e6 FREE\n".format(side, low), sim=20.0, dx=2.0), 1.0 - z.min()


def _check_by_slope(run):
    d = tempfile.mkdtemp()
    try:
        for side in "WENS":
            par, deep = _by_slope(os.path.join(d, side), side)
            s = run(par)
            peak = _res(par, "max").max()
            assert peak < 1.1 * deep, (side, peak, deep)
            # critical flow through every cell of the side at its own depth is the most there is
            lev = 1.0 + 0.2 * np.arange(16.0)
            most = (np.sqrt(9.81) * lev ** 1.5).sum() * 2.0 * 20.0
            assert 0.9 * most < s["injected_m3"] < most, (side, s["injected_m3"], most)
    finally:
        shutil.rmtree(d, True)


def test_boann_water_level_lets_fv2_take_in_no_more_than_critical_flow():
    """Boann 16.1.9: the level's ghost cell copied the speed of the water inside, so where that ran off down
    a slope to an open edge each step let in more than the last: over 8000 m of water within 1 s."""
    _need_cpu_build()
    for solver in ("fv2", "fv2h"):
        _check_by_slope(lambda p: _run(p, solver))


def test_boann_water_level_critical_inflow_opencl():
    ok, why = ob.opencl_available()
    if not ok:
        raise Skip("no OpenCL device here ({})".format(why))
    for one in (False, True):          # fv2, fv2h
        _check_by_slope(lambda p: fve.run_par(p, backend="opencl", order=2, one_stage=one))


def test_boann_water_level_critical_inflow_metal():
    ok, why = mfb.metal_available()
    if not ok:
        raise Skip("no Metal GPU here ({})".format(why))
    for one in (False, True):          # fv2, fv2h
        _check_by_slope(lambda p: fve.run_par(p, backend="metal", order=2, one_stage=one))


def _check_beside_free(run):
    """A side that is FREE in one reach and held at a level in the other: the cells under the level answer as
    they do with no FREE reach. FV2 gave them a FREE edge's slope too: 240 to 1240 m of water."""
    z = np.full((20, 40), -3.0)
    z[:, :4] = (1.0, 0.0, -1.0, -2.0)
    d = tempfile.mkdtemp()
    try:
        for side, a in (("W", z), ("E", z[:, ::-1]), ("N", z.T), ("S", z.T[::-1])):
            got = []
            for name, extra in (("level", ""), ("both", "{} 0 5 FREE\n".format(side))):
                par = _deck(os.path.join(d, side + name), a, "{} 0 100 HFIX 1.5\n".format(side) + extra,
                            h0=np.maximum(1.0 - a, 0.0), sim=200.0, dx=5.0)
                got.append((run(par)["injected_m3"], _res(par, "max").max()))
            (qa, ha), (qb, hb) = got
            assert abs(qb - qa) < 0.02 * qa and abs(hb - ha) < 0.05, (side, got)
    finally:
        shutil.rmtree(d, True)


def test_boann_water_level_beside_a_free_reach():
    _need_cpu_build()
    _check_beside_free(lambda p: _run(p, "fv2"))


def test_boann_water_level_beside_a_free_reach_opencl():
    ok, why = ob.opencl_available()
    if not ok:
        raise Skip("no OpenCL device here ({})".format(why))
    _check_beside_free(lambda p: fve.run_par(p, backend="opencl", order=2))


def test_boann_water_level_gpu_matches_cpu_build():
    """The tide deck on the Metal GPU matches its CPU build on every solver, within the tolerance
    the other GPU-vs-CPU checks use. Runs only on a Mac with a Metal GPU."""
    ok, why = mfb.metal_available()
    if not ok:
        raise Skip("no Metal GPU here ({})".format(why))
    _need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        z = _bumpy(12, 30)
        for sol in SOLVERS:
            pa = _deck(os.path.join(d, sol, "a"), z, "E 0 120 HVAR tide\n", bdy=TIDE,
                       h0=np.maximum(0.0, 0.6 - z), sim=9000.0)
            pb = _deck(os.path.join(d, sol, "b"), z, "E 0 120 HVAR tide\n", bdy=TIDE,
                       h0=np.maximum(0.0, 0.6 - z), sim=9000.0)
            sa = _run(pa, sol)
            if sol == "acc":
                sb = mfe.run_par(pb, backend="metal")
            else:
                sb = fve.run_par(pb, backend="metal", order={"fv1": 1, "dg2": 3}.get(sol, 2),
                                 one_stage=sol == "fv2h")
            assert sb["backend"] == "metal"
            diff = np.abs(_res(pa, "max") - _res(pb, "max")).max()
            assert diff < 0.002, (sol, diff)
            assert abs(sa["injected_m3"] - sb["injected_m3"]) < 2e-3 * sa["injected_m3"], (sol, sa, sb)
    finally:
        shutil.rmtree(d, True)


def _level_on_slope(d, side, fall, dx=2.0):
    """A level held along the whole side of a slope of `fall`, 1 m deep at the slope's top and deeper down
    it, open where the slope falls to: turned so that the level is on `side`. Returns the deck and the
    depths of the level along the side."""
    z = np.tile(-fall * dx * np.arange(16.0)[:, None], (1, 20))       # falls south, level on W
    a, low = {"W": (z, "S"), "E": (z[::-1], "N"), "N": (z.T, "E"), "S": (z.T[:, ::-1], "W")}[side]
    par = _deck(d, a, "{} 0 1e6 HFIX 1\n{} 0 1e6 FREE\n".format(side, low), sim=20.0, dx=dx)
    return par, 1.0 - z[:, 0]


def _check_level_on_slope(run):
    """Water comes in through a level at critical flow at the level's own depth, no faster, and stands no
    deeper than a wall can throw it up (twice the level's depth). FV1 and DG2 gave the level's ghost cell
    the speed of the water inside, so where that ran off down the slope to the open edge each step let in
    more than the last: FV1 stood 900 m deep after 20 s on the 10 % slope and 23 m on the 0.2 % one.
    The inflow is 0.96 to 0.97 of the critical flow over the 20 s, on both solvers and every side; the
    lower bound keeps a tighter limit out (half the wave speed gives 0.6, a ghost at rest 0.3)."""
    d = tempfile.mkdtemp()
    try:
        for order in (1, 3):
            for fall in (0.1, 0.002):
                for side in "WENS":
                    par, lev = _level_on_slope(os.path.join(d, "{}{}{}".format(order, fall, side)), side, fall)
                    s = run(par, order)
                    peak = _res(par, "max").max()
                    assert peak < 2.0 * lev.max(), (order, fall, side, peak, lev.max())
                    most = (np.sqrt(9.81) * lev ** 1.5).sum() * 2.0 * 20.0
                    assert 0.9 * most < s["injected_m3"] < most, (order, fall, side, s["injected_m3"], most)
    finally:
        shutil.rmtree(d, True)


def test_boann_water_level_lets_fv1_and_dg2_take_in_no_more_than_critical_flow():
    _need_cpu_build()
    _check_level_on_slope(lambda p, order: fve.run_par(p, backend="cpu", order=order))


def test_boann_water_level_on_a_slope_opencl():
    ok, why = ob.opencl_available()
    if not ok:
        raise Skip("no OpenCL device here ({})".format(why))
    _check_level_on_slope(lambda p, order: fve.run_par(p, backend="opencl", order=order))


def test_boann_water_level_on_a_slope_metal():
    ok, why = mfb.metal_available()
    if not ok:
        raise Skip("no Metal GPU here ({})".format(why))
    _check_level_on_slope(lambda p, order: fve.run_par(p, backend="metal", order=order))


def _against_a_fast_river(run):
    """A river at its normal depth (0.118 m, 1.70 m/s, Froude 1.58, conjugate depth 0.211 m) runs out through
    a level on a 2 % slope. The level is low for 300 s, rises over 60 s to `deep` over the edge cell's bed,
    stays there to 600 s and falls again by 660 s. Below the conjugate depth (0.19 m) nothing at the edge may
    move; above it the edge backs up, short of the level where the jump stands in the edge cell (0.30 m) and to
    the level further up (0.63 m), and once the level is low the river runs as before. The mean over the rows
    is what is held close: DG2 keeps a ripple of up to 0.01 m from row to row in such a sheet, tide or none."""
    slope, n, q, dx, nx = 0.02, 0.02, 0.2, 2.0, 40
    hn = (n * q / slope ** 0.5) ** 0.6
    z0 = np.tile(-slope * dx * np.arange(nx), (4, 1))
    bed = z0[0, -1]
    d = tempfile.mkdtemp()
    try:
        for side, turn in (("E", lambda a: a), ("N", lambda a: a.T[::-1])):
            z, top = turn(z0), z0.max()
            rows, cols = np.nonzero(z == top)
            pts = "".join("P {} {} QVAR river\n".format((c + 0.5) * dx, (z.shape[0] - r - 0.5) * dx)
                          for r, c in zip(rows, cols))
            for deep in (0.19, 0.30, 0.63):
                lo, hi = bed - 1.0, bed + deep
                bdy = ("levels\nriver\n2 seconds\n{0} 0\n{0} 9999\ntide\n6 seconds\n{1} 0\n{1} 300\n{2} 360\n"
                       "{2} 600\n{1} 660\n{1} 9999\n").format(q, lo, hi)
                par = _deck(os.path.join(d, "{}{}".format(side, deep)), z,
                            pts + "{} 0 1e6 HVAR tide\n".format(side), bdy=bdy, h0=np.full(z.shape, hn),
                            sim=900.0, dx=dx, n=n)
                with open(par) as f:
                    text = f.read().replace("saveint 900.0", "saveint 100")
                with open(par, "w") as f:
                    f.write(text)
                st = run(par)
                res = os.path.join(os.path.dirname(par), "results")
                at = [np.loadtxt(os.path.join(res, f), skiprows=6)[z == bed]
                      for f in sorted(os.listdir(res)) if f.endswith(".wd")]
                before, during, after = at[3], at[5], at[9]          # 300, 500 and 900 s
                assert np.abs(before - hn).max() < 0.02, (side, deep, before)
                low, high = {0.19: (before.mean() - 0.005, before.mean() + 0.005), 0.30: (0.25, 0.31),
                             0.63: (0.62, 0.64)}[deep]
                assert low < during.mean() < high, (side, deep, during, before)
                assert np.ptp(during) < 0.02 and np.ptp(after) < 0.02, (side, deep, during, after)
                assert abs(after.mean() - before.mean()) < 0.005, (side, deep, after, before)
                assert abs(st["mass_error_m3"]) < 1e-3 * st["injected_m3"], (side, deep, st["mass_error_m3"])
    finally:
        shutil.rmtree(d, True)


def test_boann_water_level_comes_in_against_a_fast_river():
    _need_cpu_build()
    for solver in ("fv1", "fv2", "fv2h", "dg2"):
        _against_a_fast_river(lambda p: _run(p, solver))


def _against_a_fast_river_gpu(backend):
    for order, one in ((1, False), (2, False), (2, True), (3, False)):
        _against_a_fast_river(lambda p: fve.run_par(p, backend=backend, order=order, one_stage=one))


def test_boann_water_level_against_a_fast_river_opencl():
    ok, why = ob.opencl_available()
    if not ok:
        raise Skip("no OpenCL device here ({})".format(why))
    _against_a_fast_river_gpu("opencl")


def test_boann_water_level_against_a_fast_river_metal():
    ok, why = mfb.metal_available()
    if not ok:
        raise Skip("no Metal GPU here ({})".format(why))
    _against_a_fast_river_gpu("metal")
