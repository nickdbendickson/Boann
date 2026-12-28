"""Several culverts or pumps on one intake cell (kernels: a9_share, nit_share, mf_culvert_share).

Each link's draw is capped on its own (culvert_drawcap of its patch's water). Up to 16.1.0 nothing
capped them together, so links sharing a cell delivered more than it held: ACC booked the made-up
water as inflow, so its mass check stayed clean, or lost the whole pool to NaN (0 / 0 in the
limiter); NIT stopped as unstable; the FV solvers made water and called it clipped volume.

The first cure held such a cell too hard and too dearly. FV1 let the links have half of what stood
in it, the others what stood in it, though the faces bring it more in the same step (a third of a
pump's flow lost in a metre of water), and every link was held against every other each step. Now
the draws are cut only where the cell would end the step below empty, and a run says so.

The decks are closed 40 x 12 m boxes with a wall across the middle: nothing runs in or out, so the
water at the end is the water at the start. In 17.0.0 an inflow into a shared cell was lost on the
finite-volume solvers in every step the links were held in, which such decks cannot show: in the
decks of _fed water comes in by points and by rain."""
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import cli
from boann.hydro import culvert as cv
from boann.hydro import opencl_backend as ob
from boann.hydro.culvert_cases import _asc
from common import Skip, need_cpu_build
from test_boann_precision import _need_opencl_double

FREE = ["culvert_relax 0"]                      # each link asks for its full flow at once


def _pump(name, x, y, x2, y2, q=20.0, **more):
    return dict({"type": "pump", "name": name, "on": 0.02, "off": 0.001,
                 "curve": [[0, q], [20, q]]}, **more), [[x, y], [x2, y2]]


def _run(solver, backend="cpu", pumps=(), culverts=(), west=0.3, east=0.0, sim=5.0, extra=FREE,
         dx=1.0, rough=0.0, points=(), rain=0.0):
    """(stats, final depths) of the box; dx: the cells' side; rough: bed bumps up to this (m).
    points: inflows (x, y, m3/s), the same all run long; rain: mm/h, likewise.
    stats["warnings"]: run.json's."""
    d = tempfile.mkdtemp(prefix="share_")
    try:
        z = np.random.default_rng(1).random((12, 40)) * rough
        z[:, 19:21] = 6.0
        h = np.zeros((12, 40))
        h[:, :19], h[:, 21:] = west, east
        _asc(os.path.join(d, "dem.asc"), z, dx)
        _asc(os.path.join(d, "start.asc"), h, dx)
        lines = ["DEMfile dem.asc", "startfile start.asc", "resroot run", "dirroot res",
                 "sim_time {:g}".format(sim), "initial_tstep 1", "massint 10",
                 "saveint {:g}".format(sim), "fpfric 0.03", "z_units metres", "xy_units metres"]
        if solver in ("nit", "subfv"):
            lines.append("subgrid {}".format(1 if solver == "nit" else 2))
        if pumps:
            with open(os.path.join(d, "st.geojson"), "w") as f:
                json.dump({"type": "FeatureCollection", "features": [
                    {"type": "Feature", "properties": p,
                     "geometry": {"type": "LineString", "coordinates": c}} for p, c in pumps]}, f)
            lines.append("structurefile st.geojson")
        if culverts:
            with open(os.path.join(d, "run.culvert"), "w") as f:
                f.write("\n".join(culverts) + "\n")
            lines.append("culvertfile run.culvert")
        if points:
            with open(os.path.join(d, "run.bci"), "w") as f:
                f.writelines("P {} {} QVAR q{}\n".format(x, y, k)
                             for k, (x, y, _q) in enumerate(points))
            with open(os.path.join(d, "run.bdy"), "w") as f:
                f.write("inflows\n" + "".join("q{0}\n2 seconds\n{1!r} 0\n{1!r} 100000\n".format(
                    k, q / dx) for k, (_x, _y, q) in enumerate(points)))
            lines += ["bcifile run.bci", "bdyfile run.bdy"]
        if rain:
            with open(os.path.join(d, "run.rain"), "w") as f:
                f.write("rain\n2 seconds\n{0!r} 0\n{0!r} 100000\n".format(rain))
            lines.append("rainfall run.rain")
        par = os.path.join(d, "run.par")
        with open(par, "w") as f:
            f.write("\n".join(lines + list(extra)) + "\n")
        js = os.path.join(d, "stats.json")
        cli.run(par, solver=solver, backend=backend, quiet=True, stats_json=js)
        with open(js) as f:
            s = json.load(f)
        with open(os.path.join(d, "res", "run.culvert"), "rb") as f:
            s["series"] = f.read()
        with open(os.path.join(d, "res", "run-0001.wd"), "rb") as f:
            s["depths"] = f.read()
        with open(os.path.join(d, "res", "run_run.json")) as f:
            s["warnings"] = json.load(f)["warnings"]
        return s, np.loadtxt(os.path.join(d, "res", "run-0001.wd"), skiprows=6)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _made(s):
    """Water in the box that was not there at the start (m3). Nothing runs in or out, and what a
    run calls its inflow must be 0 as well."""
    v0 = s["initial_volume_m3"] if "initial_volume_m3" in s else s["start_volume_m3"]
    v1 = s["final_volume_m3"] if "final_volume_m3" in s else s["end_volume_m3"]
    booked = s["inflow_m3"] if "inflow_m3" in s else s["injected_m3"]
    assert np.isfinite(v1), "the water is lost: final volume {}".format(v1)
    return max(abs(v1 - v0), abs(booked), abs(s["clipped_m3"]))


THREE = [_pump(n, 5.5, 5.5, 35.5, 3.5 + 2 * k) for k, n in enumerate("abc")]
# patches of nine cells that overlap by six and by three
WIDE = [_pump(n, 5.5 + k, 5.5, 35.5, 3.5 + k, radius=1.6) for k, n in enumerate("abc")]
# three pumps empty a cell that two others fill
CHAIN = [_pump(n, 5.5, 5.5, 35.5, 2.5 + k, q=2.0) for k, n in enumerate("abc")] + \
        [_pump(n, 3.5, 8.5, 5.5, 5.5, q=2.0) for n in "de"]


def _culverts(reverse):
    """Four boxes of 1 to 4 m span whose ends share cells on the side the water leaves."""
    out = []
    for k in range(4):
        up, dn = (6.5, 4.5 + 2 * k) if not reverse else (4.5 + 2 * k, 6.5)
        x0, x1 = (18.5, 22.5) if not reverse else (17.5, 21.5)
        out.append("c{} {} {} {} {} shape=box span={} rise=1.5 inv_up=0 inv_dn=0 length=4".format(
            k, x0, up, x1, dn, 1 + k))
    return out


FED = ("fv", "fv2", "fv2h", "dg2", "fvq", "subfv", "acc", "accq", "nit")
# four wide boxes whose inlets are one cell and whose inverts lie 3 m down, for the quadtrees (no
# pumps there): they ask for all the cell has
DEEP = ["c{} 5.5 5.5 22.5 {} shape=box span=10 rise=3.2 inv_up=-3 inv_dn=-3 length=18".format(
    k, 2.5 + 2 * k) for k in range(4)]
# in the last row, where the sources' own words begin after the cells' (and on sub-grid FV's cells)
LAST = [(38.5, 0.5, 0.2), (36.5, 0.5, 0.2)]
CAP1 = ["culvert_drawcap 1"]


def _fed(backend, precision, solvers=FED, before=(), rain=0.0, extra=()):
    """Links that ask one cell for more than it has, with 0.5 m3/s running into it: the water at the
    end is what was there and what came in. before: inflows named ahead of that one."""
    points = list(before) + [(5.5, 5.5, 0.5)]
    rate = sum(q for _x, _y, q in points) + rain / 3.6e6 * 12 * 40
    wrong = {}
    for solver in solvers:
        links = dict(culverts=DEEP) if solver in ("fvq", "accq") else dict(pumps=THREE)
        s, _h = _run(solver, backend, west=0.05, sim=30.0, points=points, rain=rain,
                     extra=FREE + ["precision " + precision] + list(extra), **links)
        v0 = s["initial_volume_m3"] if "initial_volume_m3" in s else s["start_volume_m3"]
        v1 = s["final_volume_m3"] if "final_volume_m3" in s else s["end_volume_m3"]
        came = rate * s.get("sim_time_s", 30.0)      # the FV solvers end a step past 30 s
        made = v1 - v0 - came
        if abs(made) >= (1e-3 if precision == "single" else 1e-6):
            wrong[solver] = round(made, 6)
        if extra == CAP1 and solver not in wrong:    # the deck is one that holds the links
            cut = sum(c.get("shared_cut_m3", 0.0) for c in s["culverts"])
            assert cut > 1.0, (solver, backend, precision, cut)
    assert not wrong, "m3 made of {:.1f} m3 that came in, {} in {}: {}".format(
        came, backend, precision, wrong)


def test_boann_shared_intake_keeps_an_inflow():
    """An inflow into the shared cell counts as its water and stays in the run (17.0.0: the FV
    solvers lost it in each step that held the links)."""
    need_cpu_build()
    for precision in ("single", "double"):
        _fed("cpu", precision)


def test_boann_shared_intake_keeps_to_its_own_inflow():
    """Inflows near the last cell are not added to the shared cell's too: when its sources are summed
    again each has a word of its own, and a point source's number is not such a word."""
    need_cpu_build()
    for precision in ("single", "double"):
        _fed("cpu", precision, before=LAST, extra=CAP1)


def test_boann_shared_intake_keeps_an_inflow_and_rain():
    """All but sub-grid FV, which has no rain."""
    need_cpu_build()
    for precision in ("single", "double"):
        _fed("cpu", precision, [s for s in FED if s != "subfv"], rain=200.0, extra=CAP1)


def test_boann_shared_intake_keeps_an_inflow_on_opencl():
    ok, why = ob.opencl_available()
    if not ok:
        raise Skip("no OpenCL here ({})".format(why))
    _fed("opencl", "single", before=LAST, extra=CAP1)


def test_boann_shared_intake_keeps_an_inflow_on_opencl_in_double():
    _need_opencl_double()
    _fed("opencl", "double", before=LAST, extra=CAP1)


def test_boann_shared_intake_refuses_a_point_that_is_no_cell_index():
    """What lost those inflows: (row, col, series) matched no cell, without a word."""
    gives, takes = [{7: 3}, {7: 4}], [{}, {}]
    marked, table = cv.share_table(gives, takes, 5, 3, [np.int64(7)], False)
    assert marked == [True, True] and table[4] == 1 and table[-6:] == [0, 0, 3, 1, 4, 2], table
    for bad in ((0, 7, 0), 7.0, "7"):
        try:
            cv.share_table(gives, takes, 5, 3, [bad], False)
        except TypeError as e:
            assert "flat cell index" in str(e)
        else:
            raise AssertionError("{!r} was taken".format(bad))


def _acc_family_holds(backends):
    for backend in backends:
        tol = 1e-9 if backend == "cpu" else 2e-5
        for name, kw in (("three pumps, one cell", dict(pumps=THREE)),
                         ("overlapping patches", dict(pumps=WIDE)),
                         ("a cell filled and emptied", dict(pumps=CHAIN, extra=[], sim=40.0)),
                         ("culverts", dict(culverts=_culverts(False), west=0.6,
                                           extra=FREE + ["culvert_drawcap 1"])),
                         ("culverts, reverse flow", dict(culverts=_culverts(True), west=0.0,
                                                         east=0.6,
                                                         extra=FREE + ["culvert_drawcap 1"]))):
            for solver in ("acc", "accq") if "culverts" in kw else ("acc",):
                s, _h = _run(solver, backend, **kw)
                assert _made(s) < tol, (solver, backend, name, _made(s))


def test_boann_shared_intake_acc_makes_no_water():
    """ACC and the quadtree ACC, float64 and float32: pumps on one cell, overlapping patches,
    culverts both ways, and a cell some links fill while others empty it."""
    need_cpu_build()
    _acc_family_holds(("cpu", "cpu32"))


def test_boann_shared_intake_acc_makes_no_water_on_opencl():
    ok, why = ob.opencl_available()
    if not ok:
        raise Skip("no OpenCL here ({})".format(why))
    _acc_family_holds(("opencl",))


def test_boann_shared_intake_other_solvers_make_no_water():
    """NIT, FV1, FV2, DG2 and sub-grid FV on the pump decks; the quadtree FV1 (no pumps) on four
    culverts at the default draw cap."""
    need_cpu_build()
    for solver in ("nit", "fv", "fv2", "fv2h", "dg2", "subfv"):
        for name, kw in (("three pumps, one cell", dict(pumps=THREE)),
                         ("overlapping patches", dict(pumps=WIDE))):
            s, _h = _run(solver, **kw)
            assert _made(s) < (1e-9 if solver == "nit" else 1e-4), (solver, name, _made(s))
    s, _h = _run("fvq", culverts=_culverts(False), west=0.6)
    assert _made(s) < 1e-4, ("fvq", _made(s))


def test_boann_shared_intake_reports_the_flow_that_moved():
    """One step of 0.1 s: two pumps of 1.5 m3/s and one of 3 on a cell that holds 0.3 m3 ask
    for 0.6 m3 (draw cap 1). They take the 0.3 between them in the ratio 1 : 1 : 2, and each one's
    reported flow is what its outlet got."""
    need_cpu_build()
    pumps = [_pump(n, 5.5, 5.5, 35.5, 3.5 + 2 * k, q=q)
             for k, (n, q) in enumerate((("a", 1.5), ("b", 1.5), ("c", 3.0)))]
    for solver in ("acc", "nit"):
        s, h = _run(solver, pumps=pumps, sim=0.1, extra=FREE + ["culvert_drawcap 1"])
        assert s["steps"] == 1, s["steps"]
        q = [c["peak_q_m3s"] for c in s["culverts"]]
        assert np.allclose(q, [0.75, 0.75, 1.5], rtol=1e-9), (solver, q)
        got = [h[11 - int(y), 35] for y in (3.5, 5.5, 7.5)]
        assert np.allclose(got, [0.075, 0.075, 0.15], atol=1e-3), (solver, got)
        assert h[6, 5] == 0.0, (solver, h[6, 5])


def _unmarked(real, seen=None):
    """culvert.kernel_pack with the marks of links that share a cell taken off: nothing is held."""
    def pack(*a, **k):
        out = real(*a, **k)
        caps = out[3][15:len(a[0]) * cv.BLOCK:cv.BLOCK]
        if seen is not None:
            seen.append(list(np.sign(caps)))
        caps[:] = np.abs(caps)
        return out
    return pack


def _both(solver, **kw):
    """The deck's stats as it runs, and with nothing held."""
    s = _run(solver, **kw)[0]
    real = cv.kernel_pack
    cv.kernel_pack = _unmarked(real)
    try:
        return s, _run(solver, **kw)[0]
    finally:
        cv.kernel_pack = real


def test_boann_shared_intake_is_not_cut_where_the_faces_bring_the_water():
    """Four pumps on one 5 m cell of a metre deep pool, and four culverts at one cell for the
    quadtree FV1. They ask for more in a step than half of the cell, and on ACC and NIT for more
    than all of it, but the faces bring the rest: with nothing held no water is made, so nothing
    is cut."""
    need_cpu_build()
    pumps = [_pump(n, 27.5, 27.5, 177.5, 7.5 + 10 * k, q=10.0) for k, n in enumerate("abcd")]
    decks = [(sv, dict(pumps=pumps, dx=5.0, west=1.0, sim=60.0, extra=[]))
             for sv in ("fv", "fv2", "fv2h", "dg2", "acc", "nit", "subfv")]
    boxes = ["c{} 18.5 6.5 22.5 {} shape=box span=1 rise=1.5 inv_up=0 inv_dn=0 length=4".format(
        k, 2.5 + 2 * k) for k in range(4)]
    decks.append(("fvq", dict(culverts=boxes, west=1.0, sim=20.0, extra=[])))
    for solver, kw in decks:
        held, free = _both(solver, **kw)
        assert _made(free) < 2e-3, (solver, _made(free))
        q = [[round(c["peak_q_m3s"], 3) for c in s["culverts"]] for s in (held, free)]
        assert q[0] == q[1], "{}: peak flows {} held, {} not".format(solver, *q)
        assert held["series"] == free["series"] and held["depths"] == free["depths"], solver
        assert not any("asked for" in w for w in held["warnings"]), (solver, held["warnings"])


def test_boann_shared_intake_on_a_rough_bed_makes_no_water():
    """FV2 and DG2 draw at both stages of a step and rebuild the bed's slope: three pumps that take
    all a cell of a rough, shallow pool has leave no stage of it below empty."""
    need_cpu_build()
    pumps = [_pump(n, 11.5, 6.5, 35.5, 3.5 + 2 * k, q=5.0) for k, n in enumerate("abc")]
    for solver in ("fv2", "fv2h", "dg2", "fv", "nit"):
        s, _h = _run(solver, pumps=pumps, west=0.1, rough=0.1, sim=20.0, extra=[])
        assert _made(s) < 1e-4, "{}: {:.2e} m3 made".format(solver, _made(s))


def test_boann_shared_intake_at_draw_cap_1_makes_no_water():
    """FV1 has no limit on what a cell's faces take: with culvert_drawcap 1 the links and they took
    the water twice."""
    need_cpu_build()
    for solver in ("fv", "fv2", "fv2h", "dg2"):
        s, _h = _run(solver, pumps=THREE[:2], sim=15.0, extra=FREE + ["culvert_drawcap 1"])
        assert _made(s) < 1e-4, "{}: {:.2e} m3 made".format(solver, _made(s))


def test_boann_shared_intake_that_is_cut_says_so():
    """Three pumps on a cell of a 0.3 m pool get less than they ask for: run.json names them, and
    the stats hold the volumes. A pump on its own does not."""
    need_cpu_build()
    alone = _pump("alone", 12.5, 9.5, 35.5, 9.5, q=0.01)
    for solver in ("acc", "nit", "fv", "fv2", "fv2h", "dg2", "subfv"):
        s, _h = _run(solver, pumps=THREE + [alone])
        said = [w for w in s["warnings"] if "delivered less than asked for" in w]
        assert len(said) == 1 and said[0].startswith("3 culverts or pumps"), (solver, s["warnings"])
        cut = [c.get("shared_cut_m3", 0.0) for c in s["culverts"]]
        ask = [c.get("shared_asked_m3", 0.0) for c in s["culverts"]]
        assert min(cut[:3]) > 0.01 * max(ask) and cut[3] == 0.0, (solver, cut, ask)


def test_boann_shared_intake_costs_a_step_what_is_shared():
    """The kernels look only at the entries on shared cells, so twice the links are twice the work:
    a run of 300 pairs of pumps with nine cells each against the same run with nothing held.
    Holding every link against every other took five times (ACC) to 25 times (FV1) as long."""
    need_cpu_build()
    at = [(x + 0.5, y + 0.5) for y in range(12) for x in list(range(19)) + list(range(21, 33))]
    pumps = [_pump("p{}{}".format(k, e), x, y, 35.5, 5.5, q=0.001, radius=1.6)
             for k, (x, y) in enumerate(at[:300]) for e in "ab"]
    kw = dict(pumps=pumps, west=1.0, east=1.0, sim=10.0, extra=[])
    for solver in ("acc", "nit", "fv"):
        least = [1e9, 1e9]
        for _ in range(2):
            t = [s["profile"]["host"]["run_s"] for s in _both(solver, **kw)]
            least = [min(a, b) for a, b in zip(least, t)]
        assert least[0] < 3.0 * least[1] + 0.05, "{}: {:.3f} s against {:.3f} s".format(
            solver, *least)


def test_boann_shared_intake_that_holds_enough_changes_nothing():
    """Links that share a cell with water for all of them run byte for byte as they did: the same
    deck with the marks of culvert.kernel_pack taken off, on every solver that runs pumps."""
    need_cpu_build()
    pumps = [_pump("a", 5.5, 5.5, 35.5, 5.5, q=0.05), _pump("b", 5.5, 5.5, 30.5, 5.5, q=0.04),
             _pump("c", 9.5, 5.5, 33.5, 5.5, q=0.03)]
    real, seen = cv.kernel_pack, []
    for solver in ("acc", "nit", "fv", "fv2", "fv2h", "dg2", "subfv"):
        runs = [_run(solver, pumps=pumps, extra=[])[0]]
        cv.kernel_pack = _unmarked(real, seen)
        try:
            runs.append(_run(solver, pumps=pumps, extra=[])[0])
        finally:
            cv.kernel_pack = real
        assert seen[-1] == [-1.0, -1.0, 1.0], (solver, seen[-1])   # the third is on its own
        for k in ("series", "depths", "steps", "culverts", "mass_error_m3"):
            assert runs[0][k] == runs[1][k], (solver, k)
