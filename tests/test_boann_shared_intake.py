"""Several culverts or pumps on one intake cell (kernels: a9_share, nit_share, mf_culvert_share).

Each link's draw is capped on its own (culvert_drawcap of its patch's water). Up to 16.0.1 nothing
capped them together, so links sharing a cell delivered more than it held: ACC booked the made-up
water as inflow, so its mass check stayed clean, or lost the whole pool to NaN (0 / 0 in the
limiter); NIT stopped as unstable; the FV solvers made water and called it clipped volume.

The decks are closed 40 x 12 m boxes with a wall across the middle: nothing runs in or out, so the
water at the end is the water at the start."""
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

FREE = ["culvert_relax 0"]                      # each link asks for its full flow at once


def _pump(name, x, y, x2, y2, q=20.0, **more):
    return dict({"type": "pump", "name": name, "on": 0.02, "off": 0.001,
                 "curve": [[0, q], [20, q]]}, **more), [[x, y], [x2, y2]]


def _run(solver, backend="cpu", pumps=(), culverts=(), west=0.3, east=0.0, sim=5.0, extra=FREE):
    """(stats, final depths) of the box."""
    d = tempfile.mkdtemp(prefix="share_")
    try:
        z = np.zeros((12, 40))
        z[:, 19:21] = 6.0
        h = np.zeros((12, 40))
        h[:, :19], h[:, 21:] = west, east
        _asc(os.path.join(d, "dem.asc"), z, 1.0)
        _asc(os.path.join(d, "start.asc"), h, 1.0)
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
    for solver in ("nit", "fv", "fv2", "dg2", "subfv"):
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


def test_boann_shared_intake_that_holds_enough_changes_nothing():
    """Links that share a cell with water for all of them run byte for byte as they did: the same
    deck with the marks of culvert.kernel_pack taken off, on every solver that runs pumps."""
    need_cpu_build()
    pumps = [_pump("a", 5.5, 5.5, 35.5, 5.5, q=0.05), _pump("b", 5.5, 5.5, 30.5, 5.5, q=0.04),
             _pump("c", 9.5, 5.5, 33.5, 5.5, q=0.03)]
    real, seen = cv.kernel_pack, []

    def unmarked(*a, **k):
        cells, kinds, cidx, block = real(*a, **k)
        n = len(a[0])
        caps = block[15:n * cv.BLOCK:cv.BLOCK]
        seen.append(list(np.sign(caps)))
        caps[:] = np.abs(caps)
        return cells, kinds, cidx, block

    for solver in ("acc", "nit", "fv", "fv2", "dg2", "subfv"):
        runs = [_run(solver, pumps=pumps, extra=[])[0]]
        cv.kernel_pack = unmarked
        try:
            runs.append(_run(solver, pumps=pumps, extra=[])[0])
        finally:
            cv.kernel_pack = real
        assert seen[-1] == [-1.0, -1.0, 1.0], (solver, seen[-1])   # the third is on its own
        for k in ("series", "depths", "steps", "culverts", "mass_error_m3"):
            assert runs[0][k] == runs[1][k], (solver, k)
