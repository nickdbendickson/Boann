"""Boann 15.0.1: FV2 and DG2 make no water in the first step of an inflow onto dry ground.

The step came from the water already moving, so on dry ground it was initial_tstep long whatever the
inflow. The predictor stood the step's whole inflow up in the source cell, the corrector drained it
at that depth's speed with a step many times too long for it, and the depth clip made up what the
cell did not have: 407 m3 at Taum Sauk on 10 m cells with initial_tstep 10, 5 566 m3 on 5 m cells.
Neither `cfl` nor a finer grid helped, only a short initial_tstep. mf_src_dt now counts the wave speed
of the depth the inflow reaches in the step.

The case: a dam-break inflow, at its full rate from the start, along a line of cells near the top of
a dry 20 % slope.
"""
import os
import shutil
import tempfile

import numpy as np

from common import Skip, grid, kernel_source, need_cpu_build, need_metal
from boann.hydro import opencl_backend as ob
from boann.hydro import engine_dg2, engine_fv
from boann.hydro.cases import write_asc

NY, NX, DX = 31, 40, 10.0
Q = 2000.0            # m3/s over the source line
ROWS = range(11, 20)  # the source line, column 4
SIM = 60.0


def _deck(folder, tstep, pool=0.0, sim=SIM):
    """run.par: the slope, dry, or with `pool` m of still water over a level bed."""
    os.makedirs(folder, exist_ok=True)
    x = (np.arange(NX) + 0.5) * DX
    z = np.tile(200.0 - (0.0 if pool else 0.2) * x, (NY, 1))
    write_asc(os.path.join(folder, "run.dem.asc"), z, 0.0, 0.0, DX)
    with open(os.path.join(folder, "run.bci"), "w") as f:
        for r in ROWS:
            f.write("P {:.1f} {:.1f} QVAR in\n".format(4.5 * DX, (NY - r - 0.5) * DX))
        if not pool:
            f.write("E 0 {:.1f} FREE\n".format(NY * DX))
    q = Q / len(ROWS) / DX
    with open(os.path.join(folder, "run.bdy"), "w") as f:
        f.write("inflow\nin\n2 seconds\n{0:.6f} 0\n{0:.6f} 1000\n".format(q))
    lines = ["DEMfile run.dem.asc", "resroot run", "dirroot results", "sim_time {:g}".format(sim),
             "initial_tstep {:g}".format(tstep), "massint {:g}".format(sim),
             "saveint {:g}".format(sim + 10.0), "fpfric 0.035", "bcifile run.bci",
             "bdyfile run.bdy"]
    if pool:
        write_asc(os.path.join(folder, "run.start"), np.full((NY, NX), pool), 0.0, 0.0, DX)
        lines.append("startfile run.start")
    par = os.path.join(folder, "run.par")
    with open(par, "w") as f:
        f.write("\n".join(lines) + "\n")
    return par


def _run(solver, par, backend):
    if solver == "dg2":
        return engine_dg2.run_par(par, backend=backend)
    return engine_fv.run_par(par, backend=backend, order=2)


def _check(backend):
    root = tempfile.mkdtemp(prefix="boann_first_step_")
    try:
        for solver in ("fv2", "dg2"):
            st, peak = {}, {}
            for ts in (10.0, 0.02):
                d = os.path.join(root, "{}_{:g}".format(solver, ts))
                st[ts] = _run(solver, _deck(d, ts), backend)
                peak[ts] = grid(d, "max")
            s = st[10.0]
            assert s["injected_m3"] > 0.99 * Q * SIM, (solver, s["injected_m3"])
            assert s["clipped_m3"] < 1e-5 * s["injected_m3"], (solver, s["clipped_m3"])
            assert abs(s["mass_error_m3"]) < 1e-5 * s["injected_m3"], (solver, s["mass_error_m3"])
            # the source cells peak where a run with every step 0.02 s or less has them
            src = [peak[ts][list(ROWS), 4] for ts in (10.0, 0.02)]
            assert np.abs(src[0] - src[1]).max() < 0.05 * src[1].max(), (solver, src)
    finally:
        shutil.rmtree(root, True)


def test_boann_first_step_of_an_inflow_on_dry_ground_makes_no_water():
    need_cpu_build()
    _check("cpu")


def test_boann_first_step_opencl():
    ok, why = ob.opencl_available()
    if not ok:
        raise Skip("no OpenCL device here ({})".format(why))
    _check("opencl")


def test_boann_first_step_metal():
    need_metal()
    _check("metal")


def test_boann_first_step_leaves_an_established_source_alone():
    """An inflow that does not double its cell's depth in a step does not touch the step: over 5 m of
    still water the first step is the CFL one, so a run a little shorter than it takes one step (the
    inflow's rule would cut it by about a tenth and take two)."""
    need_cpu_build()
    root = tempfile.mkdtemp(prefix="boann_first_step_")
    try:
        for solver, cfl in (("fv2", 0.45), ("dg2", 1.0 / 3.0)):
            still = cfl * DX / np.sqrt(9.80665 * 5.0)
            par = _deck(os.path.join(root, solver), 10.0, pool=5.0, sim=0.95 * still)
            st = _run(solver, par, "cpu")
            assert st["steps"] == 1, (solver, st["steps"], still)
            assert st["clipped_m3"] == 0.0, (solver, st["clipped_m3"])
    finally:
        shutil.rmtree(root, True)


def test_boann_first_step_rule_is_one_copy():
    """mf_src_dt is the same text in both kernels, and both call it."""
    body = []
    for name in ("kernels_fv2.metal", "kernels_dg2.metal"):
        s = kernel_source(name).replace("\r\n", "\n")
        i = s.index("inline float mf_src_dt(")
        body.append(s[i:s.index("\n}\n", i)])
        assert s.count("mf_src_dt(dt, src[e]") == 1, name
    assert body[0] == body[1]
