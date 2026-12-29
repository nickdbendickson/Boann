"""Boann 17.0.2: a water level (HFIX or HVAR) that stands well over the water in its edge cell sets the
step on ACC, the quadtree ACC and NIT.

Their step came from the water already in the grid, so against dry ground it was initial_tstep long. The
edge's discharge grows with the step, and in its first step the edge cell took in g H dt^2 / dx^2 times
the outside depth H: 325 m of water from a 2 m level on 2 m cells with the default initial_tstep 10, which
then ran over a levee 1 m above that level. A small initial_tstep cured that case alone: a stage that
rises at once over shallow water did the same later in the run.

Each case is run at the default step and at a very short one. The peak may not pass the short step's.
"""
import os
import shutil
import tempfile

import numpy as np

from common import Skip, grid, need_cpu_build, need_metal
from boann.hydro import cli, engine_acc9, engine_accq, engine_nit
from boann.hydro import opencl_backend as ob
from boann.hydro.cases import write_asc

NY, NX, DX, BED = 12, 32, 2.0, 10.0
SOLVERS = (("acc", engine_acc9.run_par, ()), ("accq", engine_accq.run_par, ()),
           ("nit r 1", engine_nit.run_par, ("subgrid 1",)),
           ("nit r 4", engine_nit.run_par, ("subgrid 4",)))
CASES = {   # the east edge's line, its series (s, level), the start depth, a levee's crest
    "a level against dry ground": ("HFIX 12", None, 0.0, None),
    "a levee above the level": ("HFIX 12", None, 0.0, 13.0),
    "a level over shallow water": ("HFIX 15", None, 0.3, None),
    "a stage that rises at once": ("HVAR s", ((0, 10.5), (40, 10.5), (40, 14.0), (200, 14.0)), 0.0, None),
    "a stage that rises in 4 s": ("HVAR s", ((0, 9.0), (40, 9.0), (44, 13.0), (200, 13.0)), 0.0, None)}


def _deck(folder, case, tstep, sim=90.0, extra=()):
    line, series, depth, levee = CASES[case] if isinstance(case, str) else case
    os.makedirs(folder)
    z = np.full((NY, NX), BED)
    if levee:
        z[:, 24] = levee
    write_asc(os.path.join(folder, "run.dem.asc"), z, 0.0, 0.0, DX)
    lines = ["DEMfile run.dem.asc", "resroot run", "dirroot results", "sim_time {:g}".format(sim),
             "initial_tstep {:g}".format(tstep), "massint 30", "saveint 1000", "fpfric 0.04",
             "bcifile run.bci"] + list(extra)
    with open(os.path.join(folder, "run.bci"), "w") as f:
        f.write("E 0 {:g} {}\n".format(NY * DX, line))
    if series:
        with open(os.path.join(folder, "run.bdy"), "w") as f:
            f.write("stage\ns\n{} seconds\n".format(len(series))
                    + "".join("{:g} {:g}\n".format(v, t) for t, v in series))
        lines.append("bdyfile run.bdy")
    if depth:
        write_asc(os.path.join(folder, "run.start"), np.full((NY, NX), depth), 0.0, 0.0, DX)
        lines.append("startfile run.start")
    par = os.path.join(folder, "run.par")
    with open(par, "w") as f:
        f.write("\n".join(lines) + "\n")
    return par


def _check(backend):
    tmp = tempfile.mkdtemp(prefix="boann_level_dry_")
    try:
        bad = []
        for n, case in enumerate(CASES):
            for name, run, extra in SOLVERS:
                peak = []
                for tstep in (0.05, 10.0):
                    d = os.path.join(tmp, "{}_{}_{:g}".format(n, name.replace(" ", ""), tstep))
                    st = run(_deck(d, case, tstep, extra=extra), backend=backend)
                    assert abs(st["mass_error_m3"]) < 0.5, (name, case, tstep, st["mass_error_m3"])
                    peak.append(grid(d, "max"))
                small, big = peak
                # behind the levee too, where the first step's flood used to go
                for part, cut in (("anywhere", slice(None)), ("in the field", slice(0, 24))):
                    a, b = float(small[:, cut].max()), float(big[:, cut].max())
                    if b > 1.05 * a + 0.05:
                        bad.append("{}, {}, {}: {:.2f} m, {:.2f} with short steps".format(
                            name, case, part, b, a))
        assert not bad, "\n".join(bad)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_level_on_dry_ground_does_not_flood_the_grid_in_one_step():
    need_cpu_build()
    _check("cpu")


def test_boann_level_on_dry_ground_opencl():
    ok, why = ob.opencl_available()
    if not ok:
        raise Skip(why)
    _check("opencl")


def test_boann_level_on_dry_ground_metal():
    need_metal()
    _check("metal")


def test_boann_level_on_dry_ground_goes_on_from_a_checkpoint():
    """The step a sudden rise needs is found at the start of a batch. A run that goes on from a restart
    file written at the rise ends as the run that was not stopped."""
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_level_restart_")
    try:
        for name, extra in (("acc", ()), ("nit", ("subgrid 4",))):
            d = os.path.join(tmp, name)
            par = _deck(d, "a stage that rises at once", 10.0, sim=75.0, extra=extra + ("restartint 40",))
            cli.run(par, solver=name, backend="cpu", quiet=True, products="none")
            whole = grid(d, "max")
            kept = os.path.join(tmp, name + ".npz")
            shutil.copy(os.path.join(d, "results", "run.restart.npz"), kept)
            os.remove(os.path.join(d, "results", "run.max"))
            cli.run(par, solver=name, backend="cpu", quiet=True, products="none", restart_from=kept)
            assert whole.max() > 3.0 and np.array_equal(whole, grid(d, "max")), name
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
