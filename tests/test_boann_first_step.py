"""Boann 15.0.1 and 16.0.2: the first step of an inflow onto dry ground is short enough for it.

The step came from the water already moving, so on dry ground it was initial_tstep long whatever the
inflow. The predictor stood the step's whole inflow up in the source cell, the corrector drained it
at that depth's speed with a step many times too long for it, and the depth clip made up what the
cell did not have: 407 m3 at Taum Sauk on 10 m cells with initial_tstep 10, 5 566 m3 on 5 m cells.
Neither `cfl` nor a finer grid helped, only a short initial_tstep. mf_src_dt now counts the wave speed
of the depth the inflow reaches in the step.

FV1, fvq and sub-grid FV (16.0.2) made no water in the case below, but the source cell stood too high:
22 m for 5.3 m at initial_tstep 10. FV1 and fvq did make water at a source whose inflow falls at once.
They take the same rule, sub-grid FV by volume (mf_src_dt_sub).

The case: a dam-break inflow, at its full rate from the start, along a line of cells near the top of
a dry 20 % slope.
"""
import os
import shutil
import tempfile

import numpy as np

from common import Skip, grid, kernel_source, need_cpu_build, need_metal
from boann.hydro import opencl_backend as ob
from boann.hydro import engine_dg2, engine_fv, engine_fvq, engine_subfv
from boann.hydro.cases import write_asc

NY, NX, DX = 31, 40, 10.0
Q = 2000.0            # m3/s over the source line
ROWS = range(11, 20)  # the source line, column 4
SIM = 60.0
SOLVERS = ("fv2", "fv2h", "dg2", "fv1", "fvq", "sub1", "sub2", "sub4", "sub8")   # subN: sub-grid FV, r = N
# the most steps each may take for 120 s of the steady stream below (about a tenth over what it takes; sub4
# and sub8 took 288 and 179 up to 17.1.7, and sloshed: the stream runs along a cell line)
STEPS_120S = {"fv1": 1100, "fvq": 1100, "sub1": 1300, "sub2": 660, "sub4": 450, "sub8": 450}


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
    if solver == "fvq":
        return engine_fvq.run_par(par, backend=backend)
    if solver.startswith("sub"):
        with open(par, "a") as f:
            f.write("subgrid {}\n".format(solver[3:]))
        return engine_subfv.run_par(par, backend=backend)
    return engine_fv.run_par(par, backend=backend, order=2 if solver[:3] == "fv2" else 1,
                             one_stage=solver == "fv2h")


def _check(backend):
    root = tempfile.mkdtemp(prefix="boann_first_step_")
    try:
        for solver in SOLVERS:
            st, peak = {}, {}
            for ts in (10.0, 0.02):
                d = os.path.join(root, "{}_{:g}".format(solver, ts))
                st[ts] = _run(solver, _deck(d, ts), backend)
                peak[ts] = grid(d, "max")
            s = st[10.0]
            assert s["injected_m3"] > 0.99 * Q * SIM, (solver, s["injected_m3"])
            assert s["clipped_m3"] < 1e-5 * s["injected_m3"], (solver, s["clipped_m3"])
            assert abs(s["mass_error_m3"]) < 1e-5 * s["injected_m3"], (solver, s["mass_error_m3"])
            # the source cells, and those round them, peak where a run with every step 0.02 s or
            # less has them (at r = 4 the water stands beside the source cells, not in them)
            near = [peak[ts][8:23, 1:9] for ts in (10.0, 0.02)]
            assert np.abs(near[0] - near[1]).max() < 0.05 * near[1].max(), (solver, near)
    finally:
        shutil.rmtree(root, True)


def test_boann_first_step_of_an_inflow_on_dry_ground():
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


def _point_deck(folder, tstep, z, dx, cell, series, sim):
    """run.par: one point source on dry ground z, open at the east edge."""
    os.makedirs(folder, exist_ok=True)
    ny, nx = z.shape
    write_asc(os.path.join(folder, "run.dem.asc"), z, 0.0, 0.0, dx)
    with open(os.path.join(folder, "run.bci"), "w") as f:
        f.write("P {:g} {:g} QVAR in\nE 0 {:g} FREE\n".format(
            (cell[1] + 0.5) * dx, (ny - cell[0] - 0.5) * dx, ny * dx))
    with open(os.path.join(folder, "run.bdy"), "w") as f:
        f.write("inflow\nin\n{} seconds\n".format(len(series)))
        f.writelines("{:.8f} {:g}\n".format(q / dx, t) for t, q in series)
    par = os.path.join(folder, "run.par")
    with open(par, "w") as f:
        f.write("\n".join(["DEMfile run.dem.asc", "resroot run", "dirroot results",
                           "sim_time {:g}".format(sim), "initial_tstep {:g}".format(tstep),
                           "massint {:g}".format(sim), "saveint {:g}".format(sim + 10.0),
                           "fpfric 0.035", "bcifile run.bci", "bdyfile run.bdy"]) + "\n")
    return par


def test_boann_first_step_of_a_falling_inflow_makes_no_water():
    """1000 m3/s that falls to 20 in 10 s, into one cell of a dry 10 % slope: the first step took the
    full rate for initial_tstep, and FV1 and fvq then drained the cell below 0 (a fifth of the inflow
    was water the depth clip made)."""
    need_cpu_build()
    z = np.tile(100.0 - (np.arange(48) + 0.5), (32, 1))
    series = ((0, 1000.0), (10, 20.0), (1000, 20.0))
    root = tempfile.mkdtemp(prefix="boann_first_step_")
    try:
        for solver in SOLVERS:
            par = _point_deck(os.path.join(root, solver), 10.0, z, 10.0, (16, 8), series, 60.0)
            s = _run(solver, par, "cpu")
            assert s["clipped_m3"] < 1e-3 * s["injected_m3"], (solver, s["clipped_m3"],
                                                              s["injected_m3"])
    finally:
        shutil.rmtree(root, True)


def test_boann_first_step_does_not_jump_a_peak_that_falls_at_once():
    """5000 m3/s falling to 0.5 in 3 s, initial_tstep 10. Sub-grid FV takes the rate at the end of a
    step: sized by that rate, the first step jumped the peak and took in 30 m3 of the 7479."""
    need_cpu_build()
    z = np.tile(100.0 - (np.arange(48) + 0.5), (32, 1))
    series = ((0, 5000.0), (3, 0.5), (1000, 0.5))
    root = tempfile.mkdtemp(prefix="boann_first_step_")
    try:
        for solver in ("sub1", "sub2"):
            got, peak = {}, {}
            for ts in (10.0, 0.02):
                d = os.path.join(root, "{}_{:g}".format(solver, ts))
                s = _run(solver, _point_deck(d, ts, z, 10.0, (16, 8), series, 60.0), "cpu")
                got[ts], peak[ts] = s["injected_m3"], grid(d, "max").max()
            assert got[10.0] > 0.7 * got[0.02], (solver, got)
            assert abs(peak[10.0] - peak[0.02]) < 0.1 * peak[0.02], (solver, peak)
    finally:
        shutil.rmtree(root, True)


def _check_edge(backend):
    """100 m3/s into the edge cell of a 30 % slope that falls out of a FREE edge. Water leaves that
    cell several times faster than its waves run: with the wave speed alone the cell filled in one
    step and drained below 0 in the next, and the clip made half as much water as went in."""
    fall = 1000.0 - 0.3 * 10.0 * (np.arange(24) + 0.5)
    east, south = np.tile(fall, (15, 1)), np.tile(fall[:, None], (1, 15))
    sides = {"E": (east, (7, 23)), "W": (east[:, ::-1], (7, 0)),
             "S": (south, (23, 7)), "N": (south[::-1], (0, 7))}
    root = tempfile.mkdtemp(prefix="boann_first_step_")
    try:
        for solver in ("fv1", "fv2", "fvq"):
            for side, (z, cell) in sides.items():
                peak = {}
                for ts in (10.0, 0.02) if side == "E" else (10.0,):
                    d = os.path.join(root, "{}_{}_{:g}".format(solver, side, ts))
                    par = _point_deck(d, ts, z, 10.0, cell, ((0, 100.0), (1000, 100.0)), 60.0)
                    with open(os.path.join(d, "run.bci")) as f:
                        bci = f.read().replace("E 0 ", side + " 0 ")
                    with open(os.path.join(d, "run.bci"), "w") as f:
                        f.write(bci)
                    s = _run(solver, par, backend)
                    assert abs(s["mass_error_m3"]) < 1e-4 * s["injected_m3"], (solver, side, s[
                        "mass_error_m3"], s["injected_m3"])
                    peak[ts] = grid(d, "max")[cell]
                if side == "E":
                    fine = peak[0.02]
                assert abs(peak[10.0] - fine) < 0.05 * fine, (solver, side, peak, fine)
            # an inflow that falls or stops leaves its water to drain at that speed
            for name, rate in (("falls", 20.0), ("stops", 0.0)):
                z = np.tile(1000.0 - (np.arange(24) + 0.5), (15, 1))
                par = _point_deck(os.path.join(root, solver + name), 10.0, z, 10.0, (7, 23),
                                  ((0, 1000.0), (0.5, 1000.0), (1, rate), (1000, rate)), 30.0)
                with open(par) as f:
                    text = f.read().replace("fpfric 0.035", "fpfric 0.015")
                with open(par, "w") as f:
                    f.write(text)
                s = _run(solver, par, backend)
                assert s["clipped_m3"] < 1e-4 * s["injected_m3"], (solver, name, s["clipped_m3"],
                                                                  s["injected_m3"])
    finally:
        shutil.rmtree(root, True)


def test_boann_first_step_at_a_steep_open_edge_makes_no_water():
    need_cpu_build()
    _check_edge("cpu")


def test_boann_first_step_at_a_steep_open_edge_opencl():
    ok, why = ob.opencl_available()
    if not ok:
        raise Skip("no OpenCL device here ({})".format(why))
    _check_edge("opencl")


def test_boann_first_step_at_a_steep_open_edge_metal():
    need_metal()
    _check_edge("metal")


def _check_far_free_cells(backend, precision):
    """3 m3/s into an edge cell of a 10 % slope that is a wall, or at a level: three FREE cells of the
    same side on a dry terrace 20 m up are not its way out. Until 17.0.0 FV1 sized its steps by
    their outflow speed: 3 times the steps, 8 on a steeper slope, and another result."""
    z = np.tile(100.0 - 0.5 * (np.arange(30) + 0.5), (40, 1))
    z[:18] += 20.0                                    # the terrace, then a levee either side
    z[18:22] += 3.0
    z[37:] += 3.0
    old = os.environ.get("DAMSAFETY_MF_PRECISION")
    os.environ["DAMSAFETY_MF_PRECISION"] = precision
    root = tempfile.mkdtemp(prefix="boann_first_step_")
    try:
        for solver, kind in (("fv1", "wall"), ("fv1", "level"), ("fvq", "wall")):
            got = []
            for far in ("", "E 175 190 FREE\n"):       # rows 2 to 4
                par = _point_deck(os.path.join(root, solver + kind + (far and "far")), 10.0, z, 5.0,
                                  (30, 29), ((0, 3.0), (1000, 3.0)), 200.0)
                with open(os.path.join(os.path.dirname(par), "run.bci"), "r+") as f:
                    lines = f.readlines()
                    f.seek(0)
                    f.truncate()
                    f.write(lines[0] + far + ("E 25 70 HFIX 86.5\n" if kind == "level" else ""))
                s = _run(solver, par, backend)
                got.append((s["steps"], grid(os.path.dirname(par), "max")))
            (n0, h0), (n1, h1) = got
            assert n0 == n1, "{} {} {}: {} steps, {} with FREE cells far off".format(
                solver, kind, precision, n0, n1)
            assert np.array_equal(h0, h1), (solver, kind, precision, np.abs(h0 - h1).max())
    finally:
        shutil.rmtree(root, True)
        if old is None:
            del os.environ["DAMSAFETY_MF_PRECISION"]
        else:
            os.environ["DAMSAFETY_MF_PRECISION"] = old


def test_boann_first_step_counts_an_open_edge_only_in_its_own_cells():
    need_cpu_build()
    for precision in ("single", "double"):
        _check_far_free_cells("cpu", precision)


def test_boann_first_step_counts_an_open_edge_only_in_its_own_cells_opencl():
    ok, why = ob.opencl_available()
    if not ok:
        raise Skip("no OpenCL device here ({})".format(why))
    _check_far_free_cells("opencl", "single")


def test_boann_first_step_in_double():
    """The rule holds in double too (Boann 16.1.0), whose kernels are made from the float ones."""
    need_cpu_build()
    old = os.environ.get("DAMSAFETY_MF_PRECISION")
    os.environ["DAMSAFETY_MF_PRECISION"] = "double"
    try:
        _check("cpu")
        _check_edge("cpu")
    finally:
        if old is None:
            del os.environ["DAMSAFETY_MF_PRECISION"]
        else:
            os.environ["DAMSAFETY_MF_PRECISION"] = old


def test_boann_first_step_rule_does_not_hold_for_a_steady_stream():
    """0.5 m3/s down a channel 2 m wide on a 20 % slope, 1 m cells: once the stream runs, the rule
    leaves the step alone, so the run takes about the steps it takes with a short initial_tstep."""
    need_cpu_build()
    z = np.tile(100.0 - 0.2 * (np.arange(48) + 0.5), (32, 1)) + 2.0
    z[15:17] -= 2.0               # astride two coarse cells at r = 8
    root = tempfile.mkdtemp(prefix="boann_first_step_")
    try:
        for solver, most in STEPS_120S.items():
            par = _point_deck(os.path.join(root, solver), 10.0, z, 1.0, (15, 4),
                              ((0, 0.5), (1000, 0.5)), 120.0)
            n = _run(solver, par, "cpu")["steps"]
            assert n < most, (solver, n)
    finally:
        shutil.rmtree(root, True)


def test_boann_first_step_leaves_an_established_source_alone():
    """An inflow that does not double its cell's depth in a step does not touch the step: over 5 m of
    still water the first step is the CFL one, so a run a little shorter than it takes one step (the
    inflow's rule would cut it by about a tenth and take two)."""
    need_cpu_build()
    root = tempfile.mkdtemp(prefix="boann_first_step_")
    try:
        for solver, cfl in (("fv2", 0.45), ("fv2h", 0.45), ("dg2", 1.0 / 3.0), ("fv1", 0.45), ("fvq", 0.45),
                            ("sub1", 0.45)):
            still = cfl * DX / np.sqrt(9.80665 * 5.0)
            par = _deck(os.path.join(root, solver), 10.0, pool=5.0, sim=0.95 * still)
            st = _run(solver, par, "cpu")
            assert st["steps"] == 1, (solver, st["steps"], still)
            assert st["clipped_m3"] == 0.0, (solver, st["clipped_m3"])
    finally:
        shutil.rmtree(root, True)


def test_boann_first_step_rule_is_one_copy():
    """mf_src_dt is the same text in the four kernels, and each calls it."""
    body = []
    for name in ("kernels_fv2.metal", "kernels_dg2.metal", "kernels_fv.metal", "kernels_fvq.metal"):
        s = kernel_source(name).replace("\r\n", "\n")
        i = s.index("inline float mf_src_dt(")
        body.append(s[i:s.index("\n}\n", i)])
        # FV1 and fvq call it twice (the second for the outflow of an open edge). kernels_fv2.metal has
        # FV2's one call and the two of fv2h, whose begin kernel is FV1's.
        n = {"kernels_dg2.metal": 1, "kernels_fv2.metal": 3}.get(name, 2)
        assert s.count("mf_src_dt(dt, src[e]") == n, name
    assert len(set(body)) == 1
