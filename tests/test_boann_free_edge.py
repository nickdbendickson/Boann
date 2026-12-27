"""Boann 14.0.0: a river leaves the grid through a FREE edge at its normal depth on every HLLC solver.

The case (thread "Fix FV1 backwater at free grid edge", 2026-12-08): a 200 m x 20 m channel, walls on
both sides, 80 m3/s in at the far end, bed slope 0.002, Manning n 0.02, a FREE edge where the river
leaves. Manning's normal depth is (q n / sqrt(S))^(3/5) = 1.418 m, and ACC holds it.

Before 14.0.0 the FREE edge of the HLLC solvers raised the edge cell's outward velocity to a Manning
floor driven by the surface's fall into the edge cell. The floor fed itself: it drained the edge
cell, which steepened that fall, which raised the floor, until the edge cell held a few cm moving at
20 m/s; the momentum the raised velocity carried out of the cell held the river back, and FV1 stood
at 2.6 m at 2 m cells and 4.6 m at 1 m (sub-grid FV at r = 1: 3.9 m), its time step collapsed and
the answer depended on the cell size. Two more edge faults sat under it: the edge cell's bed slope
was taken as 0 (FV1 / DG2 / quadtree FV1 backed the river up about 5 % over the last cells) and FV2's
edge cell felt half the gravity of its slope (0.8 m of backwater over 800 m). Each solver must now
hold the normal depth to 1 % from the inflow end to the edge after 10 min, leaving through the east, west, north
or south edge, at 1 m and at 2 m cells, with no near-dry edge cell, inflow = outflow, and a step
count like the uniform reach's."""
import glob
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import backends as mfb
from boann.hydro import engine_fv as ef
from boann.hydro import engine_fvq as eq
from boann.hydro import engine_subfv as es
from boann.hydro.cases import read_asc
from boann.hydro.culvert_cases import _asc
from common import Skip

L, W, Q, S0, N = 200.0, 20.0, 80.0, 0.002, 0.02
H_NORMAL = (Q / W * N / np.sqrt(S0)) ** 0.6          # 1.418 m


def _quiet(*_a, **_k):
    pass


def _need_cpu_build():
    if not mfb.find_compiler() and not mfb.prebuilt_available(mfb.FV_SPEC):
        raise Skip("no C++ compiler for the engine's CPU build")


def _channel(d, edge, dx, extra=()):
    """The channel deck, the river leaving through `edge`. Returns the .par path."""
    nl, nw = int(round(L / dx)), int(round(W / dx))
    s = (np.arange(nl) + 0.5) * dx
    zl = 10.0 + S0 * (L - s)                          # falls toward the exit
    if edge == "E":
        z = np.tile(zl, (nw, 1))
        pts = [(0.5 * dx, (j + 0.5) * dx) for j in range(nw)]
    elif edge == "W":
        z = np.tile(zl[::-1], (nw, 1))
        pts = [(L - 0.5 * dx, (j + 0.5) * dx) for j in range(nw)]
    elif edge == "S":
        z = np.tile(zl[:, None], (1, nw))
        pts = [((j + 0.5) * dx, L - 0.5 * dx) for j in range(nw)]
    else:
        z = np.tile(zl[::-1, None], (1, nw))
        pts = [((j + 0.5) * dx, 0.5 * dx) for j in range(nw)]
    _asc(os.path.join(d, "dem.asc"), z, dx)
    with open(os.path.join(d, "run.bci"), "w", encoding="utf-8") as f:
        f.write("{} -1e9 1e9 FREE\n".format(edge))
        for x, y in pts:
            f.write("P {:.3f} {:.3f} QVAR q\n".format(x, y))
    with open(os.path.join(d, "run.bdy"), "w", encoding="utf-8") as f:
        f.write("channel\nq\n2 seconds\n{0:.6f} 0\n{0:.6f} 99999\n".format(Q / nw / dx))
    lines = ["DEMfile dem.asc", "bcifile run.bci", "bdyfile run.bdy", "sim_time 600",
             "saveint 600", "massint 60", "fpfric {}".format(N), "dirroot res",
             "resroot run"] + list(extra)
    path = os.path.join(d, "run.par")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def _profile(d, edge):
    """Depth along the reach, inflow end first, mean across it; and the last .mass row."""
    h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
    prof = {"E": h.mean(0), "W": h.mean(0)[::-1], "S": h.mean(1), "N": h.mean(1)[::-1]}[edge]
    with open(os.path.join(d, "res", "run.mass")) as f:
        last = f.read().splitlines()[-1].split()
    return prof, last


def _check(name, edge, dx, run, extra=(), booked=True):
    d = tempfile.mkdtemp(prefix="fe_")
    try:
        par = _channel(d, edge, dx, extra)
        run(par)
        prof, last = _profile(d, edge)
        reach = prof[int(round(20.0 / dx)):]            # past the inflow cells' local mound
        worst = float(np.abs(reach / H_NORMAL - 1.0).max())
        assert worst < 0.01, "{} {} edge at {:g} m: depth {:.3f}..{:.3f} m (last cells {}) vs " \
            "normal {:.3f} m".format(name, edge, dx, reach.min(), reach.max(),
                                     np.round(prof[-3:], 3), H_NORMAL)
        qout = float(last[8])
        assert not booked or abs(qout - Q) < 0.01 * Q, "{} {} edge: outflow {:.2f} of {:.0f} m3/s".format(
            name, edge, qout, Q)
        return int(last[3])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_free_edge_fv1_holds_normal_depth_on_every_edge_and_cell_size():
    _need_cpu_build()
    steps = {}
    for edge in "EWNS":
        steps[edge] = _check("FV1", edge, 2.0,
                             lambda p: ef.run_par(p, backend="cpu", log=_quiet, order=1))
    s1 = _check("FV1", "E", 1.0, lambda p: ef.run_par(p, backend="cpu", log=_quiet, order=1))
    # the step count is the uniform reach's (halving the cell doubles it), not a collapsed one
    assert s1 < 2.2 * steps["E"], (s1, steps)


def test_boann_free_edge_fv2_and_dg2_hold_normal_depth():
    _need_cpu_build()
    for order, name in ((2, "FV2"), (3, "DG2")):
        for edge in "ES":
            _check(name, edge, 2.0, lambda p: ef.run_par(p, backend="cpu", log=_quiet, order=order))


def test_boann_free_edge_quadtree_fv1_and_subgrid_fv_hold_normal_depth():
    _need_cpu_build()
    _check("quadtree FV1", "E", 2.0, lambda p: eq.run_par(p, backend="cpu", log=_quiet))
    _check("quadtree FV1", "N", 2.0, lambda p: eq.run_par(p, backend="cpu", log=_quiet))
    _check("sub-grid FV r 1", "E", 2.0, lambda p: es.run_par(p, backend="cpu", log=_quiet),
           extra=("subgrid 1",), booked=False)     # (its .mass books no Qout column)


def test_boann_free_edge_fv2_lets_fast_water_out_without_a_spike():
    """Water let go down a steep slope is as deep at a FREE edge as on ground that goes on past it (Boann
    16.1.5). FV2 raised the outflow to the normal-depth speed while the water still sped up: it carried out
    more momentum than came in, the edge cell stood still and a false spike stood behind it."""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="fes_")
    try:
        for k, (slope, deep, wet, gap, dx, n) in enumerate(((0.1, 1.0, 40, 2, 5.0, 0.015), (0.02, 8.0, 40, 10, 20.0, 0.015),
                                                            (0.2, 8.0, 40, 30, 10.0, 0.03), (0.1, 3.0, 30, 30, 5.0, 0.03))):
            for edge in "EWSN":
                got = []
                for more in (0, 25):
                    m = wet + gap + more
                    z = np.tile(1000.0 - slope * dx * np.arange(m), (3, 1))
                    h0 = np.tile(np.where(np.arange(m) < wet, deep, 0.0), (3, 1))
                    turn = {"E": lambda a: a, "W": lambda a: a[:, ::-1], "S": lambda a: a.T,
                            "N": lambda a: a.T[::-1]}[edge]
                    f = os.path.join(d, "{}{}{}".format(k, edge, more))
                    os.makedirs(f)
                    _asc(os.path.join(f, "dem.asc"), turn(z), dx)
                    _asc(os.path.join(f, "h0.asc"), turn(h0), dx)
                    with open(os.path.join(f, "run.bci"), "w") as g:
                        g.write("{} 0 1e6 FREE\n".format(edge))
                    with open(os.path.join(f, "run.par"), "w") as g:
                        g.write("\n".join(["DEMfile dem.asc", "startfile h0.asc", "bcifile run.bci", "resroot run",
                                           "sim_time {:g}".format(24 * dx), "saveint 1e4", "massint 1e4",
                                           "initial_tstep 1", "fpfric {}".format(n), "dirroot res"]) + "\n")
                    ef.run_par(os.path.join(f, "run.par"), backend="cpu", log=_quiet, order=2)
                    h = read_asc(os.path.join(f, "res", "run.max"))
                    got.append({"E": h[1], "W": h[1, ::-1], "S": h[:, 1], "N": h[::-1, 1]}[edge][:wet + gap])
                off = np.abs(got[0] - got[1]).max() / got[1].max()
                assert off < 0.1, (slope, deep, dx, edge, off, got[0][-4:], got[1][-4:])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_free_edge_keeps_volume_on_a_valley_with_four_free_edges():
    """The free-edge rule keeps volume where the flood reaches the open edges of a real-looking
    valley (cases.valley_deck: NSEW FREE, NoData hole, pond, Manning file). FV2's one-sided edge
    slope first drained more than the edge cell held (a FREE-edge cell's depth slope must keep both
    of its edge depths >= 0): 13,000 m3 clipped and 26,000 m3 of volume error on the CPU build,
    1.2 million m3 clipped on OpenCL."""
    _need_cpu_build()
    from boann.hydro.cases import valley_deck
    d = tempfile.mkdtemp(prefix="fev_")
    try:
        for order, name in ((1, "FV1"), (2, "FV2"), (3, "DG2")):
            s = ef.run_par(valley_deck(os.path.join(d, name)), backend="cpu", log=_quiet, order=order)
            assert abs(s["mass_error_m3"]) < 1e-4 * s["injected_m3"], (name, s["mass_error_m3"])
            assert s["clipped_m3"] < 1e-4 * s["injected_m3"], (name, s["clipped_m3"])
    finally:
        shutil.rmtree(d, ignore_errors=True)
