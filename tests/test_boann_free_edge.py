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
    for order, name in ((2, "FV2"), (2, "fv2h"), (3, "DG2")):
        for edge in "ES":
            _check(name, edge, 2.0, lambda p: ef.run_par(p, backend="cpu", log=_quiet, order=order,
                                                            one_stage=name == "fv2h"))


def test_boann_free_edge_quadtree_fv1_and_subgrid_fv_hold_normal_depth():
    _need_cpu_build()
    _check("quadtree FV1", "E", 2.0, lambda p: eq.run_par(p, backend="cpu", log=_quiet))
    _check("quadtree FV1", "N", 2.0, lambda p: eq.run_par(p, backend="cpu", log=_quiet))
    _check("sub-grid FV r 1", "E", 2.0, lambda p: es.run_par(p, backend="cpu", log=_quiet),
           extra=("subgrid 1",), booked=False)     # (its .mass books no Qout column)


SPIKES = ((0.1, 1.0, 40, 2, 5.0, 0.015), (0.02, 8.0, 40, 10, 20.0, 0.015),    # slope, depth, wet and dry
          (0.2, 8.0, 40, 30, 10.0, 0.03), (0.1, 3.0, 30, 30, 5.0, 0.03))      # cells, cell size, n


def _no_spike(run, edges, extra=(), cells=1):
    """Water let go down a slope is as deep at a FREE edge as on ground that goes on past it. cells: how
    many DEM cells a side one cell of the solver has."""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="fes_")
    try:
        for k, (slope, deep, wet, gap, dx, n) in enumerate(SPIKES):
            for edge in edges:
                got = []
                for more in (0, 26):
                    m = wet + gap + more
                    z = np.tile(1000.0 - slope * dx * np.arange(m), (3 if cells == 1 else 2 * cells, 1))
                    h0 = np.tile(np.where(np.arange(m) < wet, deep, 0.0), (z.shape[0], 1))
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
                                           "initial_tstep 1", "fpfric {}".format(n), "dirroot res"] +
                                          list(extra)) + "\n")
                    run(os.path.join(f, "run.par"))
                    h = read_asc(os.path.join(f, "res", "run.max"))
                    got.append({"E": h[1], "W": h[1, ::-1], "S": h[:, 1], "N": h[::-1, 1]}[edge][:wet + gap])
                off = np.abs(got[0] - got[1]).max() / got[1].max()
                assert off < 0.1, (slope, deep, dx, edge, off, got[0][-4:], got[1][-4:])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_free_edge_fv2_lets_fast_water_out_without_a_spike():
    """Boann 16.1.9. FV2 raised the outflow to the normal-depth speed while the water still sped up: it
    carried out more momentum than came in, the edge cell stood still and a false spike stood behind it."""
    _no_spike(lambda p: ef.run_par(p, backend="cpu", log=_quiet, order=2), "EWSN")


def test_boann_free_edge_fv1_lets_fast_water_out_without_a_spike():
    """Boann 17.0.5: FV1, DG2, the quadtree FV1 and sub-grid FV had FV2's fault still (12.35 m for 5.02)."""
    _no_spike(lambda p: ef.run_par(p, backend="cpu", log=_quiet, order=1), "EWSN")


def test_boann_free_edge_dg2_lets_fast_water_out_without_a_spike():
    _no_spike(lambda p: ef.run_par(p, backend="cpu", log=_quiet, order=3), "EWSN")


def test_boann_free_edge_quadtree_fv1_lets_fast_water_out_without_a_spike():
    _no_spike(lambda p: eq.run_par(p, backend="cpu", log=_quiet), "EWSN")


def test_boann_free_edge_subgrid_fv_lets_fast_water_out_without_a_spike():
    for r in (1, 2):
        _no_spike(lambda p: es.run_par(p, backend="cpu", log=_quiet), "EWSN", ("subgrid {}".format(r),), r)


def test_boann_free_edge_subgrid_reference_steps_as_the_kernel_does():
    """Boann 17.0.11: subfv_hllc_ref.py, the float64 copy the sub-grid kernel is checked against, was left
    without 17.0.5's cap on the outflow floor. Deep water let go on a slope down to a FREE edge, with a
    channel one sub-cell wide in it: both step alike, on every edge."""
    _need_cpu_build()
    from boann.hydro import subfv_backend as sb
    from boann.hydro import subfv_hllc_ref as hv
    from boann.hydro import subgrid as sg
    r, nx, ny, dx, dt, steps = 4, 12, 3, 20.0, 0.02, 1000
    sides = {"E": (hv.FREE_E, lambda a: a), "W": (hv.FREE_W, lambda a: a[:, ::-1]),
             "S": (hv.FREE_S, lambda a: a.T), "N": (hv.FREE_N, lambda a: a.T[::-1])}
    for slope, deep, n in ((0.02, 8.0, 0.015), (0.05, 8.0, 0.03), (0.002, 2.0, 0.03)):
        z = np.tile(500.0 - slope * dx / r * np.arange(nx * r), (ny * r, 1))
        z[ny * r // 2] -= 1.0
        for edge, (mask, turn) in sides.items():
            zt = turn(z)
            t = sg.build_from_fine(zt, np.full(zt.shape, n), dx, r)
            v0 = sg.cell_volume(t.zbank + deep, t.s, t.asub)
            ref = hv.SubFVHLLCRef(t, free_mask=mask)
            ref.V = v0.copy()
            for _ in range(steps):
                ref.step(dt)
            back = mfb.CpuBackend(sb.SUBFV_SPEC)
            a = back.allocate(sb.subfv_buffer_layout(t.ny, t.nx, 1, 1, 1, r))
            for name, v in zip(("s", "nc2", "V", "zfx", "nf2x", "zfy", "nf2y"),
                               (t.s, t.ncell ** 2, v0) + sg.all_faces(t)):
                a[name][:] = v.reshape(-1).astype(np.float32)
            a["ok"][:], a["arr"][:], a["ser_off"][:] = 1, -9999.0, (0, 1)
            back.run_batch(sb.SubFVParams(
                nx=t.nx, ny=t.ny, wr=t.ny, wc=t.nx, free_mask=mask, n_src=1, n_series=1, r=r, m=r * r, dx=dx,
                dt0=dt, alpha=hv.CFL_CAP, g=sg.G, dry=1e-3, arr_depth=0.05, t_end=1e9, wsub=t.wsub), steps)
            went = float(a["st"].view(np.float32)[0])
            assert abs(went - steps * dt) < 1e-3 * steps * dt, (slope, edge, went)       # the same time steps
            off = np.abs(a["eta"].reshape(t.ny, t.nx) - ref.eta).max()
            assert ref.V.sum() < 0.9 * v0.sum() and off < 5e-3, (slope, edge, off, ref.V.sum() / v0.sum())


def test_boann_free_edge_subgrid_fv_drains_a_narrow_channel():
    """A channel one sub-cell wide in cells of five leaves a steep grid as deep as it runs on a longer one:
    the floor is there for such channels, and the wave speed it stops at is that of the channel."""
    _need_cpu_build()
    r, w = 5, 2.0
    d = tempfile.mkdtemp(prefix="fen_")
    try:
        for s0, n, q in ((0.002, 0.03, 8.0), (0.05, 0.02, 20.0), (0.1, 0.03, 30.0)):
            got = []
            for more in (0, 12):
                m, ny = (30 + more) * r, 3 * r
                z = np.tile(504.0 - s0 * (np.arange(m) + 0.5) * w, (ny, 1))
                z[ny // 2] -= 4.0
                f = os.path.join(d, "{}_{}".format(s0, more))
                os.makedirs(f)
                _asc(os.path.join(f, "dem.asc"), z, w)
                with open(os.path.join(f, "run.bci"), "w") as g:
                    g.write("E 0 1e6 FREE\nP {} {} QVAR q\n".format(0.5 * w, 0.5 * ny * w))
                with open(os.path.join(f, "run.bdy"), "w") as g:
                    g.write("channel\nq\n2 seconds\n{0} 0\n{0} 99999\n".format(q / w))
                with open(os.path.join(f, "run.par"), "w") as g:
                    g.write("DEMfile dem.asc\nbcifile run.bci\nbdyfile run.bdy\nresroot run\nsim_time 1200\n"
                            "saveint 1200\nmassint 1200\ninitial_tstep 1\nfpfric {}\ndirroot res\n"
                            "subgrid {}\n".format(n, r))
                es.run_par(os.path.join(f, "run.par"), backend="cpu", log=_quiet)
                h = read_asc(sorted(glob.glob(os.path.join(f, "res", "run-*.wd")))[-1])
                got.append(h.max(0)[:30 * h.shape[1] // (30 + more)])
            assert got[1].min() > 0.1 and np.abs(got[0] - got[1]).max() < 0.02, (s0, got[0][-6:], got[1][-6:])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_free_edge_dg2_makes_no_water_at_the_foot_of_a_steep_slope():
    """Metres of water let go at a FREE edge at the foot of a 20 to 30 % slope: DG2 made 2,500 to 9,600 m3
    of water (17.0.1 to 17.0.4 name the fault)."""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="fed_")
    try:
        for k, (slope, n, deep) in enumerate(((0.2, 0.01, 5.0), (0.3, 0.01, 5.0), (0.3, 0.02, 8.0), (0.25, 0.015, 3.0))):
            f, i = os.path.join(d, str(k)), np.arange(60)
            os.makedirs(f)
            _asc(os.path.join(f, "dem.asc"), np.tile(1000.0 - slope * 10.0 * i, (4, 1)), 10.0)
            _asc(os.path.join(f, "h0.asc"), np.tile(np.where(i > 45, deep, 0.0), (4, 1)), 10.0)
            with open(os.path.join(f, "run.bci"), "w") as g:
                g.write("E 0 1e6 FREE\n")
            with open(os.path.join(f, "run.par"), "w") as g:
                g.write("DEMfile dem.asc\nstartfile h0.asc\nbcifile run.bci\nresroot run\nsim_time 300\nsaveint 1e4\n"
                        "massint 1e4\ninitial_tstep 1\nfpfric {}\ndirroot res\n".format(n))
            s = ef.run_par(os.path.join(f, "run.par"), backend="cpu", log=_quiet, order=3)
            peak = read_asc(os.path.join(f, "res", "run.max")).max()
            assert abs(s["mass_error_m3"]) < 1e-3 * 5600.0 * deep and peak < 1.1 * deep, (slope, s["mass_error_m3"], peak)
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
        for order, name in ((1, "FV1"), (2, "FV2"), (2, "fv2h"), (3, "DG2")):
            s = ef.run_par(valley_deck(os.path.join(d, name)), backend="cpu", log=_quiet, order=order,
                           one_stage=name == "fv2h")
            assert abs(s["mass_error_m3"]) < 1e-4 * s["injected_m3"], (name, s["mass_error_m3"])
            assert s["clipped_m3"] < 1e-4 * s["injected_m3"], (name, s["clipped_m3"])
    finally:
        shutil.rmtree(d, ignore_errors=True)


# -- a side that is FREE on some of its cells only -----------------------------------------------
# The .bci line names the cells; the rest of the side is a wall. Up to 16.1.0 one FREE cell opened
# the whole side on every solver of the FV family: 10 FREE cells of 64 drained all 64.

def _part_runs():
    from boann.hydro import engine_acc9 as e9
    run = {"ACC": (lambda p: e9.run_par(p, backend="cpu", log=_quiet), ()),
           "quadtree FV1": (lambda p: eq.run_par(p, backend="cpu", log=_quiet), ()),
           "sub-grid FV r 2": (lambda p: es.run_par(p, backend="cpu", log=_quiet), ("subgrid 2",)),
           "sub-grid FV r 3": (lambda p: es.run_par(p, backend="cpu", log=_quiet), ("subgrid 3",))}
    for order, name in ((1, "FV1"), (2, "FV2"), (2, "fv2h"), (3, "DG2")):
        run[name] = (lambda p, o=order, one=name == "fv2h": ef.run_par(
            p, backend="cpu", log=_quiet, order=o, one_stage=one), ())
    return run


def _part_deck(d, edge, bci, wall=None, n=36, sim=300.0, dx=5.0, level=12.0, extra=(),
               slots=()):
    """Ground that falls 1 % toward `edge`, under a sheet 1 m deep that runs down to it; past wall,
    a slice of NoData lines across the grid, a still pool at `level`. bci: [(first cell, last cell,
    words)] along the edge, counted east or south; slots [(first, last)]: the grid goes on by
    three more columns past an east edge, NoData but for these rows. Returns (par, start depth),
    the depth with its rows along the edge and the edge at the last column (_along)."""
    os.makedirs(d, exist_ok=True)
    out = (np.arange(n)[::-1] + 0.5) * dx               # distance to the edge, cell by cell
    z = np.tile(10.0 + 0.01 * out, (n, 1))              # rows along the edge, columns to it (E)
    if wall is not None:
        z[wall] = np.nan
    if slots:
        more = np.full((n, 3), np.nan)
        for a, b in slots:
            more[a:b + 1] = z[0, -1] - 0.01 * dx * np.arange(1.0, 4.0)
        z = np.hstack([z, more])
    h0 = np.where(np.isfinite(z), 1.0, 0.0)
    if wall is not None:
        h0[wall.stop:] = level - z[wall.stop:]
    start = h0
    z, h0 = ({"E": a, "W": a[:, ::-1], "S": a.T, "N": a.T[::-1]}[edge] for a in (z, h0))
    _asc(os.path.join(d, "dem.asc"), np.where(np.isfinite(z), z, -9999.0), dx)
    _asc(os.path.join(d, "start.asc"), h0, dx)
    top = n * dx
    with open(os.path.join(d, "run.bci"), "w", encoding="utf-8") as f:
        for a, b, words in bci:
            lo, hi = (a * dx, (b + 1) * dx) if edge in "NS" else (top - (b + 1) * dx, top - a * dx)
            f.write("{} {:g} {:g} {}\n".format(edge, lo, hi, words))
    par = os.path.join(d, "run.par")
    with open(par, "w", encoding="utf-8") as f:
        f.write("\n".join(["DEMfile dem.asc", "startfile start.asc", "bcifile run.bci",
                           "sim_time {:g}".format(sim), "saveint {:g}".format(sim), "massint 30",
                           "fpfric 0.03", "dirroot res", "resroot run"] + list(extra)) + "\n")
    return par, start


def _along(a, edge):
    """A result grid turned as _part_deck's: rows along the edge, the edge at the last column."""
    return {"E": a, "W": a[:, ::-1], "S": a.T, "N": a[::-1].T}[edge]


def test_boann_free_edge_on_part_of_a_side_leaves_the_rest_a_wall():
    """A sheet running to an edge and, past a NoData strip, a still pool against the same edge; a
    FREE line covers the sheet's cells only. The sheet leaves; the pool must stand still: its depths
    as they started and no velocity, on every solver and every edge. (Before the fix the pool's edge
    was open too, and it drained.)"""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="fep_")
    bad = []
    try:
        for name, (run, extra) in _part_runs().items():
            for edge in "EWNS" if name in ("FV1", "quadtree FV1") else "EN":
                f = os.path.join(d, name.replace(" ", "_") + edge)
                # the wall fills a whole coarse cell at r 2 and r 3
                par, h0 = _part_deck(f, edge, [(0, 17, "FREE")], wall=slice(18, 24), extra=extra,
                                     sim=60.0)
                s = run(par)
                h = _along(read_asc(sorted(glob.glob(os.path.join(f, "res", "run-*.wd")))[-1]), edge)
                v = _along(read_asc(os.path.join(f, "res", "run.maxVc")), edge)
                lost = 25.0 * float((h0[:18] - h[:18]).sum())
                moved = float(np.abs(h[24:] - h0[24:]).max())
                if not lost > 0.2 * 25.0 * h0[:18].sum():
                    bad.append("{} {}: the FREE part did not drain ({:.0f} m3)".format(name, edge, lost))
                if moved > 1e-3 or float(v[24:].max()) > 1e-2:
                    bad.append("{} {}: the pool behind the wall part of the edge moved: depth by {:.3f} m, "
                               "{:.2f} m/s".format(name, edge, moved, float(v[24:].max())))
                if abs(s["outflow_m3"] - lost) > 2e-3 * lost:
                    bad.append("{} {}: {:.1f} m3 booked out, {:.1f} m3 gone".format(
                        name, edge, s["outflow_m3"], lost))
        assert not bad, "\n".join(bad)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_free_edge_on_part_of_a_side_passes_what_that_part_can():
    """One sheet, 6 of its 36 edge cells FREE, the first and last of them inside a coarse cell of
    the quadtree and of sub-grid FV. The same opening drawn in the ground instead, the rest of the
    side NoData and the whole of it FREE, is what the solvers always ran right: the outflows agree
    within 8 %, on sub-grid FV, whose coarse cells reach past the opening's ends, within 25 %.
    (Before the fix the opening named in the .bci passed 2.7 times that.) So it is with a level line
    on other cells of the side, on the solvers that take one."""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="feq_")
    try:
        bad = []
        free, level = [(7, 12, "FREE")], [(7, 12, "FREE"), (28, 31, "HFIX 11.3")]
        for name, (run, extra) in _part_runs().items():
            for bci in (free, level) if name in ("FV1", "FV2", "fv2h", "DG2") else (free,):
                if name == "ACC":
                    continue
                f = os.path.join(d, "{}{}".format(name.replace(" ", "_"), len(bci)))
                par, _h = _part_deck(f, "E", bci, sim=120.0, extra=extra)
                line = run(par)
                par, _h = _part_deck(f + "_slot", "E", [(0, 35, "FREE")] + bci[1:], sim=120.0,
                                     extra=extra, slots=[b[:2] for b in bci])
                ground = run(par)
                a, b = (s["outflow_m3"] - s["injected_m3"] for s in (line, ground))
                if abs(a / b - 1.0) > (0.25 if "sub-grid" in name else 0.08):
                    bad.append("{}: {:.0f} m3 through {} of 36 edge cells, {:.0f} m3 through the same "
                               "opening in the ground".format(name, a, [b[:2] for b in bci], b))
        assert not bad, "\n".join(bad)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_free_edge_on_a_whole_side_keeps_the_kernels_inputs():
    """A side that is FREE all along, or at a level all along, hands the kernels what it did before a
    side could be FREE in part: no MF_PART, no bytes past the cells in ok. On a side of both, the cells
    at a level are named as not FREE. Each open edge cell counts once in the outflow's rounding."""
    from boann.hydro import bc9, fvdeck
    d = tempfile.mkdtemp(prefix="few_")
    try:
        for k, (bci, part) in enumerate((([(0, 35, "FREE")], 0),
                                         ([(0, 35, "HFIX 11"), (3, 9, "FREE")], 1),
                                         ([(0, 35, "HFIX 11")], 0), ([(3, 9, "FREE")], 1),
                                         ([(0, 20, "FREE"), (5, 35, "HFIX 11")], 1))):
            par, _z = _part_deck(os.path.join(d, str(k)), "E", bci)
            dk = fvdeck.Deck(par)
            want = {0: 4, 2: 0}.get(k, 4 + fvdeck.FREE_PART)
            assert fvdeck.free_mask(dk) == want, (k, fvdeck.free_mask(dk))
            shut = fvdeck.shut_bytes(dk)
            free = dk.bounds.edge_kind["E"] == bc9.FREE
            assert bool(shut.any()) == bool(part), k
            assert not part or np.array_equal(shut[:dk.ny] == 0, free), (k, shut)
            cells = 7 if k == 3 else 36
            assert fvdeck.outflow_rounding(dk, 100.0) == 0.5 * fvdeck.MF_FIX * 100.0 * cells, k
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _river_deck(d, edge, bci, sim=600.0, n=60, dx=10.0):
    """A dry valley, 0.5 % down to `edge`, a river bed 50 m wide along its middle, 6 m3/s let in at its
    head. bci: [(first cell, last cell, words)] along the edge, L in the words the river's level
    there, 1.3 m over its bed (cells 27 to 32 lie under it)."""
    os.makedirs(d, exist_ok=True)
    out = (np.arange(n)[::-1]) * dx
    z = 20.0 + 0.005 * out[None, :] + np.minimum(0.15 * np.maximum(np.abs(np.arange(n) - 30.0) - 2, 0),
                                                 1.5)[:, None]
    lev, top = 21.3, n * dx
    _asc(os.path.join(d, "dem.asc"), {"E": z, "W": z[:, ::-1], "S": z.T, "N": z.T[::-1]}[edge], dx)
    with open(os.path.join(d, "run.bci"), "w", encoding="utf-8") as f:
        for a, b, words in bci:
            lo, hi = (a * dx, (b + 1) * dx) if edge in "NS" else (top - (b + 1) * dx, top - a * dx)
            f.write("{} {:g} {:g} {}\n".format(edge, lo, hi, words.replace("L", "%g" % lev)))
        for k in (30, 31):
            t = (k + 0.5) * dx
            x, y = {"E": (5.0, top - t), "W": (top - 5.0, top - t), "S": (t, top - 5.0),
                    "N": (t, 5.0)}[edge]
            f.write("P {:g} {:g} QVAR q\n".format(x, y))
    with open(os.path.join(d, "run.bdy"), "w", encoding="utf-8") as f:
        f.write("river\nq\n2 seconds\n0.3 0\n0.3 99999\ns\n3 seconds\n{:g} 0\n{:g} 300\n{:g} 600\n".format(
            lev - 0.5, lev + 0.2, lev - 0.2))
    par = os.path.join(d, "run.par")
    with open(par, "w", encoding="utf-8") as f:
        f.write("\n".join(["DEMfile dem.asc", "bcifile run.bci", "bdyfile run.bdy", "sim_time {:g}".format(sim),
                           "saveint {:g}".format(sim), "massint 60", "fpfric 0.035", "dirroot res",
                           "resroot run"]) + "\n")
    return par


def test_boann_free_edge_beside_a_river_at_a_level():
    """A river held at a level where it leaves the grid, the floodplain beside it FREE (HFIX or HVAR on
    some cells of a side, FREE on the rest). The cells at a level run as they do on a side with no FREE
    cell: FREE cells the water never reaches change nothing, and FV2, whose cells at a level took the
    FREE edge's outward slope, stays sound (one FREE cell on the side changed them all, and with the
    whole floodplain FREE FV2 ended in NaN and 1e19 m/s)."""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="fel_")
    bad = []
    try:
        for order, name in ((1, "FV1"), (2, "FV2"), (2, "fv2h"), (3, "DG2")):
            decks = [(edge, [(0, 59, "FREE"), (27, 32, "HFIX L")]) for edge in ("EWNS" if order == 2 else "E")]
            decks.append(("E", [(0, 59, "FREE"), (27, 32, "HVAR s")]))
            for k, (edge, bci) in enumerate(decks):
                f = os.path.join(d, "{}{}".format(name, k))
                s = ef.run_par(_river_deck(f, edge, bci), backend="cpu", log=_quiet, order=order,
                           one_stage=name == "fv2h")
                v = float(read_asc(os.path.join(f, "res", "run.maxVc")).max())
                h = float(read_asc(os.path.join(f, "res", "run.max")).max())
                if not (v < 10.0 and h < 2.5 and abs(s["mass_error_m3"]) < 1e-4 * s["injected_m3"]):
                    bad.append("{} {} {}: {:.3g} m/s, {:.3g} m deep, mass error {:.3g} m3".format(
                        name, edge, bci[1][2], v, h, s["mass_error_m3"]))
            got = []
            for k, more in enumerate(([], [(7, 9, "FREE")])):
                f = os.path.join(d, "{}far{}".format(name, k))
                s = ef.run_par(_river_deck(f, "E", [(27, 32, "HFIX L")] + more), backend="cpu", log=_quiet,
                               order=order, one_stage=name == "fv2h")
                got.append([read_asc(os.path.join(f, "res", e)) for e in ("run-0001.wd", "run.max", "run.maxVc")])
            assert float(got[1][1][7:10].max()) == 0.0        # the FREE cells stayed dry
            off = max(float(np.abs(a - b).max()) for a, b in zip(*got))
            if off != 0.0:
                bad.append("{}: three dry FREE cells 170 m away change the river by {:.3f} (m or m/s)".format(
                    name, off))
        assert not bad, "\n".join(bad)
    finally:
        shutil.rmtree(d, ignore_errors=True)
