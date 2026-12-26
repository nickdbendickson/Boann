"""On a Mac with a Metal GPU: the structure features run on the GPU and agree with the CPU build.

Each feature (culverts, bridges, weirs, gates, breaklines) is run on the same deck with the CPU
build (float64) and on Metal (float32), on every solver that runs it, and compared by what the
feature does rather than cell by cell, since a front, a jet or a standing wave moves by a cell
between builds: the cross-channel mean depth along the channel within 1 cm (bridge, gate,
breakline); the culvert's settled flow within 1 % and its two levels within 1 cm (the 1 m culvert
channel), or the two sides' mean depth, averaged over the last 240 s, within 1 cm (the closed
culvert box); the weir's upstream and downstream pools within 1 cm, and the weir law at each
build's pools giving back the inflow within 2 %. The stored volume agrees within 0.3 % everywhere.
These limits sit about twice above the largest gap the macOS CI runner showed (2026-12-14: 4.6 mm
on DG2's weir tailwater, 0.13 % ACC culvert flow, 1.1 % weir law, 0.12 % volume); each run prints
its own gaps. Each feature is also checked to matter: on the
ACC CPU build the deck with the feature differs from the deck without it, so the comparison is not of
two runs that never touch it. A test names every solver that disagrees, not just the first.

The feature rules themselves are held on the CPU build by test_boann_culvert, test_boann_bridge,
test_boann_structure, test_boann_breakline and test_boann_subfv_structures; this file holds the
GPU to the CPU build. Where there is no Metal GPU the tests skip."""
import glob
import os
import re
import shutil
import tempfile

import numpy as np

from boann.hydro import culvert_cases as cc
from boann.hydro.cases import read_asc
from boann.hydro import cli
from boann.hydro import structure as stc
import test_boann_breakline as tbl
import test_boann_structure as tst
from common import need_cpu_build, need_metal

GPU = "metal"
DEPTH_TOL = 0.01
VOLUME_TOL = 3e-3
FLOW_TOL = 0.01
LAW_TOL = 0.02


def _last(d):
    return read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])


def _profile_diff(a, b):
    """Largest difference of the cross-channel mean depth along the channel, where either is wet:
    cell by cell a front or a jet moves by a cell between builds, the section mean does not."""
    pa, pb = a.mean(axis=0), b.mean(axis=0)
    wet = (pa > 0.01) | (pb > 0.01)
    return float(np.abs(pa - pb)[wet].max()) if wet.any() else 0.0


def _where(a, b):
    """The column the section means differ most in, and the means around it (cpu, gpu)."""
    pa, pb = a.mean(axis=0), b.mean(axis=0)
    i = int(np.abs(pa - pb).argmax())
    lo, hi = max(i - 3, 0), i + 4
    return {"column": i, "cpu": np.round(pa[lo:hi], 3).tolist(), "gpu": np.round(pb[lo:hi], 3).tolist(),
            "cell_max": float(np.abs(a - b).max())}


def _volume(s):
    return float(s["final_volume_m3"])


def _set_free_east(d):
    with open(os.path.join(d, "run.bci")) as f:
        text = f.read()
    with open(os.path.join(d, "run.bci"), "w") as f:
        f.write(re.sub(r"HFIX [0-9.]+", "FREE", text))


def _extra(solver):
    """Words a solver needs on these small decks: the sub-grid engines a sub-grid factor, ACC a
    damped theta."""
    return ["subgrid 2"] if solver in ("nit", "subfv") else ["theta 0.7"] if solver == "acc" else []


def _culvert(d, solver, feature=True):
    par = cc.g1_channel(d, 1.0, sim=900.0, massint=5.0, culvert=feature, extra=_extra(solver))
    if solver == "subfv":
        _set_free_east(d)       # the sub-grid engine does not hold water levels
    return par


def _culvert_box(d, solver, feature=True):
    """The closed box, saved every 60 s so the comparison can average a window. ACC gets theta 0.7:
    without it the undamped box is still swinging by about 2 cm per side at 600 s, and the two
    builds could sit at different phases of that swing; with it the swing is under 1 cm."""
    extra = _extra(solver)
    par = cc.u2_box(d, dx=1.0, sim=600.0, extra=extra)
    with open(par) as f:
        lines = [ln for ln in f if feature or not ln.startswith("culvertfile")]
    with open(par, "w") as f:
        f.writelines(ln.replace("saveint 600", "saveint 60") for ln in lines)
    return par


def _bridge(d, solver, feature=True):
    extra = ["bridge_rules full"] + (["subgrid 2"] if solver == "nit" else [])
    par = cc.b1_channel(d, dx=2.0, q=160.0, tail=2.5, sim=900.0, bridge=feature, extra=extra)
    if solver == "subfv":
        _set_free_east(d)       # the sub-grid engine does not hold water levels
    return par


def _weir(d, solver, feature=True):
    dx, W, L = 2.0, 8.0, 160.0
    ny, nx = int(W / dx), int(L / dx)
    z = np.zeros((ny, nx))
    z[:, tst._xc(nx) > 82] = -2.0
    structs = [({"type": "weir", "name": "w1", "crest_z": 1.0},
                [[81.0, -5.0], [81.0, W + 5.0]])] if feature else []
    extra = ("subgrid 2",) if solver == "nit" else ()
    # 1500 s, as the weir-law checks in test_boann_structure run this channel: the pools are steady
    return tst._channel(d, structs, 1.0, z, W=W, extra=extra, sim=1500.0)


def _gate(d, solver, feature=True):
    dx, W, L = 2.0, 10.0, 160.0
    ny, nx = int(W / dx), int(L / dx)
    z = np.zeros((ny, nx))
    structs = [({"type": "gate", "name": "g1", "sill": 0.0, "opening": 0.3},
                [[81.0, -5.0], [81.0, W + 5.0]])] if feature else []
    extra = ("subgrid 2",) if solver == "nit" else ()
    return tst._channel(d, structs, 0.5, z, W=W, extra=extra, sim=900.0)


def _breakline(d, solver, feature=True):
    ny, nx, dx = 8, 40, 5.0
    xc = (np.arange(nx) + 0.5) * dx
    half = np.tile(np.where(xc < 100.0, 1.0, 0.0), (ny, 1))
    line = [(100.0, -5.0), (100.0, ny * dx + 5.0)] if feature else None
    extra = ("subgrid 2",) if solver == "subfv" else ()
    return tbl._box(d, half, dx=dx, line=line, crest=0.5, sim=300.0, extra=extra)


def _run(case, solver, backend, tmp, feature=True):
    d = os.path.join(tmp, "{}_{}_{}".format(case.__name__.strip("_"), solver, backend
                                           + ("" if feature else "_plain")))
    os.makedirs(d)
    par = case(d, solver, feature)
    s = cli.run(par, solver=solver, backend=backend, quiet=True)
    return _last(d), s, d


def _culvert_series(d):
    """(flow, upstream level, downstream level) of the culvert, averaged over the last half of the
    run: the flow the culvert passes and the levels it settles to. The channel's depth field is
    not compared cell by cell here: at 1 m cells it holds standing waves that differ between
    builds while the culvert's flow and levels do not."""
    a = np.loadtxt(os.path.join(d, "res", "run.culvert"), skiprows=1)
    a = a[a[:, 0] > 0.5 * a[:, 0].max()]
    return a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean()


def _box_sides(h):
    """Mean depth west and east of the wall in the closed culvert box."""
    xc = np.arange(h.shape[1]) + 0.5
    return float(h[:, xc < 19.0].mean()), float(h[:, xc > 21.0].mean())


def _box_window(d, n=5):
    """The two sides' mean depth averaged over the last n saved times (the last 240 s of the box's
    600 s): a residual swing of the pools moves a single snapshot but not its average over a window,
    so two builds are compared by where the box settles, not by the phase they end on."""
    files = sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-n:]
    sides = np.array([_box_sides(read_asc(f)) for f in files])
    return tuple(float(v) for v in sides.mean(axis=0))


def _weir_pools(h):
    """(upstream, downstream) water level over the weir channel: depths 40-70 m and 90-110 m
    from the west end, the downstream bed 2 m down."""
    xc = tst._xc(h.shape[1])
    return float(h[:, (xc > 40) & (xc < 70)].mean()), float(h[:, (xc > 90) & (xc < 110)].mean()) - 2.0


def _weir_law(h):
    """The weir law's flow at the modelled pools (the crest at 1 m), for the 1 m2/s inflow."""
    up, dn = _weir_pools(h)
    energy = up + (1.0 / up) ** 2 / (2.0 * tst.G)
    return stc.weir_q(energy - 1.0, dn - 1.0)


def _check(case, solver, tol=DEPTH_TOL):
    """Run case on the CPU build and the GPU and hold them together; returns what was measured,
    which the test prints, so each run shows how close the builds came, not only that they passed."""
    tmp = tempfile.mkdtemp(prefix="boann_metal_feat_")
    try:
        cpu, s_cpu, d_cpu = _run(case, solver, "cpu", tmp)
        gpu, s_gpu, d_gpu = _run(case, solver, GPU, tmp)
        assert s_gpu["backend"] == GPU, (solver, s_gpu["backend"])
        if case is _culvert_box:
            w0, e0 = _box_window(d_cpu)
            w1, e1 = _box_window(d_gpu)
            got = {"west": abs(w0 - w1), "east": abs(e0 - e1)}
            assert abs(w0 - w1) < tol and abs(e0 - e1) < tol, (solver, (w0, e0), (w1, e1))
        elif case is _weir:
            got = {}
            for tag, h in (("cpu", cpu), ("gpu", gpu)):
                law = _weir_law(h)
                got["law_" + tag] = abs(law - 1.0)
                assert abs(law - 1.0) < LAW_TOL, (solver, tag, "weir law flow for an inflow of 1", law)
            up0, dn0 = _weir_pools(cpu)
            up1, dn1 = _weir_pools(gpu)
            got.update(up=abs(up0 - up1), down=abs(dn0 - dn1))
            assert abs(up0 - up1) < tol and abs(dn0 - dn1) < tol, (solver, (up0, dn0), (up1, dn1))
        elif case is _culvert:
            q0, u0, n0 = _culvert_series(d_cpu)
            q1, u1, n1 = _culvert_series(d_gpu)
            got = {"flow": abs(q0 - q1) / max(q0, 1e-9), "up": abs(u0 - u1), "down": abs(n0 - n1)}
            assert abs(q0 - q1) < FLOW_TOL * q0 and abs(u0 - u1) < tol and abs(n0 - n1) < tol, (
                solver, (q0, u0, n0), (q1, u1, n1))
        else:
            diff = _profile_diff(cpu, gpu)
            got = {"profile": diff}
            assert diff < tol, (case.__name__, solver, diff, _where(cpu, gpu))
        v0, v1 = _volume(s_cpu), _volume(s_gpu)
        got["volume"] = abs(v0 - v1) / max(v0, 1.0)
        assert abs(v0 - v1) <= VOLUME_TOL * max(v0, 1.0), (case.__name__, solver, v0, v1)
        return got
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _matters(case):
    """The deck with the feature differs from the deck without it (ACC, CPU build)."""
    tmp = tempfile.mkdtemp(prefix="boann_metal_feat_")
    try:
        with_, _, _ = _run(case, "acc", "cpu", tmp, True)
        without, _, _ = _run(case, "acc", "cpu", tmp, False)
        assert _profile_diff(with_, without) > 0.05, case.__name__
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _feature(case, solvers, tol=DEPTH_TOL):
    need_metal()
    need_cpu_build()
    _matters(case)
    failed = []
    for solver in solvers:
        try:
            got = _check(case, solver, tol)
            print("  {} {}: {}".format(case.__name__.strip("_"), solver, ", ".join(
                "{} {:.4f}".format(k, v) for k, v in sorted(got.items()))), flush=True)
        except AssertionError as e:
            failed.append("{}: {}".format(solver, e))
    assert not failed, "; ".join(failed)


def test_boann_metal_culvert_matches_cpu_build():
    _feature(_culvert, ("acc", "fv", "fv2", "fv2h", "dg2", "subfv"))


def test_boann_metal_culvert_box_matches_cpu_build():
    _feature(_culvert_box, ("acc", "nit", "fv", "fv2", "fv2h", "dg2", "subfv"))


def test_boann_metal_bridge_matches_cpu_build():
    _feature(_bridge, ("acc", "nit", "fv", "fv2", "fv2h", "dg2", "subfv"))


def test_boann_metal_weir_matches_cpu_build():
    _feature(_weir, ("acc", "nit", "fv", "fv2", "fv2h", "dg2", "subfv"))


def test_boann_metal_gate_matches_cpu_build():
    _feature(_gate, ("acc", "nit", "fv", "fv2", "fv2h", "dg2", "subfv"))


def test_boann_metal_breakline_matches_cpu_build():
    _feature(_breakline, ("acc", "fv", "fv2", "fv2h", "dg2", "subfv", "accq", "fvq"))
