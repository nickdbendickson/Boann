"""On a Mac with a Metal GPU: the structure features run on the GPU and agree with the CPU build.

Each feature (culverts, bridges, weirs, gates, breaklines) is run on the same deck with the CPU
build (float64) and on Metal (float32), on every solver that runs it. The final water depths agree
over the wet cells (3 cm; 8 cm on the culvert channel's 1 m cells) and the stored volume within
0.5 %. Each feature is also checked to matter: on the ACC CPU build the deck with the feature
differs from the deck without it, so the comparison is not of two runs that never touch it.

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
import test_boann_breakline as tbl
import test_boann_structure as tst
from common import need_cpu_build, need_metal

GPU = "metal"
DEPTH_TOL = 0.03
VOLUME_TOL = 5e-3


def _last(d):
    return read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])


def _wet_diff(a, b):
    wet = (a > 0.01) | (b > 0.01)
    return float(np.abs(a - b)[wet].max()) if wet.any() else 0.0


def _volume(s):
    return float(s["final_volume_m3"])


def _set_free_east(d):
    with open(os.path.join(d, "run.bci")) as f:
        text = f.read()
    with open(os.path.join(d, "run.bci"), "w") as f:
        f.write(re.sub(r"HFIX [0-9.]+", "FREE", text))


def _culvert(d, solver, feature=True):
    extra = ["subgrid 2"] if solver == "nit" else ["theta 0.7"] if solver == "acc" else []
    return cc.g1_channel(d, 1.0, sim=900.0, massint=5.0, culvert=feature, extra=extra)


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
    return tst._channel(d, structs, 1.0, z, W=W, extra=extra, sim=900.0)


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
    return _last(d), s


def _check(case, solver, tol=DEPTH_TOL):
    tmp = tempfile.mkdtemp(prefix="boann_metal_feat_")
    try:
        cpu, s_cpu = _run(case, solver, "cpu", tmp)
        gpu, s_gpu = _run(case, solver, GPU, tmp)
        assert s_gpu["backend"] == GPU, (solver, s_gpu["backend"])
        diff = _wet_diff(cpu, gpu)
        assert diff < tol, (case.__name__, solver, diff)
        v0, v1 = _volume(s_cpu), _volume(s_gpu)
        assert abs(v0 - v1) <= VOLUME_TOL * max(v0, 1.0), (case.__name__, solver, v0, v1)
        return cpu, tmp
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _matters(case):
    """The deck with the feature differs from the deck without it (ACC, CPU build)."""
    tmp = tempfile.mkdtemp(prefix="boann_metal_feat_")
    try:
        with_, _ = _run(case, "acc", "cpu", tmp, True)
        without, _ = _run(case, "acc", "cpu", tmp, False)
        assert _wet_diff(with_, without) > 0.05, case.__name__
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _feature(case, solvers, tol=DEPTH_TOL):
    need_metal()
    need_cpu_build()
    _matters(case)
    for solver in solvers:
        _check(case, solver, tol)


def test_boann_metal_culvert_matches_cpu_build():
    _feature(_culvert, ("acc", "nit", "fv", "fv2", "dg2"), tol=0.08)


def test_boann_metal_bridge_matches_cpu_build():
    _feature(_bridge, ("acc", "nit", "fv", "fv2", "dg2", "subfv"))


def test_boann_metal_weir_matches_cpu_build():
    _feature(_weir, ("acc", "nit", "fv", "fv2", "dg2", "subfv"))


def test_boann_metal_gate_matches_cpu_build():
    _feature(_gate, ("acc", "nit", "fv", "fv2", "dg2", "subfv"))


def test_boann_metal_breakline_matches_cpu_build():
    _feature(_breakline, ("acc", "fv", "fv2", "dg2", "subfv"))
