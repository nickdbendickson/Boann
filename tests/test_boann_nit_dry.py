"""Dry faces in NIT's CPU build (Boann 18.0.3): kernels_nit.metal, "dry faces".

NIT draws no tiles: every kernel works every cell and every face at every step. A face whose two
cells both stand at or below every sill of it has no water over it, and no rule gives it a
discharge, a speed or a storage rate. The CPU build now asks that first and leaves the face's level
and its sums out (k_faces_nit, k_track_nit), and k_track_nit takes the east and the south face it
has worked out for the speeds for the storage rate too, which asked for them a second time. No
answer may know. A build with -DNIT_DRY_FULL=1 works every face out, as every build did up to
18.0.2 and as the GPU builds still do.

- boann_nit_dry_batches_leave_every_array_as_the_long_way_does: floods in which every batch of
  steps is made twice from the same arrays, by the library as shipped and by the one that works
  every face out. After every batch every array of the model must be the same bit for bit: levels,
  volumes, discharges, maxima, arrival times, the rows' totals, the culverts' state. Between them
  the floods go through all that reads a face: the valley as it is, with conveyance ladders, with
  the theta blend, the bed-slope gate and the depth floor, a reach with every kind of edge and
  point, rain on a closed basin (a sheet in every cell, below the sills of its faces at first), a
  bridge the flood reaches over dry ground, and a road with a culvert under it that fills and
  overtops. In float64 and float32. Every flood met faces of both kinds (counted from the arrays
  before each batch, as the kernel tells them apart), or it would show nothing.
- boann_nit_dry_floods_write_the_same_files: every result file of a valley flood is the same byte
  for byte, and the volumes booked are the same, for the shipped build on one core and on four
  against the long way, in float64 and float32. The flood is on a grid whose coarse one goes over
  the cores, and long enough that a face wrongly taken for dry shows in its files.
- boann_nit_dry_is_the_cpu_builds_alone: the text the GPU builds compile holds no word of it. Run
  through the C preprocessor as Metal reads the kernel file (no MF_CPU) and as the OpenCL build
  does (its translation, with MF_CPU and MF_OCL), the file names neither nit_face_dry nor what
  k_track_nit keeps for it; as the CPU build reads it, it names all of them, and with
  NIT_DRY_FULL none.
"""
import os
import re
import shutil
import subprocess
import tempfile

import numpy as np

from boann.hydro import backends as be
from boann.hydro import cli
from boann.hydro import culvert_cases as cc
from boann.hydro import engine_nit as en
from boann.hydro import nit_backend as nb
from boann.hydro import opencl_backend as ocl
from boann.hydro.cases import valley_deck
from common import Skip, kernel_source, same_files
from test_boann_cpu_team import STATS, _Flags, _Limit
from test_boann_nit import _bumpy, _deck, _mixed_deck
from test_boann_pcores import _Env, _need_omp_build
from test_boann_structure import _channel

FULL = "-DNIT_DRY_FULL=1"           # every face worked out, as up to 18.0.2
NIT = (nb.NIT_SPEC.name, nb.NIT_SPEC_F32.name)
SIM_S = 3000.0                      # the flood of the second test
OWN = re.compile(r"\b(nit_face_dry|wet|fhi)\b")     # what only the CPU build's shortcut names


def _quiet(*_a, **_k):
    pass


def _need_compiler():
    if not be.find_compiler():
        raise Skip("no C++ compiler here: the build that works every face out cannot be made")


def _faces(a, p):
    """(dry, wet): the inner faces between two cells of the model, told apart as nit_face_dry
    tells them."""
    ny, nx, r, sw = int(p.ny), int(p.nx), int(p.r), int(p.sw)
    eta = a["eta"].reshape(ny, nx)
    ok = a["ok"].reshape(ny, nx) != 0
    west, east = (slice(None), slice(0, nx - 1)), (slice(None), slice(1, nx))
    north, south = (slice(0, ny - 1), slice(None)), (slice(1, ny), slice(None))
    dry = wet = 0
    for sills, lo, hi in ((a["sx"].reshape(ny, nx + 1, sw)[:, 1:nx], west, east),
                          (a["sy"].reshape(ny + 1, nx, sw)[1:ny], north, south)):
        both = ok[lo] & ok[hi]
        top = np.where(eta[lo] > eta[hi], eta[lo], eta[hi])
        floor = sills[..., r] if p.nlev else sills[..., :r].min(axis=-1)
        d = both & (top <= floor)
        dry += int(d.sum())
        wet += int((both & ~d).sum())
    return dry, wet


class _Twice:
    """While this is on, every batch of NIT's steps on the CPU build is made twice from the same
    arrays: by the backend's own library, and on a copy taken just before by a library built to
    work every face out. Every array must come out the same bit for bit, or the run stops there."""

    def __init__(self):
        self.batches = self.dry = self.wet = 0

    def __enter__(self):
        me = self
        self.allocate, self.run_batch = be.CpuBackend.allocate, be.CpuBackend.run_batch

        def allocate(bk, layout):
            if bk.spec.name in NIT and FULL not in be.CPU_FLAGS:
                with _Flags(FULL):
                    bk.full = be.CpuBackend(bk.spec)
                me.allocate(bk.full, layout)
            return me.allocate(bk, layout)

        def run_batch(bk, params, nsteps, chunk=0):
            full = getattr(bk, "full", None)
            if full is None:
                return me.run_batch(bk, params, nsteps, chunk)
            for k, v in bk.arrays.items():
                np.copyto(full.arrays[k], v)
            dry, wet = _faces(bk.arrays, params)
            out = me.run_batch(bk, params, nsteps, chunk)
            me.run_batch(full, params, nsteps, chunk)
            for k, v in bk.arrays.items():
                w = full.arrays[k]
                if not np.array_equal(v.view(np.uint8), w.view(np.uint8)):
                    bad = np.flatnonzero(v.view(np.uint8).reshape(v.size, -1)
                                         != w.view(np.uint8).reshape(w.size, -1)) // v.itemsize
                    raise AssertionError(
                        "after a batch of {} steps on a {} x {} grid, array {} of {} differs at {} "
                        "of {} entries; the first at {}: {!r} as shipped, {!r} the long way".format(
                            nsteps, params.ny, params.nx, k, bk.spec.name, np.unique(bad).size,
                            v.size, int(bad[0]), v[bad[0]].item(), w[bad[0]].item()))
            me.batches += 1
            me.dry += dry
            me.wet += wet
            return out

        be.CpuBackend.allocate, be.CpuBackend.run_batch = allocate, run_batch
        return self

    def __exit__(self, *exc):
        be.CpuBackend.allocate, be.CpuBackend.run_batch = self.allocate, self.run_batch


def _valley(extra=()):
    return lambda d: valley_deck(d, ny=96, nx=128, sim_s=1500.0, extra=("subgrid 4",) + extra)


def _rain(d):
    z = _bumpy(32, 32, seed=5, amp=0.5)
    return _deck(d, z, 2.0, 1800.0, extra=("subgrid 4",), rain="x\n2 seconds\n36 0\n36 3600\n")


def _bridge(d):
    # the bridge channel with no water in it at the start: the flood comes to the deck over dry ground
    return cc.b1_channel(d, q=160.0, tail=0.0, sim=900.0, extra=["bridge_rules full", "subgrid 2"])


def _road(d):
    # test_boann_structure's road across a channel, with a culvert under it
    os.makedirs(d, exist_ok=True)
    dx, W, L, q = 2.0, 8.0, 200.0, 1.0
    ny, nx = int(W / dx), int(L / dx)
    xc = (np.arange(nx) + 0.5) * dx
    z = np.zeros((ny, nx))
    z[:, (xc > 96) & (xc < 106)] = 2.0
    cv = "c1 90 4 112 4 shape=box span=1.5 rise=1.0 inv_up=0 inv_dn=0 barrels=1\n"
    return _channel(d, [({"type": "road", "name": "rd", "crest_z": 2.0, "culvert": "c1"},
                         [[101.0, -5.0], [101.0, W + 5.0]])], q, z, W=W,
                    extra=("culvertfile c.culvert", "subgrid 2"), files={"c.culvert": cv},
                    sim=3600.0)


FLOODS = (("the valley", _valley()),
          ("the valley with conveyance ladders", _valley(("nitconvtable",))),
          ("the valley with the theta blend, the slope gate and the depth floor",
           _valley(("nittheta 0.7", "nitslopegate 0.01 0.05", "nitfloor 1"))),
          ("a reach with every kind of edge and point", lambda d: _mixed_deck(d)),
          ("rain on a closed basin", _rain),
          ("a bridge over dry ground", _bridge),
          ("a road with a culvert under it", _road))


def test_boann_nit_dry_batches_leave_every_array_as_the_long_way_does():
    _need_compiler()
    d = tempfile.mkdtemp(prefix="boann_nit_dry_")
    try:
        with _Limit():
            for what, deck in FLOODS:
                for precision in (None, "single"):
                    f = os.path.join(d, "f")
                    par = deck(f)
                    with _Twice() as tw:
                        st = en.run_par(par, backend="cpu", log=_quiet, precision=precision)
                    assert st["steps"] > 20 and tw.batches > 2, (what, precision, st["steps"])
                    assert tw.dry > 0 and tw.wet > 0, (what, precision, tw.dry, tw.wet)
                    shutil.rmtree(f, True)
    finally:
        shutil.rmtree(d, True)


def _flood(d, name, precision, threads):
    f = os.path.join(d, name)
    # (NIT shares the rows of its coarse grid, a quarter of the cells each way: 75 x 105 of them)
    par = valley_deck(f, ny=300, nx=420, sim_s=SIM_S)
    with _Env(DAMSAFETY_MF_OPENMP="1", DAMSAFETY_MF_THREADS=str(threads)):
        st = cli.run(par, solver="nit", backend="cpu", quiet=True, precision=precision)
    return st, os.path.join(f, "results")


def test_boann_nit_dry_floods_write_the_same_files():
    _need_omp_build()
    _need_compiler()
    d = tempfile.mkdtemp(prefix="boann_nit_dry_")
    try:
        with _Limit():
            for precision in (None, "single"):
                tag = "nit_" + (precision or "double")
                with _Flags(FULL):
                    st0, ref = _flood(d, tag + "_full", precision, 4)
                for threads in (1, 4):
                    st, out = _flood(d, "{}_{}".format(tag, threads), precision, threads)
                    names = same_files(ref, out)
                    assert len(names) >= 5, names
                    for k in STATS:
                        assert st.get(k) == st0.get(k), (precision, threads, k, st.get(k),
                                                         st0.get(k))
    finally:
        shutil.rmtree(d, True)


def _cpp(d, text, defines=()):
    """text as the C preprocessor leaves it with these macros defined: no comments, and every #if
    settled."""
    with open(os.path.join(d, "metal_stdlib"), "w"):
        pass                                 # what the file includes for Metal: nothing to read here
    src = os.path.join(d, "kernels.cpp")
    with open(src, "w", encoding="utf-8") as f:
        f.write(text)
    r = subprocess.run([be.find_compiler(), "-E", "-P", "-x", "c++", "-I", d]
                       + ["-D" + m for m in defines] + [src],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "k_faces_nit" in r.stdout and "k_track_nit" in r.stdout
    return r.stdout


def test_boann_nit_dry_is_the_cpu_builds_alone():
    _need_compiler()
    text = kernel_source("kernels_nit.metal")
    d = tempfile.mkdtemp(prefix="boann_nit_dry_")
    try:
        for name, t in (("Metal", _cpp(d, text)), ("OpenCL", _cpp(d, ocl.translate(text)))):
            assert not OWN.search(t), (name, sorted(set(OWN.findall(t))))
        assert set(OWN.findall(_cpp(d, text, ("MF_CPU=1",)))) == {"nit_face_dry", "wet", "fhi"}
        assert not OWN.search(_cpp(d, text, ("MF_CPU=1", "NIT_DRY_FULL=1")))
    finally:
        shutil.rmtree(d, True)
