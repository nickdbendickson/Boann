"""Shared helpers of the dry-skip tests (diagonal valley deck, result files) and the CPU build's OpenMP flags. Boann 9.0.0: the old ACC engine's dry-cell skip tests went with it (acc9's own skip is tested in test_boann_acc9.py). Was: Boann ACC's dry-cell skip (Runner 3.61.0): the CPU build runs, in each row of the wet window,
only the columns within SKIP_CHUNK + 1 cells of water (or of a face still carrying flow, or of
a source), redrawn every SKIP_CHUNK steps, as LISFLOOD-FP skips its dry cells. Water moves at
most one cell per step, so the cells it leaves out stay dry and the faces between them carry
exactly 0, which is what the full window computes there. The answer must be
the same bit for bit with the skip off (DAMSAFETY_MF_SKIP=0): checked on a diagonal valley (the
wet window is nearly the whole grid, each row holds water in a narrow band) with the q-centred
scheme, open edges, a NoData hole, a start-depth pond and a draining film at an open edge."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import backends as mfb
from boann.hydro.cases import write_asc
from common import Skip


def _need_cpu_build():
    if not mfb.prebuilt_available() and not mfb.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")


def diagonal_deck(folder, ny=150, nx=360, dx=10.0, peak_cms=150.0, sim_s=2.5 * 3600.0,
                  extra=("theta 0.7",)):
    """A valley running corner to corner (north-west high, south-east low) with a breach inflow
    at the top, an open east and south edge, a NoData hole in the channel's path, rough banks,
    a start pond far from the channel and a thin film on the east edge that drains away."""
    os.makedirs(folder, exist_ok=True)
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    along = (xx / nx + yy / ny) / 2.0                              # 0 at NW, 1 at SE
    off = np.abs(yy / ny - xx / nx) * min(ny, nx) * dx             # distance from the diagonal
    z = 200.0 - 12.0 * along + 0.03 * off + 1.2 * np.tanh(off / 40.0)
    z += 0.1 * np.sin(xx * 0.7) * np.cos(yy * 0.9)
    z[ny // 2 - 1:ny // 2 + 2, nx // 2 + 6:nx // 2 + 9] = -9999.0
    xll, yll = 0.0, 0.0
    write_asc(os.path.join(folder, "run.dem.asc"), z, xll, yll, dx)
    n = np.where(off < 30.0, 0.035, 0.08)
    write_asc(os.path.join(folder, "run.n.asc"), n, xll, yll, dx)
    h0 = np.zeros_like(z)
    h0[ny - 30:ny - 26, 20:26] = 0.6                               # a pond, far off the channel
    h0[10:40, nx - 1] = 0.004                                     # a film that drains off the E edge
    write_asc(os.path.join(folder, "run.start"), h0, xll, yll, dx)
    lines = ["DEMfile run.dem.asc", "resroot run", "dirroot results",
             "sim_time {:.1f}".format(sim_s), "initial_tstep 10.0", "massint 300.0",
             "saveint {:.1f}".format(sim_s + 10.0), "fpfric 0.06", "manningfile run.n.asc",
             "startfile run.start", "bcifile run.bci", "bdyfile run.bdy", "acceleration"]
    with open(os.path.join(folder, "run.par"), "w") as f:
        f.write("\n".join(lines + list(extra)) + "\n")
    with open(os.path.join(folder, "run.bci"), "w") as f:
        f.write("P {:.3f} {:.3f} QVAR breach\n".format(xll + 3.5 * dx, yll + (ny - 2.5) * dx))
        f.write("E {:.3f} {:.3f} FREE\n".format(yll, yll + ny * dx))
        f.write("S {:.3f} {:.3f} FREE\n".format(xll, xll + nx * dx))
    t = np.array([0.0, 0.2, 0.5, 0.9, 1.4, 2.0, 10.0]) * 3600.0
    q = np.array([0.0, 0.3, 1.0, 0.55, 0.2, 0.0, 0.0]) * peak_cms
    with open(os.path.join(folder, "run.bdy"), "w") as f:
        f.write("test inflow\nbreach\n{} seconds\n".format(len(t)))
        for tv, qv in zip(t, q):
            f.write("{:.6f} {:.1f}\n".format(qv / dx, tv))
    return os.path.join(folder, "run.par")


def _files(folder):
    res = os.path.join(folder, "results")
    out = {}
    for ext in ("max", "maxVc", "maxDV", "inittm", "maxtm", "mxe", "mass"):
        with open(os.path.join(res, "run." + ext), "rb") as f:
            out[ext] = f.read()
    return out


def test_boann_cpu_build_asks_apple_clang_for_openmp_through_libomp():
    """Apple clang has no -fopenmp of its own: on a Mac the CPU build also tries -Xpreprocessor
    -fopenmp against an LLVM libomp (this Python's conda prefix first, then Homebrew), and the
    link flags go after the source. Before Runner 3.61.0 every Mac got the one-core build."""
    d = tempfile.mkdtemp()
    keep = (mfb.sys.platform, os.environ.get("DAMSAFETY_MF_LIBOMP"))
    try:
        os.makedirs(os.path.join(d, "include"))
        os.makedirs(os.path.join(d, "lib"))
        open(os.path.join(d, "include", "omp.h"), "w").close()
        open(os.path.join(d, "lib", "libomp.dylib"), "w").close()
        os.environ["DAMSAFETY_MF_LIBOMP"] = d
        mfb.sys.platform = "linux"
        assert mfb.openmp_flag_sets() == [(["-fopenmp"], [])]
        mfb.sys.platform = "darwin"
        sets = mfb.openmp_flag_sets()
        assert sets[0] == (["-fopenmp"], []) and mfb.mac_libomp_prefixes()[0] == d
        cflags, link = sets[1]
        assert cflags == ["-Xpreprocessor", "-fopenmp"]          # no omp.h: the shim declares the calls
        lib = os.path.join(d, "lib")
        assert link == ["-L", lib, "-lomp", "-Wl,-rpath," + lib]
        cmd = mfb.cpu_build_command(mfb.FV_SPEC, "clang++", "x.dylib", openmp=True,
                                    omp_flags=sets[1])
        assert cmd.index("-lomp") > cmd.index(mfb.FV_SPEC.cpu_source) and cmd[-2:] == ["-o", "x.dylib"]
        assert "-fopenmp" not in mfb.cpu_build_command(mfb.FV_SPEC, "c++", "y", openmp=False)
    finally:
        mfb.sys.platform = keep[0]
        if keep[1] is None:
            os.environ.pop("DAMSAFETY_MF_LIBOMP", None)
        else:
            os.environ["DAMSAFETY_MF_LIBOMP"] = keep[1]
        shutil.rmtree(d, True)


def test_boann_cpu_build_retries_openmp_when_the_ways_to_ask_change():
    """A ".failed" note stops the OpenMP build being retried every run, but only while it lists
    the same ways to ask for OpenMP: a note from before (or a libomp installed since) is retried."""
    _need_cpu_build()
    if mfb.prebuilt_available() or not mfb.find_compiler():
        raise Skip("a prebuilt library is used here")
    d, d2 = tempfile.mkdtemp(), None
    keep = {k: os.environ.get(k) for k in ("DAMSAFETY_MF_CACHE", "DAMSAFETY_MF_OPENMP")}
    try:
        os.environ["DAMSAFETY_MF_CACHE"] = d
        os.environ["DAMSAFETY_MF_OPENMP"] = "1"
        omp = os.path.join(d, mfb.cpu_library_name(mfb.FV_SPEC, mfb.library_ext(), True))
        with open(omp + ".failed", "w") as f:
            f.write("an old note: just the compiler's error")
        lib = mfb.build_cpu_library(mfb.FV_SPEC)
        if lib != omp:
            raise Skip("this C++ compiler has no OpenMP")
        # A fresh cache for the second half: the OpenMP library just built is loaded (Windows will
        # not delete a loaded DLL), and the note has to sit where no OpenMP library is yet.
        d2 = tempfile.mkdtemp()
        os.environ["DAMSAFETY_MF_CACHE"] = d2
        omp2 = os.path.join(d2, os.path.basename(omp))
        tried = "\n".join(" ".join(v[0] + v[1]) for v in mfb.openmp_flag_sets())
        with open(omp2 + ".failed", "w") as f:
            f.write(tried + "\n--\nfailed before")
        lib = mfb.build_cpu_library(mfb.FV_SPEC)
        assert not lib.endswith("_omp" + mfb.library_ext()), lib      # the same ways: not retried
    finally:
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(d, True)
        if d2:
            shutil.rmtree(d2, True)
