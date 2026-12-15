"""The CPU build's floating-point rules, and the speed-ups that must not move a bit.

The CPU kernels are compiled without -ffast-math, without -ffinite-math-only and without FMA
contraction (-ffp-contract=off), so the one-core and many-core builds, and every machine, add and
multiply in the same order. -fno-math-errno only drops the errno store of sqrt and friends and
changes no result. mf_shim.h defines fmax / fmin inline (std::fmax is a libm call under -O3);
they must return the same bits as the libm ones for every input, NaNs and signed zeros included.
The dry-tile skip of FV1, FV2 and DG2 is on by default on the CPU build
(DAMSAFETY_MF_CPU_TILES=0 turns it off); the answer is the same bit for bit
(test_boann_fv_tiles.py)."""
import os
import platform
import shutil
import subprocess
import sys
import tempfile

from boann.hydro import backends as mfb
from common import Skip, need_cpu_build

FORBIDDEN = ("-ffast-math", "-Ofast", "-ffinite-math-only", "-funsafe-math-optimizations",
             "-fassociative-math", "-freciprocal-math", "-fno-signed-zeros", "-ffp-contract=fast",
             "-ffp-contract=on", "-mfma", "-mavx2", "-march=native")

_PROBE = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include "mf_shim.h"

template <class T, class U>
static bool same(T x, T y) {
    if (x != x && y != y) return true;
    U a, b;
    std::memcpy(&a, &x, sizeof a);
    std::memcpy(&b, &y, sizeof b);
    return a == b;
}

template <class T, class U>
static int check(const char* name) {
    const T v[] = {(T)-0.0, (T)0.0, (T)NAN, (T)-NAN, (T)1, (T)-1, (T)INFINITY, (T)-INFINITY,
                   (T)1e-40, (T)-1e-40, (T)3.5, (T)-3.5, (T)1e30, (T)-1e30};
    T (*lmax)(T, T) = (T (*)(T, T))std::fmax;
    T (*lmin)(T, T) = (T (*)(T, T))std::fmin;
    T (*volatile pmax)(T, T) = lmax;
    T (*volatile pmin)(T, T) = lmin;
    volatile T a, b;
    int bad = 0;
    for (T x : v)
        for (T y : v) {
            a = x;
            b = y;
            T p = pmax(a, b), r = pmin(a, b), q = fmax(a, b), s = fmin(a, b);
            if (!same<T, U>(p, q) || !same<T, U>(r, s)) {
                std::printf("%s fmax/fmin differ for %g %g\n", name, (double)x, (double)y);
                bad++;
            }
        }
    return bad;
}

int main() {
    return check<float, uint32_t>("float") + check<double, uint64_t>("double") ? 1 : 0;
}
"""


def test_boann_cpu_flags_keep_the_bit_for_bit_rules():
    flags = set(mfb.CPU_FLAGS)
    assert "-ffp-contract=off" in flags, mfb.CPU_FLAGS
    assert "-fno-math-errno" in flags, mfb.CPU_FLAGS
    assert not flags & set(FORBIDDEN), sorted(flags & set(FORBIDDEN))
    assert not [f for f in flags if f.startswith(("-march=", "-mtune=", "-mcpu="))], mfb.CPU_FLAGS


def test_boann_shim_fmax_fmin_return_the_libm_bits():
    """The inline fmax / fmin of mf_shim.h against the C library's, over NaN, +-0, infinities and
    ordinary values. The signed-zero tie is libm's own choice (second argument for float, first for
    double on glibc), so this runs where the reference is glibc."""
    need_cpu_build()
    cxx = mfb.find_compiler()
    if not cxx:
        raise Skip("no C++ compiler here (only a prebuilt library)")
    if sys.platform != "linux" or platform.libc_ver()[0] != "glibc":
        raise Skip("the signed-zero tie of fmax / fmin is the C library's own choice; checked on glibc")
    d = tempfile.mkdtemp(prefix="boann_math_")
    try:
        src = os.path.join(d, "probe.cpp")
        with open(src, "w") as f:
            f.write(_PROBE)
        exe = os.path.join(d, "probe")
        cmd = [cxx] + list(mfb.CPU_FLAGS) + ["-I", mfb.HERE, src, "-o", exe]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True)
        assert r.returncode == 0, r.stdout[-2000:]
        r = subprocess.run([exe], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True)
        assert r.returncode == 0, r.stdout[-2000:]
    finally:
        shutil.rmtree(d, True)


def test_boann_cpu_tile_skip_is_on_by_default():
    """FV1, FV2 and DG2 run the dry-tile skip on the CPU build unless DAMSAFETY_MF_CPU_TILES=0."""
    need_cpu_build()
    keep = os.environ.get("DAMSAFETY_MF_CPU_TILES")
    try:
        for spec in (mfb.FV_SPEC, mfb.FV2_SPEC, mfb.DG2_SPEC):
            os.environ.pop("DAMSAFETY_MF_CPU_TILES", None)
            assert mfb.CpuBackend(spec).tiles, spec
            os.environ["DAMSAFETY_MF_CPU_TILES"] = "0"
            assert not mfb.CpuBackend(spec).tiles, spec
            os.environ["DAMSAFETY_MF_CPU_TILES"] = "1"
            assert mfb.CpuBackend(spec).tiles, spec
    finally:
        if keep is None:
            os.environ.pop("DAMSAFETY_MF_CPU_TILES", None)
        else:
            os.environ["DAMSAFETY_MF_CPU_TILES"] = keep
