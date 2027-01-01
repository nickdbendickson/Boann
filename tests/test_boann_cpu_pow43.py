"""pow(x, 4.0f / 3.0f) without the C library's powf, where that one is slow (Boann 17.1.6).

The friction of FV1, FV2, fv2h, DG2, the quadtree FV and sub-grid FV divides by the depth to the
4/3 for every wet cell of every step. MinGW-w64's powf (the Windows build) takes some hundred
nanoseconds a call where glibc's takes under ten. A build with MF_POW43 (mf_shim.h; MinGW-w64 on
x86-64 by default, -DMF_POW43=1 anywhere) works that power out in doubles from a table and takes
its own float only when every number within one part in 2^35 of its estimate rounds to that
float; every other call goes to powf as before. The library turns the quick way on only after
its own try against powf (mf_pow43_on). So the switch must change the time and no bit.

What is tried here, on tests/cpu_pow43_check.cpp built with -DMF_POW43=1 the way the engine
builds its kernels:

- the tables in mf_shim.h are the ones tools/gen_pow43_tables.py writes, and the doubles of the
  built library are the generator's, bit for bit;
- over every 64th float from 2^-64 to 2^64 (17 million), and the ends of every piece of the
  tables, each float the quick way takes is the rounded true value, by pow in doubles and, where
  long double is wider, by powl; the estimate stays within 2^-50; about one call in 1,400 is left
  to powf, not more;
- every other call is powf's own float: other exponents, zero, negative and tiny depths, the
  infinities, NaN, and depths outside the tables;
- the library's own try says yes exactly where powf and the quick way agree on all those floats,
  and where it says yes the shim's pow is powf's float on every one of them (the test prints what
  the two cost here and what the try said);
- every CPU driver compiles with the quick way built in (pow( is a macro there, so a std::pow(
  in a driver would only fail on Windows otherwise);
- where the engine's own build has the quick way on, floods of the six solvers that take the
  4/3 power give the same result files with it and without (DAMSAFETY_MF_POW43=0), and each run's
  device line says which way it took.

tools/pow43_check.py runs the same sweeps over every float and times both ways."""
import ctypes
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

from boann.hydro import backends as be
from boann.hydro import cli
from boann.hydro.cases import valley_deck
from common import KERNEL_DIR, Skip, same_files
from test_boann_pcores import _Env

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SOURCE = os.path.join(HERE, "cpu_pow43_check.cpp")
Y = float(np.float32(4.0) / np.float32(3.0))
STATS = ("steps", "injected_m3", "rain_m3", "outflow_m3", "final_volume_m3", "clipped_m3",
         "mass_error_m3")
_LIB = []


def _gen():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    try:
        import gen_pow43_tables
    finally:
        sys.path.pop(0)
    return gen_pow43_tables


def build_check(folder, log=None):
    """tests/cpu_pow43_check.cpp as a library in folder, built as the engine builds its kernels
    plus -DMF_POW43=1, with OpenMP where the compiler has it. Returns (ctypes library, command)."""
    cxx = be.find_compiler()
    if not cxx:
        raise Skip("no C++ compiler to build the pow check")
    out = os.path.join(folder, "boann_pow43_check" + be.library_ext())
    err = ""
    for v in be.openmp_flag_sets() + [([], [])]:
        cmd = ([cxx] + list(be.CPU_FLAGS) + ["-shared", "-fPIC", "-DMF_POW43=1"] + list(v[0])
               + ["-I", KERNEL_DIR, SOURCE] + list(v[1]) + list(be._WINDOWS_LINK) + ["-o", out])
        if log:
            log(" ".join(cmd))
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True)
        if r.returncode == 0:
            try:
                return _declare(ctypes.CDLL(out)), cmd
            except OSError as e:
                err = str(e)
        else:
            err = r.stdout[-3000:]
    raise AssertionError("the pow check did not build:\n" + err)


def _declare(lib):
    u32, f32, i32 = ctypes.c_uint32, ctypes.c_float, ctypes.c_int
    i64p = ctypes.POINTER(ctypes.c_longlong)
    lib.p43_tables.argtypes = [ctypes.POINTER(ctypes.c_double)]
    lib.p43_tables.restype = None
    lib.p43_pow.argtypes = lib.p43_lib.argtypes = [f32, f32]
    lib.p43_pow.restype = lib.p43_lib.restype = f32
    lib.p43_is_sure.argtypes = [u32]
    lib.p43_sweep.argtypes = [i32, u32, u32, u32, u32, i64p]
    lib.p43_sweep.restype = None
    lib.p43_edges.argtypes = [i32, i64p]
    lib.p43_edges.restype = None
    lib.p43_worst.argtypes = [u32, u32, u32, u32]
    lib.p43_worst.restype = ctypes.c_double
    lib.p43_x87.argtypes = lib.p43_runtime.argtypes = [ctypes.POINTER(ctypes.c_int)]
    lib.p43_x87.restype = lib.p43_runtime.restype = None
    lib.p43_time.argtypes = [i32, i32, ctypes.POINTER(ctypes.c_double)]
    lib.p43_time.restype = ctypes.c_double
    lib.mf_pow43_on.argtypes = [i32]
    lib.mf_pow43_on.restype = i32
    return lib


def _lib():
    if not _LIB:
        d = tempfile.mkdtemp(prefix="boann_pow43_")
        _LIB.append(build_check(d)[0])       # the folder stays: a loaded library cannot be removed
    return _LIB[0]


def sweep(lib, what, first=0, step=64):
    """(calls, calls the quick way takes, calls that differ, bits of the smallest that differs)."""
    out = (ctypes.c_longlong * 4)()
    lib.p43_sweep(what, 0, 128, first, step, out)
    return tuple(out)


def edges(lib, what):
    out = (ctypes.c_longlong * 4)()
    lib.p43_edges(what, out)
    return tuple(out)


def x87_bits(lib):
    """The x87 unit's precision in bits: (this thread, the least and the most among the threads
    of a parallel loop); zeros where there is no x87."""
    out = (ctypes.c_int * 3)()
    lib.p43_x87(out)
    return tuple(out)


def runtime(lib):
    """The C runtime the check was built on, in words."""
    out = (ctypes.c_int * 3)()
    lib.p43_runtime(out)
    if not out[0]:
        return "not MinGW-w64"
    return "MinGW-w64 {}.{} on the {}".format(out[0], out[1], "UCRT" if out[2] else "MSVCRT")


def _bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _float(u):
    return struct.unpack("<f", struct.pack("<I", u))[0]


def _where(got):
    return "{} of {} calls differ, the smallest x = {!r} (bits {:#010x})".format(
        got[2], got[0], _float(got[3] & 0xffffffff), got[3] & 0xffffffff)


def test_boann_pow43_tables_are_the_generators():
    gen = _gen()
    assert gen.in_shim() == gen.block(), \
        "the tables in mf_shim.h are not what tools/gen_pow43_tables.py writes"
    coef, es, cs = gen.values()
    want = list(coef) + list(es) + [v for pair in cs for v in pair]
    got = (ctypes.c_double * len(want))()
    _lib().p43_tables(got)
    bad = [k for k in range(len(want))
           if struct.pack("<d", got[k]) != struct.pack("<d", want[k])]
    assert not bad, "{} of the {} doubles are not the generator's, the first at {}: {!r} for " \
                    "{!r}".format(len(bad), len(want), bad[0], got[bad[0]], want[bad[0]])


def test_boann_pow43_takes_only_the_rounded_true_value():
    lib = _lib()
    wide = lib.p43_ldbl_bits() >= 64
    for what, name in ((1, "pow in doubles"),) + (((2, "powl"),) if wide else ()):
        for first, step in ((0, 64), (37, 128)):
            got = sweep(lib, what, first, step)
            assert got[0] == 128 * len(range(first, 1 << 23, step)), got
            assert got[2] == 0, "against {}: {}".format(name, _where(got))
            left = got[0] - got[1]
            # a float is left to powf when the estimate is within 2^-35 of the middle between two
            # floats: one call in 1,024 to 2,048 by the mantissa, 1 in 1,416 over all floats
            assert got[0] / 2400.0 < left < got[0] / 900.0, \
                "{} of {} calls are left to powf".format(left, got[0])
        got = edges(lib, what)
        assert got[0] == 128 * 128 * 10 and got[2] == 0, "against {}, the tables' ends: {}".format(
            name, _where(got))
    if wide:
        worst = lib.p43_worst(0, 128, 0, 64)
        assert 0.0 < worst < 8.0, \
            "the estimate is {:.2f} x 2^-53 from powl at worst, not within 2^-50".format(worst)


def test_boann_pow43_leaves_every_other_call_to_the_c_library():
    lib = _lib()
    was = lib.mf_pow43_on(-1)
    f32 = np.float32
    try:
        assert lib.mf_pow43_on(2) == 1
        y43 = f32(4.0) / f32(3.0)
        # floats by their bits (numpy before 2.0 makes float32 ** int a float64): 0x1f800000 is
        # 2^-64 and 0x5f800000 is 2^64, the ends of the tables' range; 1 is the smallest float
        low, high = 0x1f800000, 0x5f800000
        odd = [0.0, -0.0, _float(1), -_float(1), 1e-40, 1.17549435e-38, float("inf"),
               float("-inf"), float("nan"), -1.0, -2.5, -1e-3, 3.4028234663852886e+38, 1e30, 1e20,
               _float(low - 1), _float(high), _float(high + 1), -_float(low), -_float(high - 1)]
        assert _float(low) == 2.0 ** -64 and _float(high) == 2.0 ** 64
        for x in odd:
            assert lib.p43_is_sure(_bits(x)) == 0, "the quick way takes x = {!r}".format(x)
            a, b = lib.p43_pow(x, y43), lib.p43_lib(x, y43)
            assert (a != a and b != b) or _bits(a) == _bits(b), (x, a, b)
        # the two floats at the ends of the tables' range are the quick way's to take
        for x in (_float(low), _float(high - 1)):
            assert lib.p43_is_sure(_bits(x)) == 1, "the quick way leaves x = {!r}".format(x)
            a, b = lib.p43_pow(x, y43), float(f32(np.float64(x) ** np.float64(y43)))
            assert _bits(a) == _bits(b), (x, a, b)
        rng = np.random.default_rng(43)
        xs = np.concatenate([10.0 ** rng.uniform(-6.0, 4.0, 400), [1.0, 2.0, 0.5, 1e-3, 100.0]])
        others = [f32(2.0) / f32(3.0), f32(1.5), f32(0.385), f32(1.0) / f32(6.0), f32(5.0) / f32(3.0),
                  np.nextafter(y43, f32(2)), np.nextafter(y43, f32(1)), f32(1.0), f32(2.0),
                  f32(0.0), -y43, f32(np.nan)]
        for y in others:
            for x in xs:
                a, b = lib.p43_pow(float(f32(x)), float(y)), lib.p43_lib(float(f32(x)), float(y))
                assert (a != a and b != b) or _bits(a) == _bits(b), (x, y, a, b)
        # switched off, the 4/3 power is the C library's too
        assert lib.mf_pow43_on(0) == 0
        for x in xs:
            a, b = lib.p43_pow(float(f32(x)), float(y43)), lib.p43_lib(float(f32(x)), float(y43))
            assert _bits(a) == _bits(b), (x, a, b)
    finally:
        lib.mf_pow43_on(was)


def test_boann_pow43_is_on_only_where_the_c_library_agrees():
    lib = _lib()
    was = lib.mf_pow43_on(-1)
    try:
        lib.mf_pow43_on(2)                 # on without the try: what would differ if it were on
        forced = [sweep(lib, 0, 0, 64), sweep(lib, 0, 37, 128), edges(lib, 0)]
        differ = sum(g[2] for g in forced)
        s = ctypes.c_double()
        quick_ns = lib.p43_time(1, 5, ctypes.byref(s))
        libm_ns = lib.p43_time(0, 5, ctypes.byref(s))
        lib.mf_pow43_on(0)
        says = lib.mf_pow43_on(1)
        print("      powf here takes {:.1f} ns a call, the quick way {:.1f} ns; the library's try "
              "says {}; {} of {} floats would differ; C runtime: {}; x87 precision {} bits here, "
              "{} to {} in the other threads".format(
                  libm_ns, quick_ns, "yes" if says else "no", differ, sum(g[0] for g in forced),
                  runtime(lib), *x87_bits(lib)), flush=True)
        assert says in (0, 1)
        assert bool(says) == (differ == 0), \
            "the try says {} but {} floats differ from this C library's powf ({})".format(
                says, differ, "; ".join(_where(g) for g in forced if g[2]))
        if says:
            for got in (sweep(lib, 0, 0, 64), sweep(lib, 0, 37, 128), edges(lib, 0)):
                assert got[2] == 0, _where(got)
    finally:
        lib.mf_pow43_on(was)


def test_boann_pow43_every_cpu_driver_compiles_with_it():
    cxx = be.find_compiler()
    if not cxx:
        raise Skip("no C++ compiler")
    names = sorted(n for n in os.listdir(KERNEL_DIR)
                   if n.startswith("cpu_kernels_") and n.endswith(".cpp"))
    assert len(names) >= 12, names
    bad = []
    for n in names:
        cmd = [cxx] + list(be.CPU_FLAGS) + ["-DMF_POW43=1", "-fsyntax-only", "-I", KERNEL_DIR,
                                            os.path.join(KERNEL_DIR, n)]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True)
        if r.returncode:
            bad.append(n + ":\n" + r.stdout[-1500:])
    assert not bad, "\n".join(bad)


FLOODS = (("fv", be.FV_SPEC, ()), ("fv2", be.FV2_SPEC, ()), ("fv2h", be.FV2H_SPEC, ()),
          ("dg2", be.DG2_SPEC, ()), ("fvq", None, ()), ("subfv", None, ("subgrid 2",)))


def _flood(d, name, solver, extra, quick):
    f = os.path.join(d, name)
    par = valley_deck(f, ny=110, nx=170, sim_s=700.0, extra=extra)
    with _Env(DAMSAFETY_MF_OPENMP="1", DAMSAFETY_MF_THREADS="4",
              DAMSAFETY_MF_POW43=None if quick else "0"):
        st = cli.run(par, solver=solver, backend="cpu", quiet=True)
    return st, os.path.join(f, "results")


def test_boann_pow43_floods_are_the_same_with_it_and_without():
    if not be.prebuilt_available() and not be.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")
    with _Env(DAMSAFETY_MF_OPENMP="1", DAMSAFETY_MF_POW43=None):
        backend = be.CpuBackend(be.FV_SPEC)
    if not backend.pow43:
        raise Skip("this CPU build calls the C library's powf (the quick way is built with "
                   "MinGW-w64 only, and only where its own try passes)")
    d = tempfile.mkdtemp(prefix="boann_pow43_")
    try:
        for solver, spec, extra in FLOODS:
            s0, f0 = _flood(d, solver + "_off", solver, extra, False)
            if spec is not None:
                assert ctypes.CDLL(be.build_cpu_library(spec)).mf_pow43_on(-1) == 0, solver
            s1, f1 = _flood(d, solver + "_on", solver, extra, True)
            if spec is not None:
                assert ctypes.CDLL(be.build_cpu_library(spec)).mf_pow43_on(-1) == 1, solver
            # the run's record names the way it took
            assert "quick 4/3 power" not in s0["device"], (solver, s0["device"])
            assert "quick 4/3 power" in s1["device"], (solver, s1["device"])
            same_files(f0, f1)
            for k in STATS:                 # (the quadtree and sub-grid engines report fewer)
                assert s0.get(k) == s1.get(k), (solver, k, s0.get(k), s1.get(k))
            assert s1["steps"] > 50, (solver, s1["steps"])
    finally:
        shutil.rmtree(d, True)
