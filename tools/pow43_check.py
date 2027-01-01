#!/usr/bin/env python3
"""Is mf_shim.h's quick pow(x, 4.0f / 3.0f) this computer's powf, bit for bit? And what do the
two cost here?

    python tools/pow43_check.py            every float from 2^-64 to 2^64 (1,073,741,824 of them)
    python tools/pow43_check.py --quick    every 64th of them (seconds)
    python tools/pow43_check.py --threads 8

Boann 17.1.6 works depth to the 4/3 out without the C library's powf where that one is slow
(MinGW-w64, the Windows build; MF_POW43 in boann/hydro/mf_shim.h), and only takes its own float
when that is certain to be the one powf returns. This builds tests/cpu_pow43_check.cpp with the
computer's C++ compiler the way the engine builds its kernels, loads it into this Python as the
engine's library is loaded, and

- times powf and the quick way over 65,536 depths between 1 mm and 10 m, on one core;
- asks the library's own try (65,536 depths), which is what turns the quick way on in a run;
- calls both for every float and counts the ones that differ;
- where the quick way takes its own float, compares it with the rounded true value (pow in
  doubles, and powl where long double is wider than double).

It ends with OVERALL: PASS when the quick way can be used here and no float differs, OVERALL: OFF
when this C library's powf is another one (glibc's and Apple's are fast and a last bit off the
rounded value now and then: the engine keeps calling them, and nothing is wrong), and OVERALL:
FAIL when the try and the floats disagree or a float the quick way takes is not the rounded true
value. Nothing is installed or written outside a temporary folder."""
import argparse
import ctypes
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--quick", action="store_true", help="every 64th float only")
    ap.add_argument("--threads", type=int, default=0, help="cores to use (default: all)")
    a = ap.parse_args(argv)
    if a.threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(a.threads)
    from boann.hydro import backends as be
    from boann.hydro.version import BOANN_VERSION
    import test_boann_cpu_pow43 as t

    cxx = be.find_compiler()
    if not cxx:
        print("no C++ compiler here (g++, clang++ or $CXX): nothing to check")
        print("OVERALL: FAIL")
        return 1
    version = subprocess.run([cxx, "--version"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             universal_newlines=True).stdout.splitlines()[0]
    d = tempfile.mkdtemp(prefix="boann_pow43_")
    try:
        lib, cmd = t.build_check(d)
        step = 64 if a.quick else 1
        n = 128 * len(range(0, 1 << 23, step))
        print("Boann {} pow43 check on {} {}, Python {}".format(
            BOANN_VERSION, platform.system(), platform.machine(), platform.python_version()))
        print("compiler: {} ({})".format(version, cxx))
        print("built with: " + " ".join(cmd[1:-5] + ["..."]))
        print("long double has {} bits; {} threads; the x87 unit works to {} bits in this thread "
              "and {} to {} in the others".format(lib.p43_ldbl_bits(), lib.p43_threads(),
                                                  *t.x87_bits(lib)))

        lib.mf_pow43_on(2)
        s0, s1 = ctypes.c_double(), ctypes.c_double()
        libm_ns = lib.p43_time(0, 9, ctypes.byref(s0))
        quick_ns = lib.p43_time(1, 9, ctypes.byref(s1))
        print("powf takes {:.1f} ns a call here, the quick way {:.1f} ns ({:.1f} times); the sums "
              "of the 1,048,576 results are {!r} and {!r}".format(
                  libm_ns, quick_ns, libm_ns / max(quick_ns, 1e-9), s0.value, s1.value))
        lib.mf_pow43_on(0)
        says = lib.mf_pow43_on(1)
        print("the library's own try of 65,536 depths says: {}".format(
            "yes, the quick way is on in a run" if says else "no, a run keeps calling powf"))

        lib.mf_pow43_on(2)
        t0 = time.time()
        got = [t.sweep(lib, 0, 0, step), t.edges(lib, 0)]
        differ = sum(g[2] for g in got)
        print("{} float from 2^-64 to 2^64 ({:,}), the quick way against this powf: {:,} differ "
              "({:.0f} s)".format("every" if step == 1 else "every 64th", n, differ,
                                  time.time() - t0))
        for g in got:
            if g[2]:
                print("    " + t._where(g))
        left = got[0][0] - got[0][1]
        print("    the quick way took its own float for {:,} of them (all but 1 in {:,.0f})".format(
            got[0][1], got[0][0] / max(1, left)))

        wrong = 0
        refs = [(1, "pow in doubles")] + ([(2, "powl")] if lib.p43_ldbl_bits() >= 64 else [])
        for what, name in refs:
            t0 = time.time()
            g = [t.sweep(lib, what, 0, step), t.edges(lib, what)]
            w = sum(x[2] for x in g)
            wrong += w
            print("the floats it took against the rounded true value by {}: {:,} differ "
                  "({:.0f} s)".format(name, w, time.time() - t0))
            for x in g:
                if x[2]:
                    print("    " + t._where(x))
        if lib.p43_ldbl_bits() >= 64:
            t0 = time.time()
            worst = lib.p43_worst(0, 128, 0, step)
            print("the estimate's largest error against powl: {:.2f} x 2^-53 ({:.0f} s)".format(
                worst, time.time() - t0))
            if not worst < 8.0:
                wrong += 1
        lib.mf_pow43_on(0)

        if wrong or bool(says) != (differ == 0):
            print("OVERALL: FAIL")
            return 1
        print("OVERALL: PASS (the quick way is this powf, bit for bit)" if says else
              "OVERALL: OFF (this powf is another one; the engine keeps calling it here)")
        return 0
    finally:
        shutil.rmtree(d, True)


if __name__ == "__main__":
    sys.exit(main())
