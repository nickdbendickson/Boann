"""A row's own copy of the buffers' addresses and of the parameters on the CPU build: MF_ROW_COPY
in mf_shim.h (Boann 18.0.2).

The CPU build is compiled with -fno-strict-aliasing, because the kernels keep whole-number totals
in the words of a float buffer. The compiler must then take every store a kernel makes for one
that may have changed a buffer's address in the driver's list, or a parameter, and read each of
them again before its next use. Up to 18.0.1 a good part of the kernels' instructions was nothing
but that (more than a third of the quadtree FV's on a thin flood). Each driver now copies the
addresses and the parameters into the stack frame of a row's span of threads, where no store of
a kernel reaches them, and hands its kernels the copies. Nothing a kernel works with changes, so
no result may: the copies are the same addresses and the same parameters.

A build with MF_NO_ROW_COPY defined makes no copies: the kernels read the driver's own list and
parameters, as before.

- boann_cpu_row_copy_floods_are_the_same_with_the_copies_and_without: every result file of a
  valley flood is the same byte for byte, and the volumes booked are the same, for every CPU
  driver (ACC, NIT and the quadtree ACC in float64 and float32, FV1, FV2, fv2h, DG2, the
  sub-grid FV and the quadtree FV): the build as shipped on 1 and on 4 threads against the build
  without the copies.
- boann_cpu_row_copy_is_made_in_every_driver_for_every_buffer: each of the twelve drivers makes
  the copy once, inside its loop over a row, of exactly as many addresses as its kernels take,
  and hands its kernels the copies and nothing else: address 0 to the last in their order, then
  the copy of the parameters. (The compiler checks the number against the kernels' own argument
  lists; an address taken from the driver's list in place of the copy would cost the time again
  without an error, so this reads the source.)
"""
import os
import re
import shutil
import tempfile

from boann.hydro import backends as be
from common import same_files
from test_boann_cpu_team import SOLVERS, STATS, _Flags, _Limit, _flood, _teams_on_again
from test_boann_pcores import _need_omp_build

NO_COPY = "-DMF_NO_ROW_COPY=1"


def test_boann_cpu_row_copy_floods_are_the_same_with_the_copies_and_without():
    _need_omp_build()
    with _Limit():
        d = tempfile.mkdtemp(prefix="boann_rowcopy_")
        try:
            for solver, precision, spec in SOLVERS:
                tag = solver + ("32" if precision else "")
                with _Flags(NO_COPY):
                    assert NO_COPY in be.CPU_FLAGS
                    s0, f0 = _flood(d, tag + "_nocopy", solver, precision, 4, True)
                assert NO_COPY not in be.CPU_FLAGS
                for threads in (1, 4):
                    what = "{} on {} threads".format(tag, threads)
                    st, f = _flood(d, "{}_{}".format(tag, threads), solver, precision, threads, True)
                    same_files(f0, f)
                    for k in STATS:     # (a solver without rain or clipping has no such total)
                        assert st.get(k) == s0.get(k), (what, k, st.get(k), s0.get(k))
                    assert st["steps"] > 0 and "final_volume_m3" in st, (what, sorted(st))
        finally:
            _teams_on_again()
            shutil.rmtree(d, True)


def _drivers():
    """The CPU drivers' source files, one for each library (SOLVERS names every one)."""
    seen = []
    for _solver, _precision, spec in SOLVERS:
        if spec.cpu_source not in seen:
            seen.append(spec.cpu_source)
    return seen


def test_boann_cpu_row_copy_is_made_in_every_driver_for_every_buffer():
    shim = open(be.SHIM, encoding="utf-8").read()
    assert re.search(r"^#if defined\(MF_NO_ROW_COPY\)\n#define MF_ROW_COPY\(q, pr, b, p, n\)", shim, re.M), \
        "mf_shim.h has no MF_ROW_COPY with its MF_NO_ROW_COPY form any more"
    drivers = _drivers()
    assert len(drivers) == 12, [os.path.basename(p) for p in drivers]
    for path in drivers:
        name = os.path.basename(path)
        text = open(path, encoding="utf-8").read()
        copies = re.findall(r"^( +)MF_ROW_COPY\(q, pr, b, p, (\w+)\);", text, re.M)
        assert len(copies) == 1, "{}: {} row copies, not one".format(name, len(copies))
        n = copies[0][1]
        if not n.isdigit():     # (a name: its #define gives the number)
            m = re.search(r"^#define {} (\d+)\b".format(re.escape(n)), text, re.M)
            assert m, "{}: the row copy takes {} addresses, which the file does not define".format(name, n)
            n = m.group(1)
        n = int(n)
        # the copy stands inside the loop over a row: after mf_rows' lambda opens and before its
        # loop over the row's threads
        at = text.index("MF_ROW_COPY(q, pr, b, p, ")
        rows = text.rfind("mf_rows(", 0, at)
        assert rows >= 0 and "[&](uint y, uint x0, uint x1) {" in text[rows:at], \
            "{}: the row copy is not inside mf_rows' loop over a row".format(name)
        loop = text.find("for (uint x = x0; x < x1; ++x)", at)
        assert loop >= 0 and "});" not in text[at:loop], \
            "{}: no loop over the row's threads follows the row copy".format(name)
        # the one call of a kernel takes address 0 to n - 1 of the copy, in order, then the copy
        # of the parameters and the thread's place
        calls = re.findall(r"\bK\(\((?:const )?\w+\*\)(.*?)\);", text, re.S)
        assert len(calls) == 1, "{}: {} kernel calls, not one".format(name, len(calls))
        call = "K((x*)" + calls[0] + ")"
        taken = [int(i) for i in re.findall(r"\bq\[(\d+)\]", call)]
        assert taken == list(range(n)), \
            "{}: the kernels take the addresses {} of a copy of {}".format(name, taken, n)
        assert not re.search(r"\bb\[", call), \
            "{}: the kernel call takes an address from the driver's list, not from the row's copy".format(name)
        assert re.search(r"\bq\[%d\],\s*pr,\s*g\)$" % (n - 1), call), \
            "{}: the kernel call does not end with the copy of the parameters: ...{}".format(name, call[-40:])
