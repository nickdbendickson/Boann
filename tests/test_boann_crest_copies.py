"""M8 (audit 2026-12-15): the breakline-crest device functions and their constants in the FV2 and
DG2 kernels are copied word for word from the uniform FV1 kernel (kernels_fv.metal). The quadtree
FV1 and quadtree ACC copies are already guarded (test_boann_fvq.py, test_boann_accq.py); the FV2 and
DG2 copies were not, so a fix to how a breakline crest is applied in kernels_fv.metal could silently
miss FV2 or DG2 and let those solvers overtop a crest the FV1 run holds -- an understated hazard.
These checks lock the copies: a deliberate change to the crest must update every kernel together.

The functions compared here are exactly the ones verified byte-identical today; mf_hllc and
mf_edge_face legitimately differ (FV2/DG2 carry their own higher-order face solvers) and are not
guarded. If a future change makes a crest function legitimately differ, update the lists with the
reason rather than deleting the guard."""
import os
import re

from boann.hydro import backends as mfb

HERE = os.path.dirname(os.path.abspath(mfb.__file__))

# functions each solver copies identically from kernels_fv.metal
FV2_FUNCS = ("mf_crest", "mf_crest_cap", "mf_crest_push")
DG2_FUNCS = ("mf_crest", "mf_crest_cap", "mf_crest_push", "mf_srm", "mf_srm_bed")
# #define / struct lines each solver copies identically
FV2_LINES = ("#define MF_CREST_C", "#define MF_CREST_M")
DG2_LINES = ("#define MF_CREST_C", "#define MF_CREST_M", "#define MF_SRM_D0", "#define MF_SRM_D1",
             "#define MF_SRM_F0", "#define MF_SRM_F1")
FV2_STRUCTS = ("struct SRM ",)
DG2_STRUCTS = ("struct SRM ",)


def _read(name):
    with open(os.path.join(HERE, name), encoding="utf-8") as f:
        return f.read().split("\n")


def _func(lines, name):
    for i, ln in enumerate(lines):
        if re.match(r"^inline \w[\w ]*\b%s\(" % re.escape(name), ln):
            if ln.rstrip().endswith("}"):
                return ln
            k = i
            while lines[k] != "}":
                k += 1
            return "\n".join(lines[i:k + 1])
    raise AssertionError("no function {}".format(name))


def _line(lines, pre):
    for ln in lines:
        if ln.startswith(pre):
            return ln
    raise AssertionError("no line {!r}".format(pre))


def _struct(lines, pre):
    i = next(k for k, ln in enumerate(lines) if ln.startswith(pre))
    if "};" in lines[i]:                                  # a one-line struct: struct X { ... };
        return lines[i]
    k = next(k for k in range(i + 1, len(lines)) if lines[k].startswith("};"))
    return "\n".join(lines[i:k + 1])


def _check(variant, funcs, defs, structs):
    fv = _read("kernels_fv.metal")
    other = _read("kernels_{}.metal".format(variant))
    for name in funcs:
        if _func(fv, name) != _func(other, name):
            raise AssertionError(
                "kernels_{}.metal's {} differs from kernels_fv.metal's (crest copy must match; "
                "see M8)".format(variant, name))
    for pre in defs:
        if _line(fv, pre) != _line(other, pre):
            raise AssertionError(
                "kernels_{}.metal's {!r} differs from kernels_fv.metal's".format(variant, pre))
    for pre in structs:
        if _struct(fv, pre) != _struct(other, pre):
            raise AssertionError(
                "kernels_{}.metal's {!r} differs from kernels_fv.metal's".format(variant, pre))


def test_boann_fv2_crest_copies_match_the_uniform_fv1():
    _check("fv2", FV2_FUNCS, FV2_LINES, FV2_STRUCTS)


def test_boann_dg2_crest_copies_match_the_uniform_fv1():
    _check("dg2", DG2_FUNCS, DG2_LINES, DG2_STRUCTS)
