"""L4 (audit 2026-12-15): the Params ABI guard, made explicit for every solver.

The kernel source is shared between the CPU build and the GPU (Metal/OpenCL) builds: the same
``struct Params`` is compiled for each. The CPU build exports ``mf_params_size()``; a backend checks
it against ``ctypes.sizeof(spec.params_cls)`` at construction, so a Python ``params_cls`` that drifts
from the kernel struct is caught. Because the struct is shared, that one check validates the layout
the GPU reads too -- but only when a CPU build actually runs. This test makes the check explicit and
per-spec, so a drift cannot hide behind a filtered or GPU-only run: it builds each solver's CPU
library and asserts the kernel's Params size equals Python's. A deployment that only ever runs on a
GPU should run this once (it needs a C++ compiler, not a GPU)."""
import ctypes
import os

from boann.hydro import acc9_backend as ab
from boann.hydro import backends as be
from boann.hydro import nit_backend as nb
from boann.hydro import subfv_backend as sb
from common import Skip


def _quiet(*_a, **_k):
    pass


def _need_compiler():
    if os.name == "nt":
        raise Skip("the engine's CPU build is not made on Windows (a release ships it prebuilt)")
    if not be.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")


def test_boann_params_abi_matches_the_kernels_for_every_spec():
    _need_compiler()
    specs = [be.FV_SPEC, be.FV2_SPEC, be.FV2H_SPEC, be.DG2_SPEC, be.FVQ_SPEC,
             ab.ACC9_SPEC, ab.ACCQ_SPEC, nb.NIT_SPEC, sb.SUBFV_SPEC]
    specs += [be.double_spec(s) for s in (be.FV_SPEC, be.FV2_SPEC, be.FV2H_SPEC, be.DG2_SPEC, be.FVQ_SPEC,
                                          sb.SUBFV_SPEC)] + [ab.ACC9_GPU_SPEC, nb.NIT_SPEC_F32]
    checked = 0
    for spec in specs:
        path = be.build_cpu_library(spec, log=_quiet)
        lib = ctypes.CDLL(path)
        lib.mf_params_size.restype = ctypes.c_longlong
        got = int(lib.mf_params_size())
        want = ctypes.sizeof(spec.params_cls)
        assert got == want, (
            "{}: the kernel's Params is {} bytes but Python's params_cls is {} -- the shared struct "
            "and the ctypes mirror have drifted (this is what the GPU would read as raw bytes)".format(
                spec.name, got, want))
        checked += 1
    assert checked == len(specs), "not every spec was checked"
