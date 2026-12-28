"""What `--backend auto` picks (Boann 14.19.0): an Intel Arc on Windows for ACC, FV1, FV2, DG2 and
sub-grid FV, the CPU build where there is none, for the other solvers, and when the Arc fails.

The choice is tested with stand-ins on every computer; the last test runs on a real Arc."""
import os
import shutil
import sys
import tempfile

import numpy as np

from boann.hydro import acc9_backend as ab
from boann.hydro import backends as be
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_fv as ef
from boann.hydro import engine_subfv as es
from boann.hydro import nit_backend as nb
from boann.hydro import opencl_backend as ob
from boann.hydro import subfv_backend as sb
from boann.hydro.cases import read_asc, valley_deck
from common import Skip, need_cpu_build

ARC = "Intel(R) Arc(TM) 140T GPU (16GB)"
RUN = {"acc": e9.run_par, "fv1": ef.run_par,
       "dg2": lambda p, **kw: ef.run_par(p, order=3, **kw), "subfv": es.run_par}


def _device(name, gpu=True):
    return ("platform", 0, name, "OpenCL 3.0", gpu, 2 ** 34, 128)


class _Fake:
    kind, device, fail = "opencl", "stand-in", None

    def __init__(self, spec, log=None):
        if _Fake.fail:
            raise be.BackendError(_Fake.fail)
        self.spec, self.arrays = spec, {}

    def allocate(self, _layout):
        raise be.AutoGPUError("the GPU could not allocate h")

    def close(self):
        pass


class _Computer:
    """A Windows PC (or `platform`) whose OpenCL lists `devices`, its backend a stand-in."""

    def __init__(self, devices, platform="win32", fail=None):
        self.devices, self.platform, self.fail = devices, platform, fail

    def __enter__(self):
        self.was = (sys.platform, ob.devices, ob.OpenCLBackend, _Fake.fail)
        self.env = {k: os.environ.pop(k, None)
                    for k in ("DAMSAFETY_MF_BACKEND", "DAMSAFETY_MF_CL_DEVICE")}
        sys.platform = self.platform
        ob.devices, ob.OpenCLBackend = (lambda cl=None: self.devices), _Fake
        _Fake.fail = self.fail

    def __exit__(self, *_a):
        sys.platform, ob.devices, ob.OpenCLBackend, _Fake.fail = self.was
        for k, v in self.env.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


def _arc(spec, log=None):
    return be.auto_arc(spec, log)


def test_boann_auto_takes_an_arc_on_windows_for_the_timed_solvers_only():
    with _Computer([_device(ARC)]):
        for spec in (be.FV_SPEC, be.FV2_SPEC, be.FV2H_SPEC, be.DG2_SPEC, sb.SUBFV_SPEC, ab.ACC9_GPU_SPEC):
            assert _arc(spec) is not None and _arc(spec).auto, spec.name
        assert ab.make("auto").real is np.float32
        for spec in (be.FV_SPEC, be.FV2_SPEC, be.FV2H_SPEC, be.DG2_SPEC, sb.SUBFV_SPEC):       # and in double
            bk = be.make_backend("auto", spec=spec, prec="double")
            assert bk.kind == "opencl" and bk.spec.real is np.float64, spec.name
        bk = ab.make("auto", prec="double")
        assert bk.inner.kind == "opencl" and bk.real is np.float64
        for spec in (be.FVQ_SPEC, ab.ACCQ_GPU_SPEC, nb.NIT_SPEC, nb.NIT_SPEC_F32):
            assert _arc(spec) is None, spec.name


def test_boann_auto_leaves_other_devices_and_systems_on_the_cpu():
    for devices, platform in (([], "win32"), ([_device("NVIDIA RTX 4090")], "win32"),
                              ([_device("Intel(R) UHD Graphics 770")], "win32"),
                              ([_device("Intel(R) Core(TM) Ultra 9", False)], "win32"),
                              ([_device("NVIDIA RTX 4090"), _device(ARC)], "win32"),
                              ([_device(ARC)], "linux")):
        with _Computer(devices, platform):
            assert _arc(be.FV_SPEC) is None, (devices, platform)
    with _Computer([_device("NVIDIA RTX 4090"), _device(ARC)]):
        os.environ["DAMSAFETY_MF_CL_DEVICE"] = "1"            # the Arc named as the OpenCL device
        assert _arc(be.FV_SPEC) is not None
        os.environ["DAMSAFETY_MF_CL_DEVICE"] = "7"            # no such device: the CPU, no error
        assert _arc(be.FV_SPEC) is None


def test_boann_auto_falls_back_when_the_arc_does_not_start():
    said = []
    with _Computer([_device(ARC)], fail="no driver"):
        assert _arc(be.FV_SPEC, said.append) is None
    assert any("no driver" in s and "CPU build" in s for s in said), said


def test_boann_auto_runs_on_the_cpu_when_the_grids_do_not_fit():
    need_cpu_build()
    for engine in ("acc", "fv1", "dg2", "subfv"):
        d, said = tempfile.mkdtemp(prefix="auto_"), []
        try:
            par = valley_deck(d, sim_s=600.0)
            env = os.environ.pop("DAMSAFETY_MF_BACKEND", None)
            was = be.auto_arc, be.MetalBackend
            be.auto_arc, be.MetalBackend = (lambda spec, log=None: _Fake(spec, log)), _no_metal
            try:
                s = RUN[engine](par, backend="auto", log=said.append)
            finally:
                be.auto_arc, be.MetalBackend = was
                if env is not None:
                    os.environ["DAMSAFETY_MF_BACKEND"] = env
            assert s["backend"] == "cpu", (engine, s["backend"])
            assert any("could not allocate" in t for t in said), (engine, said)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def _no_metal(*_a, **_k):
    raise be.BackendError("not in this test")


def test_boann_auto_on_a_real_arc_matches_the_cpu():
    ok, why = ob.arc_available()
    if sys.platform != "win32" or not ok:
        raise Skip("no Intel Arc on Windows here ({})".format(why))
    if os.environ.get("DAMSAFETY_MF_BACKEND"):
        raise Skip("DAMSAFETY_MF_BACKEND is set")
    need_cpu_build()
    for engine in ("acc", "fv1", "dg2", "subfv"):
        got = {}
        for backend in ("auto", "cpu"):
            d = tempfile.mkdtemp(prefix="auto_")
            try:
                par = valley_deck(d)
                s = RUN[engine](par, backend=backend)
                assert s["backend"] == ("opencl" if backend == "auto" else "cpu"), (engine, s)
                for base, _dirs, names in os.walk(d):
                    for n in names:
                        if n.endswith(".max"):
                            got[backend] = read_asc(os.path.join(base, n))
            finally:
                shutil.rmtree(d, ignore_errors=True)
        assert float(np.abs(got["auto"] - got["cpu"]).max()) < 0.02, engine
