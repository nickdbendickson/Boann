"""Boann 16.1.0: single or double precision for every solver (--precision, the deck word `precision`,
DAMSAFETY_MF_PRECISION), on the CPU build and on an OpenCL GPU that has double precision.

    python3 tests/run_tests.py precision
"""
import ctypes
import json
import os
import re
import shutil
import sys
import tempfile

import numpy as np

from boann.hydro import acc9_backend as ab
from boann.hydro import backends as be
from boann.hydro import cli
from boann.hydro import nit_backend as nb
from boann.hydro import opencl_backend as ob
from boann.hydro import precision as pr
from boann.hydro import subfv_backend as sb
from boann.hydro.cases import valley_deck
from common import Skip, grid, need_cpu_build
from test_boann_acc9 import Case, _need_opencl

FV = (be.FV_SPEC, be.FV2_SPEC, be.DG2_SPEC, be.FVQ_SPEC, sb.SUBFV_SPEC)
SOLVERS = ("acc", "accq", "nit", "fv", "fv2", "dg2", "fvq", "subfv")
MORE = {"accq": ["qt_maxlevel 2"], "fvq": ["qt_maxlevel 2"], "nit": ["subgrid 2"],
        "subfv": ["subgrid 2"]}


class Env:
    """Environment variables set for a block, and put back."""
    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = {k: os.environ.get(k) for k in self.kw}
        self.put(self.kw)

    def __exit__(self, *a):
        self.put(self.old)

    @staticmethod
    def put(kw):
        for k, v in kw.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _raises(kind, words, f, *a, **kw):
    try:
        f(*a, **kw)
    except kind as e:
        for w in words:
            assert w in str(e), (w, str(e))
        return
    raise AssertionError("no {} from {}".format(kind.__name__, f))


def _need_opencl_double():
    _need_opencl()
    cl = ob._load()
    if not ob.has_double(cl, ob._pick(ob.devices())[1]):
        raise Skip("the OpenCL device has no double precision")


def _deck(d, solver, **kw):
    kw = dict(dict(ny=30, nx=44, sim_s=1800.0, extra=MORE.get(solver, ())), **kw)
    return valley_deck(d, **kw)


def test_boann_precision_words_and_their_order():
    with Env(DAMSAFETY_MF_PRECISION=None, DAMSAFETY_MF_BACKEND=None):
        assert [pr.word(w, "x") for w in ("auto", "Single", "f32", "float32", "DOUBLE", "f64",
                                          "float64")] == ["auto"] + ["single"] * 3 + ["double"] * 3
        assert pr.word(None, "x") == "auto"
        _raises(ValueError, ("quad",), pr.word, "quad", "x")
        assert pr.wanted() == "auto"
        assert pr.wanted(None, {"precision": "double"}) == "double"
        assert pr.wanted("single", {"precision": "double"}) == "single"
        with Env(DAMSAFETY_MF_PRECISION="double"):
            assert pr.wanted() == "double"
            assert pr.wanted(None, {"precision": "single"}) == "single"
        assert be.choose("cpu32") == ("cpu", "single")
        assert be.choose("cpu", "double") == ("cpu", "double")
        _raises(be.BackendError, ("cpu32", "--backend cpu"), be.choose, "cpu32", "double")
        _raises(be.BackendError, ("Apple", "--precision single"), be.choose, "metal", "double")
        with Env(DAMSAFETY_MF_BACKEND="metal"):
            _raises(be.BackendError, ("Apple",), be.choose, "auto", "double")
        _raises(be.BackendError, ("Apple",), be.MetalBackend, be.double_spec(be.FV_SPEC))


def test_boann_precision_double_text_has_no_single_left():
    """The generated kernels: no `float` but the two bit casts, no `f` on a number, and the same
    functions. The single text is the file itself."""
    for spec in FV:
        d = be.double_spec(spec)
        assert d.base is spec and be.double_spec(spec) is d and be.double_spec(d) is d
        assert d.name == spec.name + "64" and d.kernels == spec.kernels
        for path in (spec.kernel_source, spec.cpu_source):
            with open(path, encoding="utf-8") as f:
                one = f.read()
            assert spec.text(path) == one
            two = re.sub(r"//[^\n]*", "", d.text(path))
            helper = re.search(r"(?s)\w+ \w+ mf_bits32\(.*?\n?\}", two)
            if helper:
                two = two.replace(helper.group(0), "")
            two = two.replace("as_type<float>(", "")
            assert not re.search(r"\bfloat\d?\b", two), (d.name, re.findall(r".*\bfloat\d?\b.*", two)[:3])
            assert not re.search(r"(?<![\w.])(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?f\b", two), d.name
            assert one.count("kernel void ") == two.count("kernel void "), d.name
        for (n, a), (m, b) in zip(spec.params_cls._fields_, d.params_cls._fields_):
            assert n == m and b is (ctypes.c_double if a is ctypes.c_float else a), (d.name, n)


def test_boann_precision_layout():
    d = be.double_spec(be.FV_SPEC)
    lay = [("h", np.float32, 10), ("st", np.uint32, be.S_WORDS), ("k", np.int32, 3)]
    assert be.real_layout(be.FV_SPEC, lay) == lay
    assert [(n, np.dtype(t), c) for n, t, c in be.real_layout(d, lay)] == [
        ("h", np.dtype(np.float64), 10), ("st", np.dtype(np.uint32), 3 * be.S_WORDS),
        ("k", np.dtype(np.int32), 3)]


def _pairs(backend, solvers):
    """Each solver in single and double: both keep the water and say what they ran in, the results
    differ and lie close together."""
    d = tempfile.mkdtemp(prefix="boann_prec_")
    try:
        for s in solvers:
            st = {}
            for p in ("single", "double"):
                par = _deck(os.path.join(d, s, p), s)
                st[p] = cli.run(par, solver=s, backend=backend, quiet=True, products="none", precision=p)
                assert st[p]["precision"] == {"single": "float32", "double": "float64"}[p], (s, st[p])
                assert (st[p]["backend"] == "opencl") == (backend == "opencl"), (s, st[p]["backend"])
                assert abs(st[p]["mass_error_m3"]) < 1e-4 * st[p]["injected_m3"], (s, p, st[p])
                with open(st[p]["run_json"], encoding="utf-8") as f:
                    assert json.load(f)["precision"] == st[p]["precision"], (s, p)
            # double books its totals finely enough to close the mass balance as far as the water does
            assert abs(st["double"]["mass_error_m3"]) < 1e-9 * st["double"]["injected_m3"], (s, st)
            a, b = (grid(os.path.join(d, s, p), "max") for p in ("single", "double"))
            assert b.max() > 0.5, s
            # the grids are written to the millimetre, so the difference shows in the mass balance
            assert st["single"]["mass_error_m3"] != st["double"]["mass_error_m3"], (s, st)
            off = np.abs(a - b)
            assert np.quantile(off, 0.99) < 0.01, (s, float(np.quantile(off, 0.99)), float(off.max()))
    finally:
        shutil.rmtree(d, True)


def test_boann_precision_every_solver_on_the_cpu():
    need_cpu_build()
    _pairs("cpu", SOLVERS)


def test_boann_precision_opencl_solvers_in_double():
    _need_opencl_double()
    _pairs("opencl", ("acc", "accq", "fv", "nit", "subfv"))


def test_boann_precision_opencl_double_matches_the_cpu():
    """The same double kernels on the OpenCL device and the CPU build: they differ by round-off."""
    _need_opencl_double()
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="boann_prec_")
    try:
        for s in ("acc", "fv", "fv2"):
            a, b = _deck(os.path.join(d, s, "a"), s), _deck(os.path.join(d, s, "b"), s)
            sa = cli.run(a, solver=s, backend="cpu", quiet=True, products="none", precision="double")
            sb_ = cli.run(b, solver=s, backend="opencl", quiet=True, products="none", precision="double")
            assert sa["steps"] == sb_["steps"], (s, sa["steps"], sb_["steps"])
            off = np.abs(grid(os.path.join(d, s, "a"), "max") - grid(os.path.join(d, s, "b"), "max")).max()
            assert off < 1e-3, (s, float(off))
    finally:
        shutil.rmtree(d, True)


def test_boann_precision_double_keeps_a_small_inflow_on_deep_water():
    """What single precision rounds away or up in the finite-volume solvers, double keeps: a trickle
    into 200 m of still water, to a millionth."""
    need_cpu_build()
    z = np.zeros((12, 12))
    for s in ("fv", "fv2", "dg2"):
        c = Case(z, dx=30.0, start=z + 200.0, sim=600.0, n=0.03,
                 rain="c\n2 seconds\n1 0\n1 1e6\n", extra="precision double\n")
        try:
            st = cli.run(c.par, solver=s, backend="cpu", quiet=True, products="none")
            fell = 1.0 / 3.6e6 * 600.0 * z.size * 900.0
            assert st["precision"] == "float64"
            assert abs(st["injected_m3"] - fell) < 0.01 * fell, (s, st["injected_m3"], fell)
            assert abs(st["mass_error_m3"]) < 1e-3 * fell, (s, st["mass_error_m3"], fell)
        finally:
            c.close()


def test_boann_precision_restart_in_double():
    """A double run resumes bit for bit, and a single run does not take its restart file."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="boann_prec_")
    try:
        for s in ("fv", "acc"):
            a = _deck(os.path.join(d, s, "a"), s, extra=("precision double", "restartint 600"))
            cli.run(a, solver=s, backend="cpu", quiet=True, products="none")
            want = grid(os.path.join(d, s, "a"), "max")
            keep = os.path.join(d, s, "keep.npz")
            shutil.copy(os.path.join(d, s, "a", "results", "run.restart.npz"), keep)
            cli.run(a, solver=s, backend="cpu", quiet=True, products="none", restart_from=keep)
            assert np.array_equal(want, grid(os.path.join(d, s, "a"), "max")), s
            _raises(Exception, ("float",), cli.run, a, solver=s, backend="cpu", quiet=True,
                    products="none", restart_from=keep, precision="single")
    finally:
        shutil.rmtree(d, True)


def test_boann_precision_wrong_words_stop_the_run():
    d = tempfile.mkdtemp(prefix="boann_prec_")
    try:
        a = _deck(d, "fv", extra=("precision quad",))
        _raises(Exception, ("quad",), cli.run, a, solver="fv", backend="cpu", quiet=True)
        b = _deck(os.path.join(d, "b"), "fv")
        _raises(Exception, ("cpu32",), cli.run, b, solver="fv", backend="cpu32", quiet=True,
                precision="double")
        if sys.platform != "darwin":
            _raises(Exception, ("Apple",), cli.run, b, solver="nit", backend="metal", quiet=True,
                    precision="double")
    finally:
        shutil.rmtree(d, True)


def test_boann_precision_word_leaves_the_grid_tools_alone():
    """DAMSAFETY_MF_PRECISION is the solvers': the terrain conditioner's fill gives the same grid."""
    need_cpu_build()
    from boann.grid import fill
    z = np.random.default_rng(3).random((40, 50)).astype(np.float32) * 5.0
    out = []
    for w in (None, "double"):
        with Env(DAMSAFETY_MF_PRECISION=w):
            bk = be.make_backend("cpu", spec=fill.SPEC, prec="single")
            assert bk.spec is fill.SPEC
            bk.close()
            r = fill.fill_dem(z, backend="cpu")
            out.append(np.asarray(r[0] if isinstance(r, tuple) else r))
    assert np.array_equal(out[0], out[1])
