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

FV = (be.FV_SPEC, be.FV2_SPEC, be.FV2H_SPEC, be.DG2_SPEC, be.FVQ_SPEC, sb.SUBFV_SPEC)
SOLVERS = ("acc", "accq", "nit", "fv", "fv2", "fv2h", "dg2", "fvq", "subfv")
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
        for s in ("acc", "fv", "fv2", "fv2h"):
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
    for s in ("fv", "fv2", "fv2h", "dg2"):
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
    from boann.grid import fill
    if not be.cpu_available(fill.SPEC):         # a release ships no library for the grid tools
        raise Skip("no C++ compiler for the grid tools' CPU build")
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


def _box(d, name, series, massint, sim, solver, dt0=10.0):
    """A flat closed box of 12 x 12 cells of 10 m with one inflow series (m2/s over a 10 m cell); the deck's path."""
    os.makedirs(os.path.join(d, name))
    np.savetxt(os.path.join(d, name, "dem.asc"), np.full((12, 12), 10.0), fmt="%.1f", comments="", header=(
        "ncols 12\nnrows 12\nxllcorner 0\nyllcorner 0\ncellsize 10\nNODATA_value -9999"))
    with open(os.path.join(d, name, "b.bci"), "w") as f:
        f.write("P 65 65 QVAR q\n")
    with open(os.path.join(d, name, "b.bdy"), "w") as f:
        f.write("c\nq\n{} seconds\n".format(len(series)) + "".join(
            "{!r} {!r}\n".format(float(q), float(t)) for t, q in series))
    p = os.path.join(d, name, "run.par")
    with open(p, "w") as f:
        f.write("DEMfile dem.asc\nresroot run\ndirroot res\nsim_time {!r}\ninitial_tstep {!r}\nmassint {!r}\n"
                "saveint {!r}\nfpfric 0.03\nbcifile b.bci\nbdyfile b.bdy\n{}\n".format(
                    sim, dt0, massint, sim, "\n".join(MORE.get(solver, ()))))
    return p


def test_boann_precision_double_takes_a_sudden_step_whole():
    """An output time a rounding before a sudden step of the inflow (massint 7.2 adds up to a hair less than
    7200), a step written over a microsecond, or over 1 ms at 11.6 days (16.1.3): the solver step from there on
    takes the rate after it, in double as in single. It took the rate before: 16000 m3 of 18000."""
    need_cpu_build()

    def block(a, b, w=0.0, q=20.0):
        return [(0, 0), (a, 0), (a + w, q), (b, q), (b + w, 0), (1e8, 0)]
    cases = {"massint": (block(7200.0, 7290.0), 7.2, 7400.0, 18000.0),
             "tenth": (block(100.0, 130.0), 0.1, 160.0, 6000.0),
             "microsecond": (block(3600.0, 3700.0, 1e-6), 300.0, 3800.0, 20000.0),
             "lone": (block(3600.0, 3700.0, 2e-5), 7.2, 3800.0, 20000.0)}
    d = tempfile.mkdtemp()
    try:
        for solver in ("fv", "fv2", "fv2h", "dg2", "fvq", "subfv"):
            for name, (series, massint, sim, want) in cases.items():
                if solver != "fv" and name == "tenth":
                    continue
                p = _box(d, solver + name, series, massint, sim, solver)
                s = cli.run(p, solver=solver, backend="cpu", quiet=True, products="none", precision="double")
                assert abs(s["injected_m3"] - want) < 1e-3 * want, (solver, name, s["injected_m3"], want)
    finally:
        shutil.rmtree(d, True)


def test_boann_precision_step_knots_in_double():
    """Every clock that next_step counts as on a sudden step reads the value after it, and one a solver step
    before it the value before; single precision's knots are what they were."""
    from boann.hydro import bc9
    from boann.hydro import fvdeck as fd
    for ts in (0.5, 7200.0, 1.1e6):
        tol = bc9.side_tol(ts)
        for w in (0.0, 0.5 * tol, 3.0 * tol, 6.0 * tol, 1e3 * tol):
            tv = [0.0, ts, ts + w, 3.0 * ts, 4.0 * ts]
            (_n, tk, vk), = fd.step_knots([("q", tv, [1.0, 1.0, 5.0, 5.0, 5.0])], gap=ts, real=np.float64)[0]
            times = fd.step_knots([("q", tv, [1.0, 1.0, 5.0, 5.0, 5.0])], gap=ts, real=np.float64)[1]
            assert np.all(np.diff(tk) >= 0.0) and len(times), (ts, w, tk)
            for k in np.linspace(-1.0, 1.0, 9):
                clock = float(times[-1]) + 0.999 * k * tol
                assert not np.isfinite(fd.next_step(times, clock)) or w == 0.0
                assert np.interp(clock, tk, vk) == 5.0, (ts, w, k, np.interp(clock, tk, vk))
            assert np.interp(ts - 4.0 * tol, tk, vk) == 1.0, (ts, w)
    # a surge written every millisecond after days is a record, each knot of it kept, not one step
    for base, dt in ((3e5, 1e-3), (2.6e6, 1e-2)):
        tv = np.concatenate([[0.0], base + dt * np.arange(2001), [2.0 * base]])
        qv = np.concatenate([[1.0], 1.0 + 2.0 * np.sin(np.pi * np.arange(2001) / 2000.0), [1.0]])
        series, times = fd.step_knots([("w", tv, qv)], gap=10.0, real=np.float64)
        assert len(series[0][1]) == tv.size and abs(np.max(series[0][2]) - 3.0) < 1e-9 and not len(times)
    same = [("q", [0.0, 7200.0, 7200.0, 9000.0], [0.0, 0.0, 20.0, 20.0])]
    (_n, tk, vk), = fd.step_knots(same)[0]
    s = np.float32(7200.0)
    assert list(tk) == [0.0, s - np.spacing(s), s, 9000.0] and list(vk) == [0.0, 0.0, 20.0, 20.0]
    ramp = [("q", [0.0, 100.0, 200.0], [0.0, 5.0, 0.0])]                # no step: as it was given
    assert list(fd.step_knots(ramp, real=np.float64)[0][0][1]) == [0.0, 100.0, 200.0]


def test_boann_precision_engine_command_lines_take_the_word():
    """python -m boann.hydro.engine_fv --precision double DECK, in either order; they dropped it."""
    need_cpu_build()
    import importlib
    seen = []
    for mod in ("engine_fv", "engine_fv2", "engine_fv2h", "engine_dg2", "engine_fvq", "engine_accq"):
        m = importlib.import_module("boann.hydro." + mod)
        was = m.run_par
        m.run_par = lambda p, **kw: seen.append((p, kw["backend"], kw["precision"])) or {"wall_s": 0.0}
        try:
            for argv in (["--precision", "double", "a.par"], ["a.par", "--precision=double"],
                         ["-backend", "cpu", "a.par", "-precision", "double"], ["a.par"]):
                assert m.main([mod] + argv) == 0
            _raises(SystemExit, ("--precision needs",), m.main, [mod, "a.par", "--precision"])
            _raises(SystemExit, ("a.par",), m.main, [mod, "--precision", "a.par"])
            assert pr.from_argv(["x", "--precision", "double", "a.par", "--precision=single"]) == (
                "single", ["x", "a.par"])
        finally:
            m.run_par = was
        assert seen == [("a.par", "auto", "double"), ("a.par", "auto", "double"), ("a.par", "cpu", "double"),
                        ("a.par", "auto", None)], (mod, seen)
        del seen[:]


def test_boann_precision_messages():
    """A bare 64 in a TOML case; the restart refusal names the flag; NIT's lost inflow points to double; members
    that set the precision beside --precision."""
    need_cpu_build()
    from boann.hydro import ensemble, outputs
    assert pr.word("64.0") == "double" and pr.word("32.0") == "single"
    lost = {"scheme": "nit", "precision": "float32", "final_volume_m3": 1e6, "initial_volume_m3": 1e6,
            "injected_m3": 1e4, "mass_error_m3": -1e4}
    said = " ".join(outputs.manifest_warnings(lost, 1.0, "EPSG:26913"))
    assert "too low" in said and "--precision double" in said, said
    assert "--precision" not in " ".join(outputs.manifest_warnings(dict(lost, precision="float64"), 1.0,
                                                                   "EPSG:26913"))
    d = tempfile.mkdtemp()
    try:
        p = _deck(d, "fv", extra=["restartint 600"])
        cli.run(p, solver="fv", backend="cpu", quiet=True, products="none", precision="double")
        rst = [os.path.join(r, f) for r, _d, fs in os.walk(d) for f in fs if f.endswith(".restart.npz")]
        assert rst, os.listdir(d)
        _raises(Exception, ("--precision double",), cli.run, p, solver="fv", backend="cpu", quiet=True,
                products="none", restart_from=rst[0])
        _raises(ensemble.EnsembleError, ("--precision double",), ensemble.run, p,
                vary=["precision=single,double"], solver="fv", backend="cpu", quiet=True, precision="double",
                out_dir=os.path.join(d, "ens"))
        ensemble.run(p, vary=["precision=single,double"], solver="fv", backend="cpu", quiet=True,
                     out_dir=os.path.join(d, "ens"))
        with open(os.path.join(d, "ens", "ensemble.json")) as f:
            assert [m["precision"] for m in json.load(f)["members"]] == ["float32", "float64"]
    finally:
        shutil.rmtree(d, True)


def test_boann_precision_outflow_allowance_goes_over_a_restart():
    """ACC books the flow over the grid's edge in units of 1e-4 m3/s on a GPU in single: what that can be off by
    stays with the run when the CPU finishes it."""
    need_cpu_build()
    from boann.hydro import engine_acc9 as e9
    d = tempfile.mkdtemp()
    was = e9.outflow_rounding
    try:
        p = _deck(d, "acc", extra=["restartint 1000"])
        e9.outflow_rounding = lambda dk, kind, t, real=np.float32: 2.0 * t         # as on a GPU
        s = cli.run(p, solver="acc", backend="cpu", quiet=True, products="none", precision="single")
        assert abs(s["outflow_rounding_m3"] - 3600.0) < 1e-6, s["outflow_rounding_m3"]
        rst = [os.path.join(r, f) for r, _d, fs in os.walk(d) for f in fs if f.endswith(".restart.npz")]
        e9.outflow_rounding = was
        s = cli.run(p, solver="acc", backend="cpu", quiet=True, products="none", precision="single",
                    restart_from=rst[0])
        assert 2000.0 <= s["outflow_rounding_m3"] < 2100.0, s["outflow_rounding_m3"]
    finally:
        e9.outflow_rounding = was
        shutil.rmtree(d, True)
