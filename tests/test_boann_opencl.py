"""Boann's OpenCL backend (boann/hydro/opencl_backend.py): the same .metal kernel
files, translated to OpenCL C, on a GPU that is not Apple's (Intel Arc, AMD, NVIDIA).

- the translation of every engine's kernel file runs (no OpenCL needed);
- where an OpenCL device is here (CI: PoCL, a CPU OpenCL, .github/workflows/opencl-engine.yml;
  PierreD's Arc PC), each solver on OpenCL against the CPU build with the tolerances the Metal GPU is
  held to (test_metalflood.metalflood_gpu_matches_cpu_build and the FV2 / DG2 twins), two OpenCL
  runs bit for bit, and the dry-tile skip on == off bit for bit on OpenCL.

'auto' picks OpenCL only for an Intel Arc on Windows (test_boann_auto_backend.py)."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro.deckio import NODATA
from boann.hydro import backends as mfb
from boann.hydro import engine as mfe
from boann.hydro import engine_fv as fve
from boann.hydro import engine_subfv as sfe
from boann.hydro.cases import read_asc, valley_deck, diagonal_valley_deck, slot_channel_deck
from boann.hydro.cases import write_asc as _write_asc

from boann.hydro import opencl_backend as ob
from common import Skip, need_cpu_build as _need_cpu_build

# every engine's kernel file translates to OpenCL C (kernels_subfv.metal's one reference out-param
# became a pointer, valid in Metal and OpenCL alike, so sub-grid FV translates now too)
TRANSLATED = ("kernels_fv.metal", "kernels_fv2.metal", "kernels_dg2.metal",
              "kernels_subfv.metal", "kernels_fvq.metal", "kernels_accq.metal")
TOL = (("max", 0.01), ("maxVc", 0.1), ("inittm", 0.01))


def _need_opencl_device():
    ok, why = ob.opencl_available()
    if not ok:
        raise Skip("no OpenCL device here ({})".format(why))


def _need_opencl():
    _need_opencl_device()
    _need_cpu_build()


def _res(folder, ext):
    return read_asc(os.path.join(folder, "results", "run." + ext))


def _run(solver, deck, backend):
    if solver == "acc":
        return mfe.run_par(deck, backend=backend)
    if solver == "nit":
        from boann.hydro import engine_nit
        return engine_nit.run_par(deck, backend=backend)
    return fve.run_par(deck, backend=backend, order={"fv1": 1, "dg2": 3}.get(solver, 2),
                       one_stage=solver == "fv2h")


def _compare(da, db, sa, sb, what):
    assert abs(sa["steps"] - sb["steps"]) <= max(3, sa["steps"] // 200), (what, sa["steps"],
                                                                         sb["steps"])
    worst = {}
    for ext, tol in TOL:
        x = _res(da, ext)
        y = _res(db, ext)
        m = (x != NODATA) & (y != NODATA)
        if ext == "inittm":
            # only where the peak stands clear of the arrival depth: a cell that just grazes it
            # can cross it at very different times in float32 and float64
            m &= _res(da, "max") >= 0.01
        d = float(np.abs(x - y)[m].max()) if m.any() else 0.0
        worst[ext] = d
        assert d <= tol, (what, ext, d)
    return worst


def test_boann_opencl_translates_every_kernel_file():
    """translate() gives OpenCL C for each engine's kernels: no Metal attribute, reference or
    C++ cast left, one thread position per kernel."""
    here = os.path.dirname(os.path.abspath(ob.__file__))
    for name in TRANSLATED:
        with open(os.path.join(here, name), encoding="utf-8") as f:
            src = f.read()
        out = ob.translate(src).split("\n#line 1\n", 1)[1]     # the source, after the shim
        assert "constant Params&" not in out, name
        assert "as_type<" not in out, name
        assert "uint2 gid GID" not in out, name
        assert out.count("get_global_id(0)") == src.count("kernel void "), name
        assert "typedef struct Params" in out, name


def test_boann_opencl_solvers_match_cpu_build():
    """ACC, FV1, FV2 and DG2 on the OpenCL device against the CPU build of the same kernels,
    on the test valley: the Metal GPU's tolerances (1 cm depth, 0.1 m/s velocity, 0.01 h arrival,
    steps within 0.5%), the run reports the OpenCL backend, and water is kept."""
    _need_opencl()
    d = tempfile.mkdtemp(prefix="boann_ocl_")
    try:
        for solver in ("acc", "fv1", "fv2", "fv2h", "dg2"):
            a = valley_deck(os.path.join(d, solver + "_cpu"))
            b = valley_deck(os.path.join(d, solver + "_ocl"))
            sa = _run(solver, a, "cpu")
            sb = _run(solver, b, "opencl")
            assert sb["backend"] == "opencl", (solver, sb.get("backend"))
            w = _compare(os.path.dirname(a), os.path.dirname(b), sa, sb, solver)
            if "mass_error_m3" in sb and "injected_m3" in sb:
                assert abs(sb["mass_error_m3"]) < 1e-4 * max(sb["injected_m3"], 1.0), (solver, sb)
            print("  {:<4} OpenCL vs CPU: steps {} vs {}, worst {}".format(
                solver, sb["steps"], sa["steps"], w))
    finally:
        shutil.rmtree(d, True)


def test_boann_opencl_window_follows_a_narrow_flood():
    """A flood 5 cells wide between high banks, FV1, FV2 and DG2: the water reaches the far end of
    the channel, no water is lost, and the peak depths match the CPU build. Before Boann 14.16.4 a
    SIMD group whose first cell was dry did not report its wet cells, the run window stopped
    growing at row 71, and the water past it was lost."""
    _need_opencl()
    d = tempfile.mkdtemp(prefix="boann_ocl_slot_")
    try:
        for solver in ("fv1", "fv2", "fv2h", "dg2"):
            a = slot_channel_deck(os.path.join(d, solver + "_cpu"))
            b = slot_channel_deck(os.path.join(d, solver + "_ocl"))
            sa = _run(solver, a, "cpu")
            sb = _run(solver, b, "opencl")
            h = _res(os.path.dirname(b), "max")
            last = int(np.flatnonzero((h > 0.01).any(axis=1)).max())
            assert last == h.shape[0] - 1, (solver, "the water stops at row", last)
            assert abs(sb["mass_error_m3"]) < 1e-4 * sb["injected_m3"], (solver, sb)
            _compare(os.path.dirname(a), os.path.dirname(b), sa, sb, solver + " slot")
    finally:
        shutil.rmtree(d, True)


def test_boann_opencl_side_free_in_part_matches_cpu_build():
    """A side FREE on some cells only, the others walls or at a level, on OpenCL: FV1, FV2, DG2 and the
    quadtree FV1 (walls only) within 1 cm and 0.1 m/s of the CPU build, the same volume out within
    0.1 %. The kernels read which cells are FREE past the cells of ok, a longer buffer than the grid."""
    _need_opencl()
    from boann.hydro import engine_fvq
    from test_boann_free_edge import _part_deck
    d = tempfile.mkdtemp(prefix="boann_ocl_part_")
    try:
        walls = [(7, 12, "FREE")]
        for solver, edge, bci in [(s, e, b) for s in ("fv1", "fv2", "fv2h", "dg2")
                                  for e, b in (("E", walls), ("N", walls + [(24, 29, "HFIX 11.3")]))] + \
                [("fvq", "E", walls)]:
            got = {}
            for backend in ("cpu", "opencl"):
                f = os.path.join(d, solver, edge, backend)
                par, _h = _part_deck(f, edge, bci, sim=60.0)
                s = engine_fvq.run_par(par, backend=backend) if solver == "fvq" else \
                    _run(solver, par, backend)
                assert s["backend"] == backend, (solver, s["backend"])
                got[backend] = (s["outflow_m3"], [read_asc(os.path.join(f, "res", "run." + e))
                                                  for e in ("max", "maxVc")])
            (qa, a), (qb, b) = got["cpu"], got["opencl"]
            assert qa > 100.0 and abs(qa - qb) < 1e-3 * qa, (solver, edge, qa, qb)
            off = [float(np.abs(x - y).max()) for x, y in zip(a, b)]
            assert off[0] < 0.01 and off[1] < 0.1, (solver, edge, off)
    finally:
        shutil.rmtree(d, True)


def test_boann_opencl_eddy_viscosity_beside_walls_matches_cpu_build():
    """DG2 `visc wu` beside a levee, a gate 1 mm off its sill and a crest under water, along rows and
    along a column, on OpenCL: within 1 cm and 0.02 m/s of the CPU build, and still behind the levee."""
    _need_opencl()
    from test_boann_ice_n_visc import _two_lanes
    d = tempfile.mkdtemp(prefix="boann_ocl_visc_")
    try:
        for wall in ("levee", "crack", "low"):
            for turn in (False, True):
                a, b = (_two_lanes(os.path.join(d, "{}{}{}".format(wall, turn, k)), wall, turn=turn,
                                   backend=k) for k in ("cpu", "opencl"))
                off = [float(np.abs(a[e] - b[e]).max()) for e in (".max", ".maxVc")]
                assert off[0] < 0.01 and off[1] < 0.02, (wall, turn, off)
                assert wall != "levee" or float(b[".maxVc"][3:].max()) == 0.0, (wall, turn)
    finally:
        shutil.rmtree(d, True)


def _subfv_channel_deck(folder, r, sim=120.0):
    """A fine DEM of a channel below a flat floodplain with a start pool over the left end; closed
    walls, 'subgrid r' so the sub-grid FV solver runs on the coarsened grid."""
    os.makedirs(folder, exist_ok=True)
    ny, nx = 4 * r, 10 * r
    dxf = 3.0
    z = np.full((ny, nx), 10.0)
    lo = (ny - r) // 2
    z[lo:lo + r, :] = 8.0
    h0 = np.zeros((ny, nx))
    h0[:, :nx // 4] = 4.0
    xll, yll = 500000.0, 5200000.0
    _write_asc(os.path.join(folder, "run.dem.asc"), z, xll, yll, dxf)
    _write_asc(os.path.join(folder, "run.start"), h0, xll, yll, dxf)
    lines = ["DEMfile run.dem.asc", "resroot run", "dirroot results", "startfile run.start",
             "sim_time {:.1f}".format(sim), "initial_tstep 2.0", "massint {:.1f}".format(sim),
             "saveint {:.1f}".format(sim + 10.0), "fpfric 0.03", "subgrid {}".format(r)]
    with open(os.path.join(folder, "run.par"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return os.path.join(folder, "run.par")


def test_boann_opencl_fvq_matches_cpu_build():
    """Gate G8 on OpenCL: the quadtree FV1 (test_boann_fvq.fvq_gpu_vs_cpu) within the uniform
    FV1's GPU tolerances of the CPU build."""
    _need_opencl()
    import test_boann_fvq as tq
    print("  fvq OpenCL vs CPU: {}".format(tq.fvq_gpu_vs_cpu("opencl")))


def test_boann_opencl_accq_matches_cpu_build():
    """The quadtree ACC (test_boann_accq.accq_gpu_vs_cpu) on OpenCL within the uniform ACC's GPU
    tolerances of the float64 CPU build."""
    _need_opencl_device()
    import test_boann_accq as ta
    ta._need_cpu_build()
    print("  accq OpenCL vs CPU: {}".format(ta.accq_gpu_vs_cpu("opencl")))


def test_boann_opencl_qt_culverts_match_cpu_build():
    """Culverts on both quadtree engines (test_boann_qt_structures.qt_culvert_gpu_vs_cpu) on OpenCL
    against the CPU build (Boann 12.4.0)."""
    _need_opencl_device()
    import test_boann_accq as ta
    import test_boann_qt_structures as tc
    ta._need_cpu_build()
    print("  quadtree culverts OpenCL vs CPU: {}".format(tc.qt_culvert_gpu_vs_cpu("opencl")))


def test_boann_opencl_qt_breach_matches_cpu_build():
    """An in-terrain breach on both quadtree engines (test_boann_qt_breach.qt_breach_gpu_vs_cpu)
    on OpenCL against the CPU build (Boann 13.6.0)."""
    _need_opencl_device()
    import test_boann_accq as ta
    import test_boann_qt_breach as tb
    ta._need_cpu_build()
    print("  quadtree breach OpenCL vs CPU: {}".format(tb.qt_breach_gpu_vs_cpu("opencl")))


def test_boann_opencl_qt_losses_match_cpu_build():
    """Rainfall losses on both quadtree engines (test_boann_qt_losses.qt_losses_gpu_vs_cpu) on
    OpenCL against the CPU build (Boann 13.8.0)."""
    _need_opencl_device()
    import test_boann_accq as ta
    import test_boann_qt_losses as tl
    ta._need_cpu_build()
    print("  quadtree losses OpenCL vs CPU: {}".format(tl.qt_losses_gpu_vs_cpu("opencl")))


def test_boann_opencl_subfv_matches_cpu_build():
    """Sub-grid FV (its kernels_subfv.metal now translates) on the OpenCL device against the CPU
    build: the Metal GPU's tolerances, the run reports the OpenCL backend, and mass is kept."""
    _need_opencl()
    d = tempfile.mkdtemp(prefix="boann_ocl_subfv_")
    try:
        r = 4
        a = _subfv_channel_deck(os.path.join(d, "cpu"), r)
        b = _subfv_channel_deck(os.path.join(d, "ocl"), r)
        sa = sfe.run_par(a, backend="cpu")
        sb = sfe.run_par(b, backend="opencl")
        assert sb["backend"] == "opencl", sb.get("backend")
        w = _compare(os.path.join(d, "cpu"), os.path.join(d, "ocl"), sa, sb, "subfv")
        # the deck has no inflow, so the limit scales with the water stored (float32 round-off
        # on 5,760 m3 is a few 1e-4 m3 on a real GPU and in the CPU build alike)
        assert abs(sb["mass_error_m3"]) < max(1e-4 * sb["injected_m3"],
                                              1e-6 * sb["final_volume_m3"], 1e-4), sb
        print("  subfv OpenCL vs CPU: steps {} vs {}, worst {}".format(
            sb["steps"], sa["steps"], w))
    finally:
        shutil.rmtree(d, True)


def test_boann_opencl_repeats_bit_for_bit():
    """Two OpenCL runs of the same deck give the same grids bit for bit (every sum over threads is
    an integer atomic, so the order the work-items run in cannot show)."""
    _need_opencl()
    d = tempfile.mkdtemp(prefix="boann_ocl_")
    try:
        for solver in ("acc", "fv2"):
            a = valley_deck(os.path.join(d, solver + "1"))
            b = valley_deck(os.path.join(d, solver + "2"))
            sa = _run(solver, a, "opencl")
            sb = _run(solver, b, "opencl")
            assert sa["steps"] == sb["steps"], (solver, sa["steps"], sb["steps"])
            for ext, _tol in TOL:
                assert np.array_equal(_res(os.path.dirname(a), ext),
                                      _res(os.path.dirname(b), ext)), (solver, ext)
    finally:
        shutil.rmtree(d, True)


def test_boann_opencl_tile_skip_is_inert():
    """The GPU dry-tile skip on OpenCL: on == off bit for bit (DAMSAFETY_ACC9_SKIP, ACC's own
    switch; up to 16.2.0 this set DAMSAFETY_MF_TILES, which ACC does not read, and so compared
    ACC with itself), on the diagonal valley whose window is mostly dry ground."""
    _need_opencl()
    d = tempfile.mkdtemp(prefix="boann_ocl_")
    old = os.environ.get("DAMSAFETY_ACC9_SKIP")
    try:
        out = {}
        for tag, val in (("on", "1"), ("off", "0")):
            os.environ["DAMSAFETY_ACC9_SKIP"] = val
            deck = diagonal_valley_deck(os.path.join(d, tag), ny=90, nx=210, dx=10.0,
                                        peak_cms=400.0, sim_s=1800.0)
            out[tag] = (os.path.dirname(deck), mfe.run_par(deck, backend="opencl"))
        assert out["on"][1]["steps"] == out["off"][1]["steps"]
        for ext, _tol in TOL:
            assert np.array_equal(_res(out["on"][0], ext), _res(out["off"][0], ext)), ext
    finally:
        if old is None:
            os.environ.pop("DAMSAFETY_ACC9_SKIP", None)
        else:
            os.environ["DAMSAFETY_ACC9_SKIP"] = old
        shutil.rmtree(d, True)


_COPY_MODES = (("zero_copy", {"DAMSAFETY_MF_CL_ZEROCOPY": "1", "DAMSAFETY_MF_CL_SYNC": None}),
               ("on_demand", {"DAMSAFETY_MF_CL_ZEROCOPY": "0", "DAMSAFETY_MF_CL_SYNC": None}),
               ("full_sync", {"DAMSAFETY_MF_CL_ZEROCOPY": "0", "DAMSAFETY_MF_CL_SYNC": "full"}))


def _with_env(kv, fn):
    was = {k: os.environ.get(k) for k in kv}
    try:
        for k, v in kv.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return fn()
    finally:
        for k, v in was.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _result_files(folder):
    res = os.path.join(folder, "results")
    out = {}
    for name in sorted(os.listdir(res)):
        with open(os.path.join(res, name), "rb") as f:
            out[name] = f.read()
    return out


def _modes_agree(make_deck, run, what):
    """Every result file (grids, .mass, gauge, snapshots) of the same deck, byte for byte, in the
    three ways the grids reach the GPU. A zero-copy leg the device cannot do is left out."""
    d = tempfile.mkdtemp(prefix="boann_ocl_modes_")
    try:
        files, used = {}, []
        for tag, env in _COPY_MODES:
            deck = make_deck(os.path.join(d, tag))
            try:
                st = _with_env(env, lambda: run(deck))
            except Exception as e:          # noqa: BLE001 - only the zero-copy leg may decline
                if tag == "zero_copy" and ("zero-copy" in str(e) or "host memory" in str(e)):
                    print("  {}: zero-copy not possible here ({})".format(what, e))
                    continue
                raise
            assert st["backend"] == "opencl", (what, tag, st.get("backend"))
            files[tag] = _result_files(os.path.dirname(deck))
            used.append(tag)
        ref = files["full_sync"]
        for tag in used:
            assert sorted(files[tag]) == sorted(ref), (what, tag, sorted(files[tag]))
            for name in ref:
                assert files[tag][name] == ref[name], (what, tag, name)
        return used
    finally:
        shutil.rmtree(d, True)


def test_boann_opencl_copy_modes_agree():
    """Zero-copy buffers (a GPU sharing host memory), copies on demand (only the state words read
    back each batch; a grid read back when the engine looks it up) and the full read-back every
    batch give every result file byte for byte: ACC, FV1, FV2, DG2 and NIT on the test valley with a start depth, a gauge and snapshots (the engine reads h,
    the fluxes and the maxima between batches)."""
    _need_opencl_device()
    # (Boann 10.8.1: NIT is in the list. Before, its kernels took double precision on OpenCL
    # over float32 buffers and it stopped at t = 0.)
    for solver in ("acc", "fv1", "fv2", "fv2h", "dg2", "nit"):
        extra = ()
        used = _modes_agree(
            lambda f, x=extra: valley_deck(f, saveint=1800.0, sim_s=2 * 3600.0, extra=x),
            lambda deck, s=solver: _run(s, deck, "opencl"), solver)
        print("  {:<5} copy modes identical: {}".format(solver, ", ".join(used)))


def test_boann_opencl_nit_rain_on_deep_water_keeps_its_volume():
    """15.0.0: light rain on deep pools is all there on the OpenCL device too (test_boann_nit.py has the
    why)."""
    _need_opencl_device()
    from test_boann_nit import _deep_rain_keeps_its_volume
    _deep_rain_keeps_its_volume(lambda deck: _run("nit", deck, "opencl"), sim=1800.0)


def test_boann_opencl_copy_modes_agree_with_a_breach():
    """The in-terrain breach reads the maxima at the notch and lowers z between batches: the same
    result files, byte for byte, in every way the grids reach the GPU (ACC, FV1)."""
    _need_opencl_device()
    from test_boann_terrain_breach import _ridge_deck, _spec, _write_breach

    def deck(folder):
        _z, cells, pool = _ridge_deck(folder, sim_s=120.0)
        return _write_breach(folder, _spec(cells, formation_s=60.0, update_s=10.0), pool=pool)

    for solver in ("acc", "fv1"):
        used = _modes_agree(deck, lambda par, s=solver: _run(s, par, "opencl"), solver + "+breach")
        print("  {:<4} breach, copy modes identical: {}".format(solver, ", ".join(used)))


def test_boann_opencl_copy_modes_agree_with_a_quadtree_breach():
    """The same on the quadtree (fvq, accq), whose breach reads and writes the leaves: the same
    result files, byte for byte, in every way the grids reach the GPU, and the CPU build's answer
    with copies on demand (review #64: with copies the fvq notch never opened on the GPU)."""
    _need_opencl_device()
    import test_boann_qt_breach as tb
    from boann.hydro import engine_accq, engine_fvq, qtmesh
    case = tb._valley()
    lv = np.ones(qtmesh.tiles_of(*case[0].shape), int)
    for solver, eng in (("fvq", engine_fvq), ("accq", engine_accq)):
        used = _modes_agree(lambda f: tb._deck(f, *case),
                            lambda par, e=eng: e.run_par(par, backend="opencl", levels=lv),
                            solver + "+breach")
        print("  {:<4} breach, copy modes identical: {}".format(solver, ", ".join(used)))
    tb._need_cpu_build()
    print("  copies on demand vs CPU: {}".format(_with_env(
        dict(_COPY_MODES)["on_demand"], lambda: tb.qt_breach_gpu_vs_cpu("opencl"))))


def test_boann_opencl_fast_mode_within_tolerance():
    """The opt-in fast mode (DAMSAFETY_MF_CL_FAST=1: the driver's own divide and square root):
    ACC and FV1 still match the CPU build within the Metal GPU's tolerances, the device line says
    so, and water is kept. (Its bits differ from the default build; that is the trade.)"""
    _need_opencl()
    d = tempfile.mkdtemp(prefix="boann_ocl_fast_")
    try:
        for solver in ("acc", "fv1"):
            a = valley_deck(os.path.join(d, solver + "_cpu"))
            b = valley_deck(os.path.join(d, solver + "_fast"))
            sa = _run(solver, a, "cpu")
            sb = _with_env({"DAMSAFETY_MF_CL_FAST": "1"}, lambda: _run(solver, b, "opencl"))
            assert sb["backend"] == "opencl", sb.get("backend")
            assert "fast divide/sqrt" in sb["device"], sb["device"]
            w = _compare(os.path.dirname(a), os.path.dirname(b), sa, sb, solver + " fast")
            if "mass_error_m3" in sb and "injected_m3" in sb:
                assert abs(sb["mass_error_m3"]) < 1e-4 * max(sb["injected_m3"], 1.0), (solver, sb)
            print("  {} fast mode vs CPU: worst {}".format(solver, w))
    finally:
        shutil.rmtree(d, True)


def test_boann_opencl_full_profile_times_kernels_and_changes_nothing():
    """The full profile on OpenCL (profiling events on each kernel of a batch's first steps and
    one span over the rest): every result file byte for byte as without it, and the profile
    names each kernel the solver runs with its GPU time (ACC, FV1)."""
    _need_opencl_device()
    d = tempfile.mkdtemp(prefix="boann_ocl_prof_")
    try:
        for solver in ("acc", "fv1"):
            out = {}
            for tag, val in (("off", None), ("on", "1")):
                deck = valley_deck(os.path.join(d, solver + "_" + tag), saveint=1800.0,
                                   sim_s=2 * 3600.0)
                st = _with_env({"DAMSAFETY_MF_PROFILE": val},
                               lambda dk=deck: _run(solver, dk, "opencl"))
                out[tag] = (_result_files(os.path.dirname(deck)), st)
            (fa, so), (fb, sn) = out["off"], out["on"]
            assert sorted(fa) == sorted(fb), solver
            for name in fa:
                assert fa[name] == fb[name], (solver, name)
            pr = sn["profile"]
            assert pr["mode"] == "full" and so["profile"]["mode"] == "basic", (solver, pr["mode"])
            names = [k["name"] for k in pr.get("kernels", [])]
            assert names and all(k["calls"] > 0 for k in pr["kernels"]), (solver, pr)
            assert pr["gpu"]["steps"] > 0 and pr["gpu"]["gpu_s"] > 0, (solver, pr["gpu"])
            print("  {} profile: {} kernels timed, GPU {:.3f} s over {} steps".format(
                solver, len(names), pr["gpu"]["gpu_s"], pr["gpu"]["steps"]))
    finally:
        shutil.rmtree(d, True)
