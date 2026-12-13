"""Boann 13.8.0: rainfall losses on the quadtree (engine_fvq.py, engine_accq.py). losses.py runs on
the fine grid as on the uniform engines; each leaf's share of the rain is the mean of its fine
cells' shares, and return flow lands on a leaf as its fine cells' volume over its area. Run-on
(`runon`) is refused: a coarse cell holds one level over fine cells that each soak in their own
way.

Gates: a mesh of fine cells only runs a losses deck (SCS curve number with return flow) to the
uniform engine's bits (peak depth, run stats); on the valley with coarse cells the net rain, the
lost and the returned volume are the uniform engine's within 0.1 %, the mass check closes and
peak depths stay within 5 cm; Green-Ampt and the SCS dry-spell recovery run; a run-on deck is
refused."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_accq as eaq
from boann.hydro import engine_fv as efv
from boann.hydro import engine_fvq as efq
from boann.hydro import qtmesh
from boann.hydro.deckio import EngineError
from test_boann_accq import _need_cpu_build
from test_boann_fvq import _deck, _results, _valley
from common import Skip

LOSSES = ("losses scs", "cn 75", "return_frac 0.5", "return_k_h 0.2")
KEYS = ("rain_m3", "loss_m3", "return_m3", "rain_gross_m3", "outflow_m3", "final_volume_m3")
ENGINES = (("fvq", efv.run_par, efq.run_par), ("accq", e9.run_par, eaq.run_par))


def _quiet(*_a, **_k):
    pass


def _run(fn, extra, backend="cpu", **kw):
    z, _h = _valley()
    d = tempfile.mkdtemp(prefix="qtloss_")
    try:
        par = _deck(d, z, np.zeros_like(z), sim=3600.0, rain=60.0, extra=extra)
        s = fn(par, backend=backend, log=_quiet, **kw)
        return _results(d), s
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_qt_losses_all_fine_is_the_uniform_engine_bit_for_bit():
    """Gate G0 with losses: SCS CN 75 and return flow under 60 mm/h; a quadtree of fine cells
    only writes the uniform engine's peak depths and run totals to the same bits."""
    _need_cpu_build()
    z, _h = _valley()
    lv0 = np.zeros(qtmesh.tiles_of(*z.shape), int)
    for name, uni, quad in ENGINES:
        a, sa = _run(uni, LOSSES)
        b, sb = _run(quad, LOSSES, levels=lv0)
        if not np.array_equal(a["max"], b["max"]):
            raise AssertionError("{}: peak depth differs by {}".format(
                name, np.abs(a["max"] - b["max"]).max()))
        for k in KEYS:
            if sa[k] != sb[k]:
                raise AssertionError("{}: {} {} vs {}".format(name, k, sb[k], sa[k]))
        if not (sb["loss_m3"] > 0.5 * sb["rain_gross_m3"] and sb["return_m3"] > 100.0):
            raise AssertionError("{}: the losses did not run: {}".format(name, sb))


def test_boann_qt_losses_on_coarse_cells_keep_the_volumes():
    """On the valley at qt_tol 0.5 (coarse leaves): net rain, loss and return flow within 0.1 %
    of the uniform engine, the mass check closed, peak depths within 5 cm; Green-Ampt and
    the SCS dry-spell recovery run too."""
    _need_cpu_build()
    for name, uni, quad in ENGINES:
        a, sa = _run(uni, LOSSES)
        b, sb = _run(quad, LOSSES + ("qt_tol 0.5",))
        if not sb["quadtree"]["reduction"] > 1.5:
            raise AssertionError("{}: no coarse cells {}".format(name, sb["quadtree"]))
        for k in ("rain_m3", "loss_m3", "return_m3", "rain_gross_m3", "final_volume_m3"):
            if abs(sb[k] - sa[k]) > 1e-3 * max(abs(sa[k]), 1.0):
                raise AssertionError("{}: {} {} vs {}".format(name, k, sb[k], sa[k]))
        if abs(sb["mass_error_m3"]) > 1e-4 * sb["rain_gross_m3"]:
            raise AssertionError("{}: mass error {}".format(name, sb["mass_error_m3"]))
        m = (a["max"] != -9999.0) & (b["max"] != -9999.0)
        if np.abs(a["max"] - b["max"])[m].max() > 0.05:
            raise AssertionError("{}: peak depth {}".format(
                name, np.abs(a["max"] - b["max"])[m].max()))
        _g, sg = _run(quad, ("losses greenampt", "ga_ks 3.4", "ga_psi 88.9", "ga_dtheta 0.3", "qt_tol 0.5"))
        if not 0.0 < sg["loss_m3"] < sg["rain_gross_m3"] or \
                abs(sg["mass_error_m3"]) > 1e-4 * sg["rain_gross_m3"]:
            raise AssertionError("{}: Green-Ampt {}".format(name, sg))
        _r, sr = _run(quad, ("losses scs", "cn 75", "scs_dry_h 0.1", "qt_tol 0.5"))
        if not 0.0 < sr["loss_m3"] < sr["rain_gross_m3"]:
            raise AssertionError("{}: recovery {}".format(name, sr))


def test_boann_qt_losses_refuse_runon():
    """`runon` is refused on both quadtree engines with a message that names the way round."""
    for name, _uni, quad in ENGINES:
        try:
            _run(quad, ("losses greenampt", "ga_ks 3.4", "ga_psi 88.9", "ga_dtheta 0.3", "runon 1", "qt_tol 0.5"))
        except EngineError as e:
            if "runon" not in str(e) or "drop" not in str(e):
                raise AssertionError("{}: {}".format(name, e))
        else:
            raise AssertionError("{} ran a run-on deck".format(name))


def qt_losses_gpu_vs_cpu(backend):
    """The coarse valley with losses and return flow on both quadtree engines, backend against
    the CPU build: run totals within 0.5 %, peak depth within 2 cm. The Metal workflow runs it on
    the Mac, test_boann_opencl.py on OpenCL."""
    out = {}
    for name, _uni, quad in ENGINES:
        a, sa = _run(quad, LOSSES + ("qt_tol 0.5",))
        b, sb = _run(quad, LOSSES + ("qt_tol 0.5",), backend=backend)
        if sb["backend"] != backend:
            raise AssertionError("{} ran on {}".format(name, sb["backend"]))
        for k in ("rain_m3", "loss_m3", "return_m3", "final_volume_m3"):
            if abs(sb[k] - sa[k]) > 5e-3 * max(abs(sa[k]), 1.0):
                raise AssertionError("{} on {}: {} {} vs {}".format(name, backend, k, sb[k],
                                                                   sa[k]))
        m = (a["max"] != -9999.0) & (b["max"] != -9999.0)
        dh = float(np.abs(a["max"] - b["max"])[m].max())
        if dh > 0.02:
            raise AssertionError("{} on {}: peak depth {}".format(name, backend, dh))
        out[name] = dh
    return out


def test_boann_qt_losses_metal_matches_cpu_build():
    """Losses on both quadtree engines on the Apple GPU (qt_losses_gpu_vs_cpu)."""
    from boann.hydro import backends as mfb
    ok, why = mfb.metal_available()
    if not ok:
        raise Skip("no Metal GPU here ({})".format(why))
    _need_cpu_build()
    print("  quadtree losses Metal vs CPU: {}".format(qt_losses_gpu_vs_cpu("metal")))
