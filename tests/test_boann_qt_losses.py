"""Boann 13.8.0: rainfall losses on the quadtree (engine_fvq.py, engine_accq.py). losses.py runs on
the fine grid as on the uniform engines; each leaf's share of the rain is the mean of its fine
cells' shares, and return flow lands on a leaf as its fine cells' volume over its area. Run-on
(`runon`, Green-Ampt: water standing on a cell soaks in too) now runs as well: each fine cell
soaks at its own pour depth (eng.h_fine spreads the leaf's one level over its fine beds) and the
volume comes back off the one leaf level.

Gates: a mesh of fine cells only runs a losses deck (SCS curve number with return flow) to the
uniform engine's bits (peak depth, run stats); on the valley with coarse cells the net rain, the
lost and the returned volume are the uniform engine's within 0.1 %, the mass check closes and
peak depths stay within 5 cm; Green-Ampt and the SCS dry-spell recovery run. Run-on runs on both
quadtree engines: on a mesh of fine cells only it matches the uniform engine's depth field
bit-for-bit (the summed run totals to within float reduction rounding), and on coarse cells the
mass check closes and the soaked volume stays within the ponded water and the rain.

The coarse total is NOT bounded by the uniform engine's (Boann 14.14.1; 14.14.0 claimed it was).
Pouring a leaf's water into its low fine beds soaks less than spreading it only while every fine
cell of the leaf shares one remaining capacity, which makes min(depth, room) concave in depth.
Where the deck's Ks, psi x dtheta or the dry-at-the-start mask differ inside a leaf the pour can
land the leaf's whole column on the cells that drink fastest, and the leaf then soaks MORE: the
quadtree run comes out SHALLOWER than the same deck on a uniform grid, which is the understating
direction. losses.runon_subgrid counts those leaves and post_run warns about them; the gate here
is that the warning fires on exactly that ground and stays silent on uniform ground."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_accq as eaq
from boann.hydro import engine_fv as efv
from boann.hydro import engine_fvq as efq
from boann.hydro import outputs
from boann.hydro import qtmesh
from boann.hydro.cases import read_asc
from boann.hydro.culvert_cases import _asc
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


RUNON = ("losses greenampt", "ga_ks 3.4", "ga_psi 88.9", "ga_dtheta 0.3", "runon 1")


def test_boann_qt_losses_runon_all_fine_is_the_uniform_engine_bit_for_bit():
    """Run-on (Green-Ampt: water standing on a cell soaks in too) now runs on both quadtree
    engines. A quadtree of fine cells only soaks each cell exactly as the uniform engine does:
    the peak-depth field is bit-identical and the run totals (the run-on volume included) agree
    to within float reduction rounding. The per-leaf and uniform grids sum the same water in a
    different order, so the last few ULP of a summed total can differ by BLAS build (Green-Ampt
    sums this way even with no run-on; SCS happens not to), while the depth field itself stays
    bit-for-bit."""
    _need_cpu_build()
    z, _h = _valley()
    lv0 = np.zeros(qtmesh.tiles_of(*z.shape), int)
    for name, uni, quad in ENGINES:
        a, sa = _run(uni, RUNON)
        b, sb = _run(quad, RUNON, levels=lv0)
        if not sa.get("runon_m3", 0.0) > 0.0:
            raise AssertionError("{}: run-on soaked nothing on the uniform engine {}".format(name, sa))
        if not np.array_equal(a["max"], b["max"]):
            raise AssertionError("{}: peak depth differs by {}".format(
                name, np.abs(a["max"] - b["max"]).max()))
        # The depth field above is bit-identical; the summed run totals are reductions over the
        # grid and the per-leaf and uniform grids sum them in a different order, so the last few
        # ULP can differ by BLAS build. Assert the two paths agree to within that float rounding
        # -- orders of magnitude tighter than the ~1e-3 coarsening gap, so a real divergence
        # still fails loudly.
        for k in ("rain_m3", "loss_m3", "runon_m3", "rain_gross_m3", "outflow_m3",
                  "final_volume_m3"):
            if abs(sa[k] - sb[k]) > 1e-12 * max(abs(sa[k]), 1.0):
                raise AssertionError("{}: {} {} vs {}".format(name, k, sb[k], sa[k]))


def test_boann_qt_losses_runon_on_coarse_cells_closes_mass():
    """On the valley at qt_tol 0.5 the mesh carries coarse leaves (1.8x fewer cells) and run-on
    runs: each fine cell soaks the water standing on it at its own pour depth (eng.h_fine spreads
    a leaf's one level over its fine beds, the lowest first) and the volume comes back off the one
    leaf level. On THIS deck the ponded water that run-on finds all sits on fine leaves -- the
    engines report runon_subgrid coarse_groups 0, so not one coarse leaf soaks any of it. That is
    worth knowing and is asserted below; the coarse-leaf pour itself is driven by
    test_boann_qt_losses_runon_on_varying_ground_can_soak_more, not here. The guarantees this
    asserts are the ones the scheme actually makes: the mass check closes (the grid water removed is exactly the run-on
    booked), run-on soaks a positive, physical share of the rain, and it never soaks more than
    the available ponded water (so it cannot exceed the uniform engine's run-on, which holds the
    same water at each cell's own depth with no leaf re-levelling).

    It does NOT assert the coarse run-on equals the uniform engine's, nor that it is below it.
    The pour concentrates a leaf's ponded water into its low fine beds, leaving the high beds
    dry; with the uniform ground of this valley the whole run soaks LESS than the uniform grid
    (0.90 against 2.11 m3), but that is a property of uniform ground, not a law of the scheme
    (test_boann_qt_losses_runon_on_varying_ground_can_soak_more shows the reverse, and Boann
    14.14.1 corrected the 14.14.0 claim). It is a sub-grid closure of the one-level-per-leaf mesh
    (the same approximation the quadtree already makes for flow, the rain factor and return
    flow), not a mass error. On a mesh of fine cells only the depth field is bit-identical and
    the summed totals agree to within float reduction rounding
    (test_boann_qt_losses_runon_all_fine_is_the_uniform_engine_bit_for_bit); the gap here is the
    cost of coarsening, and localising run-on to a fine sub-mesh is the lever to shrink it."""
    _need_cpu_build()
    for name, uni, quad in ENGINES:
        a, sa = _run(uni, RUNON)
        b, sb = _run(quad, RUNON + ("qt_tol 0.5",))
        if not sb["quadtree"]["reduction"] > 1.5:
            raise AssertionError("{}: no coarse cells {}".format(name, sb["quadtree"]))
        if abs(sb["mass_error_m3"]) > 1e-4 * sb["rain_gross_m3"]:
            raise AssertionError("{}: mass error {}".format(name, sb["mass_error_m3"]))
        # net rain and gross rain are leaf-mean quantities the quadtree already matches closely
        for k in ("rain_m3", "rain_gross_m3"):
            if abs(sb[k] - sa[k]) > 1e-2 * max(abs(sa[k]), 1.0):
                raise AssertionError("{}: {} {} vs {}".format(name, k, sb[k], sa[k]))
        # Run-on is positive, is part of the loss, and stays within the gross rain. loss >= ro
        # holds by construction (book_runon adds took to lost), so the real bound here is the
        # rain: the soil cannot have taken more water than fell (Boann 14.14.1 -- the 14.14.0
        # chain asserted nothing the code could fail).
        ro = sb.get("runon_m3", 0.0)
        if not ro > 0.0:
            raise AssertionError("{}: run-on soaked nothing on a coarse mesh {}".format(name, sb))
        if not ro <= sb["rain_gross_m3"]:
            raise AssertionError("{}: run-on {} is over the gross rain {}".format(
                name, ro, sb["rain_gross_m3"]))
        # The coarse total is lower than the uniform engine's on THIS valley (0.9 vs 2.1 m3 for
        # fvq): its ground is one ground, so min(depth, room) is concave in depth and soaking a
        # concentrated column takes less than spreading the same water. Assert that, and that
        # Boann keeps quiet about the closure here, because on uniform ground the closure is the
        # conservative one. Varying ground is the other test.
        if not ro <= sa.get("runon_m3", 0.0) * (1.0 + 1e-9):
            raise AssertionError("{}: coarse run-on {} is over the uniform engine's {} on "
                                 "uniform ground".format(name, ro, sa.get("runon_m3", 0.0)))
        # No coarse leaf of this mesh soaks any run-on: the water that ponds long enough to soak
        # collects in the valley floor, which qt_tol keeps fine. So runon_subgrid has nothing to
        # report and Boann stays silent -- it must not warn about a closure this run never used.
        sg = sb.get("runon_subgrid") or {}
        if sg.get("coarse_groups") or sg.get("varying_groups"):
            raise AssertionError("{}: this deck is meant to soak run-on on fine leaves only, so "
                                 "the coarse-leaf closure it reports should be empty: {} (if the "
                                 "deck or qt_tol changed so coarse leaves now soak, assert the "
                                 "closure here instead of deleting this)".format(name, sg))
        if _subgrid_warning(sb):
            raise AssertionError("{}: warned about a coarse run-on closure this run never used: "
                                 "{}".format(name, _subgrid_warning(sb)))


def _subgrid_warning(stats):
    """post_run's warning about a run-on closure that may not be the conservative one, or None."""
    for m in outputs.manifest_warnings(stats, None, None):
        if "pour can soak MORE" in m:
            return m
    return None


def _pitted_runon(fn, hetero, dx=20.0, step=4, pit=0.4, **kw):
    """Flat ground with one pit per `step` x `step` block under an hour of 60 mm/h rain, run-on on,
    no outlet. With `hetero` the only permeable soil sits ON the pits -- exactly where a coarse
    leaf's pour puts the leaf's whole ponded column -- so the leaf drinks through its one fast
    cell; without it the same soil covers every cell. Returns (peak depth grid, stats)."""
    yy, xx = np.mgrid[0:32, 0:32]
    low = ((xx % step) == 0) & ((yy % step) == 0)
    z = -pit * low.astype(np.float64)
    ks = np.where(low, 200.0, 0.0) if hetero else np.full(z.shape, 200.0 / (step * step))
    d = tempfile.mkdtemp(prefix="qtrunon_")
    try:
        _asc(os.path.join(d, "dem.asc"), z, dx)
        _asc(os.path.join(d, "start.asc"), np.zeros_like(z), dx)
        _asc(os.path.join(d, "ks.asc"), ks, dx)
        with open(os.path.join(d, "run.bci"), "w") as f:
            f.write("")                      # no outlet: every drop stays or soaks in
        with open(os.path.join(d, "run.rain"), "w") as f:
            f.write("rain\n2 hours\n60 0\n60 1\n")
        par = os.path.join(d, "run.par")
        with open(par, "w") as f:
            f.write("\n".join([
                "DEMfile dem.asc", "startfile start.asc", "sim_time 3600", "saveint 1800",
                "massint 600", "fpfric 0.3", "dirroot res", "resroot run", "bcifile run.bci",
                "rainfall run.rain", "losses greenampt", "ga_ksfile ks.asc", "ga_psi 88.9",
                "ga_dtheta 0.3", "runon 1"] + list(kw.pop("extra", ()))) + "\n")
        st = fn(par, backend="cpu", log=_quiet, **kw)
        return read_asc(os.path.join(d, "res", "run.max")), st
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_qt_losses_runon_on_varying_ground_can_soak_more():
    """Boann 14.14.1. The 14.14.0 docs guaranteed that a coarse leaf soaks LESS run-on than the
    uniform grid, so a quadtree run could only come out deeper -- the safe direction. It is not
    true. Concavity of min(depth, room) needs one `room` across the leaf; where the ground varies
    inside it, the pour lands the leaf's whole column on the cells that drink fastest and the leaf
    soaks MORE, leaving peak depths LOWER than the same deck on a uniform grid.

    This pins the counter-example rather than the claim: on pitted ground whose only permeable
    soil is on the pits, the coarse run soaks more than the uniform engine and ends shallower, and
    Boann says so in the run's warnings. The run-on-off control shows the gap is run-on's doing
    and not the mesh's, and the uniform-ground case (same terrain, the same total conductivity
    spread evenly) keeps the conservative direction and stays silent, so the warning is not just
    always on."""
    _need_cpu_build()
    for name, uni, quad in ENGINES:
        mq, sq = _pitted_runon(quad, True, extra=("qt_tol 0.5",))
        mu, su = _pitted_runon(uni, True)
        if not (sq.get("runon_subgrid") or {}).get("varying_groups"):
            raise AssertionError("{}: no varying coarse leaf on the counter-example {}".format(
                name, sq.get("runon_subgrid")))
        if abs(sq["mass_error_m3"]) > 1e-4 * sq["rain_gross_m3"]:
            raise AssertionError("{}: mass error {}".format(name, sq["mass_error_m3"]))
        # the coarse leaf really does soak MORE than the uniform grid here
        if not sq["runon_m3"] > su["runon_m3"] * 1.02:
            raise AssertionError("{}: coarse run-on {} did not exceed the uniform engine's {} on "
                                 "varying ground -- the counter-example stopped reproducing, so "
                                 "the bound this test denies may have become true; re-derive it "
                                 "before weakening this".format(name, sq["runon_m3"],
                                                                su["runon_m3"]))
        # ... and the quadtree run is therefore the SHALLOWER one, the understating direction
        if not sq["final_volume_m3"] < su["final_volume_m3"]:
            raise AssertionError("{}: extra soaking left no less water: {} vs {}".format(
                name, sq["final_volume_m3"], su["final_volume_m3"]))
        # run-on off, same mesh: the quadtree and the uniform engine agree closely, so the gap
        # above is run-on's and not the coarsening's
        _mq0, sq0 = _pitted_runon(quad, True, extra=("qt_tol 0.5", "runon 0"))
        _mu0, su0 = _pitted_runon(uni, True, extra=("runon 0",))
        gap0 = abs(sq0["final_volume_m3"] - su0["final_volume_m3"])
        gap1 = abs(sq["final_volume_m3"] - su["final_volume_m3"])
        if not gap1 > 10.0 * max(gap0, 1e-9):
            raise AssertionError("{}: the volume gap is not run-on's doing (off {}, on {})".format(
                name, gap0, gap1))
        # Boann must say so, and name the leaves
        msg = _subgrid_warning(sq)
        if not msg:
            raise AssertionError("{}: no warning about a non-conservative run-on closure "
                                 "{}".format(name, sq.get("runon_subgrid")))
        if "may be LOWER" not in msg:
            raise AssertionError("{}: the warning does not name the direction: {}".format(
                name, msg))
        # the same terrain with the conductivity spread evenly: conservative again, and silent
        mh, sh = _pitted_runon(quad, False, extra=("qt_tol 0.5",))
        _mhu, shu = _pitted_runon(uni, False)
        if (sh.get("runon_subgrid") or {}).get("varying_groups"):
            raise AssertionError("{}: uniform ground read as varying {}".format(
                name, sh.get("runon_subgrid")))
        if _subgrid_warning(sh):
            raise AssertionError("{}: cried wolf on uniform ground: {}".format(
                name, _subgrid_warning(sh)))
        if not sh["runon_m3"] <= shu["runon_m3"] * (1.0 + 1e-9):
            raise AssertionError("{}: coarse run-on {} over the uniform engine's {} on uniform "
                                 "ground".format(name, sh["runon_m3"], shu["runon_m3"]))
        if not (np.isfinite(mq[mq != -9999.0]).all() and np.isfinite(mh[mh != -9999.0]).all()):
            raise AssertionError("{}: a non-finite peak depth".format(name))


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


def test_boann_qt_losses_return_flow_gets_all_of_the_runs_time():
    """16.1.9: as the uniform FV1 (test_boann_return_flow.py), the quadtree FV1 dropped the time
    its steps ran past each loss interval. What comes back does not depend on lossint."""
    _need_cpu_build()
    back = [_run(efq.run_par, LOSSES + ("lossint {}".format(lossint),))[1]["return_m3"]
            for lossint in (60, 5)]
    assert back[0] > 10.0 and abs(back[1] - back[0]) < 1.5e-2 * back[0], back    # was 7.7 %
