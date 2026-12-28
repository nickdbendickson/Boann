"""Boann 11.2.0 rainfall losses (losses.py): the SCS curve number and Green-Ampt methods on the
rain, per cell, on ACC, FV1 and NIT. Off unless the deck names a method.

Checked on the CPU builds: the curve-number formula against NEH 630 Ch. 10's worked numbers, the
Green-Ampt interval solution against a fine explicit integration of the same equation, closed
boxes on every engine (the water left equals the method's excess to round-off, the lost volume is
gross - net, the mass check closes, and <resroot>.infil holds the lost depth), a per-cell curve
number grid, a sloping plane with an open edge, and that a deck that says `losses none` writes the
same files as one without the word."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import engine as mfe
from boann.hydro import losses
from common import need_cpu_build, need_metal
from test_boann_rain import _compare, _deck, _res, _slope

# 36 mm/h for 1 h, then dry (the step-start sampling of test_boann_rain's closed box)
RAIN = ((36.0, 0.0), (36.0, 0.9999), (0.0, 1.0), (0.0, 1.5))
P = 0.036


def _engines():
    from boann.hydro import engine_fv, engine_nit
    return (("acc", mfe.run_par, ()), ("fv1", engine_fv.run_par, ()),
            ("nit", engine_nit.run_par, ("subgrid 2",)),
            ("fv2", lambda p, **k: engine_fv.run_par(p, order=2, **k), ()),
            ("fv2h", lambda p, **k: engine_fv.run_par(p, order=2, one_stage=True, **k), ()),
            ("dg2", lambda p, **k: engine_fv.run_par(p, order=3, **k), ()))   # Boann 14.8.0 / 14.10.0


def _write_grid(path, a, dx=10.0):
    ny, nx = a.shape
    with open(path, "w") as f:
        f.write("ncols {}\nnrows {}\nxllcorner 0\nyllcorner 0\ncellsize {}\nNODATA_value -9999\n"
                .format(nx, ny, dx))
        np.savetxt(f, a, fmt="%.4f")


def _scs_q(p, cn, lam=0.2):
    s = (1000.0 / cn - 10.0) * 0.0254
    ia = lam * s
    return (p - ia) ** 2 / (p - ia + s) if p > ia else 0.0


def _ga_fine(K, S, i, T, F0=0.0, h=0.01):
    """Cumulative infiltration after T s of rain at i (m/s) by small explicit steps of
    dF/dt = min(i, K (1 + S / F))."""
    F = F0
    n = int(round(T / h))
    for _ in range(n):
        cap = K * (1.0 + S / F) if F > 0.0 else np.inf
        F += min(i, cap) * h
    return F


def test_boann_losses_curve_number_matches_neh630():
    """NEH 630 Ch. 10 (Eq. 10-11, Ia = 0.2 S): P = 5 in on CN 80 gives Q = 2.89 in; no runoff
    until P passes Ia; CN 100 passes all the rain."""
    lo = losses.ScsLosses(np.array([[80.0, 100.0, 60.0]]), np.ones((1, 3), bool), 0.2, 60.0)
    q = lo.q_of(5.0 * 0.0254) / 0.0254
    assert abs(q[0, 0] - 4.5 ** 2 / 7.0) < 1e-9, q          # S 2.5 in, Ia 0.5 in
    assert abs(q[0, 1] - 5.0) < 1e-9, q
    assert lo.q_of(0.5 * 0.0254 * 0.99)[0, 0] == 0.0        # below Ia: nothing runs off
    s60 = 1000.0 / 60.0 - 10.0
    assert abs(q[0, 2] - (5.0 - 0.2 * s60) ** 2 / (5.0 + 0.8 * s60)) < 1e-9


def test_boann_losses_green_ampt_matches_a_fine_integration():
    """The ponding-time solution over 60 s intervals equals a 0.01 s explicit integration of the
    Green-Ampt capacity (a loam: Ks 3.4 mm/h, psi 88.9 mm, dtheta 0.3), before ponding, through
    it and after it, and never takes more than the rain."""
    K, S = 3.4 * losses.MM_PER_H, 0.0889 * 0.3
    for i_mmh in (2.0, 20.0, 80.0):
        i = i_mmh * losses.MM_PER_H
        lo = losses.GreenAmptLosses(np.full((1, 1), 3.4 * losses.MM_PER_H),
                                    np.full((1, 1), 88.9 * losses.MM), np.full((1, 1), 0.3),
                                    np.ones((1, 1), bool), 60.0)
        ts, rate = np.array([0.0, 7200.0]), np.array([i, i])
        for k in range(60):
            lo.plan(60.0 * k, 60.0 * (k + 1), ts, rate)
            lo.commit(i * 60.0)
        want = _ga_fine(K, S, i, 3600.0)
        got = float(lo.F[0, 0])
        assert abs(got - want) < 2e-3 * want + 1e-6, (i_mmh, got, want)
        assert got <= i * 3600.0 + 1e-12
        if i_mmh == 2.0:
            assert abs(got - i * 3600.0) < 1e-12               # below Ks: all of it soaks in


def test_boann_losses_curve_number_closed_box_every_engine():
    """36 mm on a flat closed box with CN 80 everywhere: every engine keeps exactly the NEH 630
    excess (6.25 mm), reports the rest as lost, and its mass check closes."""
    need_cpu_build()
    z = np.full((12, 16), 50.0)
    z[3, 4] = np.nan
    valid = np.isfinite(z)
    area = valid.sum() * 100.0
    q = _scs_q(P, 80.0)
    for name, run, extra in _engines():
        d = tempfile.mkdtemp(prefix="loss_cn_" + name + "_")
        # 16.1.6: NIT too rains on the valid ground only; it rained on whole coarse cells (2 x 2
        # here), the NoData cell of its block included
        area = valid.sum() * 100.0
        try:
            st = run(_deck(d, z, rain=RAIN, sim=int(1.5 * 3600),
                           extra=extra + ("losses scs", "cn 80")), backend="cpu")
            assert abs(st["rain_gross_m3"] - P * area) < 2e-3 * P * area, (name, st)
            assert abs(st["rain_m3"] - q * area) < 2e-3 * q * area, (name, st["rain_m3"], q * area)
            assert abs(st["rain_m3"] + st["loss_m3"] - st["rain_gross_m3"]) < 1e-6 * P * area, name
            assert abs(st["mass_error_m3"]) < 1e-4 * st["rain_gross_m3"], (name, st)
            h = _res(d, "max")
            assert np.allclose(h[valid], q, atol=6e-4), (name, h[valid].min(), h[valid].max(), q)  # .max: 3 decimals
            inf = _res(d, "infil")
            assert np.allclose(inf[valid], P - q, atol=5e-5), (name, inf[valid].min(), P - q)
            assert inf[~valid].max() == -9999.0
            assert st["losses"]["method"] == "scs"
        finally:
            shutil.rmtree(d, True)


def test_boann_losses_curve_number_grid_per_cell():
    """A curve-number grid: two basins split by a wall, CN 98 in one and CN 60 in the other, each
    keeps its own excess; the grid's no-data cells take the single cn value."""
    need_cpu_build()
    z = np.full((10, 21), 50.0)
    z[:, 10] = 60.0                                     # a wall the rain cannot cross
    cn = np.full(z.shape, 98.0)
    cn[:, 11:] = 60.0
    cn[0, 0] = -9999.0                                  # takes cn 75 below
    for name, run, extra in [e for e in _engines() if e[0] in ("acc", "fv1", "fv2", "fv2h")]:   # NIT's coarse cells would straddle the wall
        d = tempfile.mkdtemp(prefix="loss_grid_" + name + "_")
        try:
            _write_grid(os.path.join(d, "cn.asc"), cn)
            st = run(_deck(d, z, rain=RAIN, sim=int(1.5 * 3600),
                           extra=extra + ("losses scs", "cnfile cn.asc", "cn 75")), backend="cpu")
            inf = _res(d, "infil")
            assert np.allclose(inf[1:, :10], P - _scs_q(P, 98.0), atol=5e-5), (name, inf[1:, :10])
            assert np.allclose(inf[:, 11:], P - _scs_q(P, 60.0), atol=5e-5), (name, inf[:, 11:])
            assert abs(inf[0, 0] - (P - _scs_q(P, 75.0))) < 5e-5, (name, inf[0, 0])
            assert abs(st["mass_error_m3"]) < 1e-4 * st["rain_gross_m3"], (name, st)
            cn_used = np.where(cn > 0, cn, 75.0)
            want = sum(_scs_q(P, c) for c in cn_used.ravel()) * 100.0
            assert abs(st["rain_m3"] - want) < 2e-3 * want, (name, st["rain_m3"], want)
        finally:
            shutil.rmtree(d, True)


def test_boann_losses_green_ampt_closed_box_every_engine():
    """36 mm/h for 1 h on a closed box of sandy loam (Rawls et al. 1983: Ks 10.9 mm/h, psi
    110.1 mm, dtheta 0.3): the soil takes what the Green-Ampt equation lets it, every engine."""
    need_cpu_build()
    z = np.full((10, 14), 50.0)
    valid = np.isfinite(z)
    area = valid.sum() * 100.0
    K, S = 10.9 * losses.MM_PER_H, 0.1101 * 0.3
    i = 36.0 * losses.MM_PER_H
    F = _ga_fine(K, S, i, 3600.0)
    for name, run, extra in _engines():
        d = tempfile.mkdtemp(prefix="loss_ga_" + name + "_")
        try:
            st = run(_deck(d, z, rain=RAIN, sim=int(1.5 * 3600),
                           extra=extra + ("losses greenampt", "ga_ks 10.9", "ga_psi 110.1",
                                          "ga_dtheta 0.3")), backend="cpu")
            lost = st["loss_m3"] / area
            assert abs(lost - F) < 3e-3 * F, (name, lost, F)
            assert abs(st["mass_error_m3"]) < 1e-4 * st["rain_gross_m3"], (name, st)
            assert np.allclose(_res(d, "infil")[valid], lost, atol=5e-5), name
        finally:
            shutil.rmtree(d, True)


def test_boann_losses_slope_runs_off_less_and_balances():
    """The open-edge slope of test_boann_rain with CN 70: less runs off than without losses, the
    lost volume is gross - net, and the balance closes."""
    need_cpu_build()
    for name, run, extra in [e for e in _engines() if e[0] in ("acc", "fv1", "fv2", "fv2h")]:
        d0, d1 = tempfile.mkdtemp(), tempfile.mkdtemp()
        try:
            st0 = run(_deck(d0, _slope(), free="E", extra=extra), backend="cpu")
            st1 = run(_deck(d1, _slope(), free="E", extra=extra + ("losses scs", "cn 70")),
                      backend="cpu")
            assert st1["outflow_m3"] < 0.5 * st0["outflow_m3"], (name, st0, st1)
            assert abs(st1["rain_gross_m3"] - st0["rain_m3"]) < 1e-3 * st0["rain_m3"], name
            assert abs(st1["rain_m3"] + st1["loss_m3"] - st1["rain_gross_m3"]) < 1e-3, name
            tol = 1e-4 if name == "acc" else 1e-3
            assert abs(st1["mass_error_m3"]) < tol * (st1["rain_gross_m3"] + st1["outflow_m3"]), \
                (name, st1)
        finally:
            shutil.rmtree(d0, True)
            shutil.rmtree(d1, True)


def test_boann_losses_off_writes_the_same_files():
    """`losses none` (and losses on a deck with no rain) changes nothing: the result grids are
    byte for byte those of the same deck without the word, on every engine."""
    need_cpu_build()
    for name, run, extra in _engines():
        d0, d1 = tempfile.mkdtemp(), tempfile.mkdtemp()
        try:
            run(_deck(d0, _slope(), free="E", extra=extra), backend="cpu")
            run(_deck(d1, _slope(), free="E", extra=extra + ("losses none",)), backend="cpu")
            for ext in ("max", "maxVc", "inittm", "mass"):
                a = open(os.path.join(d0, "results", "run." + ext), "rb").read()
                b = open(os.path.join(d1, "results", "run." + ext), "rb").read()
                assert a == b, (name, ext)
            assert not os.path.exists(os.path.join(d1, "results", "run.infil"))
        finally:
            shutil.rmtree(d0, True)
            shutil.rmtree(d1, True)


def _subgrid_case(ks, cap=None, frozen=None, h0=None, ny=8, nx=8, side=4, h=0.10):
    """A Losses with run-on on an ny x nx loss grid, grouped into side x side leaves, asked the
    question a quadtree engine asks it at the end of a run. `h` is the water standing on the grid
    when run-on runs (a number, or a grid). Returns (runon_subgrid dict, the capacity
    runon_capacity gave)."""
    lo = losses.Losses(np.ones((ny, nx), bool), 60.0, "greenampt")
    lo.set_greenampt(np.asarray(ks, np.float64), np.full((ny, nx), 100.0),
                     np.full((ny, nx), 0.3), 0.0)
    lo.runon = True
    if frozen is not None:
        lo.set_frozen(frozen, cap, np.inf)              # frozen for the whole run
    lo.set_runon_cells(np.zeros((ny, nx)) if h0 is None else h0)
    yy, xx = np.mgrid[0:ny, 0:nx]
    own = (yy // side) * (nx // side) + (xx // side)
    lo.t0, lo.t1 = 0.0, 60.0
    c = lo.runon_capacity(np.broadcast_to(np.asarray(h, np.float64), (ny, nx)))
    if c is not None:
        lo.book_runon(c)                    # the engine books what it took; runon_subgrid reads it
    return lo.runon_subgrid(own, int(own.max()) + 1), c


def test_boann_losses_runon_subgrid_reads_the_capacity_the_run_actually_used():
    """Boann 14.14.1 (PR #39 review). runon_subgrid tells a quadtree engine whether its
    one-level-per-leaf run-on pour is the conservative closure on this ground, and post_run warns
    when it is not. It must therefore compare the fields runon_capacity really read, and only the
    cells that really soak -- getting either wrong makes it miss a leaf that can understate depth,
    or cry wolf over one that cannot soak at all.

    Under `frozen limited` runon_capacity caps the soak by frozen_cap and reads neither ga_ks nor
    ga_psi x ga_dtheta, so a leaf with uniform soil and a varying frozen_cap has a varying
    capacity and must be counted (it was not, and stayed silent). A leaf that began wholly under
    water takes no run-on whatever its soil, so it must not be counted (it was). Nor may a leaf
    that could have soaked but never saw any water, nor any leaf at all on a run that soaked
    nothing -- on a wide DEM most leaves never flood, and under a soils grid each of those has a
    varying ga_ks, so counting them would bury the leaves that really did soak."""
    yy, xx = np.mgrid[0:8, 0:8]
    low = ((yy % 4) == 0) & ((xx % 4) == 0)             # one cell per 4 x 4 leaf
    # frozen ground: one soil, but only one cell per leaf has any frozen capacity
    sg, c = _subgrid_case(np.full((8, 8), 20.0), cap=np.where(low, 0.5, 0.0), frozen="limited")
    assert sorted(np.unique(np.round(c, 6))) == [0.0, 0.1], np.unique(c)   # room really varies
    assert sg == {"coarse_groups": 4, "varying_groups": 4,
                  "cells_in_varying_groups": 64}, sg
    # the same frozen deck with one frozen_cap everywhere is the conservative closure: silent
    sg, _c = _subgrid_case(np.full((8, 8), 20.0), cap=np.full((8, 8), 0.5), frozen="limited")
    assert sg == {"coarse_groups": 4, "varying_groups": 0, "cells_in_varying_groups": 0}, sg
    # ... and a varying ga_ks does not raise it, because frozen ground never reads ga_ks
    sg, _c = _subgrid_case(np.where(low, 400.0, 1e-4), cap=np.full((8, 8), 0.5), frozen="limited")
    assert sg["varying_groups"] == 0, sg
    # unfrozen, varying ga_ks: every leaf counted
    sg, _c = _subgrid_case(np.where(low, 400.0, 1e-4))
    assert sg == {"coarse_groups": 4, "varying_groups": 4,
                  "cells_in_varying_groups": 64}, sg
    # leaf 0 starts wholly under water: it soaks nothing, so it is left out of both counts
    h0 = np.zeros((8, 8))
    h0[0:4, 0:4] = 2.0
    sg, c = _subgrid_case(np.where(low, 400.0, 1e-4), h0=h0)
    assert float(c[0:4, 0:4].max()) == 0.0                      # really soaks nothing
    assert sg == {"coarse_groups": 3, "varying_groups": 3,
                  "cells_in_varying_groups": 48}, sg
    # a leaf only PARTLY wet at the start is counted: the cells that stayed wet hold poured water
    # they cannot soak, so the leaf's room is not one number
    h0 = np.zeros((8, 8))
    h0[0, 0:4] = 2.0
    sg, _c = _subgrid_case(np.full((8, 8), 20.0), h0=h0)        # one uniform soil
    assert sg == {"coarse_groups": 4, "varying_groups": 1,
                  "cells_in_varying_groups": 16}, sg
    # all cells dry, one soil: the conservative closure, and silent
    sg, _c = _subgrid_case(np.full((8, 8), 20.0))
    assert sg == {"coarse_groups": 4, "varying_groups": 0, "cells_in_varying_groups": 0}, sg
    # a leaf whose cells COULD soak but that never saw water is not counted
    h = np.zeros((8, 8))
    h[0:4, 0:4] = 0.10                                  # water reaches leaf 0 only
    sg, _c = _subgrid_case(np.where(low, 400.0, 1e-4), h=h)
    assert sg == {"coarse_groups": 1, "varying_groups": 1,
                  "cells_in_varying_groups": 16}, sg
    # ... and with no water anywhere, nothing is counted at all
    sg, _c = _subgrid_case(np.where(low, 400.0, 1e-4), h=0.0)
    assert sg == {"coarse_groups": 0, "varying_groups": 0, "cells_in_varying_groups": 0}, sg
    # `frozen restricted` soaks nothing ever (runon_capacity returns None every interval), so no
    # field was read and no leaf may be flagged, varying ga_ks or not
    sg, c = _subgrid_case(np.where(low, 400.0, 1e-4), frozen="restricted")
    assert c is None, c
    assert sg == {"coarse_groups": 0, "varying_groups": 0, "cells_in_varying_groups": 0}, sg
    # run-on off: nothing to report at all
    lo = losses.Losses(np.ones((8, 8), bool), 60.0, "greenampt")
    lo.set_greenampt(np.full((8, 8), 20.0), np.full((8, 8), 100.0), np.full((8, 8), 0.3), 0.0)
    assert lo.runon_subgrid(np.zeros((8, 8), int), 1) is None


def test_boann_losses_runon_subgrid_counts_uneven_snow_as_uneven_ground():
    """Boann 14.14.1 (PR #39 review). Snow is a deck grid (swefile) that changes how much of an
    interval's water a cell's ground has already taken, and so the room run-on finds there -- on
    the frozen branch through Ffz, on the Green-Ampt branch through F. A leaf of one soil under
    one frozen_cap but UNEVEN snow therefore has uneven room from the first interval on, and the
    pour can land its column on the bare, roomy cells. runon_subgrid must count it (it did not).

    Unlike F's own drift this is not run-on feeding back on itself: run-on never adds to the snow,
    so the unevenness is the deck's, not the scheme's, and it can push the pour the dangerous way.
    (self.swe is spent down as the snow melts, so the comparison is against the deck's own grid,
    self.swe0.)"""
    mm = 0.001
    ny = nx = 4                                      # one 4 x 4 coarse leaf
    own = np.zeros((ny, nx), np.int64)

    def frozen_case(swe):
        lo = losses.Losses(np.ones((ny, nx), bool), 3600.0, "greenampt")
        lo.set_greenampt(np.full((ny, nx), 10.0 * mm / 3600.0), np.full((ny, nx), 100.0 * mm),
                         np.full((ny, nx), 0.3), 0.0)
        lo.runon = True
        lo.set_frozen("limited", np.full((ny, nx), 20.0 * mm), np.inf)   # one cap, frozen all run
        lo.set_snow((np.array([0.0, 3600.0]), np.array([30.0, 30.0]) * mm / 3600.0), swe)
        lo.set_runon_cells(np.zeros((ny, nx)))
        lo.plan(0.0, 3600.0)
        lo.commit(32.0 * mm)                          # a frozen hour of melt and rain
        lo.t0, lo.t1 = 0.0, 3600.0
        c = lo.runon_capacity(np.full((ny, nx), 10.0 * mm))
        if c is not None:
            lo.book_runon(c)
        return lo.runon_subgrid(own, 1), c

    # snow on the top half only: the bare cells keep their room, the snowed ones spent it
    sg, c = frozen_case(np.where(np.arange(ny)[:, None] < 2, 50.0 * mm, 0.0) * np.ones((1, nx)))
    assert sorted(np.unique(np.round(c / mm, 6))) == [0.0, 10.0], np.unique(c)
    assert sg == {"coarse_groups": 1, "varying_groups": 1,
                  "cells_in_varying_groups": 16}, sg
    # one snow depth everywhere, room left over: it soaks, and Boann keeps quiet
    sg, c = frozen_case(np.zeros((ny, nx)))
    assert float(c.min()) > 0.0, c
    assert sg == {"coarse_groups": 1, "varying_groups": 0, "cells_in_varying_groups": 0}, sg
    # a melt series with no swefile is unlimited snow everywhere: still one ground, and here the
    # melt spends the whole frozen cap, so nothing soaks and nothing is counted
    sg, c = frozen_case(None)
    assert c is None or float(c.max()) == 0.0
    assert sg == {"coarse_groups": 0, "varying_groups": 0, "cells_in_varying_groups": 0}, sg


def test_boann_losses_runon_subgrid_judges_each_leaf_on_the_room_it_actually_met():
    """Boann 14.14.1 (PR #39 review). Frozen ground and thawed ground set a cell's run-on room by
    different fields, and a run with `frozen_until` is frozen for part of it and thawed for the
    rest. Which room a leaf met is therefore a property of WHEN it ponded, not of the run: a leaf
    that only ponded after the thaw never saw frozen_cap and must not be judged on a varying
    frozen_capfile, nor a frozen-only leaf on a varying ga_ksfile. runon_subgrid used to keep one
    run-wide record, so one frozen interval anywhere made every leaf answer for frozen_cap."""
    mm = 0.001
    ny, nx, side = 4, 8, 4                           # two 4 x 4 leaves, side by side
    yy, xx = np.mgrid[0:ny, 0:nx]
    own = (xx // side).astype(np.int64)

    def run(cap, ks, before, after):
        lo = losses.Losses(np.ones((ny, nx), bool), 60.0, "greenampt")
        lo.set_greenampt(ks, np.full((ny, nx), 100.0 * mm), np.full((ny, nx), 0.3), 0.0)
        lo.runon = True
        lo.set_frozen("limited", cap, 1800.0)        # frozen until t = 1800 s, then thawed
        lo.set_runon_cells(np.zeros((ny, nx)))
        for t0, t1, wet in ((0.0, 60.0, before), (3600.0, 3660.0, after)):
            lo.t0, lo.t1 = t0, t1
            h = np.zeros((ny, nx))
            h[:, wet] = 10.0 * mm
            c = lo.runon_capacity(h)
            if c is not None:
                lo.book_runon(c)
        return lo.runon_subgrid(own, 2)

    one_k = np.full((ny, nx), 20.0 * mm / 3600.0)
    vary_k = np.where((yy % 2) == 0, 400.0, 0.1) * mm / 3600.0
    one_cap = np.full((ny, nx), 50.0 * mm)
    vary_cap = np.where((yy % 2) == 0, 50.0 * mm, 1.0 * mm)
    lo_0, hi_1 = slice(0, side), slice(side, 2 * side)   # leaf 0 ponds frozen, leaf 1 thawed

    # a varying frozen_capfile answers for the frozen-only leaf alone
    assert run(vary_cap, one_k, lo_0, hi_1) == {
        "coarse_groups": 2, "varying_groups": 1, "cells_in_varying_groups": 16}
    # ... and a varying ga_ksfile for the thawed-only leaf alone
    assert run(one_cap, vary_k, lo_0, hi_1) == {
        "coarse_groups": 2, "varying_groups": 1, "cells_in_varying_groups": 16}
    # one cap and one soil: both leaves soaked, neither is flagged
    assert run(one_cap, one_k, lo_0, hi_1) == {
        "coarse_groups": 2, "varying_groups": 0, "cells_in_varying_groups": 0}
    # a leaf that ponds on BOTH sides of the thaw answers for both fields
    assert run(vary_cap, one_k, lo_0, lo_0)["varying_groups"] == 1
    assert run(one_cap, vary_k, lo_0, lo_0)["varying_groups"] == 1


def test_boann_losses_refuses_a_bad_deck():
    need_cpu_build()
    z = np.full((6, 6), 50.0)
    for extra, msg in ((("losses",), "needs a method"), (("losses horton",), "scs, greenampt or none"),
                       (("losses scs",), "cn or cnfile"),
                       (("losses greenampt", "ga_ks 1"), "ga_psi")):
        d = tempfile.mkdtemp()
        try:
            try:
                mfe.run_par(_deck(d, z, rain=RAIN, sim=600, extra=extra), backend="cpu")
            except mfe.EngineError as e:
                assert msg in str(e), (extra, e)
            else:
                raise AssertionError("ran with {}".format(extra))
        finally:
            shutil.rmtree(d, True)


def test_boann_losses_restart_resumes_bit_for_bit():
    """A rain run with losses resumed from its restart file writes the same files as the
    uninterrupted run (the losses' per-cell state is in the restart file), ACC, FV1 and NIT."""
    need_cpu_build()
    from boann.hydro import cli
    from boann.hydro.cases import valley_deck
    from test_boann_rain import _write_rain
    tmp = tempfile.mkdtemp(prefix="boann_loss_restart_")
    try:
        for solver, ex in (("acc", ()), ("fv", ()), ("nit", ("subgrid 2",))):
            ex = list(ex) + ["rainfall run.rain", "losses greenampt", "ga_ks 3.4", "ga_psi 88.9",
                             "ga_dtheta 0.3", "lossint 90"]
            a = valley_deck(os.path.join(tmp, solver, "A"), sim_s=5400.0, extra=ex)
            b = valley_deck(os.path.join(tmp, solver, "B"), sim_s=5400.0,
                            extra=ex + ["restartint 2000"])
            for par in (a, b):
                _write_rain(os.path.join(os.path.dirname(par), "run.rain"),
                            ((30.0, 0.0), (30.0, 1.0), (0.0, 1.01), (0.0, 2.0)))
            cli.run(a, solver=solver, backend="cpu", quiet=True, products="none")
            cli.run(b, solver=solver, backend="cpu", quiet=True, products="none")
            ra = os.path.join(tmp, solver, "A", "results")
            rb = os.path.join(tmp, solver, "B", "results")
            assert not _compare(ra, rb), (solver, _compare(ra, rb))
            keep = os.path.join(tmp, solver, "ck.npz")
            shutil.copy(os.path.join(rb, "run.restart.npz"), keep)
            for n in os.listdir(rb):
                if n.startswith("run.max") or n == "run.infil":
                    os.remove(os.path.join(rb, n))
            cli.run(b, solver=solver, backend="cpu", quiet=True, products="none",
                    restart_from=keep)
            diff = _compare(ra, rb)
            assert not diff, (solver, "resumed run differs", diff)
            assert os.path.isfile(os.path.join(rb, "run.infil")), solver
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_losses_toml_table_writes_the_deck_words():
    from boann.hydro import tomldeck
    d = tempfile.mkdtemp()
    try:
        case = os.path.join(d, "case.toml")
        with open(case, "w") as f:
            f.write('[domain]\ndem = "dem.asc"\n[time]\nsim_time = 3600\n'
                    '[sources]\nrain = "storm.rain"\n'
                    '[losses]\nmethod = "greenampt"\ninterval = 30\nks_file = "ks.asc"\n'
                    'psi = 110.1\ndtheta = 0.3\nf0 = 1.5\n')
        lines = tomldeck.read_case(case)[0]
        text = "\n".join("{} {}".format(k, v) for k, v in lines)
        for word in ("losses greenampt", "lossint 30", "ga_psi 110.1", "ga_dtheta 0.3",
                     "ga_f0 1.5"):
            assert word in text, (word, text)
        assert "ga_ksfile" in text and "ks.asc" in text, text
    finally:
        shutil.rmtree(d, True)


def test_boann_losses_prep_grids_from_land_cover_and_soils():
    """`boann losses cn` maps NLCD classes and soil groups through TR-55's table (dual groups take
    D unless drained); `boann losses greenampt` maps texture classes through Rawls et al. (1983)."""
    from boann.hydro import losses_prep as lp
    cn = lp.curve_numbers(np.array([[82, 41, 11], [21, np.nan, 24]]),
                          np.array([[2, 4, 1], [7, 3, 3]]))
    assert cn[0, 0] == 78 and cn[0, 1] == 77 and cn[0, 2] == 100, cn
    assert cn[1, 0] == 80 and np.isnan(cn[1, 1]) and cn[1, 2] == 94, cn
    assert lp.curve_numbers(np.array([[21]]), np.array([[7]]), drained=True)[0, 0] == 74
    ks, psi, dth = lp.green_ampt(np.array([[3, 4, 0]]), saturation=0.5)
    assert abs(ks[0, 0] - 10.9) < 1e-9 and abs(psi[0, 0] - 110.1) < 1e-9
    assert abs(dth[0, 0] - 0.412 * 0.5) < 1e-12 and abs(ks[0, 1] - 3.4) < 1e-9
    assert np.isnan(ks[0, 2])


def test_boann_losses_gpu_matches_cpu_build():
    """ACC, FV1 and NIT with curve-number losses on the Metal GPU (float32) match their CPU
    builds. Runs only on a Mac with a Metal GPU (the metal-engine CI job)."""
    need_metal()
    need_cpu_build()
    for name, run, extra in _engines():
        d = tempfile.mkdtemp()
        try:
            ex = extra + ("losses scs", "cn 75")
            sa = run(_deck(os.path.join(d, "a"), _slope(), free="E", extra=ex), backend="cpu")
            sb = run(_deck(os.path.join(d, "b"), _slope(), free="E", extra=ex), backend="metal")
            assert sb["backend"] == "metal", (name, sb["backend"])
            assert abs(sa["loss_m3"] - sb["loss_m3"]) < 1e-3 * sa["loss_m3"], (name, sa, sb)
            assert abs(sa["rain_m3"] - sb["rain_m3"]) < 1e-3 * sa["rain_m3"], (name, sa, sb)
            dmax = np.abs(_res(os.path.join(d, "a"), "max") - _res(os.path.join(d, "b"), "max"))
            assert dmax.max() < 0.005, (name, dmax.max())
        finally:
            shutil.rmtree(d, True)
