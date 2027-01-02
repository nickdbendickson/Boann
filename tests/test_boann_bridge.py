"""Boann bridges (DamSafety_Core/boann/hydro/bridge.py + the bridge faces in kernels_acc9.metal,
kernels_nit.metal and kernels_fv.metal):
the bridge file reader and its defaults (deck top from the DEM, low chord = deck top - 1.0 m marked
assumed), the faces a deck line crosses closing the opening, and the B1 channel (200 x 20 m, 3
piers) at low flow (pier form loss), pressure flow (sluice through the opening) and deck
overtopping (opening plus deck weir) against the face rules' own equations, a pool at rest under
a bridge staying still, a deck with an empty bridge file running exactly as one with none, and
the engines that do not run bridges yet refusing the file. NIT (10.11.0) runs the same rules on its
coarse faces and must match ACC on B1; FV1 (10.11.0) caps the HLLC mass flux and puts the pier drag
on the face's two cells, so it is held to the rules' own equations."""

import glob
import math
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import bridge as br
from boann.hydro import culvert_cases as cc
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_fv as ef
from boann.hydro import engine_nit as en
from boann.hydro import bc9
from boann.hydro.cases import read_asc
from common import kernel_source, need_cpu_build

G = 9.80665


def _quiet(*_a, **_k):
    pass


def _run_dg2(par, **kw):
    return ef.run_par(par, order=3, **kw)


def _run_fv2(par, **kw):
    return ef.run_par(par, order=2, **kw)


def _run_fv2h(par, **kw):
    return ef.run_par(par, order=2, one_stage=True, **kw)


def _b1(q, tail, rules="full", bridge=True, dx=2.0, backend="cpu", sim=2400.0, engine="acc",
        r=1, span=None, at=None, **kw):
    """(upstream depth, downstream depth, stats) next to the bridge at the run's end: the cells
    within `span` m of the deck line (default one model cell: dx, or dx r on NIT), or with `at`
    the cells whose centres are nearest `at` m upstream and downstream of it."""
    d = tempfile.mkdtemp(prefix="b1_")
    try:
        extra = ["bridge_rules " + rules] + (["subgrid {}".format(r)] if engine == "nit" else [])
        par = cc.b1_channel(d, dx=dx, q=q, tail=tail, sim=sim, bridge=bridge, extra=extra, **kw)
        run = {"acc": e9.run_par, "nit": en.run_par, "fv1": ef.run_par, "fv2": _run_fv2, "fv2h": _run_fv2h,
               "dg2": _run_dg2}[engine]
        s = run(par, backend=backend, log=_quiet)
        h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
        xc = (np.arange(h.shape[1]) + 0.5) * dx
        w = span if span is not None else dx * (r if engine == "nit" else 1)
        if at is not None:
            return (float(h[:, np.argmin(np.abs(xc - 100.0 + at))].mean()),
                    float(h[:, np.argmin(np.abs(xc - 100.0 - at))].mean()), s)
        up = float(h[:, (xc < 100.0) & (xc > 100.0 - w - 1e-9)].mean())
        dn = float(h[:, (xc > 100.0) & (xc < 100.0 + w + 1e-9)].mean())
        return up, dn, s
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _solve_up(q, ed, zlow=3.0, ztop=4.0, beta=0.15):
    """upstream level the full rules need to pass q per metre with downstream level ed (bed 0:
    the approach velocity head is (q / level)^2 / 2g)"""
    lo, hi = max(ed, zlow), 30.0
    for _ in range(80):
        m = 0.5 * (lo + hi)
        c = br.cap(m + br.approach_head(q, m), ed, 0.0, zlow, ztop, beta, 0.5, 0.8, 1.6, 0.5)
        lo, hi = (m, hi) if c < q else (lo, m)
    return 0.5 * (lo + hi)


def test_boann_bridge_file_defaults_and_assumed_low_chord():
    """No deck_top: the road crest at the approaches from the DEM; no low_chord: deck top - 1.0 m,
    marked assumed; a given low chord is not marked."""
    d = tempfile.mkdtemp(prefix="brf_")
    try:
        path = os.path.join(d, "b.bridge")
        with open(path, "w") as f:
            f.write("# test\nb1 10 -1 10 21 piers=2\nb2 30 -1 30 21 deck_top=7 low_chord=5.5\n")
        bs = br.read_bridges(path)
        assert [b.name for b in bs] == ["b1", "b2"]
        assert bs[0].low_chord_assumed and bs[0].deck_top_from_dem
        assert not bs[1].low_chord_assumed and not bs[1].deck_top_from_dem
        nx, ny, dx = 40, 20, 1.0
        z = np.zeros((ny, nx))
        z[:, :2] = 6.0                     # no road: ends read the channel; both rows hold a bank
        z[0, :] = 6.5
        z[-1, :] = 6.2
        g = bc9.Grid(nx, ny, dx, 0.0, 0.0, np.ones((ny, nx), bool))
        pb = br.Placed(bs[0], g, z)
        assert abs(pb.deck_top - 6.2) < 1e-9, pb.deck_top        # the lower approach
        assert abs(pb.low_chord - 5.2) < 1e-9, pb.low_chord
        s = br.summary([pb], br.Settings())
        assert s[0]["low_chord_assumed"] is True
        for bad in ("b 0 0 0 0", "b 0 0 5 0 piers=x", "b 0 0 5 0 colour=red",
                    "b 0 0 5 0 deck_top=3 low_chord=4"):
            with open(path, "w") as f:
                f.write(bad + "\n")
            try:
                br.read_bridges(path)
            except br.BridgeError:
                continue
            raise AssertionError("accepted: " + bad)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_bridge_faces_close_the_opening():
    """For straight and slanted deck lines, every 4-connected path of cells from one side of the
    line to the other within its span crosses a flagged face."""
    nx, ny, dx = 30, 30, 1.0
    g = bc9.Grid(nx, ny, dx, 0.0, 0.0, np.ones((ny, nx), bool))
    for (x1, y1, x2, y2) in ((15, 2, 15, 28), (3, 10, 27, 10), (4, 4, 26, 26), (5, 25, 25, 12),
                             (7.3, 3.1, 21.9, 26.4)):
        b = br.Bridge("t", x1, y1, x2, y2, deck_top=5)
        faces = br.bridge_faces(b, g)
        cut = set()
        for ax, f, L, R in faces:
            cut.add((min(L, R), max(L, R)))
        L = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / L, (y2 - y1) / L

        def side(c):
            j, i = divmod(c, nx)
            return (g.x_centre(i) - x1) * uy - (g.y_centre(j) - y1) * ux

        def along(c):
            j, i = divmod(c, nx)
            return (g.x_centre(i) - x1) * ux + (g.y_centre(j) - y1) * uy

        for c in range(nx * ny):
            j, i = divmod(c, nx)
            for n in ((c + 1) if i + 1 < nx else None, (c + nx) if j + 1 < ny else None):
                if n is None:
                    continue
                crosses = (side(c) > 0) != (side(n) > 0)
                inside = 0.5 * dx < along(c) < L - 0.5 * dx and 0.5 * dx < along(n) < L - 0.5 * dx
                if crosses and inside:
                    assert (min(c, n), max(c, n)) in cut, ((x1, y1, x2, y2), c, n)
        # the opening the piers share: about the line's length
        pb = br.Placed(b, g, np.zeros((ny, nx)))
        assert abs(pb.opening - L) <= 2.0 * dx, (pb.opening, L)


def test_boann_bridge_low_flow_pier_loss():
    """80 m3/s at 2 m tailwater (below the 3 m low chord): the extra drop across the bridge over
    the open cut is the pier form loss Cd beta V^2 / 2g (Cd 1.2, beta 3 / 20), within 3 mm, and
    the full rules leave it alone."""
    need_cpu_build()
    up0, dn0, _ = _b1(80.0, 2.0, bridge=False)
    up1, dn1, s1 = _b1(80.0, 2.0, rules="drag")
    up2, dn2, _ = _b1(80.0, 2.0, rules="full")
    v = 4.0 / up1
    want = 1.2 * 0.15 * v * v / (2.0 * G)
    got = (up1 - dn1) - (up0 - dn0)
    assert abs(got - want) < 0.003, (got, want)
    assert abs(up2 - up1) < 1e-6, (up1, up2)
    assert abs(s1["mass_error_m3"]) < 1e-3, s1["mass_error_m3"]
    b = s1["bridges"][0]
    assert b["faces"] == 10 and abs(b["pier_share"] - 0.15) < 1e-9, b


def test_boann_bridge_pressure_and_overtopping_follow_the_cap():
    """160 m3/s at 2.5 m tailwater fills the opening (pressure flow, free outlet), 280 m3/s at 3.5 m
    tops the 4 m deck (orifice + weir): the upstream level is the one the sluice / orifice + deck
    weir rules (on the upstream energy level) need for the flow at the downstream level, within
    2 cm, at 2 and 4 m cells. (Tailwater above critical depth: at 280 m3/s and 2.5 m the outflow
    is supercritical and the jump below the deck never settles.)"""
    need_cpu_build()
    for dx in (2.0, 4.0):
        for q, tail in ((160.0, 2.5), (280.0, 3.5)):
            up, dn, s = _b1(q, tail, rules="full", dx=dx)
            want = _solve_up(q / 20.0, dn)
            assert abs(up - want) < 0.02, (dx, q, up, want)
            assert up > 3.0, up
            assert abs(s["mass_error_m3"]) < 1e-3, s["mass_error_m3"]
    up, _, _ = _b1(280.0, 3.5, rules="full")
    assert up > 4.0, up                          # the deck is overtopped


def test_boann_bridge_pool_at_rest_stays_still():
    """A still pool over the deck (5 m deep, no inflow) under the full rules: nothing moves."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="b1r_")
    try:
        par = cc.b1_channel(d, dx=2.0, q=0.0, tail=5.0, sim=600.0)
        e9.run_par(par, backend="cpu", log=_quiet)
        h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
        assert np.abs(h - 5.0).max() < 1e-6, np.abs(h - 5.0).max()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_bridge_float32_build_matches():
    """The float32 build (the GPU's arithmetic) holds the pressure-flow pool within 1 cm."""
    need_cpu_build()
    up64, _, _ = _b1(160.0, 2.5, backend="cpu")
    up32, _, _ = _b1(160.0, 2.5, backend="cpu32")
    assert abs(up64 - up32) < 0.01, (up64, up32)


def test_boann_bridge_empty_file_changes_nothing():
    """A deck with an empty bridge file writes the same files as one with none."""
    need_cpu_build()
    d0, d1 = tempfile.mkdtemp(prefix="b0_"), tempfile.mkdtemp(prefix="b1e_")
    try:
        p0 = cc.b1_channel(d0, dx=4.0, q=80.0, tail=2.0, sim=300.0, bridge=False)
        p1 = cc.b1_channel(d1, dx=4.0, q=80.0, tail=2.0, sim=300.0, bridge=False)
        with open(os.path.join(d1, "run.bridge"), "w") as f:
            f.write("# no bridges\n")
        with open(p1, "a") as f:
            f.write("bridgefile run.bridge\n")
        e9.run_par(p0, backend="cpu", log=_quiet)
        e9.run_par(p1, backend="cpu", log=_quiet)
        for ext in (".max", ".maxVc", ".mass"):
            a = open(os.path.join(d0, "res", "run" + ext), "rb").read()
            b = open(os.path.join(d1, "res", "run" + ext), "rb").read()
            assert a == b, ext
    finally:
        shutil.rmtree(d0, ignore_errors=True)
        shutil.rmtree(d1, ignore_errors=True)



def test_boann_bridge_nit_matches_acc():
    """NIT runs ACC's bridge rules on its coarse faces: on B1 (low flow with the pier drag,
    pressure flow, overtopping) the upstream depth at 2 m cells (r 1) and 4 m coarse cells (r 2)
    is ACC's within 5 mm, with the same faces (10 at r 1, 5 at r 2) and the same pier share."""
    need_cpu_build()
    for q, tail, rules in ((80.0, 2.0, "drag"), (160.0, 2.5, "full"), (280.0, 3.5, "full")):
        ua, _, sa = _b1(q, tail, rules=rules)
        for r in (1, 2):
            un, _, sn = _b1(q, tail, rules=rules, engine="nit", r=r, span=2.0)
            assert abs(un - ua) < 0.005, (q, r, un, ua)
            b = sn["bridges"][0]
            assert b["faces"] == 10 // r and abs(b["pier_share"] - 0.15) < 1e-9, b
            vol = q * 2400.0
            assert abs(sn["mass_error_m3"]) < 1e-6 * vol, (q, r, sn["mass_error_m3"])


def test_boann_bridge_fv1_follows_the_rules():
    """FV1 on B1. Low flow: the pier drag takes the energy Cd beta V^2 / 2g across the bridge
    (the surface drop between 15 m either side, less the open channel's, times 1 - Fr^2), within
    3 mm, at 2 and 4 m cells (1 m: the same, left out for time). Pressure flow and overtopping: the cell next to the deck stands at
    the level the sluice / orifice + deck weir rules need for the flow at the downstream cell's
    level, within 3 cm (FV1's approach velocity is the cell's own, not q / h), at 2 and 4 m cells."""
    need_cpu_build()
    for dx in (2.0, 4.0):
        u1, d1, s1 = _b1(80.0, 2.0, rules="drag", engine="fv1", dx=dx, at=15.0)
        u0, d0, _ = _b1(80.0, 2.0, bridge=False, engine="fv1", dx=dx, at=15.0)
        v = 4.0 / u1
        fr2 = v * v / (G * u1)
        got = ((u1 - d1) - (u0 - d0)) * (1.0 - fr2)
        want = 1.2 * 0.15 * v * v / (2.0 * G)
        assert abs(got - want) < 0.003, (dx, got, want)
    for dx in (2.0, 4.0):
        for q, tail in ((160.0, 2.5), (280.0, 3.5)):
            up, dn, s = _b1(q, tail, rules="full", engine="fv1", dx=dx)
            want = _solve_up(q / 20.0, dn)
            assert abs(up - want) < 0.03, (dx, q, up, want)      # FV1: the cell's own velocity
            assert abs(s["mass_error_m3"]) < 1e-5 * q * 2400.0, s["mass_error_m3"]


def test_boann_bridge_dg2_follows_the_rules():
    """DG2 (Boann 14.1.0) runs FV1's bridge rules on its faces. Low flow: the pier drag takes the
    energy Cd beta V^2 / 2g across the bridge (as the FV1 test measures it) within 3 mm at 2 and
    4 m cells. Pressure flow and overtopping at 2 m cells: the cell next to the deck stands at the
    level the rules need for the flow at the downstream cell's level, within 3 cm."""
    need_cpu_build()
    for dx in (2.0, 4.0):
        u1, d1, s1 = _b1(80.0, 2.0, rules="drag", engine="dg2", dx=dx, at=15.0)
        u0, d0, _ = _b1(80.0, 2.0, bridge=False, engine="dg2", dx=dx, at=15.0)
        v = 4.0 / u1
        fr2 = v * v / (G * u1)
        got = ((u1 - d1) - (u0 - d0)) * (1.0 - fr2)
        want = 1.2 * 0.15 * v * v / (2.0 * G)
        assert abs(got - want) < 0.003, (dx, got, want)
        assert abs(s1["mass_error_m3"]) < 1e-5 * 80.0 * 2400.0, s1["mass_error_m3"]
    for q, tail in ((160.0, 2.5), (280.0, 3.5)):
        up, dn, s = _b1(q, tail, rules="full", engine="dg2", dx=2.0)
        want = _solve_up(q / 20.0, dn)
        assert abs(up - want) < 0.03, (q, up, want)
        # float32 rounding: DG2's error on this deck is the same with and without the bridge
        assert abs(s["mass_error_m3"]) < 2e-5 * q * 2400.0, s["mass_error_m3"]


def test_boann_bridge_fv2_follows_the_rules():
    """FV2 (Boann 14.10.0) runs FV1's bridge rules on its faces (the cap on the cell averages, the
    pier drag on each stage). Low flow: the pier drag takes the energy Cd beta V^2 / 2g across the
    bridge (as the FV1 test measures it) within 3 mm at 2 and 4 m cells. Pressure flow and
    overtopping at 2 m cells: the cell next to the deck stands at the level the rules need for the
    flow at the downstream cell's level, within 3 cm; mass as FV1's."""
    need_cpu_build()
    for dx in (2.0, 4.0):
        u1, d1, s1 = _b1(80.0, 2.0, rules="drag", engine="fv2", dx=dx, at=15.0)
        u0, d0, _ = _b1(80.0, 2.0, bridge=False, engine="fv2", dx=dx, at=15.0)
        v = 4.0 / u1
        fr2 = v * v / (G * u1)
        got = ((u1 - d1) - (u0 - d0)) * (1.0 - fr2)
        want = 1.2 * 0.15 * v * v / (2.0 * G)
        assert abs(got - want) < 0.003, (dx, got, want)
        assert abs(s1["mass_error_m3"]) < 1e-5 * 80.0 * 2400.0, s1["mass_error_m3"]
    for q, tail in ((160.0, 2.5), (280.0, 3.5)):
        up, dn, s = _b1(q, tail, rules="full", engine="fv2", dx=2.0)
        want = _solve_up(q / 20.0, dn)
        assert abs(up - want) < 0.03, (q, up, want)
        assert abs(s["mass_error_m3"]) < 1e-5 * q * 2400.0, s["mass_error_m3"]






def test_boann_bridge_nit_and_fv1_pool_at_rest_and_empty_file():
    """NIT (float64 and float32), FV1, FV2 and DG2: a still pool over the deck stays still under the
    full rules, and an empty bridge file writes the same files as none."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="b1rn_")
    try:
        for name, run in (("nit", lambda p: en.run_par(p, backend="cpu", log=_quiet)),
                          ("nit32", lambda p: en.run_par(p, backend="cpu", precision="f32",
                                                         log=_quiet)),
                          ("fv1", lambda p: ef.run_par(p, backend="cpu", log=_quiet)),
                          ("fv2", lambda p: _run_fv2(p, backend="cpu", log=_quiet)),
                          ("fv2h", lambda p: _run_fv2h(p, backend="cpu", log=_quiet)),
                          ("dg2", lambda p: _run_dg2(p, backend="cpu", log=_quiet))):
            f = os.path.join(d, name)
            par = cc.b1_channel(f, dx=2.0, q=0.0, tail=5.0, sim=600.0)
            run(par)
            h = read_asc(sorted(glob.glob(os.path.join(f, "res", "run-*.wd")))[-1])
            assert np.abs(h - 5.0).max() < 1e-5, (name, np.abs(h - 5.0).max())
            f0, f1 = os.path.join(d, name + "0"), os.path.join(d, name + "1")
            p0 = cc.b1_channel(f0, dx=4.0, q=80.0, tail=2.0, sim=300.0, bridge=False)
            p1 = cc.b1_channel(f1, dx=4.0, q=80.0, tail=2.0, sim=300.0, bridge=False)
            with open(os.path.join(f1, "run.bridge"), "w") as fh:
                fh.write("# no bridges\n")
            with open(p1, "a") as fh:
                fh.write("bridgefile run.bridge\n")
            run(p0)
            run(p1)
            for ext in (".max", ".maxVc", ".mass"):
                a = open(os.path.join(f0, "res", "run" + ext), "rb").read()
                b = open(os.path.join(f1, "res", "run" + ext), "rb").read()
                assert a == b, (name, ext)
    finally:
        shutil.rmtree(d, ignore_errors=True)


# HEC-RAS 6.6 1D steady, B1 with Boann's coefficients (tools/validation/bridge_hecras, plan p02:
# momentum + pressure/weir, sluice Cd 0.5, orifice Cd 0.8, weir C 1.6): water level 2 m upstream
# of the deck (x 98)
_HEC_B1 = {(160.0, 2.5): 3.1867, (200.0, 2.5): 4.0934, (160.0, 3.5): 4.0878}


def test_boann_bridge_pressure_flow_matches_hecras():
    """B1 in pressure flow (free outlet 160 and 200 m3/s at 2.5 m; submerged outlet with the
    energy just over the deck, 160 m3/s at 3.5 m): the level 2 m upstream of the deck is HEC-RAS
    6.6's (same coefficients) within 2 cm on ACC and NIT. FV1 within 5 cm on the free-outlet
    cases (its downstream cell sits in the jet under the deck, so the submerged case is left to
    the kit's report)."""
    need_cpu_build()
    for (q, tail), want in _HEC_B1.items():
        for engine in ("acc", "nit", "fv1"):
            if engine == "fv1" and tail > 3.0:
                continue
            d = tempfile.mkdtemp(prefix="b1h_")
            try:
                extra = ["bridge_rules full"] + (["subgrid 1"] if engine == "nit" else [])
                par = cc.b1_channel(d, dx=2.0, q=q, tail=tail, sim=2400.0, extra=extra)
                run = {"acc": e9.run_par, "nit": en.run_par, "fv1": ef.run_par}[engine]
                run(par, backend="cpu", log=_quiet)
                h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
                prof = h.mean(axis=0)
                xc = (np.arange(prof.size) + 0.5) * 2.0
                got = float(np.interp(98.0, xc, prof))
                tol = 0.05 if engine == "fv1" else 0.02
                assert abs(got - want) < tol, (engine, q, tail, got, want)
            finally:
                shutil.rmtree(d, ignore_errors=True)


def _turned(engine, deg, q, tail, bridge="", extra=(), sim=900.0, dx=2.0):
    """Depth 20-40 m upstream of x = 100 m in B1's channel (20 m wide, closed sides, n 0.02) turned
    `deg` to the grid, the east end held at `tail`; bridge: the bridge's key=value words."""
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    nx, ny = int(round((200.0 * c + 20.0) / dx)), int(round((200.0 * s + 60.0) / dx))
    j, i = np.mgrid[0:ny, 0:nx]
    x, y = (i + 0.5) * dx, (ny - j - 0.5) * dx
    # 30.5: an opening of 20 m at 4 degrees (ten faces) and of 19.8 m at 45 (fourteen)
    x0, y0 = nx * dx - 200.0 * c, 30.5 if deg else 30.0
    along, off = (x - x0) * c + (y - y0) * s, (y - y0) * c - (x - x0) * s
    chan = (np.abs(off) <= 10.0) & (along >= 0.0)
    inn = chan & (along < 8.0)
    d = tempfile.mkdtemp(prefix="b1t_")
    try:
        cc._asc(os.path.join(d, "dem.asc"), np.where(chan, 0.0, 30.0), dx)
        cc._asc(os.path.join(d, "start.asc"), np.where(chan, tail, 0.0), dx)
        cc._write(d, "run.bci", "".join("P {} {} QVAR inflow\n".format(a, b)
                                        for a, b in zip(x[inn], y[inn]))
                  + "E 0 {} HFIX {}\n".format(ny * dx, tail))
        cc._write(d, "run.bdy", "t\ninflow\n2 seconds\n{0} 0\n{0} {1}\n".format(
            q / (dx * inn.sum()), sim + 100.0))
        lines = ["DEMfile dem.asc", "startfile start.asc", "bcifile run.bci", "bdyfile run.bdy",
                 "resroot run", "dirroot res", "sim_time {}".format(sim), "initial_tstep 1",
                 "massint {}".format(sim), "saveint {}".format(sim), "fpfric 0.02"]
        if bridge:
            bx, by = x0 + 100.0 * c, y0 + 100.0 * s
            cc._write(d, "run.bridge", "b1 {} {} {} {} {}\n".format(
                bx - 12.0 * s, by + 12.0 * c, bx + 12.0 * s, by - 12.0 * c, bridge))
            lines.append("bridgefile run.bridge")
        run = {"acc": e9.run_par, "nit": en.run_par, "fv1": ef.run_par}[engine]
        run(cc._par(d, lines, extra), backend="cpu", log=_quiet)
        h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
        return float(h[chan & (np.abs(off) < 6.0) & (along > 60.0) & (along < 80.0)].mean())
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_bridge_at_a_slant_holds_back_what_it_does_along_the_grid():
    """200 m3/s in B1's channel with no piers, along the grid and turned 45 degrees: the level
    upstream of the bridge is the same within 0.1 m with a free outlet (low chord 3 m; 2.75 m
    with no bridge), and on ACC with a drowned one (2 m). The turned deck line is 1.41 times as
    many faces long; each passed the whole cap, and the turned bridge held nothing back. At 4
    degrees on ACC the line has no step in the water, so its faces must pass all but the whole cap:
    the share 1 / (|ux| + |uy|) for each lifted the level 0.3 m too high."""
    need_cpu_build()
    for engine, low, degs in (("acc", 3.0, (4, 45)), ("acc", 2.0, (4, 45)), ("nit", 3.0, (45,)),
                              ("fv1", 3.0, (45,))):
        extra = ["subgrid 1"] if engine == "nit" else []
        up = [_turned(engine, deg, 200.0, 2.5, "deck_top=8 low_chord={}".format(low), extra)
              for deg in (0,) + degs]
        assert up[0] > 3.2 and max(abs(u - up[0]) for u in up) < 0.1, (engine, low, up)


def test_boann_bridge_pier_drag_at_45_degrees_is_the_drag_along_the_grid():
    """80 m3/s at 2.5 m tailwater past heavy piers (Cd 6, so the loss stands out) on FV1: turned 45
    degrees the piers lift the level upstream by what they do along the grid, within 15 %. The
    water crosses each face of the turned line with 0.71 of its speed, which halved the drag."""
    need_cpu_build()
    piers = "deck_top=8 low_chord=7 piers=3 pier_width=1 pier_cd=6"
    lift = [_turned("fv1", deg, 80.0, 2.5, piers, ["bridge_rules drag"])
            - _turned("fv1", deg, 80.0, 2.5) for deg in (0, 45)]
    assert lift[0] > 0.05 and abs(lift[1] / lift[0] - 1.0) < 0.15, lift


def test_boann_bridge_fv2_rules_are_fv1s_byte_for_byte():
    """kernels_fv2.metal carries the same copy of kernels_fv.metal's bridge rules (MF_OK_BX to
    the end of mf_bdrag) as DG2."""
    def block(name):
        t = kernel_source(name)
        a = t.index("#define MF_OK_BX 8u")
        return t[a:t.index("\n}\n", t.index("inline float mf_bdrag(")) + 3]
    fv, f2 = block("kernels_fv.metal"), block("kernels_fv2.metal")
    assert len(fv) > 3000 and fv == f2


def test_boann_bridge_dg2_rules_are_fv1s_byte_for_byte():
    """kernels_dg2.metal carries a copy of kernels_fv.metal's bridge rules (MF_OK_BX to the end of
    mf_bdrag): each kernel file is compiled alone, so they cannot share one. The copies must stay
    byte-identical, so a change to one is a change to both."""
    def block(name):
        t = kernel_source(name)
        a = t.index("#define MF_OK_BX 8u")
        return t[a:t.index("\n}\n", t.index("inline float mf_bdrag(")) + 3]
    fv, dg = block("kernels_fv.metal"), block("kernels_dg2.metal")
    assert len(fv) > 3000 and fv == dg
