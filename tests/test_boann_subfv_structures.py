"""Boann sub-grid FV (engine_subfv.py, Boann 14.11.0): weirs / roads / gates / pumps, culverts,
bridges and breaklines on the coarse grid.

A face structure or bridge rules the coarse face it lies on with FV1's laws on the coarse cells'
levels, summed over the face's sub-edges; a culvert or pump draws from and adds to the coarse cells'
volumes (mass exact); a breakline raises the coarse face's sub-edge sills to its crest. At r = 1 each
runs as FV1 does on the same deck. Decks with none of these files run bit for bit as before."""
import glob
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import culvert_cases as cc
from boann.hydro import engine_fv as ef
from boann.hydro import engine_subfv as es
from boann.hydro import structure as stc
from boann.hydro import subfv_backend as sb
from boann.hydro.cases import read_asc
from boann.hydro.culvert_cases import _asc
import test_boann_breakline as tbl
import test_boann_structure as tst
from common import need_cpu_build

G = 9.81


def _quiet(*_a, **_k):
    pass


def _sfv(par):
    return es.run_par(par, backend="cpu", log=_quiet)


def _fv1(par):
    return ef.run_par(par, backend="cpu", log=_quiet)


def _last(d):
    return read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])


def _closed(d):
    with open(os.path.join(d, "run.bci"), "w") as f:
        f.write("\n")


def _weir(run, q, zdn, extra=()):
    """(upstream level, the weir law's flow at the modelled levels, stats) for a 1 m crest across
    an 8 m channel, inflow q m2/s, a free (2 m drop) or drowned tailwater."""
    d = tempfile.mkdtemp(prefix="sfw_")
    try:
        dx, W, L = 2.0, 8.0, 160.0
        ny, nx = int(W / dx), int(L / dx)
        xc = tst._xc(nx)
        z = np.zeros((ny, nx))
        z[:, xc > 82] = zdn
        par = tst._channel(d, [({"type": "weir", "name": "w1", "crest_z": 1.0},
                                [[81.0, -5.0], [81.0, W + 5.0]])], q, z, W=W, extra=extra)
        s = run(par)
        e = tst._eta(d, z)
        up = e[:, (xc > 40) & (xc < 70)].mean()
        dn = e[:, (xc > 90) & (xc < 110)].mean()
        E = up + (q / up) ** 2 / (2 * G)
        return up, stc.weir_q(E - 1.0, dn - 1.0), s
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_subfv_structure_weir_matches_fv1_and_the_law():
    """A weir across the channel, free and drowned: at r = 1 the pool stands where FV1 puts it
    (within 2 mm); at r = 1, 2 and 4 the weir law at the modelled levels gives back the inflow
    within 3 %, and the run reports the structure on its coarse faces."""
    need_cpu_build()
    for q, zdn in ((1.0, -2.0), (1.0, 0.0)):
        up1, _law, _s = _weir(_fv1, q, zdn)
        for r in (1, 2, 4):
            up, law, s = _weir(_sfv, q, zdn, extra=("subgrid {}".format(r),))
            assert abs(law - q) < 0.03 * q, (r, q, zdn, law)
            if r == 1:
                assert abs(up - up1) < 2e-3, (q, zdn, up, up1)
            st = s["structures"][0]
            assert st["name"] == "w1" and st["faces"] == 4 // r, (r, st)
            assert abs(st["share"] - 1.0) < 1e-9


def test_boann_subfv_structure_gate_and_closed_gate():
    """A gate (sill 0, opening 0.3 m) passes the gate law at the modelled levels within 3 % at
    r = 1 and 2; a closed gate passes nothing."""
    need_cpu_build()
    for r in (1, 2):
        d = tempfile.mkdtemp(prefix="sfg_")
        try:
            dx, W, L, q, a = 2.0, 10.0, 160.0, 0.5, 0.3
            ny, nx = int(W / dx), int(L / dx)
            xc = tst._xc(nx)
            z = np.zeros((ny, nx))
            par = tst._channel(d, [({"type": "gate", "name": "g1", "sill": 0.0, "opening": a},
                                    [[81.0, -5.0], [81.0, W + 5.0]])], q, z, W=W,
                               extra=("subgrid {}".format(r),), sim=2400.0)
            _sfv(par)
            e = tst._eta(d, z)
            up = e[:, (xc > 40) & (xc < 70)].mean()
            dn = e[:, (xc > 84) & (xc < 96)].mean()
            E = up + (q / up) ** 2 / (2 * G)
            law = stc.gate_q(E, dn, a)
            assert abs(law - q) < 0.03 * q, (r, up, dn, law)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    d = tempfile.mkdtemp(prefix="sfc_")
    try:
        dx, W, L = 2.0, 8.0, 120.0
        ny, nx = int(W / dx), int(L / dx)
        xc = tst._xc(nx)
        z = np.zeros((ny, nx))
        par = tst._channel(d, [({"type": "gate", "name": "g1", "sill": 0.0, "opening": 0.0},
                                [[61.0, -5.0], [61.0, W + 5.0]])], 0.2, z, W=W,
                           extra=("subgrid 2",), sim=900.0)
        _sfv(par)
        h = _last(d)
        assert h[:, xc > 64].sum() < 1e-6, h[:, xc > 64].sum()
        assert h[:, xc < 58].mean() > 0.5
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_subfv_structure_pump_mass_exact():
    """A pond walled off by a closed gate, a pump from it into the empty channel, the box closed:
    the pump runs from its on level, stops near its off level, peaks at the curve's 0.6 m3/s, and
    the box keeps its volume to float32 rounding (r = 1 and 2)."""
    need_cpu_build()
    for r in (1, 2):
        d = tempfile.mkdtemp(prefix="sfp_")
        try:
            dx, W, L = 2.0, 8.0, 200.0
            ny, nx = int(W / dx), int(L / dx)
            xc = tst._xc(nx)
            z = np.zeros((ny, nx))
            h0 = np.zeros((ny, nx))
            h0[:, xc < 60] = 1.0
            par = tst._channel(d, [({"type": "gate", "name": "wall", "sill": 0.0, "opening": 0.0},
                                    [[61.0, -5.0], [61.0, W + 5.0]]),
                                   ({"type": "pump", "name": "p1", "on": 0.8, "off": 0.3,
                                     "curve": [[0, 0.6], [2, 0.4], [4, 0.0]]},
                                    [[31.0, 3.0], [151.0, 3.0]])],
                               0.0, z, W=W, h0=h0, extra=("subgrid {}".format(r),), sim=3600.0)
            _closed(d)
            s = _sfv(par)
            pond = _last(d)[:, xc < 60]
            assert 0.2 < pond.mean() < 0.4, (r, pond.mean())
            assert abs(s["mass_error_m3"]) < 1e-6 * 480.0, (r, s["mass_error_m3"])
            assert s["clipped_m3"] == 0.0, (r, s["clipped_m3"])
            pk = [c for c in s["culverts"] if c["name"] == "p1"][0]
            assert pk["pump"] is True and abs(pk["peak_q_m3s"] - 0.6) < 0.05, (r, pk)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_subfv_structure_lake_at_rest():
    """Still water over a weir crest stays still to the bit, and water below the crest stays
    behind it (r = 1 and 2)."""
    need_cpu_build()
    for r in (1, 2):
        d = tempfile.mkdtemp(prefix="sfr_")
        try:
            dx, W, L = 2.0, 8.0, 80.0
            ny, nx = int(W / dx), int(L / dx)
            xc = tst._xc(nx)
            z = np.zeros((ny, nx))
            h0 = np.full((ny, nx), 1.5)
            par = tst._channel(d, [({"type": "weir", "name": "w", "crest_z": 1.0},
                                    [[41.0, -5.0], [41.0, W + 5.0]])], 0.0, z, W=W, h0=h0,
                               east="", extra=("subgrid {}".format(r),), sim=300.0)
            _closed(d)
            _sfv(par)
            e = tst._eta(d, z)
            assert np.abs(e - 1.5).max() < 1e-5, (r, np.abs(e - 1.5).max())
            h0 = np.zeros((ny, nx))
            h0[:, xc < 40] = 0.8
            _asc(os.path.join(d, "start.asc"), h0, dx)
            shutil.rmtree(os.path.join(d, "res"), ignore_errors=True)
            _sfv(par)
            h = _last(d)
            assert h[:, xc > 42].sum() < 1e-9, (r, h[:, xc > 42].sum())
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_subfv_structure_road_culvert_crossing():
    """A road fill with a culvert under it (r = 2): the run writes the crossing column, and culvert
    plus overtopping carry the inflow once the pond is full."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="sfx_")
    try:
        dx, W, L, q = 2.0, 8.0, 200.0, 1.0
        ny, nx = int(W / dx), int(L / dx)
        xc = tst._xc(nx)
        z = np.zeros((ny, nx))
        z[:, (xc > 96) & (xc < 106)] = 2.0
        cvl = "c1 90 4 112 4 shape=box span=1.5 rise=1.0 inv_up=0 inv_dn=0 barrels=1\n"
        par = tst._channel(d, [({"type": "road", "name": "rd", "crest_z": 2.0, "culvert": "c1"},
                                [[101.0, -5.0], [101.0, W + 5.0]])], q, z, W=W,
                           extra=("culvertfile c.culvert", "subgrid 2"),
                           files={"c.culvert": cvl}, sim=3600.0)
        s = _sfv(par)
        rows = open(os.path.join(d, "res", "run.structure")).read().split("\n")
        head = rows[0].split()
        assert head[-1] == "rd_crossing_Q", head
        last = [float(v) for v in rows[-2].split()]
        assert abs(last[-1] - q * W) < 0.05 * q * W, last
        assert last[head.index("rd_Q")] > 0.1, last
        assert s["structures"][0]["culvert"] == "c1"
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _sides(d):
    h = _last(d)
    xc = np.arange(h.shape[1]) + 0.5
    return h[:, xc < 19.0].mean(), h[:, xc > 21.0].mean()


def test_boann_subfv_culvert_levels_the_box_mass_exact():
    """The U2 box (1 m water one side, a culvert through the wall): at r = 1, 2 and 4 the culvert
    levels it to 1 m each side within 1 cm, the volume kept to float32 rounding and nothing
    clipped; with equal water both sides it carries nothing and the volume does not change."""
    need_cpu_build()
    for r in (1, 2, 4):
        d = tempfile.mkdtemp(prefix="sfu_")
        try:
            par = cc.u2_box(d, dx=1.0, sim=2400.0, extra=["subgrid {}".format(r)])
            s = _sfv(par)
            vol = s["final_volume_m3"]
            assert abs(s["mass_error_m3"]) < 1e-6 * vol, (r, s["mass_error_m3"])
            assert s["clipped_m3"] == 0.0, (r, s["clipped_m3"])
            west, east = _sides(d)
            assert abs(west - 1.0) < 0.01 and abs(east - 1.0) < 0.01, (r, west, east)
            assert s["culverts"][0]["peak_q_m3s"] > 1.0, (r, s["culverts"])
        finally:
            shutil.rmtree(d, ignore_errors=True)
    d = tempfile.mkdtemp(prefix="sfu_")
    try:
        par = cc.u2_box(d, dx=1.0, sim=600.0, level=1.0, east=1.0, extra=["subgrid 2"])
        s = _sfv(par)
        a = np.loadtxt(os.path.join(d, "res", "run.culvert"), skiprows=1, ndmin=2)
        assert np.abs(a[:, 1]).max() == 0.0, a[:, 1]
        assert s["mass_error_m3"] == 0.0, s["mass_error_m3"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _bridge(run, q, r=None, bridge=True):
    """(upstream, downstream) depth 8-20 m either side of B1's deck line, the east end FREE (the
    sub-grid engine does not hold water levels)."""
    d = tempfile.mkdtemp(prefix="sfb_")
    try:
        extra = ["bridge_rules full"] + (["subgrid {}".format(r)] if r else [])
        par = cc.b1_channel(d, dx=2.0, q=q, tail=2.0, sim=1500.0, bridge=bridge, extra=extra)
        with open(os.path.join(d, "run.bci")) as f:
            bci = f.read().replace("HFIX 2", "FREE")
        with open(os.path.join(d, "run.bci"), "w") as f:
            f.write(bci)
        run(par)
        h = _last(d)
        xc = (np.arange(h.shape[1]) + 0.5) * 2.0
        return h[:, (xc > 80) & (xc < 92)].mean(), h[:, (xc > 108) & (xc < 120)].mean()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_subfv_bridge_matches_fv1():
    """B1 in pressure flow and overtopping (280 m3/s): at r = 1 the levels either side of the deck
    are FV1's within 1 mm; at r = 2 and 4 the afflux the bridge makes is FV1's within 10 %."""
    need_cpu_build()
    u1, d1 = _bridge(_fv1, 280.0)
    aff = u1 - d1
    assert aff > 0.2, aff
    for r in (1, 2, 4):
        u, dn = _bridge(_sfv, 280.0, r=r)
        if r == 1:
            assert abs(u - u1) < 1e-3 and abs(dn - d1) < 1e-3, (u, dn, u1, d1)
        assert abs((u - dn) - aff) < 0.1 * aff, (r, u - dn, aff)


def test_boann_subfv_bridge_pool_at_rest_stays_still():
    """Still water under and over B1's deck stays still (r = 2)."""
    need_cpu_build()
    for level in (2.0, 3.5):
        d = tempfile.mkdtemp(prefix="sfbr_")
        try:
            par = cc.b1_channel(d, dx=2.0, q=0.0, tail=level, sim=300.0, extra=["subgrid 2"])
            _closed(d)
            s = _sfv(par)
            assert s["bridges"], s
            h = _last(d)
            assert np.abs(h - level).max() < 1e-5, (level, np.abs(h - level).max())
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_subfv_breakline_holds_rests_and_levels():
    """A breakline across a closed box, r = 1, 2 and 4: water below a 1.5 m crest stays on its
    side; a lake 1 m deep over a 0.5 m crest does not move; with the crest at 0.5 m the water
    levels across with the volume kept, as FV1 does at r = 1 (within 2 mm: the .wd's last digit)."""
    need_cpu_build()
    ny, nx, dx = 8, 40, 5.0
    xc = (np.arange(nx) + 0.5) * dx
    half = np.tile(np.where(xc < 100.0, 1.0, 0.0), (ny, 1))
    line = [(100.0, -5.0), (100.0, ny * dx + 5.0)]
    d = tempfile.mkdtemp(prefix="sfl_")
    try:
        _fv1(tbl._box(d, half, dx=dx, line=line, crest=0.5))
        ref = _last(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    for r in (1, 2, 4):
        for h, crest, want in ((half, 1.5, "held"), (np.ones((ny, nx)), 0.5, "rest"),
                               (half, 0.5, "over")):
            d = tempfile.mkdtemp(prefix="sfl_")
            try:
                par = tbl._box(d, h, dx=dx, line=line, crest=crest,
                               extra=("subgrid {}".format(r),))
                s = _sfv(par)
                hh = _last(d)
                tag = (r, crest, want)
                assert s["breaklines"]["faces"] == ny // r, (tag, s["breaklines"])
                if want == "held":
                    assert float(hh[:, xc > 100.0].max()) == 0.0, tag
                    assert abs(float(hh[:, xc < 100.0].mean()) - 1.0) < 1e-3, tag
                elif want == "rest":
                    assert float(np.abs(hh - 1.0).max()) < 1e-5, tag
                else:
                    e = float(hh[:, xc > 100.0].mean())
                    w = float(hh[:, xc < 100.0].mean())
                    assert 0.45 < e < 0.5 < w < 0.55, (tag, w, e)
                    assert abs(e + w - 1.0) < 2e-3, (tag, w, e)
                    if r == 1:
                        assert np.abs(hh - ref).max() < 2e-3, np.abs(hh - ref).max()
            finally:
                shutil.rmtree(d, ignore_errors=True)


def test_boann_subfv_inputs_that_place_nothing_change_nothing():
    """A deck without the four files keeps the sub-grid FV kernel plan and buffers it had before
    them; and the same deck with an empty culvert file, an empty bridge file, an empty structure
    file and a breakline below ground runs bit for bit as it."""
    p = sb.SubFVParams()
    names = [k for k, _ in sb._subfv_plan(p)]
    assert names == ["k_begin_subfv", "k_eta_subfv", "k_faces_subfv", "k_limit_subfv",
                     "k_cont_subfv", "k_end_subfv"], names
    lay0 = sb.subfv_buffer_layout(5, 7, 2, 1, 4, 2)
    lay1 = sb.subfv_buffer_layout(5, 7, 2, 1, 4, 2, n_culv_src=0, n_cblock=0, side=False)
    assert lay0 == lay1
    need_cpu_build()
    ny, nx, dx = 6, 30, 5.0
    xc = (np.arange(nx) + 0.5) * dx
    h = np.tile(np.where(xc < 60.0, 1.0, 0.0), (ny, 1))
    z = np.tile(0.002 * xc, (ny, 1))
    outs = []
    for with_files in (False, True):
        d = tempfile.mkdtemp(prefix="sfn_")
        try:
            par = tbl._box(d, h, z=z, dx=dx, sim=300.0,
                           line=[(75.0, -5.0), (75.0, 40.0)] if with_files else None,
                           crest=-1.0, extra=("subgrid 2",))
            if with_files:
                open(os.path.join(d, "empty.culvert"), "w").close()
                with open(os.path.join(d, "run.bridge"), "w") as f:
                    f.write("# no bridges\n")
                with open(os.path.join(d, "st.geojson"), "w") as f:
                    json.dump({"type": "FeatureCollection", "features": []}, f)
                with open(par, "a") as f:
                    f.write("culvertfile empty.culvert\nbridgefile run.bridge\n"
                            "structurefile st.geojson\n")
            _sfv(par)
            outs.append([open(f, "rb").read() for f in sorted(
                glob.glob(os.path.join(d, "res", "run*.max*")) +
                glob.glob(os.path.join(d, "res", "run-*.wd")) +
                glob.glob(os.path.join(d, "res", "run.mass")))])
        finally:
            shutil.rmtree(d, ignore_errors=True)
    assert outs[0] and outs[0] == outs[1]
