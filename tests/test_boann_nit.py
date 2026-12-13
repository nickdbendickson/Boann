"""Boann 9.0.0: the NIT sub-grid local-inertial solver (boann/hydro/engine_nit.py).

NIT is Nithila Devi & Kuiry (2024) as written clean-room in the Boann 9.0 clean-engine spec, with
the hidden-barrier scan and channel sinuosity. It replaces the old sub-grid local inertial: the
words subli / gpu-subli now select it. These tests are the spec's acceptance gates for NIT that
can run in the cloud on the CPU build:

  - a lake at rest stays at rest (exactly, in float64) on a bumpy bed with every edge kind;
  - a closed-box dam break keeps its volume to 1e-9;
  - a FREE edge drains, an HFIX / HVAR edge fills and drains, an inflow and rain all balance;
  - the breach-cell depth does not depend on the Courant number (0.5 vs 0.7) by more than 1 cm;
  - NIT r = 1 on a straight slope runs at the Manning normal depth;
  - the compiled kernel equals the float64 reference (nit_ref.py) step for step;
  - the multi-core CPU build equals one core bit for bit;
  - the float32 build (what the Apple GPU runs) stays within 1 cm and CSI 0.99 of float64;
  - (11.1.0) the opt-in conveyance ladders follow the sub-edge sums, the kernel equals the
    reference with them on, and off is the old answer bit for bit.

Run standalone:  python3 tests/run_tests.py
"""

# nit_replaces_the_old_subgrid_words is ported without its core/lisflood.py
# half (resolve_exe, GPU_SUBLI_EXE, boann_info); the cli.solver_key words are kept.
import os
import shutil
import tempfile

import numpy as np
from common import Skip



def _mods():
    from boann.hydro import engine_nit as en
    from boann.hydro import nit_backend as nb
    from boann.hydro import nit_ref as nr
    from boann.hydro import nit_tables as nt
    return en, nb, nr, nt


def _need_cpu_build():
    from boann.hydro import backends as mfb
    if not (mfb.prebuilt_available() or mfb.find_compiler()) or os.name == "nt":
        raise Skip("no CPU build of the engine here")


class _Env:
    def __init__(self, **kv):
        self.kv, self.old = kv, {}

    def __enter__(self):
        for k, v in self.kv.items():
            self.old[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def __exit__(self, *a):
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _asc(path, a, dx):
    with open(path, "w") as f:
        f.write("ncols {}\nnrows {}\nxllcorner 0\nyllcorner 0\ncellsize {}\nNODATA_value -9999\n"
                .format(a.shape[1], a.shape[0], dx))
        np.savetxt(f, a, fmt="%.6f")


def _deck(folder, z, dx, sim, bci="", bdy="", extra=(), start=None, n=0.03, massint=60.0,
          rain=None):
    os.makedirs(folder, exist_ok=True)
    _asc(os.path.join(folder, "run.dem.asc"), z, dx)
    lines = ["DEMfile run.dem.asc", "resroot run", "dirroot results", "sim_time {:g}".format(sim),
             "initial_tstep 5", "massint {:g}".format(massint), "saveint {:g}".format(sim + 10),
             "fpfric {:g}".format(n)]
    if bci:
        open(os.path.join(folder, "run.bci"), "w").write(bci)
        lines.append("bcifile run.bci")
    if bdy:
        open(os.path.join(folder, "run.bdy"), "w").write(bdy)
        lines.append("bdyfile run.bdy")
    if start is not None:
        _asc(os.path.join(folder, "run.start"), start, dx)
        lines.append("startfile run.start")
    if rain is not None:
        open(os.path.join(folder, "run.rain"), "w").write(rain)
        lines.append("rainfall run.rain")
    lines += list(extra)
    par = os.path.join(folder, "run.par")
    open(par, "w").write("\n".join(lines) + "\n")
    return par


def _read_asc(path):
    with open(path) as f:
        head = [next(f) for _ in range(6)]
        a = np.loadtxt(f, ndmin=2)
    nod = float(head[5].split()[1])
    return np.where(a == nod, np.nan, a)


def _bumpy(ny, nx, seed=1, amp=1.0):
    return np.random.default_rng(seed).uniform(0.0, amp, (ny, nx))


def test_nit_reference_lake_at_rest_is_exact():
    _en, _nb, nr, nt = _mods()
    z = _bumpy(40, 48)
    T = nt.Tables(z, 4, 2.0)
    ok = np.ones((T.nyc, T.nxc), bool)
    ne = 2 * (T.nxc + T.nyc)
    for kind in (0, 2, 3):           # closed, HFIX and HVAR at the lake level
        m = nr.Model(T, ok, np.full(ok.shape, 0.03), series=[(np.array([0.0, 1e6]),
                                                               np.array([1.5, 1.5]))],
                     ekind=np.full(ne, kind), elev=np.full(ne, 1.5),
                     eser=np.full(ne, 0 if kind == 3 else -1),
                     eta0=np.full(ok.shape, 1.5), dt_max=5.0)
        eta0 = m.eta.copy()
        for _ in range(60):
            m.step(m.stable_dt())
        assert np.abs(m.qx).max() == 0.0 and np.abs(m.qy).max() == 0.0, kind
        assert np.array_equal(m.eta, eta0), kind


def test_nit_reference_closed_box_keeps_its_volume():
    _en, _nb, nr, nt = _mods()
    T = nt.Tables(_bumpy(40, 48), 4, 2.0)
    ok = np.ones((T.nyc, T.nxc), bool)
    e0 = np.where(np.arange(T.nxc)[None, :] < 5, 3.0, 0.0) + np.zeros(ok.shape)
    m = nr.Model(T, ok, np.full(ok.shape, 0.03), eta0=e0, dt_max=5.0)
    for _ in range(400):
        m.step(m.stable_dt())
    assert abs(m.mass_error()) / m.volume() < 1e-9, m.mass_error()
    assert m.vol_clipped < 1e-12 * m.volume(), m.vol_clipped


def _mixed_deck(folder, sim=600.0, extra=("subgrid 4",)):
    """A sloping reach with a channel and a road: a QVAR inflow point, a FREE east edge, an HFIX
    stretch on the west edge and an HVAR point."""
    rng = np.random.default_rng(3)
    ny, nx, dx = 48, 64, 2.0
    xx = np.arange(nx)[None, :] * 1.0
    z = 10 - 0.02 * xx + rng.uniform(0, 0.3, (ny, nx)) + np.zeros((ny, nx))
    z[20:24, :] -= 1.0
    z[:, 40] += 0.8
    bci = ("P 3.00 {:.2f} QVAR in\nE -1e9 1e9 FREE\nW 0 30 HFIX 9.6\nP 100 40 HVAR lev\n"
           .format(ny * dx - 22 * dx))
    bdy = "x\nin\n3 seconds\n0 0\n2.5 200\n0 500\nlev\n2 seconds\n9.0 0\n9.4 600\n"
    return _deck(folder, z, dx, sim, bci=bci, bdy=bdy, extra=extra)


def test_nit_kernel_equals_the_float64_reference():
    _need_cpu_build()
    en, nb, nr, _nt = _mods()
    d = tempfile.mkdtemp(prefix="nit_ref_")
    try:
        deck = en.Deck(_mixed_deck(d))
        m = en.Model(deck, nb.make_backend("cpu"))
        ser = [(np.asarray(ts), np.asarray(vs) * (deck.dxf / m.t.dx if k == 0 else 1.0))
               for k, (ts, vs) in enumerate(deck.series)]
        ref = nr.Model(m.t, m.ok, m.ncell, series=ser, points=m.points, ekind=m.ekind,
                       elev=m.elev, eser=np.where(m.ekind == 3, m.eser, -1),
                       face_rule=deck.rule, cfl=deck.cfl, dt_max=deck.dt_max)
        ref.V, ref.eta = m.ref.V.copy(), m.ref.eta.copy()
        ref.V0 = ref.volume()
        t = 0.0
        for _ in range(300):
            out = m.batch(t, 600.0, 1)
            ref.step(float(m.a["cst"][nb.C["DT"]]))
            t = out["t"]
        eta = m.a["eta"].reshape(m.nyc, m.nxc)
        assert np.abs(eta - ref.eta).max() < 1e-10, np.abs(eta - ref.eta).max()
        assert abs(ref.mass_error()) < 1e-8 * max(ref.vol_in, 1.0), ref.mass_error()
    finally:
        shutil.rmtree(d, True)


def _run(par, **kw):
    en = _mods()[0]
    return en.run_par(par, backend="cpu", **kw)


def test_nit_face_options_kernel_equals_the_float64_reference():
    """10.5.0: the theta blend and the bed-slope gate (ported from Segais) give the same answer in
    the compiled kernel as in the float64 reference, step for step."""
    _need_cpu_build()
    en, nb, nr, _nt = _mods()
    d = tempfile.mkdtemp(prefix="nit_opt_")
    try:
        deck = en.Deck(_mixed_deck(d, extra=("subgrid 4", "nittheta 0.7",
                                             "nitslopegate 0.01 0.05")))
        assert deck.theta_min == 0.7 and deck.slope_gate == (0.01, 0.05)
        m = en.Model(deck, nb.make_backend("cpu"))
        assert m.p.theta == 1 and m.p.gate == 1
        ser = [(np.asarray(ts), np.asarray(vs) * (deck.dxf / m.t.dx if k == 0 else 1.0))
               for k, (ts, vs) in enumerate(deck.series)]
        ref = nr.Model(m.t, m.ok, m.ncell, series=ser, points=m.points, ekind=m.ekind,
                       elev=m.elev, eser=np.where(m.ekind == 3, m.eser, -1),
                       face_rule=deck.rule, cfl=deck.cfl, dt_max=deck.dt_max,
                       theta_min=0.7, slope_gate=(0.01, 0.05))
        ref.V, ref.eta = m.ref.V.copy(), m.ref.eta.copy()
        ref.V0 = ref.volume()
        t = 0.0
        for _ in range(300):
            out = m.batch(t, 600.0, 1)
            ref.step(float(m.a["cst"][nb.C["DT"]]))
            t = out["t"]
        eta = m.a["eta"].reshape(m.nyc, m.nxc)
        assert np.abs(eta - ref.eta).max() < 1e-10, np.abs(eta - ref.eta).max()
        assert abs(ref.mass_error()) < 1e-8 * max(ref.vol_in, 1.0), ref.mass_error()
    finally:
        shutil.rmtree(d, True)


def test_nit_depth_floor_kernel_equals_the_float64_reference_and_is_off_by_default():
    """13.2.0: `nitfloor 1` (the slope rule's depth floor) gives the same answer in the compiled
    kernel as in the float64 reference, step for step; without it the run is the slope rule
    unchanged, and it is ignored (with a note) under facerule subedge."""
    _need_cpu_build()
    en, nb, nr, _nt = _mods()
    d = tempfile.mkdtemp(prefix="nit_floor_")
    try:
        deck = en.Deck(_mixed_deck(d, extra=("subgrid 4", "nitfloor 1")))
        assert deck.depth_floor is True
        m = en.Model(deck, nb.make_backend("cpu"))
        assert float(m.a["cst"][nb.C["FLOOR"]]) == 1.0
        ser = [(np.asarray(ts), np.asarray(vs) * (deck.dxf / m.t.dx if k == 0 else 1.0))
               for k, (ts, vs) in enumerate(deck.series)]
        ref = nr.Model(m.t, m.ok, m.ncell, series=ser, points=m.points, ekind=m.ekind,
                       elev=m.elev, eser=np.where(m.ekind == 3, m.eser, -1),
                       face_rule=deck.rule, cfl=deck.cfl, dt_max=deck.dt_max, depth_floor=True)
        ref.V, ref.eta = m.ref.V.copy(), m.ref.eta.copy()
        ref.V0 = ref.volume()
        t = 0.0
        for _ in range(300):
            out = m.batch(t, 600.0, 1)
            ref.step(float(m.a["cst"][nb.C["DT"]]))
            t = out["t"]
        eta = m.a["eta"].reshape(m.nyc, m.nxc)
        assert np.abs(eta - ref.eta).max() < 1e-10, np.abs(eta - ref.eta).max()
        assert abs(ref.mass_error()) < 1e-8 * max(ref.vol_in, 1.0), ref.mass_error()
        assert en.Deck(_mixed_deck(os.path.join(d, "o"), extra=("subgrid 4",))).depth_floor is False
        assert en.Deck(_mixed_deck(os.path.join(d, "s"), extra=(
            "subgrid 4", "facerule subedge", "nitfloor 1"))).depth_floor is False

        def run(tag, *extra):
            s = _run(_mixed_deck(os.path.join(d, tag), sim=300.0, extra=("subgrid 4",) + extra))
            return s, _read_asc(os.path.join(d, tag, "results", "run.max"))
        s0, h0 = run("base")
        assert s0["depth_floor"] is False
        _s, h_off = run("off", "nitfloor 0")
        assert np.array_equal(h0, h_off)
    finally:
        shutil.rmtree(d, True)


def test_nit_face_options_are_off_by_default_and_change_the_answer_when_on():
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="nit_optoff_")
    try:
        def run(tag, *extra):
            s = _run(_mixed_deck(os.path.join(d, tag), sim=300.0, extra=("subgrid 4",) + extra))
            return s, _read_asc(os.path.join(d, tag, "results", "run.max"))
        s0, h0 = run("base")
        assert s0["theta_min"] == 0.0 and s0["slope_gate"] is None
        _s, h_off = run("off", "nittheta 0", "nitslopegate off")
        assert np.array_equal(h0, h_off)
        # a gate that is 1 everywhere is the slope rule; one that is 0 everywhere is subedge
        _s, h_one = run("one", "nitslopegate 0 0")
        assert np.array_equal(h0, h_one)
        _s, h_sub = run("sub", "facerule subedge")
        _s, h_zero = run("zero", "nitslopegate 1e9 1e9")
        assert np.array_equal(h_sub, h_zero)
        s_t, h_t = run("theta", "nittheta 0.7")
        assert not np.array_equal(h0, h_t) and s_t["theta_min"] == 0.7
        assert abs(s_t["mass_error_m3"]) < 1e-9 * max(s_t["injected_m3"], 1.0), s_t
    finally:
        shutil.rmtree(d, True)


def test_nit_conv_ladder_follows_the_subedge_sums():
    """11.1.0: a face's conveyance ladder (nit_tables.conv_ladders) is exact at its nodes, dry
    below its lowest sill, and between nodes within 0.5 % of the sub-edge sums, flow-weighted."""
    _en, _nb, _nr, nt = _mods()
    rng = np.random.default_rng(7)
    sills = np.cumsum(rng.uniform(0.0, 0.4, (400, 16)), axis=-1) + rng.uniform(0, 5, (400, 1))
    sills = rng.permuted(sills, axis=-1)
    L = 24
    lad = nt.conv_ladders(sills, L, 6.0)
    assert lad.shape == (400, 2 * L + 2)
    u = np.arange(L) / (L - 1.0)
    for k in (1, 5, L - 1):
        lev = lad[:, 0] + lad[:, 1] * u[k] * u[k]
        d = np.maximum(lev[:, None] - sills, 0.0)
        sd, sk = nt.conv_lookup(lad, lev)
        assert np.allclose(sd, d.sum(-1), rtol=1e-12, atol=1e-12)
        assert np.allclose(sk, (d ** (5.0 / 3.0)).sum(-1), rtol=1e-9, atol=1e-12)
    sd, sk = nt.conv_lookup(lad, sills.min(-1) - 0.01)
    assert not sd.any() and not sk.any()
    ef = sills.min(-1) + rng.uniform(0.0, 1.0, 400) ** 2 * (np.ptp(sills, -1) + 6.0)
    d = np.maximum(ef[:, None] - sills, 0.0)
    sd, sk = nt.conv_lookup(lad, ef)
    e1 = np.abs(sd - d.sum(-1)).sum() / d.sum()
    e53 = np.abs(sk - (d ** (5.0 / 3.0)).sum(-1)).sum() / (d ** (5.0 / 3.0)).sum()
    assert e1 < 0.005 and e53 < 0.005, (e1, e53)


def test_nit_conv_ladder_kernel_equals_the_float64_reference():
    """11.1.0: with "nitconvtable" the compiled kernel (ladder after each face's sills) gives the
    float64 reference's answer step for step, with the theta blend, the slope gate and (13.2.0)
    the depth floor on too."""
    _need_cpu_build()
    en, nb, nr, _nt = _mods()
    d = tempfile.mkdtemp(prefix="nit_conv_")
    try:
        deck = en.Deck(_mixed_deck(d, extra=("subgrid 4", "nitconvtable 12", "nitconvpad 3",
                                             "nittheta 0.7", "nitslopegate 0.01 0.05",
                                             "nitfloor 1")))
        assert deck.conv_levels == 12 and deck.conv_pad == 3.0
        m = en.Model(deck, nb.make_backend("cpu"))
        assert m.p.nlev == 12 and m.p.sw == 4 + 26 and m.t.cx.shape[-1] == 26
        ser = [(np.asarray(ts), np.asarray(vs) * (deck.dxf / m.t.dx if k == 0 else 1.0))
               for k, (ts, vs) in enumerate(deck.series)]
        ref = nr.Model(m.t, m.ok, m.ncell, series=ser, points=m.points, ekind=m.ekind,
                       elev=m.elev, eser=np.where(m.ekind == 3, m.eser, -1),
                       face_rule=deck.rule, cfl=deck.cfl, dt_max=deck.dt_max,
                       theta_min=0.7, slope_gate=(0.01, 0.05), depth_floor=True)
        ref.V, ref.eta = m.ref.V.copy(), m.ref.eta.copy()
        ref.V0 = ref.volume()
        t = 0.0
        for _ in range(300):
            out = m.batch(t, 600.0, 1)
            ref.step(float(m.a["cst"][nb.C["DT"]]))
            t = out["t"]
        eta = m.a["eta"].reshape(m.nyc, m.nxc)
        assert np.abs(eta - ref.eta).max() < 1e-10, np.abs(eta - ref.eta).max()
        assert abs(ref.mass_error()) < 1e-8 * max(ref.vol_in, 1.0), ref.mass_error()
    finally:
        shutil.rmtree(d, True)


def test_nit_conv_ladder_is_off_by_default_and_close_to_the_sums_when_on():
    """11.1.0: no "nitconvtable" (or 0) is the sub-edge sums bit for bit; a 32-level ladder moves
    the valley's maximum depth by under 3 cm and keeps the volume."""
    _need_cpu_build()
    from boann.hydro.cases import valley_deck
    d = tempfile.mkdtemp(prefix="nit_convoff_")
    try:
        def run(tag, *extra, **kw):
            f = os.path.join(d, tag)
            s = _run(valley_deck(f, sim_s=1800.0, extra=("subgrid 8",) + extra), **kw)
            return s, _read_asc(os.path.join(f, "results", "run.max"))
        s0, h0 = run("base")
        assert s0["conv_levels"] == 0
        _s, h_off = run("off", "nitconvtable 0")
        assert np.array_equal(h0, h_off, equal_nan=True)
        s1, h1 = run("on", "nitconvtable 32")
        assert s1["conv_levels"] == 32 and not np.array_equal(h0, h1, equal_nan=True)
        a, b = np.nan_to_num(h0), np.nan_to_num(h1)
        w = (a >= 0.1) | (b >= 0.1)
        assert np.abs(a - b)[w].max() < 0.03, np.abs(a - b)[w].max()
        assert abs(s1["mass_error_m3"]) < 1e-9 * max(s1["injected_m3"], 1.0), s1
        s2, h2 = run("f32", "nitconvtable 32", precision="f32")
        c = np.nan_to_num(h2)
        assert np.abs(b - c)[w].max() < 0.01, np.abs(b - c)[w].max()
    finally:
        shutil.rmtree(d, True)


def test_nit_engine_balances_inflow_free_hfix_hvar_and_rain():
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="nit_bal_")
    try:
        s = _run(_mixed_deck(os.path.join(d, "a")))
        tot = s["start_volume_m3"] + s["injected_m3"] + s["rain_m3"]
        assert s["injected_m3"] > 0 and s["outflow_m3"] != 0, s
        assert abs(s["mass_error_m3"]) < 1e-9 * max(tot, 1.0), s
        # rain over a closed basin: the volume is the rain, nothing else
        z = _bumpy(32, 32, seed=5, amp=0.5)
        par = _deck(os.path.join(d, "r"), z, 2.0, 1800.0, extra=("subgrid 4",),
                    rain="x\n2 seconds\n36 0\n36 3600\n")
        s = _run(par)
        want = 36e-3 / 3600.0 * 1800.0 * z.size * 4.0
        assert abs(s["final_volume_m3"] - want) < 1e-9 * want, (s["final_volume_m3"], want)
        assert abs(s["mass_error_m3"]) < 1e-9 * want, s
    finally:
        shutil.rmtree(d, True)


def test_nit_lake_at_rest_with_every_edge_kind_in_the_engine():
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="nit_rest_")
    try:
        z = _bumpy(32, 40, seed=7)
        start = np.full(z.shape, 1.8)
        for name, bci, bdy in (("closed", "", ""),
                               ("hfix", "N -1e9 1e9 HFIX 1.8\nS -1e9 1e9 HFIX 1.8\n", ""),
                               ("hvar", "W -1e9 1e9 HVAR lev\n",
                                "x\nlev\n2 seconds\n1.8 0\n1.8 9000\n")):
            par = _deck(os.path.join(d, name), z, 2.0, 900.0, bci=bci, bdy=bdy,
                        extra=("subgrid 4",), start=start - z)
            s = _run(par)
            # the start depths go through a 6-decimal ASCII grid, so the cells' levels agree with
            # the lake to about 1e-7 m, not bit for bit (the exact gate is the reference's, above,
            # and the kernel equals the reference)
            assert s["max_velocity_mps"] < 1e-9, (name, s["max_velocity_mps"])
            assert abs(s["injected_m3"]) < 1e-6 and abs(s["outflow_m3"]) < 1e-6, (name, s)
            assert abs(s["mass_error_m3"]) < 1e-9 * s["start_volume_m3"], (name, s)
    finally:
        shutil.rmtree(d, True)


def test_nit_breach_cell_depth_does_not_depend_on_the_courant_number():
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="nit_cfl_")
    try:
        maxes = []
        for cfl in ("0.5", "0.7"):
            par = _mixed_deck(os.path.join(d, cfl), extra=("subgrid 4", "cfl " + cfl))
            _run(par)
            maxes.append(_read_asc(os.path.join(d, cfl, "results", "run.max")))
        src = maxes[0][20:24, 0:4]
        assert np.nanmax(np.abs(src - maxes[1][20:24, 0:4])) < 0.01, \
            np.nanmax(np.abs(src - maxes[1][20:24, 0:4]))
    finally:
        shutil.rmtree(d, True)


def test_nit_r1_runs_at_the_manning_normal_depth():
    """A wide straight slope (S 1e-3, n 0.03) fed q per unit width at every west cell and drained
    by a FREE east edge settles at h = (q n / sqrt(S))^(3/5) in the middle of the reach."""
    _need_cpu_build()
    en, nb, _nr, _nt = _mods()
    d = tempfile.mkdtemp(prefix="nit_mann_")
    try:
        ny, nx, dx, S, n, q = 6, 120, 10.0, 1e-3, 0.03, 1.0
        z = 5.0 - S * (np.arange(nx)[None, :] + 0.5) * dx + np.zeros((ny, nx))
        h = (q * n / np.sqrt(S)) ** 0.6
        bci = "".join("P {:g} {:g} QVAR in\n".format(0.5 * dx, (j + 0.5) * dx) for j in range(ny))
        bci += "E -1e9 1e9 FREE\n"
        bdy = "x\nin\n2 seconds\n{0} 0\n{0} 1e7\n".format(q)
        par = _deck(d, z, dx, 6 * 3600.0, bci=bci, bdy=bdy, n=n, start=np.full(z.shape, h),
                    extra=("subgrid 1", "facerule subedge", "saveint 21600"))
        _run(par)
        # the last snapshot (the maximum holds the first minutes, while the reach starts moving);
        # the grid is written to 3 decimals
        snaps = sorted(f for f in os.listdir(os.path.join(d, "results")) if f.endswith(".wd"))
        got = _read_asc(os.path.join(d, "results", snaps[-1]))[:, nx // 3: 2 * nx // 3]
        assert np.nanmax(np.abs(got - h)) < 6e-4, (np.nanmax(np.abs(got - h)), h)
    finally:
        shutil.rmtree(d, True)


def _spec_acc_dam_break(h0, dx, n, sim, dt_max, cfl=0.7):
    """Maximum depth of the spec's ACC (theta 1, closed walls, flat bed) on a dam break, written
    here from the Boann 9.0 spec's ACC section alone (face update, limiter, continuity, time step)
    as the oracle for the NIT r = 1 gate."""
    g, h_dry, h_vel, h_max = 9.81, 1e-3, 0.01, 10.0
    h = h0.astype(np.float64).copy()
    ny, nx = h.shape
    qx, qy = np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
    hmax, t = h.copy(), 0.0
    alpha = min(cfl, 0.7)
    while t < sim - 1e-9:
        hfx = np.maximum(h[:, :-1], h[:, 1:])
        hfy = np.maximum(h[:-1, :], h[1:, :])
        ux = np.zeros_like(qx)
        ux[:, 1:-1] = np.where(hfx > h_vel, np.abs(qx[:, 1:-1]) / np.maximum(hfx, h_vel), 0.0)
        uy = np.zeros_like(qy)
        uy[1:-1, :] = np.where(hfy > h_vel, np.abs(qy[1:-1, :]) / np.maximum(hfy, h_vel), 0.0)
        u = np.maximum.reduce([ux[:, :-1], ux[:, 1:], uy[:-1, :], uy[1:, :]])
        wet = h > h_dry
        c = np.where(wet, np.sqrt(g * h) + u, 0.0)
        dt = alpha * dx / c.max() if wet.any() else dt_max
        dt = min(dt, dt_max, sim - t)

        def face(q, hf, S, qp):
            hc = np.minimum(hf, h_max)
            # 13.0.0: friction on the new discharge, q (1 + c |q|) = num solved exactly, then one
            # pass with the transverse mean qp held (2-D friction)
            num = q - g * hc * dt * S
            c = g * dt * n * n / np.maximum(hc, h_dry) ** (7.0 / 3.0)
            q1 = 2.0 * num / (1.0 + np.sqrt(1.0 + 4.0 * c * np.abs(num)))
            qn = np.where(qp == 0.0, q1, num / (1.0 + c * np.sqrt(q1 * q1 + qp * qp)))
            return np.where(hf > h_dry, qn, 0.0)
        qpx = 0.25 * (qy[:-1, :-1] + qy[1:, :-1] + qy[:-1, 1:] + qy[1:, 1:])
        qpy = 0.25 * (qx[:-1, :-1] + qx[:-1, 1:] + qx[1:, :-1] + qx[1:, 1:])
        nqx, nqy = np.zeros_like(qx), np.zeros_like(qy)
        nqx[:, 1:-1] = face(qx[:, 1:-1], hfx, (h[:, 1:] - h[:, :-1]) / dx, qpx)
        # y faces: q positive south, S = (eta_south - eta_north) / dx
        nqy[1:-1, :] = face(qy[1:-1, :], hfy, (h[1:, :] - h[:-1, :]) / dx, qpy)
        out = (np.maximum(nqx[:, 1:], 0) - np.minimum(nqx[:, :-1], 0)
               + np.maximum(nqy[1:, :], 0) - np.minimum(nqy[:-1, :], 0)) * dt * dx
        f = np.where(out > h * dx * dx, h * dx * dx / np.maximum(out, 1e-300), 1.0)
        nqx[:, 1:-1] *= np.where(nqx[:, 1:-1] > 0, f[:, :-1], f[:, 1:])
        nqy[1:-1, :] *= np.where(nqy[1:-1, :] > 0, f[:-1, :], f[1:, :])
        h = np.maximum(h + dt / dx * (nqx[:, :-1] - nqx[:, 1:] + nqy[:-1, :] - nqy[1:, :]), 0.0)
        qx, qy, t = nqx, nqy, t + dt
        hmax = np.maximum(hmax, h)
    return hmax


def test_nit_r1_subedge_is_the_acc_scheme_on_a_flat_dam_break():
    """Spec gate: NIT at r = 1 with the subedge face rule (crests off) is ACC with theta 1 on a
    flat bed: maximum depths within 1 mm of the spec's ACC step (and of engine_acc9 when this
    copy of Boann has it)."""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="nit_db_")
    try:
        z = np.zeros((20, 80))
        h0 = np.where(np.arange(80)[None, :] < 20, 2.0, 0.0) + np.zeros(z.shape)
        par = _deck(os.path.join(d, "nit"), z, 5.0, 300.0, start=h0, n=0.03,
                    extra=("subgrid 1", "facerule subedge", "nitcrests 0"))
        _run(par)
        got = _read_asc(os.path.join(d, "nit", "results", "run.max"))
        want = _spec_acc_dam_break(h0, 5.0, 0.03, 300.0, 5.0)
        assert np.nanmax(np.abs(got - want)) <= 1e-3 + 5e-4, np.nanmax(np.abs(got - want))
        try:
            from boann.hydro import engine_acc9
        except ImportError:
            return
        par = _deck(os.path.join(d, "acc9"), z, 5.0, 300.0, start=h0, n=0.03)
        engine_acc9.run_par(par, backend="cpu")
        a9 = _read_asc(os.path.join(d, "acc9", "results", "run.max"))
        assert np.nanmax(np.abs(got - a9)) <= 1e-3, np.nanmax(np.abs(got - a9))
    finally:
        shutil.rmtree(d, True)


def test_nit_cpu_build_gives_the_same_answer_on_any_core_count():
    _need_cpu_build()
    from boann.hydro.cases import valley_deck
    d = tempfile.mkdtemp(prefix="nit_cores_")
    try:
        runs = []
        for threads in ("1", "4"):
            f = os.path.join(d, threads)
            par = valley_deck(f, ny=160, nx=200, dx=5.0, sim_s=900.0, extra=("subgrid 2",))
            with _Env(DAMSAFETY_MF_OPENMP="1", DAMSAFETY_MF_THREADS=threads):
                _run(par)
            runs.append(os.path.join(f, "results"))
        for name in sorted(os.listdir(runs[0])):
            a = open(os.path.join(runs[0], name), "rb").read()
            b = open(os.path.join(runs[1], name), "rb").read()
            assert a == b, name
    finally:
        shutil.rmtree(d, True)


def _f64_vs(run32, tag):
    """CSI at 0.1 m and the largest depth difference of a float32 run against the float64 CPU
    build on the test valley (r = 4, 30 min)."""
    from boann.hydro.cases import valley_deck
    d = tempfile.mkdtemp(prefix="nit_" + tag + "_")
    try:
        res, stats = [], []
        for name, fn in (("f64", lambda p: _run(p)), (tag, run32)):
            f = os.path.join(d, name)
            par = valley_deck(f, sim_s=1800.0, extra=("subgrid 4",))
            stats.append(fn(par))
            res.append(_read_asc(os.path.join(f, "results", "run.max")))
        a, b = (np.nan_to_num(x) for x in res)
        wa, wb = a >= 0.1, b >= 0.1
        return (wa & wb).sum() / max((wa | wb).sum(), 1), float(np.abs(a - b)[wa | wb].max()), stats
    finally:
        shutil.rmtree(d, True)


def test_nit_float32_build_stays_within_a_centimetre_of_float64():
    """The float32 CPU build (the same kernel source the Apple GPU runs) against float64."""
    _need_cpu_build()
    csi, worst, st = _f64_vs(lambda p: _run(p, precision="f32"), "f32")
    assert st[0]["precision"] == "float64" and st[1]["precision"] == "float32", st
    assert csi >= 0.99 and worst < 0.01, (csi, worst)


def test_nit_metal_gpu_stays_within_a_centimetre_of_the_cpu_build():
    from boann.hydro import backends as mfb
    ok, why = mfb.metal_available()
    if not ok:
        raise Skip("no Metal GPU here ({})".format(why))
    _need_cpu_build()
    en = _mods()[0]
    csi, worst, st = _f64_vs(lambda p: en.run_par(p, backend="metal"), "metal")
    assert st[1]["backend"] == "metal", st[1]
    print("  NIT Metal vs CPU float64: CSI {:.4f}, largest depth difference {:.4f} m".format(
        csi, worst))
    assert csi >= 0.99 and worst < 0.01, (csi, worst)


def test_nit_sinuosity_is_opt_in_and_the_barrier_scan_on():
    """Channel sinuosity friction runs only with "nitsinuosity 1" (Lake Delhi: it raised the
    surveyed marks 0.45 ft); the hidden-barrier scan runs by default."""
    _need_cpu_build()
    from boann.hydro.cases import valley_deck
    d = tempfile.mkdtemp(prefix="nit_sin_")
    try:
        s0 = _run(valley_deck(os.path.join(d, "a"), sim_s=600.0, extra=("subgrid 4",)))
        s1 = _run(valley_deck(os.path.join(d, "b"), sim_s=600.0,
                              extra=("subgrid 4", "nitsinuosity 1")))
        assert s0["sinuosity"] == "off" and isinstance(s1["sinuosity"], dict), (s0, s1)
        assert isinstance(s0["auto_crests"], dict), s0["auto_crests"]
    finally:
        shutil.rmtree(d, True)


def test_nit_subedge_roughness_weights_are_one_for_a_uniform_n():
    """14.2.0: with one n everywhere the per-sub-edge weights are exactly 1 and the weighted
    ladders are the plain ladders bit for bit; a rough sub-edge (n doubled) carries half the
    conveyance term of a smooth one at the same depth."""
    _en, _nb, _nr, nt = _mods()
    rng = np.random.default_rng(11)
    z = rng.uniform(0.0, 2.0, (16, 24))
    n = np.full(z.shape, 0.05)
    nx_, ny_ = nt.subedge_n(n, 4)
    assert nx_.shape == (4, 7, 4) and ny_.shape == (5, 6, 4)
    wx, wy = nt.roughness_weights(nx_, ny_, np.full((4, 6), 0.05))
    assert (wx == 1.0).all() and (wy == 1.0).all()
    t = nt.Tables(z, 4, 1.0, conv_levels=16)
    cx, cy = t.cx.copy(), t.cy.copy()
    t.weight_ladders(wx, wy)
    assert np.array_equal(cx, t.cx) and np.array_equal(cy, t.cy)
    # one face, two sub-edges at the same sill: n 0.05 and 0.10 against a face n of 0.05
    lad = nt.conv_ladders(np.zeros((1, 2)), 8, 2.0, weights=np.array([[1.0, 0.5]]))
    _sd, sk = nt.conv_lookup(lad, np.array([1.0]))
    assert abs(sk[0] - 1.5) < 1e-9, sk
    t0 = nt.Tables(z, 4, 1.0)
    try:
        t0.weight_ladders(wx, wy)
        raise AssertionError("weights without ladders should be refused")
    except ValueError:
        pass


def test_nit_subedge_roughness_kernel_equals_the_float64_reference():
    """14.2.0: "nitsubn 1" (each sub-edge at its own fine n) turns the ladders on, and the compiled
    kernel gives the float64 reference's answer step for step."""
    _need_cpu_build()
    en, nb, nr, _nt = _mods()
    d = tempfile.mkdtemp(prefix="nit_subn_")
    try:
        par = _mixed_deck(d, extra=("subgrid 4", "nitsubn 1"))
        n = np.where(np.arange(64)[None, :] % 7 < 3, 0.03, 0.12) + np.zeros((48, 1))
        n[20:24, :] = 0.025
        _asc(os.path.join(d, "run.n.asc"), n, 2.0)
        open(par, "a").write("manningfile run.n.asc\n")
        deck = en.Deck(par)
        assert deck.sub_n and deck.conv_levels == en.DEFAULT_CONV_LEVELS
        assert any("nitsubn" in x for x in deck.notes)
        m = en.Model(deck, nb.make_backend("cpu"))
        rec = m.records["sub_n"]
        assert rec["faces_weighted"] > 0 and rec["weight_min"] < 1.0 < rec["weight_max"], rec
        ser = [(np.asarray(ts), np.asarray(vs) * (deck.dxf / m.t.dx if k == 0 else 1.0))
               for k, (ts, vs) in enumerate(deck.series)]
        ref = nr.Model(m.t, m.ok, m.ncell, series=ser, points=m.points, ekind=m.ekind,
                       elev=m.elev, eser=np.where(m.ekind == 3, m.eser, -1),
                       face_rule=deck.rule, cfl=deck.cfl, dt_max=deck.dt_max)
        ref.V, ref.eta = m.ref.V.copy(), m.ref.eta.copy()
        ref.V0 = ref.volume()
        t = 0.0
        for _ in range(300):
            out = m.batch(t, 600.0, 1)
            ref.step(float(m.a["cst"][nb.C["DT"]]))
            t = out["t"]
        eta = m.a["eta"].reshape(m.nyc, m.nxc)
        assert np.abs(eta - ref.eta).max() < 1e-10, np.abs(eta - ref.eta).max()
        assert abs(ref.mass_error()) < 1e-8 * max(ref.vol_in, 1.0), ref.mass_error()
    finally:
        shutil.rmtree(d, True)


def test_nit_subedge_roughness_is_off_by_default_and_moves_the_answer_on_mixed_n():
    """14.2.0: no "nitsubn" is the old answer; on the valley's smooth channel and rough banks it
    moves the depths, keeps the volume, and with a uniform n it is the ladder run bit for bit."""
    _need_cpu_build()
    from boann.hydro.cases import valley_deck
    d = tempfile.mkdtemp(prefix="nit_subnrun_")
    try:
        def run(tag, *extra, nfile=True):
            f = os.path.join(d, tag)
            s = _run(valley_deck(f, sim_s=1200.0, nfile=nfile, extra=("subgrid 8",) + extra))
            return s, _read_asc(os.path.join(f, "results", "run.max"))
        s0, h0 = run("lad", "nitconvtable 32")
        assert s0["sub_n"] == "off"
        s1, h1 = run("subn", "nitsubn 1")
        assert s1["conv_levels"] == 32 and s1["sub_n"]["faces_weighted"] > 0
        assert not np.array_equal(h0, h1, equal_nan=True)
        assert abs(s1["mass_error_m3"]) < 1e-9 * max(s1["injected_m3"], 1.0), s1
        _s, u0 = run("ulad", "nitconvtable 32", nfile=False)
        _s, u1 = run("usubn", "nitsubn 1", nfile=False)
        assert np.array_equal(u0, u1, equal_nan=True)
    finally:
        shutil.rmtree(d, True)


def test_nit_downscale_grows_into_low_ground_beside_the_flood_but_not_past_a_ridge():
    """14.2.0 downscale.py: the nearest method is NIT's own .max; bilinear reaches half a cell
    into the dry cell next door (dry centres take no weight); costgrow wets low ground in the dry cell next door, stops at a ridge and after
    `grow` coarse cells, and never adds a pixel the wet set cannot reach."""
    from boann.hydro import downscale as ds
    dxf = 1.0
    z = np.full((4, 16), 5.0)             # one row of four 4 x 4 cells
    z[:, 0:4] = 1.0                       # cell 0: wet, level 2
    z[:, 4:8] = 1.5                       # cell 1: dry in the model, ground below the level
    z[:, 8:12] = 1.5                      # cell 2: low too, two cells away
    z[1:3, 12:16] = 1.0                   # cell 3: a pit behind a ridge (rows 0 and 3 high)
    wse = np.array([[2.0, np.nan, np.nan, np.nan]])
    geo = dict(xll_c=0.0, ytop_c=4.0, dxc=4.0, xll_f=0.0, ytop_f=4.0, dxf=dxf)
    h_n, _w, _i = ds.downscale(wse, z, method="nearest", **geo)
    assert np.allclose(h_n[:, 0:4], 1.0) and not h_n[:, 4:].any()
    h_b, _w, _i = ds.downscale(wse, z, method="bilinear", **geo)
    assert np.allclose(h_b[:, 0:4], 1.0) and np.allclose(h_b[:, 4:6], 0.5), h_b
    assert not h_b[:, 6:].any()            # the bilinear level reaches half a cell past the wet one
    h_c, _w, info = ds.downscale(wse, z, method="costgrow", grow_cells=1, **geo)
    assert np.allclose(h_c[:, 4:8], 0.5) and not h_c[:, 8:].any(), h_c
    assert info["wet_px"] == 32 and info["native_wet_px"] == 16
    h_g, _w, _i = ds.downscale(wse, z, method="costgrow", grow_cells=3, **geo)
    assert np.allclose(h_g[:, 8:12], 0.5)
    # the pit in cell 3 is below the grown level but walled off from the flood: stays dry
    z2 = z.copy()
    z2[:, 11] = 9.0                        # a ridge closing cell 2 from cell 3
    h_r, _w, _i = ds.downscale(wse, z2, method="costgrow", grow_cells=4, **geo)
    assert not h_r[:, 11:].any() and h_r[:, 8:11].all()
    # a sloping surface between two wet cells: bilinear, no stair step
    zz = np.zeros((4, 8))
    hb, _w, _i = ds.downscale(np.array([[2.0, 4.0]]), zz, xll_c=0.0, ytop_c=4.0, dxc=4.0,
                              xll_f=0.0, ytop_f=4.0, dxf=1.0, method="bilinear")
    assert np.allclose(hb[0], [2.0, 2.0, 2.25, 2.75, 3.25, 3.75, 4.0, 4.0]), hb[0]


def test_nit_downscale_writes_extra_outputs_and_leaves_max_alone():
    """14.2.0: "nitdownscale" writes .ds.max / .ds.mxe and changes no other result; off by
    default; a bad method is refused."""
    _need_cpu_build()
    en = _mods()[0]
    from boann.hydro.cases import valley_deck
    d = tempfile.mkdtemp(prefix="nit_ds_")
    try:
        def run(tag, *extra):
            f = os.path.join(d, tag)
            s = _run(valley_deck(f, sim_s=1200.0, extra=("subgrid 4",) + extra))
            return s, os.path.join(f, "results")
        s0, r0 = run("off")
        assert s0["downscale"] == "off" and not os.path.exists(os.path.join(r0, "run.ds.max"))
        s1, r1 = run("on", "nitdownscale")
        assert s1["downscale"]["method"] == "bilinear"
        for k in ("run.max", "run.mxe", "run.inittm", "run.maxVc"):
            assert open(os.path.join(r0, k)).read() == open(os.path.join(r1, k)).read(), k
        h, g = _read_asc(os.path.join(r1, "run.max")), _read_asc(os.path.join(r1, "run.ds.max"))
        wet_h, wet_g = np.nan_to_num(h) > 1e-3, np.nan_to_num(g) > 1e-3
        assert wet_g.sum() >= wet_h.sum() * 0.98 and s1["downscale"]["wet_px"] == wet_g.sum()
        try:
            en.Deck(valley_deck(os.path.join(d, "bad"), extra=("subgrid 4", "nitdownscale cubic")))
            raise AssertionError("a bad method should be refused")
        except en.EngineError:
            pass
    finally:
        shutil.rmtree(d, True)


def test_nit_replaces_the_old_subgrid_words():
    from boann.hydro import cli
    for w in ("subli", "gpu-subli", "nit", "gpu-nit"):
        assert cli.solver_key(w) == "nit", w
