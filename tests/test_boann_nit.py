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
    if not (mfb.prebuilt_available() or mfb.find_compiler()):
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


def _ref_step(ref, m, C):
    """The reference's copy of the step the kernels just took (15.0.0: the full step its faces were
    updated over, how far the discharges go, and whether it moved the rest of one)."""
    dt, full, w, rest, part = (float(m.a["cst"][C[k]]) for k in ("DT", "FULL", "W", "REST", "PART"))
    ref.step(dt, full, w, rest != 0.0, part)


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
            _ref_step(ref, m, nb.C)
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
            _ref_step(ref, m, nb.C)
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
            _ref_step(ref, m, nb.C)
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
            _ref_step(ref, m, nb.C)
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


def _spec_acc_dam_break(h0, dx, n, events, dt_max, cfl=0.7):
    """Maximum depth of the spec's ACC (theta 1, closed walls, flat bed) on a dam break, written
    here from the Boann 9.0 spec's ACC section alone (face update, limiter, continuity, time step;
    15.0.0: the full step is held, and an event only splits its volume update) as the oracle for
    the NIT r = 1 gate. events: the times a step must land on; the last is the end."""
    g, h_dry, h_vel, h_max = 9.81, 1e-3, 0.01, 10.0
    h = h0.astype(np.float64).copy()
    ny, nx = h.shape
    qx, qy = np.zeros((ny, nx + 1)), np.zeros((ny + 1, nx))
    hmax, t, hold, part = h.copy(), 0.0, 0.0, 0.0
    alpha = min(cfl, 0.7)
    while t < events[-1] - 1e-9:
        to = min(e for e in events if e > t + 1e-9) - t
        hfx = np.maximum(h[:, :-1], h[:, 1:])
        hfy = np.maximum(h[:-1, :], h[1:, :])
        ux = np.zeros_like(qx)
        ux[:, 1:-1] = np.where(hfx > h_vel, np.abs(qx[:, 1:-1]) / np.maximum(hfx, h_vel), 0.0)
        uy = np.zeros_like(qy)
        uy[1:-1, :] = np.where(hfy > h_vel, np.abs(qy[1:-1, :]) / np.maximum(hfy, h_vel), 0.0)
        u = np.maximum.reduce([ux[:, :-1], ux[:, 1:], uy[:-1, :], uy[1:, :]])
        wet = h > h_dry
        c = np.where(wet, np.sqrt(g * h) + u, 0.0)
        top = dx / c.max() if wet.any() else 1e30
        lim = min(min(alpha / 0.98, 0.7) * top, dt_max)     # the longest step the wave limit allows
        pick = min(min(alpha, 0.98 * 0.7) * top, dt_max)    # the one to hold
        rest = 0.0 < part <= 1.05 * lim
        if not rest:
            if not hold:
                hold = to / max(np.ceil(to / pick - 1e-4), 1.0)     # a whole fraction, if near
                hold = pick if hold * 1.05 < pick else hold
            full = left = part = min(hold, 1.05 * lim)
            if hold > lim * 1.0002 or pick > 1.2 * hold:   # a new step next: this one ends half way
                part, hold = 0.5 * full, 0.0
        dt = to if to <= part + 1e-4 * full else part
        part = part - dt if part - dt > 1e-4 * full else 0.0
        w = 1.0 if part == 0.0 and left - dt < 0.25 * full else dt / left   # the discharges' share
        left = left - dt

        def face(q, hf, S, qp):
            hc = np.minimum(hf, h_max)
            # 13.0.0: friction on the new discharge, q (1 + c |q|) = num solved exactly, then one
            # pass with the transverse mean qp held (2-D friction)
            num = q - g * hc * full * S
            c = g * full * n * n / np.maximum(hc, h_dry) ** (7.0 / 3.0)
            q1 = 2.0 * num / (1.0 + np.sqrt(1.0 + 4.0 * c * np.abs(num)))
            qn = np.where(qp == 0.0, q1, num / (1.0 + c * np.sqrt(q1 * q1 + qp * qp)))
            return np.where(hf > h_dry, qn, 0.0)
        qpx = 0.25 * (qy[:-1, :-1] + qy[1:, :-1] + qy[:-1, 1:] + qy[1:, 1:])
        qpy = 0.25 * (qx[:-1, :-1] + qx[:-1, 1:] + qx[1:, :-1] + qx[1:, 1:])
        if rest:                                            # the full step's faces stand
            nqx, nqy = raw[0].copy(), raw[1].copy()
        else:
            nqx, nqy = np.zeros_like(qx), np.zeros_like(qy)
            nqx[:, 1:-1] = face(qx[:, 1:-1], hfx, (h[:, 1:] - h[:, :-1]) / dx, qpx)
            # y faces: q positive south, S = (eta_south - eta_north) / dx
            nqy[1:-1, :] = face(qy[1:-1, :], hfy, (h[1:, :] - h[:-1, :]) / dx, qpy)
            raw = nqx.copy(), nqy.copy()
        out = (np.maximum(nqx[:, 1:], 0) - np.minimum(nqx[:, :-1], 0)
               + np.maximum(nqy[1:, :], 0) - np.minimum(nqy[:-1, :], 0)) * dt * dx
        f = np.where(out > h * dx * dx, h * dx * dx / np.maximum(out, 1e-300), 1.0)
        nqx[:, 1:-1] *= np.where(nqx[:, 1:-1] > 0, f[:, :-1], f[:, 1:])
        nqy[1:-1, :] *= np.where(nqy[1:-1, :] > 0, f[:-1, :], f[1:, :])
        h = np.maximum(h + dt / dx * (nqx[:, :-1] - nqx[:, 1:] + nqy[:-1, :] - nqy[1:, :]), 0.0)
        qx, qy = (np.where((w < 1.0) & (r != 0.0), a + w * (b - a), b)
                  for a, b, r in zip((qx, qy), (nqx, nqy), raw))
        t += dt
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
        want = _spec_acc_dam_break(h0, 5.0, 0.03, (300.0,), 5.0)
        assert np.nanmax(np.abs(got - want)) <= 1e-3 + 5e-4, np.nanmax(np.abs(got - want))
        # 15.0.0: the same with a snapshot every 7 s, which splits most of the full steps
        par = _deck(os.path.join(d, "ev"), z, 5.0, 300.0, start=h0, n=0.03,
                    extra=("subgrid 1", "facerule subedge", "nitcrests 0", "saveint 7"))
        _run(par)
        ev = _read_asc(os.path.join(d, "ev", "results", "run.max"))
        want = _spec_acc_dam_break(h0, 5.0, 0.03, [7.0 * k for k in range(1, 43)] + [300.0], 5.0)
        assert np.nanmax(np.abs(ev - want)) <= 1e-3 + 5e-4, np.nanmax(np.abs(ev - want))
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


def _rain_kept(z, start, dx, rate, sim, run, extra=()):
    """(the share of the booked rain a closed deck holds at the end, booked rain m3, its share of what
    fell, the stats) of a float32 run, 2 x 2 fine cells to a coarse one."""
    d = tempfile.mkdtemp(prefix="nit_r32_")
    try:
        k = np.ones((2, 2))
        s = run(_deck(d, np.kron(z, k), dx / 2.0, sim, start=np.kron(start, k), n=0.04, massint=600.0,
                      rain="c\n2 seconds\n{0} 0\n{0} 1e6\n".format(rate), extra=("subgrid 2",) + extra))
        log = np.loadtxt(os.path.join(d, "results", "run.mass"), skiprows=1, ndmin=2)
    finally:
        shutil.rmtree(d, True)
    assert s["precision"] == "float32", s["precision"]
    assert log[-1, 11] == round(s["rain_m3"], 4), (log[-1, 11], s["rain_m3"])     # Rain-Inf+Evap
    held = s["final_volume_m3"] - s["start_volume_m3"]
    fell = s.get("rain_gross_m3", s["rain_m3"]) / (rate / 3.6e6 * sim * z.size * dx * dx)
    return held / s["rain_m3"], fell, s


def _deep_rain_keeps_its_volume(run, sim=7200.0):
    for depth, dx, rate in ((5.0, 5.0, 5.0), (17.3, 10.0, 5.0), (40.0, 5.0, 5.0), (40.0, 10.0, 1.0),
                            (150.0, 20.0, 5.0)):
        flat = np.zeros((6, 6))
        kept, fell, s = _rain_kept(flat, flat + depth, dx, rate, sim, run)
        assert abs(kept - 1.0) < 1e-3, (depth, dx, rate, kept, s["rain_m3"])
        assert abs(fell - 1.0) < 0.01, (depth, dx, rate, fell)


def test_nit_float32_rain_keeps_its_volume():
    """15.0.0: the GPUs' arithmetic adds all the rain. At a constant step every cell of a deep pool
    rounded the same few litres on its thousands of cubic metres the same way each step: 5 mm/h on 40 m of
    water was lost whole (14.19.1 too), and on 17 m two thirds too much was made. On still pools up to 150 m
    deep, and on one that takes the runoff of the ground round it, without and with losses, whose cells
    each get a share."""
    _need_cpu_build()
    from test_boann_acc9 import _rain_pool

    def run(par):
        return _run(par, precision="f32")
    _deep_rain_keeps_its_volume(run)
    z, h = _rain_pool(22, 21)
    for extra in ((), ("saveint 7",), ("losses scs", "cn 80"),
                  ("losses greenampt", "ga_ks 1", "ga_psi 100", "ga_dtheta 0.2", "lossint 60")):
        kept, fell, s = _rain_kept(z, h, 90.0, 20.0, 7200.0, run, extra)
        assert abs(kept - 1.0) < 1e-5, (extra, kept, s["rain_m3"])
        assert abs(fell - 1.0) < 1e-3, (extra, fell)
        assert not extra[1:] or 0.1 < s["rain_m3"] / s["rain_gross_m3"] < 0.9, (extra, s["rain_m3"])


def test_nit_float32_lands_on_every_event():
    """15.0.0: the GPUs' arithmetic lands on times float32 cannot hold exactly: snapshots every 7.3 s and
    the end of the run. It stopped with "made no progress" there."""
    _need_cpu_build()
    from boann.hydro import engine_nit as en
    z = np.zeros((8, 20))
    d = tempfile.mkdtemp(prefix="nit_land_")
    try:
        for sim, every in ((600.0, 7.3), (600.1, 600.1), (3600.7, 900.3)):
            f = os.path.join(d, "{:g}".format(sim))
            st = en.run_par(_deck(f, z, 30.0, sim, bci="P 75 75 QVAR in\n",
                                  bdy="x\nin\n2 seconds\n0.5 0\n0.5 1e5\n", start=z + 3.0,
                                  extra=("subgrid 2", "saveint {}".format(every))),
                            backend="cpu", precision="f32")
            snaps = [p for p in os.listdir(os.path.join(f, "results")) if p.endswith(".wd")]
            assert st["precision"] == "float32" and len(snaps) == int(sim / every + 1e-9) + 1, (
                sim, every, sorted(snaps))
    finally:
        shutil.rmtree(d, True)


def test_nit_float32_clock_keeps_time_for_days():
    """15.0.0: over a day at a step of half a second an inflow puts its hydrograph's volume in. The
    float32 clock rounded each step it added the same way, and ran up to 1.6 % fast or slow."""
    _need_cpu_build()
    from boann.hydro import engine_nit as en
    d = tempfile.mkdtemp(prefix="nit_clock_")
    sim, dx, q = 86400.0, 5.0, 0.004
    z = np.zeros((12, 12))
    try:
        st = en.run_par(_deck(d, z, dx / 2, sim, bci="P 16.25 16.25 QVAR in\n",
                              bdy="x\nin\n2 seconds\n{0} 0\n{0} {1}\n".format(q, sim),
                              start=z + 9.7, extra=("subgrid 2",), massint=sim / 10),
                        backend="cpu", precision="f32")
        want = q * dx / 2 * sim
        assert st["precision"] == "float32"
        assert abs(st["injected_m3"] - want) < 2e-4 * want, (st["injected_m3"], want, st["steps"])
    finally:
        shutil.rmtree(d, True)


def test_nit_rows_stand_on_the_first_step_past_their_time():
    """15.0.0: a .mass row is at most a step late also where the step grows fast, a column of water 30 m
    high collapsing from a first step of a tenth of a second."""
    _need_cpu_build()
    z = np.zeros((60, 60))
    h = z.copy()
    h[28:34, 28:34] = 30.0
    for every in (5.0, 17.0, 60.0):
        d = tempfile.mkdtemp(prefix="nit_rows_")
        try:
            _run(_deck(d, z, 5.0, 1800.0, bci="N 0 999 FREE\nE 0 999 FREE\n", start=h,
                       extra=("subgrid 2", "initial_tstep 60"), massint=every))
            r = np.loadtxt(os.path.join(d, "results", "run.mass"), skiprows=1)
            t, dt = r[:, 0], r[:, 1]
            due = (np.floor((t[:-1] + 2e-3) / every) + 1.0) * every
            late = (t[1:] - due) / dt[1:]
            assert len(t) > 25 and late.max() < 1.1, (every, late.max(), t[1:][late.argmax()])
        finally:
            shutil.rmtree(d, True)


def test_nit_float32_losses_give_each_cell_its_share():
    """15.0.0: rain that falls in whole parcels keeps every cell's share of it. Still pools behind walls,
    each its own depth and curve number, end as much deeper as in float64."""
    _need_cpu_build()
    depth = np.array([[2.0, 9.0, 31.0], [17.3, 40.0, 5.0]])
    cn = np.array([[70.0, 80.0, 90.0], [85.0, 75.0, 95.0]])
    z, h, c = np.full((7, 10), 60.0), np.zeros((7, 10)), np.full((7, 10), 80.0)
    for (j, i), dep in np.ndenumerate(depth):
        at = np.s_[1 + 3 * j:3 + 3 * j, 1 + 3 * i:3 + 3 * i]
        z[at], h[at], c[at] = 0.0, dep, cn[j, i]
    k, rise = np.ones((2, 2)), {}
    d = tempfile.mkdtemp(prefix="nit_share_")
    try:
        for prec in (None, "f32"):
            f = os.path.join(d, str(prec))
            os.makedirs(f)
            _asc(os.path.join(f, "cn.asc"), np.kron(c, k), 5.0)
            _run(_deck(f, np.kron(z, k), 5.0, 14400.0, start=np.kron(h, k), n=0.04,
                       rain="c\n2 seconds\n20 0\n20 1e6\n",
                       extra=("subgrid 2", "losses scs", "cnfile cn.asc", "restartint 14000")),
                 precision=prec)
            with np.load(os.path.join(f, "results", "run.restart.npz")) as ck:
                V = ck["a__V"].astype(float).reshape(z.shape)
            rise[prec] = (V / 100.0 - h)[z == 0.0]
    finally:
        shutil.rmtree(d, True)
    assert rise[None].max() > 3.0 * rise[None].min() > 0.005, rise[None]
    assert np.abs(rise["f32"] - rise[None]).max() < 2e-5, (rise["f32"], rise[None])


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
    _deep_rain_keeps_its_volume(lambda p: en.run_par(p, backend="metal"), sim=1800.0)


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
            _ref_step(ref, m, nb.C)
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


def test_nit_deep_pool_does_not_ring():
    """15.0.0: 5 m of water, a snapshot a minute. 2 cm waves stay centimetres and a 50 m3/s inflow
    lifts the pool by its volume and a first splash: steps cut to land on the snapshots, and a step
    that followed the pool's own ripples, pumped both to many metres. Volume to round-off."""
    _need_cpu_build()
    ny, nx, dx = 12, 21, 10.0
    x, y = (np.arange(2 * nx) + 0.5) / (2 * nx), (np.arange(2 * ny) + 0.5) / (2 * ny)
    z = np.zeros((2 * ny, 2 * nx))
    d = tempfile.mkdtemp(prefix="nit_ring_")
    try:
        for mx, my in ((5, 3), (20, 11)):
            a = 0.02 * np.cos(np.pi * mx * x)[None, :] * np.cos(np.pi * my * y)[:, None]
            f = os.path.join(d, "m{}".format(mx))
            _run(_deck(f, z, dx / 2, 1200.0, start=5.0 + a,
                       extra=("subgrid 2", "saveint 60", "initial_tstep 10")))
            top = np.nanmax(_read_asc(os.path.join(f, "results", "run.max")))
            assert top < 5.2, (mx, my, top)
        f = os.path.join(d, "in")
        s = _run(_deck(f, z, dx / 2, 600.0, start=z + 5.0, bci="P 105 55 QVAR in\n",
                       bdy="x\nin\n2 seconds\n5 0\n5 1e6\n",
                       extra=("subgrid 2", "saveint 60", "initial_tstep 10")))
        got = _read_asc(os.path.join(f, "results", "run.max"))
        rise = 50.0 * 600.0 / (ny * nx * dx * dx)
        assert np.nanmedian(got) < 5.0 + rise + 0.5, (np.nanmedian(got), rise)
        assert abs(s["mass_error_m3"]) < 1e-9 * 5.0 * ny * nx * dx * dx, s
    finally:
        shutil.rmtree(d, True)


def test_nit_valley_peak_is_the_same_at_any_cfl():
    """15.0.0: nothing the step does to keep pools from ringing may hold a steady river up: the peak
    depth of the valley case is the same at cfl 0.7 as at 0.3, where a pool never rang as fast (a
    first try at a rule for two-cell waves kept itself going there, 0.36 m too deep)."""
    _need_cpu_build()
    from boann.hydro import cases
    d = tempfile.mkdtemp(prefix="nit_steady_")
    try:
        got = []
        for cfl in ("0.7", "0.3"):
            f = os.path.join(d, cfl)
            _run(cases.valley_deck(f, sim_s=5400.0, extra=("subgrid 2", "cfl " + cfl)))
            got.append(_read_asc(os.path.join(f, "results", "run.max")))
        assert np.nanmax(np.abs(got[0] - got[1])) < 0.1, np.nanmax(np.abs(got[0] - got[1]))
    finally:
        shutil.rmtree(d, True)


def test_nit_interleaved_events_do_not_pump_a_deep_pool():
    """15.0.0: an inflow into a 10 m deep pool of 180 m cells, with a snapshot a minute and series
    knots every 10 s from 3 s or every 20 s from 7 s, which interleave: the pool rises by the inflow
    (1.43 m; 0.1 m more at the source) and no more, whatever the batches. Steps cut at each event took
    it to 32 m, steps made equal up to the next one to 14 m. And 2 cm waves beside a pit whose level
    swings the wave limit stay centimetres: the step before each change of the held one goes half
    way (metres without)."""
    _need_cpu_build()
    from boann.hydro import engine_nit as en
    from test_boann_acc9 import _swing_deck
    two = np.ones((2, 2))
    ex = ("subgrid 2", "saveint 60", "initial_tstep 10")
    d = tempfile.mkdtemp(prefix="nit_ev_")
    keep = en.BATCH_STEPS
    try:
        z = np.zeros((24, 42))
        for first, every in ((3.0, 10.0), (7.0, 20.0)):
            t = [0.0] + list(np.arange(first, 7200.0 + every, every))
            bdy = "x\nin\n{} seconds\n".format(len(t)) + "".join(
                "{:.6f} {:g}\n".format(18.0 * (1 + 1e-4 * (i % 2)), x) for i, x in enumerate(t))
            got = []
            for n in (keep, 1):
                en.BATCH_STEPS = n
                f = os.path.join(d, "p{:g}_{}".format(first, n))
                s = _run(_deck(f, z, 90.0, 7200.0, start=z + 10.0, n=0.04, extra=ex,
                               bci="P 1845 1035 QVAR in\n", bdy=bdy))
                got.append(_read_asc(os.path.join(f, "results", "run.max")))
                rise = s["injected_m3"] / (z.size * 90.0 * 90.0)
                assert np.nanmax(got[-1]) < 10.0 + rise + 0.2, (first, n, np.nanmax(got[-1]), rise)
                assert abs(s["mass_error_m3"]) < 1e-9 * 10.0 * z.size * 90.0 * 90.0, s
            assert np.array_equal(got[0], got[1], equal_nan=True), first
        en.BATCH_STEPS = keep
        for swing in (0.6, 4.0):
            z, h, bci, bdy = _swing_deck(60.0, swing, 3600.0)
            f = os.path.join(d, "swing{:g}".format(swing))
            _run(_deck(f, np.kron(z, two), 5.0, 3600.0, start=np.kron(h, two), n=0.04, bci=bci,
                       bdy=bdy, extra=ex))
            top = np.nanmax(_read_asc(os.path.join(f, "results", "run.max"))[:, :42])
            assert top < 5.1, (swing, top)
    finally:
        en.BATCH_STEPS = keep
        shutil.rmtree(d, True)


def test_nit_no_step_passes_the_wave_limit():
    """15.0.0: a held step, and the rest of one, never run on past the wave and storage limits when
    they fall: a pit's level jumps from 0.5 to 20 m between two rain knots. Each step is at most 1.05 of
    the limits (cfl 0.7) of the state it starts from."""
    _need_cpu_build()
    from boann.hydro import engine_nit as en
    from boann.hydro import nit_backend as nb
    from test_boann_acc9 import _jump_deck
    two = np.ones((2, 2))
    z, h, bci, bdy, rain = _jump_deck()
    d = tempfile.mkdtemp(prefix="nit_lim_")
    keep, batch, seen = en.BATCH_STEPS, en.Model.batch, []

    def one(self, *a, **kw):
        wave, rate = (float(self.a["cst"][nb.C[k]]) for k in ("WSIG", "RATE"))
        out = batch(self, *a, **kw)
        if max(wave / 10.0, rate) > 0.0:
            seen.append(float(self.a["cst"][nb.C["LASTDT"]]) * max(wave / 10.0, rate))
        return out
    try:
        en.BATCH_STEPS, en.Model.batch = 1, one
        _run(_deck(d, np.kron(z, two), 5.0, 400.0, start=np.kron(h, two), n=0.04, bci=bci, bdy=bdy,
                   rain=rain, extra=("subgrid 2", "initial_tstep 10")))
        assert len(seen) > 100 and max(seen) <= 0.7 * 1.05 * (1 + 1e-9), (len(seen), max(seen))
    finally:
        en.BATCH_STEPS, en.Model.batch = keep, batch
        shutil.rmtree(d, True)


def test_nit_dense_events_do_not_damp_a_resolved_wave():
    """15.0.0: a long wave on a rising pool keeps the height it has without events when rain knots come
    every 2 s, closer together than the step: the half-way step before a change of the held one is
    taken once."""
    _need_cpu_build()
    from test_boann_acc9 import _seiche_deck, _wave_left
    two = np.ones((2, 2))
    d = tempfile.mkdtemp(prefix="nit_wave_")
    try:
        got = []
        for every in (0, 2):
            z, h, rain, sim, period, height = _seiche_deck(every)
            f = os.path.join(d, str(every))
            _run(_deck(f, np.kron(z, two), 45.0, float(sim), start=np.kron(h, two), n=1e-4, rain=rain,
                       extra=("subgrid 2", "saveint {}".format(round(period / 8)),
                              "initial_tstep 10")))
            got.append(_wave_left(os.path.join(f, "results"), height, 9))
        assert got[0] > 0.9 and abs(got[1] - got[0]) < 0.05, got
    finally:
        shutil.rmtree(d, True)


def test_nit_dam_break_peaks_do_not_depend_on_the_snapshots():
    """15.0.0: behind a dam-break front the peak depths are the same with a snapshot every second as
    with none, and at the default cfl near NIT's own small-step ones. Damping the step again at each
    event took up to 1.8 m off, dropping the rest of a step while its faces kept the whole of it
    added 1 m, and a half-way step at every other step, where the wave limit flutters, took 0.7 m."""
    _need_cpu_build()
    from test_boann_acc9 import _front_peaks
    d = tempfile.mkdtemp(prefix="nit_front_")

    def run(z, h, dx, sim, extra):
        f = tempfile.mkdtemp(dir=d)
        _run(_deck(f, z, dx, sim, start=h, n=0.03, extra=["initial_tstep 10"] + extra.split("\n")))
        return _read_asc(os.path.join(f, "results", "run.max"))
    try:
        for deck in ((run, 10.0, 0.0, 0.0, 30.0), (run, 8.0, 1.0, 0.002, 30.0)):
            want = _front_peaks(*deck)
            got = _front_peaks(*deck, extra="saveint 1")
            assert np.abs(got - want).max() < 0.2, (got, want)
            fine = _front_peaks(*deck, extra="cfl 0.1")
            assert np.abs(fine - want).max() < 0.4, (want, fine)
    finally:
        shutil.rmtree(d, True)


def _bci_deck(folder, bci):
    """A 32 x 32 plane, 2 m pixels, with an inflow, a tide and nothing else set. No barrier scan: its
    note would be among those the tests read."""
    z = 10.0 - 0.01 * np.arange(32)[None, :] + np.zeros((32, 32))
    return _deck(folder, z, 2.0, 300.0, bci=bci, extra=("subgrid 4", "nitcrests 0"),
                 bdy="x\nin\n2 seconds\n1.0 0\n1.0 1e5\ntide\n2 seconds\n9.9 0\n9.9 1e5\n")


def test_nit_refuses_a_boundary_line_it_would_not_run():
    """A .bci line NIT did not know was left out without a word: with QFIX, or HVR for HVAR, the flood
    ran with no inflow at all. It is refused with its file and line, as ACC refuses it."""
    _need_cpu_build()
    en = _mods()[0]
    good = "P 3 33 QVAR in\n"
    d = tempfile.mkdtemp(prefix="nit_bci_")
    try:
        for k, (line, words) in enumerate((
                ("P 3 33 QFIX 5", "QFIX is not supported"),
                ("P 3 33 QVR in", "unknown boundary kind 'QVR'"),
                ("P 3 33 QVAR", "QVAR needs one series name"),
                ("P 3 33 QVAR inn", "series 'inn' is not in the .bdy"),
                ("P 3 33", "a point line is"),
                ("P 3 33 FREE", "FREE is an edge kind"),
                ("P x 33 HFIX 9", "is not two numbers"),
                ("E 0 64 HVR tide", "unknown boundary kind 'HVR'"),
                ("E 0 64 HFIX", "HFIX needs one level"),
                ("E 0 64 HFIX nan", "HFIX level is not finite"),
                ("E 0 64 HVAR", "HVAR needs one series name"),
                ("E 0 64 QVAR in", "a QVAR edge is not supported"),
                ("E FREE", "an edge line is"),
                ("EAST 0 64 FREE", "is not an edge"))):
            for at, bci in ((1, line + "\n" + good), (3, good + "# the tide\n" + line + "\n")):
                par = _bci_deck(os.path.join(d, "{}_{}".format(k, at)), bci)
                try:
                    s = _run(par)
                except en.EngineError as e:
                    assert words in str(e) and "run.bci line {}:".format(at) in str(e), (line, str(e))
                else:
                    raise AssertionError("{!r} ran, with {:.0f} m3 in".format(
                        line, s["injected_m3"]))
    finally:
        shutil.rmtree(d, True)


def test_nit_runs_every_boundary_line_it_knows():
    """What NIT could run before it still runs: comments, blank lines, small letters, words after the
    value (named in a note, for NIT does not read them). A byte-order mark hid the first line: the
    inflow was lost."""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="nit_bcok_")
    try:
        plain = "P 3 33 QVAR in\nP 61 5 HFIX 9.7\nW 0 20 HVAR tide\nE 0 64 FREE\n"
        a = _run(_bci_deck(os.path.join(d, "a"), plain))
        assert abs(a["injected_m3"]) > 100.0 and not a["notes"], (a["injected_m3"], a["notes"])
        b = _run(_bci_deck(os.path.join(d, "b"), "# boundaries\n\np 3 33 qvar in # the river\n#P 9 9 QFIX 1\n"
                           "P 61 5 hfix 9.7 m\nw 0 20 HVAR tide\nE 0 64 free 0.01\n"))
        par = _bci_deck(os.path.join(d, "c"), plain)
        bci = os.path.join(d, "c", "run.bci")
        text = open(bci, "rb").read()
        open(bci, "wb").write(b"\xef\xbb\xbf" + text)
        c = _run(par)
        for s in (b, c):
            for k in ("injected_m3", "outflow_m3", "final_volume_m3", "steps"):
                assert s[k] == a[k], (k, s[k], a[k])
        assert [n.split("run.bci ")[1].split(":")[0] for n in b["notes"]] == ["line 5", "line 7"], b["notes"]
    finally:
        shutil.rmtree(d, True)


def test_nit_closed_edges_and_other_comment_marks():
    """An edge line may say CLOSED: a wall, on cells an earlier line opened too, as in the other solvers.
    The marks other programs start a comment with are passed over, as up to 16.1.0. Both stopped the
    run."""
    _need_cpu_build()
    en = _mods()[0]
    d = tempfile.mkdtemp(prefix="nit_closed_")
    keys = ("injected_m3", "outflow_m3", "final_volume_m3", "steps")
    try:
        def run(name, bci):
            s = _run(_bci_deck(os.path.join(d, name), "P 3 33 QVAR in\n" + bci))
            return [s[k] for k in keys], s["notes"]
        wall, _n = run("wall", "")
        part, _n = run("part", "E 0 32 FREE\n")
        full, _n = run("full", "E 0 64 FREE\n")
        assert wall[1] == 0.0 < part[1] < full[1], (wall, part, full)
        for k, (bci, want, noted) in enumerate((
                ("E 0 64 CLOSED\n", wall, None),
                ("e 0 64 closed\n", wall, None),
                ("E 0 64 CLOSED 0 ; shut\n", wall, "'0 ; shut' is not read"),
                ("E 0 64 CLOSED // shut\n", wall, None),
                ("E 0 64 FREE\nE 0 64 CLOSED\n", wall, None),
                ("E 0 64 HFIX 9.6\nE 0 64 CLOSED\n", wall, None),
                ("E 0 64 HVAR tide\nE 0 64 CLOSED\n", wall, None),
                ("E 0 64 FREE\nE 32 64 CLOSED\n", part, None),
                ("E 0 64 CLOSED\nE 0 64 FREE\n", full, None),
                ("E 0 64 FREE\nE 900 990 CLOSED\n", full, "covers no edge cell"),
                ("; a\n;E 0 64 FREE\n// b\n//E 0 64 FREE\n! c\n!E 0 64 FREE\n* d\n*E 0 64 FREE\n*** e\n",
                 wall, None))):
            got, notes = run(str(k), bci)
            assert got == want, (bci, got, want)
            assert [noted in n for n in notes] == [True] if noted else not notes, (bci, notes)
        for bci, words in (("P 9 9 CLOSED\n", "CLOSED is an edge kind"), ("E 0 64 CLOSE\n", "kind 'CLOSE'"),
                           ("EE 0 64 CLOSED\n", "start a comment with '#'")):
            try:
                run("bad", bci)
            except en.EngineError as e:
                assert words in str(e) and "run.bci line 2:" in str(e), (bci, str(e))
            else:
                raise AssertionError("{!r} ran".format(bci))
    finally:
        shutil.rmtree(d, True)


def test_nit_mean_bed_leaves_out_what_lies_outside_the_grid():
    """No-data and padding pixels are 1000 m walls in the tables; the mean bed the slope rule reads
    counted them, so a flat bed at 100 m with one padded column in four had its mean at 350 m."""
    _need_cpu_build()
    en, nb, _nr, _nt = _mods()
    d = tempfile.mkdtemp(prefix="nit_mean_")
    try:
        z = np.full((9, 11), 100.0)              # the last coarse column has 1 of 4 padded, the last
        z[0, 0] = -9999.0                        # row 3; one pixel of the first cell is no-data
        for prec in (None, "f32"):
            m = en.Model(en.Deck(_deck(d, z, 2.0, 60.0, extra=("subgrid 4",))),
                         nb.make_backend("cpu", precision=prec))
            assert np.abs(m.t.zmean - 100.0).max() < 1e-9, m.t.zmean
            assert np.abs(m.a["zb"][1::2] - 100.0).max() < 1e-5, m.a["zb"][1::2]
        z = 10.0 + _bumpy(8, 8)                  # a grid all inside: the plain mean, bit for bit
        t = en.Model(en.Deck(_deck(d, z, 2.0, 60.0, extra=("subgrid 4",))),
                     nb.make_backend("cpu")).t
        assert np.array_equal(t.zmean, t.s.mean(axis=-1)) and t.wall == np.inf
    finally:
        shutil.rmtree(d, True)


def _run_small(par, **kw):
    with _Env(DAMSAFETY_MF_OPENMP="0"):                 # a grid this small runs faster on one core
        return _run(par, **kw)


def _end_state(folder, z, sim, precision=None, **kw):
    """The stats, and each coarse cell's level and volume just before the end (from a restart file)."""
    extra = ("subgrid 4", "restartint {:g}".format(0.9 * sim)) + tuple(kw.pop("extra", ()))
    s = _run_small(_deck(folder, z, 2.0, sim, extra=extra, **kw), precision=precision)
    with np.load(os.path.join(folder, "results", "run.restart.npz")) as ck:
        shape = (-(-z.shape[0] // 4), -(-z.shape[1] // 4))
        return s, ck["a__eta"].astype(float).reshape(shape), ck["a__V"].astype(float).reshape(shape)


def _channels():
    """(bed, deck words) of two sloping channels with a steady inflow, one coarse cell wide and half a
    coarse cell wide, no-data beside them."""
    z = np.full((80, 12), -9999.0)
    z[:, :4] = z[:, 8:10] = 20.0 - 0.02 * np.arange(80)[:, None]
    bci = "S -1e9 1e9 FREE\n" + "".join("P {} 159 QVAR in\n".format(x) for x in (1, 3, 5, 7, 17, 19))
    return z, dict(bci=bci, bdy="x\nin\n2 seconds\n0.3 0\n0.3 1e5\n", n=0.05, massint=300.0)


def test_nit_water_runs_the_same_past_a_no_data_hole():
    """A hole of no-data in one coarse cell that no face sees and that leaves the cell's mean bed alone
    changes nothing about steady flow. Its walls in the mean bed took the slope rule's drop off the
    face above the cell, and the water stood 17 mm lower there."""
    _need_cpu_build()
    z, flow = _channels()
    hole = z.copy()
    hole[41:43, 1] = -9999.0                            # rows 40..43 are the cell's: its middle two
    d = tempfile.mkdtemp(prefix="nit_hole_")
    try:
        for k, (extra, prec, tol) in enumerate((((), None, 1e-6), ((), "f32", 2e-4),
                                                (("nitfloor 1",), None, 1e-6),
                                                (("nitslopegate 0.002 0.02",), None, 1e-6))):
            f = os.path.join(d, str(k))
            s, eta, V = _end_state(f + "a", z, 1500.0, prec, extra=extra, **flow)
            _s, holed, _V = _end_state(f + "b", hole, 1500.0, prec, extra=extra, **flow)
            assert V[:, 0].min() > 0.2 * 64.0 and s["outflow_m3"] > 100.0, (extra, V[:, 0])
            off = np.abs(holed[:, 0] - eta[:, 0])
            assert off.max() < tol, (extra, prec, off.argmax(), off.max())
    finally:
        shutil.rmtree(d, True)


def test_nit_a_channel_half_a_cell_wide_runs_at_its_own_level():
    """A channel half a coarse cell wide has half the ground, half the water and half of each face, so
    it runs at the level of one a whole cell wide. `nitfloor` took the walls beside it for sills and
    its water for half as deep, and lost its drop."""
    _need_cpu_build()
    z, flow = _channels()
    d = tempfile.mkdtemp(prefix="nit_half_")
    try:
        for k, (extra, prec, tol) in enumerate((((), None, 1e-6), (("nitfloor 1",), None, 1e-6),
                                                (("nitfloor 1",), "f32", 2e-4))):
            _s, eta, _V = _end_state(os.path.join(d, str(k)), z, 1500.0, prec, extra=extra, **flow)
            off = np.abs(eta[:, 2] - eta[:, 0])
            assert off.max() < tol, (extra, prec, off.argmax(), off.max())
    finally:
        shutil.rmtree(d, True)


def _ragged(ny=26, nx=31, seed=9):
    """A bumpy DEM whose edge runs slantwise across the coarse cells, with a hole in it, and whose size
    is no whole number of them: the bed, and which pixels are valid."""
    z = 5.0 + _bumpy(ny, nx, seed=seed, amp=0.4)
    jj, ii = np.mgrid[0:ny, 0:nx]
    valid = (ii > 0.45 * jj - 2.0) & ~((abs(jj - 13) < 3) & (abs(ii - 20) < 2))
    return np.where(valid, z, -9999.0), valid


def test_nit_rain_falls_on_the_ground_inside_the_dem_only():
    """A coarse cell partly outside the DEM (its edge, a hole, the padding to whole cells) took rain on
    its full area, up to r x r times too much. The rain booked, the rain on the ground and the rain
    that fell on the DEM's pixels are one volume, in the stats, the .mass file and the depths."""
    _need_cpu_build()
    z, valid = _ragged()
    fell = 0.036 / 3600.0 * 1800.0 * valid.sum() * 4.0          # 36 mm/h for half an hour, 2 m pixels
    d = tempfile.mkdtemp(prefix="nit_edge_")
    try:
        for r in (1, 2, 4, 7):
            for prec, tol in ((None, 1e-9), ("f32", 2e-5)):
                f = os.path.join(d, "{}{}".format(r, prec))
                s = _run_small(_deck(f, z, 2.0, 1800.0, rain="x\n2 seconds\n36 0\n36 3600\n",
                                     extra=("subgrid {}".format(r), "saveint 1800")), precision=prec)
                for k in ("rain_m3", "injected_m3", "final_volume_m3"):
                    assert abs(s[k] / fell - 1.0) < tol, (r, prec, k, s[k], fell)
                assert abs(s["mass_error_m3"]) < tol * fell, (r, prec, s["mass_error_m3"])
                log = np.loadtxt(os.path.join(f, "results", "run.mass"), skiprows=1)
                h = _read_asc(os.path.join(f, "results", "run-0001.wd"))
                assert abs(log[-1, 11] / fell - 1.0) < 1e-5 + tol, (r, prec, log[-1, 11], fell)
                assert np.array_equal(np.isfinite(h), valid)
                assert abs(np.nansum(h) * 4.0 / fell - 1.0) < 5e-3, (r, prec, np.nansum(h) * 4.0, fell)
    finally:
        shutil.rmtree(d, True)


def test_nit_mass_area_counts_the_ground_inside_the_dem_only():
    """The .mass file's Area was the whole coarse cell's for a cell partly outside the DEM, up to r x r
    times its ground: volume over area was not the depth. In NIT and in sub-grid FV."""
    _need_cpu_build()
    from boann.hydro import engine_subfv as sf
    d = tempfile.mkdtemp(prefix="nit_area_")
    try:
        for k, valid in enumerate((np.ones((5, 5), bool), np.ones((8, 12), bool), _ragged()[1])):
            z = np.where(valid, 5.0, -9999.0)
            for name in ("nit", "subfv"):
                f = os.path.join(d, name + str(k))
                par = _deck(f, z, 2.0, 60.0, start=np.where(valid, 0.5, 0.0), extra=("subgrid 4",))
                _run_small(par) if name == "nit" else sf.run_par(par, backend="cpu")
                log = np.loadtxt(os.path.join(f, "results", "run.mass"), skiprows=1, ndmin=2)[-1]
                assert log[4] == valid.sum() * 4.0, (name, k, log[4], valid.sum() * 4.0)
                assert abs(log[5] / log[4] - 0.5) < 1e-4, (name, k, log[5], log[4])
    finally:
        shutil.rmtree(d, True)


def test_nit_losses_and_melt_count_the_ground_inside_the_dem_only():
    """The same with losses and snowmelt: gross rain, melt, loss and what is left on the ground are all
    those of the DEM's pixels, and the loss is what the .infil raster says soaked in."""
    _need_cpu_build()
    z, valid = _ragged()
    area = valid.sum() * 4.0
    fell = 0.036 / 3600.0 * 1800.0 * area
    d = tempfile.mkdtemp(prefix="nit_edgeloss_")
    try:
        for k, extra in enumerate((("losses scs", "cn 80"),
                                   ("losses greenampt", "ga_ks 5", "ga_psi 100", "ga_dtheta 0.2", "runon"),
                                   ("losses scs", "cn 80", "snowmelt melt.txt", "swe 1"))):
            for prec, tol in ((None, 1e-9), ("f32", 2e-5)):
                f = os.path.join(d, "{}{}".format(k, prec))
                os.makedirs(f)
                open(os.path.join(f, "melt.txt"), "w").write("x\n2 seconds\n4 0\n4 3600\n")
                s = _run_small(_deck(f, z, 2.0, 1800.0, rain="x\n2 seconds\n36 0\n36 3600\n",
                                     extra=("subgrid 4",) + extra), precision=prec)
                melt = s.get("melt_m3", 0.0)
                assert (melt > 0.0) == (k == 2) and abs(melt - (k == 2) * 0.001 * area) < 1e-5 * fell, melt
                assert abs(s["rain_gross_m3"] / (fell + melt) - 1.0) < 1e-6, (k, prec, s["rain_gross_m3"], fell)
                soaked = np.nansum(_read_asc(os.path.join(f, "results", "run.infil"))) * 4.0
                assert 0.1 * fell < s["loss_m3"] and abs(soaked - s["loss_m3"]) < 1e-4 * area, (
                    k, prec, soaked, s["loss_m3"])
                left = s["rain_gross_m3"] - s["loss_m3"]
                assert abs(s["final_volume_m3"] - left) < 1e-6 * fell + tol * fell, (
                    k, prec, s["final_volume_m3"], left)
    finally:
        shutil.rmtree(d, True)


def test_nit_an_open_edge_ends_where_the_dem_ends():
    """The padding to whole coarse cells stood open beside the last pixel of a FREE or water-level edge:
    a channel one pixel wide on the DEM's border left by an outlet four pixels wide, 0.10 m deep where
    0.28 m belongs. Along the edge the padding is wall, as the same pixels given as no-data are."""
    _need_cpu_build()
    en, nb, _nr, nt = _mods()
    from boann.hydro import engine_subfv as sf
    d = tempfile.mkdtemp(prefix="nit_padedge_")
    try:
        # each side's sills: the DEM's own border pixels, then walls, whichever way the DEM is padded
        for ny, nx in ((8, 8), (8, 9), (9, 8), (9, 11), (3, 2)):
            z = np.round(5.0 + _bumpy(ny, nx, seed=ny * nx), 6)
            par = _deck(os.path.join(d, "sills"), z, 2.0, 60.0,
                        extra=("subgrid 4", "nitconvtable 256", "nitcrests 0"))
            t = en.Model(en.Deck(par), nb.make_backend("cpu")).t
            b = sf.sg.all_faces(sf.Engine(sf.Deck(par), sf.be.make_backend("cpu", spec=sf.sb.SUBFV_SPEC)).t)
            for k, (sill, lad, sub, own) in enumerate((
                    (t.sy[0], t.cy[0], b[2][0], z[0]), (t.sy[-1], t.cy[-1], b[2][-1], z[-1]),
                    (t.sx[:, 0], t.cx[:, 0], b[0][:, 0], z[:, 0]),
                    (t.sx[:, -1], t.cx[:, -1], b[0][:, -1], z[:, -1]))):
                for row in (sill.reshape(-1), sub.reshape(-1)):
                    assert np.array_equal(row[:own.size], own), (ny, nx, k, row, own)
                    assert (row[own.size:] > 1000.0).all(), (ny, nx, k, row)
                # and a ladder that spends its nodes below those walls (Sh is exact but at its kinks)
                for lev in (5.3, 6.0, 9.0):
                    dep = np.maximum(lev - sill, 0.0).sum(axis=-1)
                    sh = nt.conv_lookup(lad, np.full(len(sill), lev))[0]
                    assert np.abs(sh - dep).max() < 0.01, (ny, nx, k, lev, sh, dep)
        # a channel of one pixel along the border, 3 columns (or rows) short of a whole coarse cell
        z = np.full((40, 9), -9999.0)
        z[:, 8] = 20.0 - 0.02 * np.arange(40)
        own = z[:, 8:] > 0.0
        for k, (line, prec) in enumerate((("FREE", None), ("FREE", "f32"), ("HFIX 19.6", None))):
            for side, turn in (("S", lambda a: a), ("N", lambda a: a[::-1]), ("E", lambda a: a.T),
                               ("W", lambda a: a.T[:, ::-1])):
                got = []
                for name, bed in (("pad", z), ("nodata", np.pad(z, ((0, 0), (0, 3)), constant_values=-9999.0))):
                    bed = turn(bed)
                    j, i = np.argwhere(bed == 20.0)[0]
                    f = os.path.join(d, "{}{}{}".format(k, side, name))
                    s = _run_small(_deck(
                        f, bed, 2.0, 400.0, n=0.05, extra=("subgrid 4",),
                        bci="P {:g} {:g} QVAR in\n{} -1e9 1e9 {}\n".format(
                            2 * i + 1, 2 * (bed.shape[0] - j) - 1, side, line),
                        bdy="x\nin\n2 seconds\n0.3 0\n0.3 1e5\n"), precision=prec)
                    h = _read_asc(os.path.join(f, "results", "run.max"))
                    got.append(([s[q] for q in ("injected_m3", "outflow_m3", "final_volume_m3", "steps")],
                                h[np.isfinite(h)]))
                assert got[0][0] == got[1][0], (side, line, prec, got[0][0], got[1][0])
                assert np.array_equal(got[0][1], got[1][1]) and got[0][1].size == own.sum(), (side, line)
                assert got[0][1].min() > 0.2, (side, line, got[0][1])
    finally:
        shutil.rmtree(d, True)


def test_nit_kernel_equals_the_float64_reference_on_a_ragged_edge():
    """The rain, the limiter and the mean bed of cells partly outside the grid: the same in the compiled
    kernel as in the float64 reference, step for step, with a FREE edge that drains thin sheets."""
    _need_cpu_build()
    en, nb, nr, _nt = _mods()
    z, valid = _ragged()
    z = np.where(valid, z - 0.05 * np.arange(z.shape[1])[None, :], z)
    d = tempfile.mkdtemp(prefix="nit_edgeref_")
    try:
        for k, extra in enumerate(((), ("nitfloor 1",), ("facerule subedge",))):
            deck = en.Deck(_deck(os.path.join(d, str(k)), z, 2.0, 900.0, bci="E -1e9 1e9 FREE\n",
                                 rain="x\n3 seconds\n90 0\n90 300\n0 400\n", extra=("subgrid 4",) + extra))
            with _Env(DAMSAFETY_MF_OPENMP="0"):
                m = en.Model(deck, nb.make_backend("cpu"))
            ref = nr.Model(m.t, m.ok, m.ncell, series=deck.series, ekind=m.ekind, elev=m.elev,
                           rain=deck.series[deck.rain_index], face_rule=deck.rule, cfl=deck.cfl,
                           dt_max=deck.dt_max, depth_floor=deck.depth_floor)
            t, vin = 0.0, 0.0
            for _ in range(250):
                out = m.batch(t, 900.0, 1)
                _ref_step(ref, m, nb.C)
                t, vin = out["t"], vin + out["vrain"]
            eta = m.a["eta"].reshape(m.nyc, m.nxc)
            assert ref.vol_out > 1.0 and np.abs(eta - ref.eta).max() < 1e-10, (extra, ref.vol_out,
                                                                                np.abs(eta - ref.eta).max())
            assert abs(vin - ref.vol_rain) < 1e-9 * vin, (extra, vin, ref.vol_rain)
            assert abs(vin / (0.09 / 3600.0 * 350.0 * valid.sum() * 4.0) - 1.0) < 1e-9, (extra, vin)
    finally:
        shutil.rmtree(d, True)


def test_nit_rain_falls_on_the_valid_ground_only():
    """16.1.6: a coarse cell that is partly no-data, or partly past the grid's edge (a grid that is
    not a multiple of the sub-grid factor), took rain over its whole area: 19 % too much on a
    round watershed, with the mass balance at 0 %. Rain falls on the valid fine cells, with and
    without losses; a grid of whole coarse cells is computed as it was (no rain share)."""
    _need_cpu_build()
    en, nb = _mods()[:2]
    rain = "x\n2 seconds\n30 0\n30 3600\n"                 # 15 mm in the 1800 s run
    yy, xx = np.mgrid[:60, :60]
    grids = (("whole", np.zeros((20, 20)), False),
             ("odd", np.zeros((21, 21)), True),
             ("hole", np.where(xx[:20, :20] >= 17, np.nan, 0.0), True),
             ("round", np.where((yy - 30) ** 2 + (xx - 30) ** 2 < 24 ** 2, 0.0, np.nan), True))
    d = tempfile.mkdtemp(prefix="nit_rain_valid_")
    try:
        for name, z, partly in grids:
            fell = 0.015 * np.isfinite(z).sum() * 100.0
            for r in (2, 4):
                for prec, tol in (("double", 1e-9), ("single", 2e-4)):
                    for loss in ((), ("losses scs", "cn 100")):
                        tag = "{}_{}_{}_{}".format(name, r, prec, len(loss))
                        par = _deck(os.path.join(d, tag), z, 10.0, 1800.0, rain=rain,
                                    extra=("subgrid {}".format(r),) + loss)
                        s = en.run_par(par, backend="cpu", precision=prec)
                        assert abs(s["rain_m3"] - fell) < tol * fell, (tag, s["rain_m3"], fell)
                        assert abs(s["final_volume_m3"] - fell) < tol * fell, (tag, s, fell)
                        assert abs(s["mass_error_m3"]) < tol * fell, (tag, s)
                        if loss:
                            assert abs(s["rain_gross_m3"] - fell) < tol * fell, (tag, s, fell)
        # the rain share is carried only where it is needed
        for name, z, partly in grids:
            deck = en.Deck(_deck(os.path.join(d, "s_" + name), z, 10.0, 1800.0, rain=rain,
                                 extra=("subgrid 4",)))
            bk = nb.make_backend("cpu")
            try:
                assert en.Model(deck, bk).share is partly, name
            finally:
                bk.close()
    finally:
        shutil.rmtree(d, True)


def test_nit_arrival_needs_a_millimetre_by_default():
    """16.2.1: NIT's .inittm counted any depth over 0 as arrived, so rain made every cell arrive
    at the first wet step, also one that never held a millimetre. Its default inittm_depth is
    1 mm, as the product says and as ACC's."""
    _need_cpu_build()
    en = _mods()[0]
    z = np.zeros((20, 20))
    d = tempfile.mkdtemp(prefix="nit_arr_")
    try:
        def arrival(tag, mm, extra=()):
            par = _deck(os.path.join(d, tag), z, 10.0, 3600.0, extra=("subgrid 2",) + extra,
                        rain="x\n2 seconds\n{0} 0\n{0} 3600\n".format(mm))
            s = en.run_par(par, backend="cpu")
            return _read_asc(os.path.join(os.path.dirname(par), "results", "run.inittm")), s
        arr, _s = arrival("thin", 0.5)                  # 0.5 mm in the hour: never a millimetre
        assert not (arr >= 0).any(), arr[arr >= 0][:5]
        arr, s = arrival("deep", 10.0)                  # 1 mm after 360 s = 0.1 h
        assert (arr >= 0).all() and abs(arr.mean() - 0.1) < 0.02 and arr.min() > 0.05, \
            (arr.min(), arr.mean(), arr.max())
        arr, _s = arrival("asked", 0.5, extra=("inittm_depth 0",))     # the old rule, when asked
        assert (arr >= 0).all() and arr.max() < 0.05, arr.max()
    finally:
        shutil.rmtree(d, True)


def test_nit_scan_holds_a_straight_levee_and_the_run_says_a_slanted_one_can_leak():
    """A levee one pixel wide and 2 m high, inside a column or a row of coarse cells, holds a 1 m pool.
    One at a slant may not, and from 18.0.0 the log and run.json's notes say so."""
    _need_cpu_build()
    from boann.hydro import outputs
    z = np.full((48, 48), 10.0)
    z[:, 25] = 12.0
    start = np.where(np.arange(48) < 24, np.ones((48, 1)), 0.0)
    d = tempfile.mkdtemp(prefix="nit_levee_")
    try:
        for name, zz, h0 in (("ns", z, start), ("we", z.T, start.T)):
            said = []
            par = _deck(os.path.join(d, name), zz, 2.0, 200.0, start=h0, extra=("subgrid 4",))
            run = outputs.post_run(par, _run(par, log=said.append), solver="nit", products="none")
            h = _read_asc(os.path.join(d, name, "results", "run.max"))
            h = h if name == "ns" else h.T
            assert h[:, 28:].max() == 0.0 and h[:, :24].min() > 0.9, (name, h[0])
            for text in (" ".join(run.get("notes", ())), " ".join(said)):
                assert "slant" in text and "subgrid 1" in text, text
        for extra in (("subgrid 1",), ("subgrid 4", "nitcrests 0")):
            assert _mods()[0].Deck(_deck(d, z, 2.0, 200.0, extra=extra)).notes == [], extra
    finally:
        shutil.rmtree(d, True)


def test_nit_scan_leaves_water_along_a_road_and_round_a_bend_open():
    """Two low lines side by side in one coarse cell: the ditches of a road at r 4, the limbs of a
    tight bend at r 8. A scan that takes the lowest pass between the cells' lowest pixels dams both
    (tried for 18.0.0); this one lets out about what subgrid 1 does."""
    _need_cpu_build()
    ny, nx, dx = 40, 80, 2.0
    x, y = np.meshgrid((np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dx)
    bed = 20.0 - 0.005 * x
    off = np.abs(y - 36.0)                                # the middle of a row of 8 m cells
    rough = np.random.default_rng(1).uniform(-0.05, 0.05, x.shape)
    road = np.where(off < 2.0, bed + 1.0, np.where(off < 4.0, bed - 1.0 + rough, bed))
    xs = np.linspace(-20.0, nx * dx + 20.0, 2000)
    ys = 46.0 + 26.0 * np.sin(2.0 * np.pi * xs / 40.0)
    near = np.array([np.hypot(xs - a, ys - b).min() for a, b in zip(x.flat, y.flat)])
    bend = np.where(near.reshape(x.shape) < 3.0, bed - 1.5, bed + 0.02 * np.abs(y - 46.0))
    d = tempfile.mkdtemp(prefix="nit_along_")
    try:
        for name, z, r, q in (("road", road, 4, 0.5), ("bend", bend, 8, 3.0)):
            rows = np.flatnonzero(z[:, 0] < 19.5)
            bci = "E -1e9 1e9 FREE\n" + "".join(
                "P 1 {} QVAR q\n".format((ny - j - 0.5) * dx) for j in rows)
            bdy = "x\nq\n2 seconds\n{0} 0\n{0} 9999\n".format(q / len(rows) / dx)
            s = _run_small(_deck(os.path.join(d, name), z, dx, 1500.0, bci=bci, bdy=bdy,
                                 extra=("subgrid {}".format(r),)))
            # subgrid 1 lets 81 % of the inflow out by then on the road and 69 % on the bend
            assert s["outflow_m3"] > 0.6 * s["injected_m3"], (name, s["outflow_m3"])
    finally:
        shutil.rmtree(d, True)


def test_nit_gauge_reads_map_coordinates():
    """18.0.0: a gauge on a DEM whose corner is not at 0, 0 (every real one). It was looked up as if
    the corner were there, fell off the grid and wrote 0 all run. 3 m3/s down a channel, on a grid
    padded south and east to whole coarse cells; a gauge off the grid stops, as on ACC and FV1."""
    en = _mods()[0]
    _need_cpu_build()
    x0, y0, dx = 500000.0, 4100000.0, 5.0
    z = np.tile(10.0 - 0.01 * np.arange(30), (10, 1))
    d = tempfile.mkdtemp(prefix="nit_gauge_")
    try:
        bci = "E {} {} FREE\n".format(y0, y0 + 50.0) + "".join(
            "P {} {} QVAR q\n".format(x0 + 2.5, y0 + 2.5 + dx * j) for j in range(10))
        par = _deck(d, z, dx, 1200.0, bci=bci, bdy="x\nq\n2 seconds\n0.06 0\n0.06 9999\n",
                    extra=("subgrid 4", "gaugefile run.gauge"))
        dem = os.path.join(d, "run.dem.asc")
        with open(dem) as f:
            text = f.read()
        with open(dem, "w") as f:
            f.write(text.replace("xllcorner 0", "xllcorner {}".format(x0)).replace(
                "yllcorner 0", "yllcorner {}".format(y0)))
        gauge = os.path.join(d, "run.gauge")
        with open(gauge, "w") as f:
            f.write("1\n{} {} E 50\n".format(x0 + 72.0, y0 + 48.0))
        _run(par)
        with open(os.path.join(d, "results", "run.discharge")) as f:
            q = float(f.read().split()[-1])
        assert abs(q - 3.0) < 0.03, q
        with open(gauge, "w") as f:
            f.write("1\n72.0 48.0 E 50\n")
        try:
            _run(par)
        except en.EngineError as e:
            assert "off the grid" in str(e), e
        else:
            raise AssertionError("a gauge off the grid ran")
    finally:
        shutil.rmtree(d, True)
