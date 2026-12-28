"""Boann 14.6.0: a static ice cover (ice.py), depth-varying Manning n per land cover
(roughness.py) and the Wu eddy viscosity on DG2 (kernels_dg2.metal k_viscn/k_viscf/k_visca_dg2).
All three are off unless the deck asks; without the words a run writes the same files as before.

Checked on the CPU builds:
  * ice: a steady flow down a long strip sits at the Manning normal depth of the cover's composite
    roughness (Belokon-Sabaneev n_c, hydraulic radius half the depth) under the ice, and the water
    level a hole in the ice shows is that depth + 0.916 x thickness, on ACC, FV1, DG2 and NIT;
  * depth-varying n: the same strip sits at the normal depth of the curve's n at that depth, one
    curve per land-cover class (two strips side by side, two classes), on ACC, FV1 and DG2; a flat
    curve is the plain n bit for bit; a resumed run is the uninterrupted one;
  * eddy viscosity: one DG2 step's viscous change equals an independent numpy evaluation of the
    closure (Collecutt et al. 2020, Eq. 9) on the step's state; on a wide channel with a smooth
    half and a rough half it smooths the velocity jump between them, more with a larger C3D, and
    leaves the discharge and the mass alone; `visc off` is no word at all;
  * the refusals (solvers that do not run a word, bad values)."""
import json
import math
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import ice as icem
from boann.hydro import roughness
from boann.hydro.cases import write_asc
from common import Skip, need_cpu_build as _need_cpu_build

S = 0.001          # bed slope of the strip
Q1 = 1.0           # unit discharge, m2/s
N_BED = 0.03
DX = 10.0
NX = 90
XLL, YLL = 500000.0, 5200000.0
# The checks below compare each solver with itself: a strip with the feature against the same strip
# with a plain n that the feature should equal. Against the analytic Manning normal depth only ACC
# is held tight (1 %): on this 10 m strip down a 0.1 % slope FV1, DG2 and NIT sit 2-6 % shallow
# with any plain n (their own discretisation, not these features), so they are held at 7 %.
TOL = {"acc": 0.01, "fv1": 0.07, "dg2": 0.07, "nit": 0.07}


def _engines(dg2=True, nit=False):
    from boann.hydro import engine_acc9, engine_fv, engine_dg2, engine_nit
    out = [("acc", engine_acc9.run_par, ()), ("fv1", engine_fv.run_par, ())]
    if dg2:
        out.append(("dg2", engine_dg2.run_par, ()))
    if nit:
        out.append(("nit", engine_nit.run_par, ("subgrid 1",)))
    return out


def _strip(folder, rows=1, q=(Q1,), extra=(), sim=4 * 3600.0, n_rows=None):
    """A long strip (or strips, one row each, NoData rows between them) down a slope S, a steady
    unit inflow q at the west end of each strip, a FREE east edge. Returns the .par path."""
    os.makedirs(folder, exist_ok=True)
    ny = 2 * rows - 1
    xx = np.arange(NX, dtype=float)
    z = np.full((ny, NX), -9999.0)
    for k in range(rows):
        z[2 * k] = 100.0 + S * DX * (NX - 1 - xx)
    write_asc(os.path.join(folder, "run.dem.asc"), z, XLL, YLL, DX)
    if n_rows is not None:              # a plain n per strip, or per cell of each strip (manningfile)
        n = np.full(z.shape, N_BED)
        for k, nk in enumerate(n_rows):
            n[2 * k] = nk
        write_asc(os.path.join(folder, "run.n.asc"), n, XLL, YLL, DX, fmt="%.6f")
        extra = tuple(extra) + ("manningfile run.n.asc",)
    lines = ["DEMfile run.dem.asc", "resroot run", "dirroot results", "sim_time {:.1f}".format(sim),
             "initial_tstep 5.0", "massint 600.0", "saveint {:.1f}".format(sim / 2.0),
             "fpfric {:g}".format(N_BED), "bcifile run.bci", "bdyfile run.bdy"] + list(extra)
    with open(os.path.join(folder, "run.par"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(folder, "run.bci"), "w") as f:
        for k in range(rows):
            r = 2 * k
            f.write("P {:.3f} {:.3f} QVAR q{}\n".format(XLL + 0.5 * DX, YLL + (ny - r - 0.5) * DX, k))
        f.write("E {:.3f} {:.3f} FREE\n".format(YLL, YLL + ny * DX))
    with open(os.path.join(folder, "run.bdy"), "w") as f:
        f.write("strip inflow\n")
        for k in range(rows):
            qk = q[k] if k < len(q) else q[-1]
            f.write("q{}\n2 seconds\n{:.6f} 0\n{:.6f} {:.1f}\n".format(k, qk, qk, sim + 100.0))
    return os.path.join(folder, "run.par")


def _depth_row(folder, row=0):
    """A strip's whole row of depths at the end of the run (see _depth_mid)."""
    res = os.path.join(folder, "results")
    last = sorted(n for n in os.listdir(res) if n.startswith("run-") and n.endswith(".wd"))[-1]
    with open(os.path.join(res, last)) as f:
        for _ in range(6):
            f.readline()
        return np.loadtxt(f, ndmin=2)[row]


def _same_profile(a, b, tol=0.003):
    """True when two depth rows agree over the middle third within tol (relative)."""
    m = slice(NX // 3, 2 * NX // 3)
    return float(np.max(np.abs(a[m] / b[m] - 1.0))) < tol


def _depth_mid(folder, row=0):
    """Mean depth over the middle third of a strip's row at the end of the run (the last depth
    snapshot; the inflow is constant, so the flow is steady by then. Not .max: ACC's filling
    front overshoots the steady depth on the way down the strip)."""
    res = os.path.join(folder, "results")
    last = sorted(n for n in os.listdir(res) if n.startswith("run-") and n.endswith(".wd"))[-1]
    with open(os.path.join(res, last)) as f:
        for _ in range(6):
            f.readline()
        h = np.loadtxt(f, ndmin=2)
    return float(h[row, NX // 3:2 * NX // 3].mean())


def _level_mid(folder, row=0):
    p = os.path.join(folder, "results", "run.mxe")
    with open(p) as f:
        for _ in range(6):
            f.readline()
        e = np.loadtxt(f, ndmin=2)
    xx = np.arange(NX // 3, 2 * NX // 3, dtype=float)
    bed = 100.0 + S * DX * (NX - 1 - xx)
    return float((e[row, NX // 3:2 * NX // 3] - bed).mean())


def _normal(n_of_y, q=Q1):
    y = 1.0
    for _ in range(200):
        y = (q * n_of_y(y) / math.sqrt(S)) ** 0.6
    return y


def _ice_file(folder, t, n_ice, rows=None):
    """A polygon over the whole strip (x from the 10th cell on), thickness t and underside n_ice."""
    x0, x1 = XLL + 10 * DX, XLL + NX * DX + 50.0
    y0, y1 = YLL - 50.0, YLL + 500.0
    feat = {"type": "Feature", "properties": {"thickness": t, "n_ice": n_ice},
            "geometry": {"type": "Polygon",
                         "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}}
    with open(os.path.join(folder, "ice.geojson"), "w") as f:
        json.dump({"type": "FeatureCollection", "features": [feat]}, f)


def test_boann_ice_strip_sits_at_the_composite_normal_depth():
    """A 0.3 m cover with underside n 0.02 over a bed of n 0.03: the liquid depth under it is the
    normal depth for n_eff = 2^(2/3) ((0.03^1.5 + 0.02^1.5) / 2)^(2/3) (1.15 m, open water 0.97 m;
    ACC within 1 %), the same as the open strip run with n_eff (0.2 %), and the peak level over the
    bed (.mxe, what a hole in the ice shows) is at least that + 0.916 x 0.3 m (ACC, FV1, DG2, NIT)."""
    _need_cpu_build()
    t, ni = 0.3, 0.02
    n_eff = icem.R_FACTOR * float(icem.composite_n(N_BED, ni))
    y_open = _normal(lambda y: N_BED)
    y_ice = _normal(lambda y: n_eff)
    assert 1.15 < y_ice < 1.16 and 0.96 < y_open < 0.98, (y_ice, y_open)
    d = tempfile.mkdtemp(prefix="boann_ice_")
    try:
        for name, run, extra in _engines(nit=True):
            fo = os.path.join(d, name, "open")
            run(_strip(fo, extra=extra), backend="cpu")
            fi = os.path.join(d, name, "ice")
            os.makedirs(fi)
            _ice_file(fi, t, ni)
            st = run(_strip(fi, extra=extra + ("icefile ice.geojson",)), backend="cpu")
            yo, yi = _depth_mid(fo), _depth_mid(fi)
            assert abs(yo / y_open - 1.0) < TOL[name], (name, yo, y_open)
            assert abs(yi / y_ice - 1.0) < TOL[name], (name, yi, y_ice)
            # the cover's own effect, free of the solver's bias: the same strip open, with n_eff
            fu = os.path.join(d, name, "neff")
            run(_strip(fu, extra=extra, n_rows=(n_eff,)), backend="cpu")
            assert abs(yi / _depth_mid(fu) - 1.0) < 0.002, (name, yi, _depth_mid(fu))
            # .mxe is the peak level (the filling front overshoots the steady one): at least the
            # steady liquid depth + the lift
            lev = _level_mid(fi)
            assert lev >= yi + 0.916 * t - 0.01, (name, lev, yi)
            if name != "nit":
                assert st["ice"]["cells"] == NX - 10 and st["ice"]["sg"] == 0.916, st["ice"]
    finally:
        shutil.rmtree(d, True)


def test_boann_ice_file_rules():
    """Feature properties win over the deck's ice_thickness / ice_n; a later feature wins where
    two overlap; a feature with neither is refused; a file that covers no cell is refused; the
    deck words without an icefile are refused."""
    d = tempfile.mkdtemp(prefix="boann_icef_")
    try:
        sq = lambda x0, x1: {"type": "Polygon", "coordinates": [[[x0, 0], [x1, 0], [x1, 30],
                                                                 [x0, 30], [x0, 0]]]}
        feats = [{"type": "Feature", "properties": {}, "geometry": sq(0, 60)},
                 {"type": "Feature", "properties": {"thickness": 1.5, "n_ice": 0.08},
                  "geometry": sq(30, 60)}]
        with open(os.path.join(d, "a.geojson"), "w") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f)
        par = {"icefile": "a.geojson", "ice_thickness": "0.4", "ice_n": "0.015"}
        c = icem.from_par(par, d, (3, 10), 10.0, 0.0, 0.0)
        assert c.mask[:, :6].all() and not c.mask[:, 6:].any()
        assert np.allclose(c.thickness[0, :3], 0.4) and np.allclose(c.thickness[0, 3:6], 1.5)
        assert np.allclose(c.n_ice[0, :3], 0.015) and np.allclose(c.n_ice[0, 3:6], 0.08)
        z, n = c.apply(np.full((3, 10), 50.0), np.full((3, 10), 0.04), np.ones((3, 10), bool))
        assert np.allclose(z[0, :3], 50.0 + 0.916 * 0.4) and np.allclose(z[0, 6:], 50.0)
        want = 2 ** (2 / 3) * ((0.04 ** 1.5 + 0.08 ** 1.5) / 2) ** (2 / 3)
        assert np.allclose(n[0, 3:6], want) and np.allclose(n[0, 6:], 0.04)
        for bad, word in (({"icefile": "a.geojson"}, "no thickness"),
                          ({"icefile": "a.geojson", "ice_thickness": "0.4"}, "no n_ice"),
                          ({"icefile": "a.geojson", "ice_thickness": "0.4", "ice_n": "0.02",
                            "ice_sg": "1.2"}, "ice_sg"),
                          ({"ice_n": "0.02"}, "without an icefile"),
                          ({"icefile": "missing.geojson", "ice_thickness": "1", "ice_n": "0.02"},
                           "cannot read")):
            try:
                icem.from_par(bad, d, (3, 10), 10.0, 0.0, 0.0)
            except icem.IceError as e:
                assert word in str(e), (bad, e)
            else:
                raise AssertionError("not refused: {}".format(bad))
        try:
            icem.from_par(par, d, (3, 10), 10.0, 1e6, 1e6)
        except icem.IceError as e:
            assert "covers no cell" in str(e), e
        else:
            raise AssertionError("an ice file off the grid was not refused")
    finally:
        shutil.rmtree(d, True)


CURVE = (0.2, 0.06, 2.0, 0.025)      # Y1 N1 Y2 N2: rough at sheet depth, smooth when deep


def _curve_n(y, c=CURVE):
    return float(roughness.curve(y, *c))


def test_boann_depth_n_strips_sit_at_the_curve_normal_depth():
    """Two strips side by side, class 1 on the curve 0.2 m n 0.06 -> 2 m n 0.025 and class 2 on
    0.1 m n 0.10 -> 1 m n 0.04; each sits at the normal depth of its own n(y) (the fixed point of
    y = (q n(y) / sqrt S)^(3/5); ACC within 1 %), and on every solver a plain n grid frozen at n(each
    cell's final depth) gives the same depths again within 0.3 % (ACC; the FV strips are not a
    unique fixed point under the FREE edge, so they are held to the normal-depth tolerance only)."""
    _need_cpu_build()
    c2 = (0.1, 0.10, 1.0, 0.04)
    y1 = _normal(lambda y: _curve_n(y))
    y2 = _normal(lambda y: _curve_n(y, c2))
    assert 0.2 < y1 < 2.0 and 1.0 < y2, (y1, y2)
    d = tempfile.mkdtemp(prefix="boann_ndepth_")
    try:
        for name, run, extra in _engines():
            f = os.path.join(d, name)
            par = _strip(f, rows=2, extra=extra + ("nclassfile cls.asc", "ndepthfile n.txt"))
            cls = np.full((3, NX), -9999.0)
            cls[0], cls[2] = 1, 2
            write_asc(os.path.join(f, "cls.asc"), cls, XLL, YLL, DX, fmt="%.0f")
            with open(os.path.join(f, "n.txt"), "w") as fh:
                fh.write("# class y1 n1 y2 n2\n1 {} {} {} {}\n2 {} {} {} {}\n".format(*(CURVE + c2)))
            st = run(par, backend="cpu")
            g1, g2 = _depth_mid(f, 0), _depth_mid(f, 2)
            assert abs(g1 / y1 - 1.0) < TOL[name], (name, g1, y1)
            assert abs(g2 / y2 - 1.0) < TOL[name], (name, g2, y2)
            # free of the solver's bias: the steady state is a fixed point, so a plain n grid
            # frozen at n(each cell's final depth) gives the same depths again
            assert st["depth_n"]["classes"] == [1, 2] and st["depth_n"]["cells"] == 2 * NX, st
            if name != "acc":
                continue
            r1, r2 = _depth_row(f, 0), _depth_row(f, 2)
            fu = os.path.join(d, name + "_plain")
            run(_strip(fu, rows=2, extra=extra, n_rows=(roughness.curve(r1, *CURVE),
                                                        roughness.curve(r2, *c2))), backend="cpu")
            assert _same_profile(_depth_row(fu, 0), r1), (name, _depth_row(fu, 0)[30:60:6], r1[30:60:6])
            assert _same_profile(_depth_row(fu, 2), r2), (name, _depth_row(fu, 2)[30:60:6], r2[30:60:6])
    finally:
        shutil.rmtree(d, True)


def test_boann_depth_n_flat_curve_is_the_plain_n_and_ice_composes():
    """ndepth with n1 = n2 = the deck's n writes the same depths as no ndepth (ACC, FV1);
    under an ice cover the curve's n is the cover's composite (the strip at the composite of
    n(y) and n_ice)."""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="boann_nflat_")
    try:
        for name, run, extra in _engines(dg2=False):
            a = os.path.join(d, name, "a")
            b = os.path.join(d, name, "b")
            run(_strip(a, extra=extra, sim=3600.0), backend="cpu")
            run(_strip(b, extra=extra + ("ndepth 0.1 {0} 1.0 {0}".format(N_BED),), sim=3600.0),
                backend="cpu")
            ha = np.loadtxt(os.path.join(a, "results", "run.max"), skiprows=6)
            hb = np.loadtxt(os.path.join(b, "results", "run.max"), skiprows=6)
            assert np.array_equal(ha, hb), (name, np.abs(ha - hb).max())
            f = os.path.join(d, name, "ice")
            os.makedirs(f)
            _ice_file(f, 0.2, 0.02)
            run(_strip(f, extra=extra + ("icefile ice.geojson",
                                         "ndepth {} {} {} {}".format(*CURVE))), backend="cpu")
            want = _normal(lambda y: icem.R_FACTOR * float(icem.composite_n(_curve_n(y), 0.02)))
            got = _depth_mid(f)
            assert abs(got / want - 1.0) < TOL[name], (name, got, want)
            # the same cover over a plain bed n frozen at n(each cell's final depth): same depths
            row = _depth_row(f)
            fu = os.path.join(d, name, "plain")
            os.makedirs(fu)
            _ice_file(fu, 0.2, 0.02)
            run(_strip(fu, extra=extra + ("icefile ice.geojson",),
                       n_rows=(roughness.curve(row, *CURVE),)), backend="cpu")
            assert _same_profile(_depth_row(fu), row), (name, _depth_row(fu)[30:60:6], row[30:60:6])
    finally:
        shutil.rmtree(d, True)


def test_boann_depth_n_restart_resumes_bit_for_bit():
    """Depth-varying n resumed from a restart file writes the same files as the uninterrupted
    run (ACC, FV1); the DG2 eddy viscosity likewise."""
    _need_cpu_build()
    from boann.hydro import cli
    from boann.hydro.cases import valley_deck
    from test_boann_restart import _compare
    tmp = tempfile.mkdtemp(prefix="boann_ndepth_restart_")
    try:
        for solver, ex in (("acc", ["ndepth 0.05 0.09 0.8 0.04"]),
                           ("fv", ["ndepth 0.05 0.09 0.8 0.04"]),
                           ("dg2", ["visc wu 6 0.5"])):
            a = valley_deck(os.path.join(tmp, solver, "A"), sim_s=3600.0, extra=ex)
            b = valley_deck(os.path.join(tmp, solver, "B"), sim_s=3600.0,
                            extra=ex + ["restartint 1500"])
            cli.run(a, solver=solver, backend="cpu", quiet=True, products="none")
            cli.run(b, solver=solver, backend="cpu", quiet=True, products="none")
            ra = os.path.join(tmp, solver, "A", "results")
            rb = os.path.join(tmp, solver, "B", "results")
            assert not _compare(ra, rb), (solver, _compare(ra, rb))
            keep = os.path.join(tmp, solver, "ck.npz")
            shutil.copy(os.path.join(rb, "run.restart.npz"), keep)
            for n in os.listdir(rb):
                if n.startswith("run.max"):
                    os.remove(os.path.join(rb, n))
            cli.run(b, solver=solver, backend="cpu", quiet=True, products="none",
                    restart_from=keep)
            diff = _compare(ra, rb)
            assert not diff, (solver, "resumed run differs", diff)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _visc_reference(h, hu, hv, ok, n2, dt, dx, c3, c2, g=9.81, shares=None):
    """numpy float64 of the DG2 viscous change of the element-average discharges (the closure of
    Collecutt et al. 2020 Eq. 9 as kernels_dg2.metal documents it), written from that text. shares: the open share of the x face
    east of each cell and of the y face south of it (None: all 1)."""
    ny, nx = h.shape
    wet = ok & (h > 1e-3)
    hs = np.where(wet, h, 1.0)
    u = np.where(wet, hu / hs, 0.0)
    v = np.where(wet, hv / hs, 0.0)
    nuh = np.zeros_like(h)
    for r in range(ny):
        for c in range(nx):
            if not wet[r, c]:
                continue
            nb = {"w": (r, c - 1), "e": (r, c + 1), "n": (r - 1, c), "s": (r + 1, c)}
            have = {k: (0 <= a < ny and 0 <= b < nx) for k, (a, b) in nb.items()}
            wt = {k: bool(have[k] and wet[nb[k]]) for k in nb}
            op = {k: float(wt[k]) for k in nb}
            if shares is not None:
                own = {"w": (0, (r, c - 1)), "e": (0, (r, c)), "n": (1, (r - 1, c)), "s": (1, (r, c))}
                op = {k: float(shares[own[k][0]][own[k][1]]) if wt[k] else 0.0 for k in nb}
            lw = min(h[r, c], 0.5 * dx)
            lm = lw + min([op[k] for k in nb if have[k]]) * (h[r, c] - lw)
            ustar = math.sqrt(g * n2[r, c] * (u[r, c] ** 2 + v[r, c] ** 2)) / h[r, c] ** (1 / 6)
            nu3 = c3 * lm * ustar
            nu2 = 0.0
            if c2 > 0:
                def grad(lo, hi, a):
                    # the two one-sided gradients weighed by the faces' shares, times the larger
                    if not op[lo] + op[hi]:
                        return 0.0
                    s = sum(op[k] * sg * (a[nb[k]] - a[r, c]) / dx
                            for k, sg in ((lo, -1.0), (hi, 1.0)) if wt[k])
                    return max(op[lo], op[hi]) * s / (op[lo] + op[hi])
                dudx, dvdx = grad("w", "e", u), grad("w", "e", v)
                dudy, dvdy = grad("n", "s", u), grad("n", "s", v)
                nu2 = c2 * lm * lm * math.sqrt(dudx ** 2 + dvdy ** 2 + 0.5 * (dudy + dvdx) ** 2)
            nuh[r, c] = h[r, c] * math.hypot(nu2, nu3)

    def face(a, b):
        if not (wet[a] and wet[b]):
            return 0.0, 0.0
        k = min(0.5 * (nuh[a] + nuh[b]), 0.125 * dx * dx / dt * min(h[a], h[b])) / dx
        if shares is not None:
            k *= shares[0 if a[0] == b[0] else 1][a]
        return -k * (u[b] - u[a]), -k * (v[b] - v[a])
    du = np.zeros_like(h)
    dv = np.zeros_like(h)
    for r in range(ny):
        for c in range(nx - 1):
            fu, fv = face((r, c), (r, c + 1))
            du[r, c] -= dt / dx * fu
            du[r, c + 1] += dt / dx * fu
            dv[r, c] -= dt / dx * fv
            dv[r, c + 1] += dt / dx * fv
    for r in range(ny - 1):
        for c in range(nx):
            fu, fv = face((r, c), (r + 1, c))
            du[r, c] -= dt / dx * fu
            du[r + 1, c] += dt / dx * fu
            dv[r, c] -= dt / dx * fv
            dv[r + 1, c] += dt / dx * fv
    return np.where(wet, du, 0.0), np.where(wet, dv, 0.0)


def _visc_step(d, make_deck):
    """{"off" / "on": (h, hu, hv, dt, n2, valid, dx)}: the element averages after one DG2 step from a
    sheared wet state with a dry patch, on make_deck(folder, extra words), without and with visc."""
    from boann.hydro import backends as be
    from boann.hydro import engine_fv
    res = {}
    for tag, ex in (("off", []), ("on", ["visc wu 6 0.5"])):
        deck = engine_fv.Deck(make_deck(os.path.join(d, tag), ex))
        bk = be.make_backend("cpu", spec=be.DG2_SPEC)
        try:
            eng = engine_fv.Engine(deck, bk, limiter=True)
            a = eng.a
            ny, nx = deck.ny, deck.nx
            yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
            h = 0.4 + 1.2 * np.exp(-((yy - 7) / 4.0) ** 2) + 0.1 * np.sin(xx)
            h[2:4, 12:15] = 0.0                                       # a dry patch
            h = np.where(deck.valid, h, 0.0)
            u = 1.5 * np.tanh((yy - 7) / 2.0) + 0.2 * np.cos(xx / 3.0)
            v = 0.4 * np.sin(xx / 2.0)
            for k in ("Uh", "Uhu", "Uhv"):
                a[k][:] = 0.0
            a["Uh"][0::3] = h.ravel()
            a["Uhu"][0::3] = (h * u).ravel()
            a["Uhv"][0::3] = (h * v).ravel()
            wm = float(np.max(np.abs(u) + np.abs(v) + np.sqrt(9.81 * h)))
            a["st"][engine_fv.S_WMAX] = np.float32(wm).view(np.uint32)
            eng.win = (0, ny, 0, nx)
            out = eng.batch(0.0, 1000.0, 1, False)
            assert out["steps"] == 1
            res[tag] = (np.array(a["Uh"][0::3], np.float64).reshape(ny, nx),
                        np.array(a["Uhu"][0::3], np.float64).reshape(ny, nx),
                        np.array(a["Uhv"][0::3], np.float64).reshape(ny, nx),
                        out["dt"], np.array(a["n2"][:ny * nx], np.float64).reshape(ny, nx),
                        deck.valid.copy(), deck.dx)
        finally:
            bk.close()
    return res


def _check_visc_step(res, shares=None):
    """The step's viscous change against _visc_reference: to float32 rounding, no depth touched, no
    momentum made."""
    h0, hu0, hv0, dt, n2, ok, dx = res["off"]
    h1, hu1, hv1, dt1, *_ = res["on"]
    assert dt == dt1 and np.array_equal(h0, h1)
    du, dv = _visc_reference(h0, hu0, hv0, ok, n2, dt, dx, 6.0, 0.5, shares=shares)
    assert np.abs(du).max() > 1e-4 and np.abs(dv).max() > 1e-5, (np.abs(du).max(), np.abs(dv).max())
    tol = 2e-5 * max(1.0, float(np.abs(hu0).max()))
    assert np.abs((hu1 - hu0) - du).max() < tol, np.abs((hu1 - hu0) - du).max()
    assert np.abs((hv1 - hv0) - dv).max() < tol, np.abs((hv1 - hv0) - dv).max()
    assert abs(float((hu1 - hu0).sum())) < 1e-3 * float(np.abs(du).sum())


def test_boann_dg2_eddy_viscosity_step_matches_numpy():
    """One DG2 step from a sheared wet state (a NoData hole, a dry patch, the grid edges) with
    `visc wu 6 0.5` and without: the difference of the element-average discharges is the numpy
    closure on the step's state (to float32 rounding), the depths are the same bit for bit, and
    the momentum it moves sums to 0 (to rounding)."""
    _need_cpu_build()
    from boann.hydro.cases import valley_deck
    d = tempfile.mkdtemp(prefix="boann_visc_op_")
    try:
        _check_visc_step(_visc_step(
            d, lambda f, ex: valley_deck(f, ny=14, nx=18, sim_s=60.0, extra=ex)))
    finally:
        shutil.rmtree(d, True)


def _line_file(path, *feats):
    """A GeoJSON of (properties, coordinates) lines."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": p, "geometry": {"type": "LineString", "coordinates": c}}
            for p, c in feats]}, f)


def test_boann_dg2_eddy_viscosity_step_over_crests_and_gates_matches_numpy():
    """The same step on a flat box with a levee and a gate across it, along columns and along rows:
    each face passes the share of the viscous flux that is open, the higher level's depth on the
    crest, at the gate no more than its opening, over the shallower cell's depth, 0 to 1; the mixing
    length and the velocity gradients go with it. The levee is dry, in part under water and well
    under it along its length. (Before, a face passed the whole flux once water topped the crest or
    the gate was off its sill.)"""
    _need_cpu_build()
    ny, nx, dx, crest, gate = 14, 18, 5.0, 0.85, 0.3
    top = ny * dx

    def box(across):
        def make(f, ex):
            os.makedirs(f, exist_ok=True)
            write_asc(os.path.join(f, "run.dem.asc"), np.zeros((ny, nx)), 0.0, 0.0, dx)
            col = lambda c: [[c * dx, top + 5.0], [c * dx, -5.0]]                   # noqa: E731
            row = lambda r: [[-5.0, top - r * dx], [nx * dx + 5.0, top - r * dx]]   # noqa: E731
            _line_file(os.path.join(f, "l.geojson"),
                       ({"crest_z": crest}, col(6) if across else row(5)))
            _line_file(os.path.join(f, "s.geojson"),
                       ({"type": "gate", "name": "g", "sill": 0.0, "opening": gate},
                        col(11) if across else row(9)))
            par = os.path.join(f, "run.par")
            with open(par, "w", encoding="utf-8") as fh:
                fh.write("\n".join(["DEMfile run.dem.asc", "resroot run", "dirroot results",
                                    "sim_time 60", "initial_tstep 5.0", "massint 60", "saveint 60",
                                    "fpfric 0.03", "breaklinefile l.geojson",
                                    "structurefile s.geojson"] + list(ex)) + "\n")
            return par
        return make

    d = tempfile.mkdtemp(prefix="boann_visc_walls_")
    try:
        seen = []
        for across in (True, False):
            res = _visc_step(os.path.join(d, str(across)), box(across))
            h = res["off"][0]
            shares = [np.ones((ny, nx)), np.ones((ny, nx))]
            if across:
                a, b = h[:, 5], h[:, 6]
                shares[0][:, 5] = sh = np.clip((np.maximum(a, b) - crest) / np.minimum(a, b), 0, 1)
                a, b = h[:, 10], h[:, 11]
                shares[0][:, 10] = np.clip(np.minimum(np.maximum(a, b), gate) / np.minimum(a, b), 0, 1)
            else:
                a, b = h[4], h[5]
                wet = np.minimum(a, b) > 0
                shares[1][4] = sh = np.clip((np.maximum(a, b) - crest) / np.where(wet, np.minimum(a, b), 1),
                                            0, 1)
                a, b = h[8], h[9]
                shares[1][8] = np.clip(np.minimum(np.maximum(a, b), gate) / np.minimum(a, b), 0, 1)
            seen.append(sh)
            _check_visc_step(res, shares)
        assert seen[0].min() == 0.0 and seen[0].max() > 0.3 and seen[1].max() > 0.3, seen
    finally:
        shutil.rmtree(d, True)


def _two_roughness_channel(folder, extra=(), sim=3 * 3600.0, ny=16, nx=60, dx=5.0):
    """A wide flat-bottomed channel down a slope, walls N and S, the north half n 0.02 and the
    south half n 0.06, a steady inflow along the west edge cells, a FREE east edge."""
    os.makedirs(folder, exist_ok=True)
    xx = np.arange(nx, dtype=float)
    z = np.tile(100.0 + S * dx * (nx - 1 - xx), (ny, 1))
    write_asc(os.path.join(folder, "run.dem.asc"), z, XLL, YLL, dx)
    n = np.full((ny, nx), 0.02)
    n[ny // 2:] = 0.06
    write_asc(os.path.join(folder, "run.n.asc"), n, XLL, YLL, dx)
    lines = ["DEMfile run.dem.asc", "resroot run", "dirroot results", "sim_time {:.1f}".format(sim),
             "initial_tstep 5.0", "massint 300.0", "saveint {:.1f}".format(sim + 10.0),
             "fpfric 0.03", "manningfile run.n.asc", "bcifile run.bci", "bdyfile run.bdy",
             "gaugefile run.gauge"] + list(extra)
    with open(os.path.join(folder, "run.par"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(folder, "run.bci"), "w") as f:
        for r in range(ny):
            f.write("P {:.3f} {:.3f} QVAR q\n".format(XLL + 0.5 * dx, YLL + (ny - r - 0.5) * dx))
        f.write("E {:.3f} {:.3f} FREE\n".format(YLL, YLL + ny * dx))
    with open(os.path.join(folder, "run.bdy"), "w") as f:
        f.write("inflow\nq\n2 seconds\n{0:.6f} 0\n{0:.6f} {1:.1f}\n".format(1.0, sim + 100.0))
    with open(os.path.join(folder, "run.gauge"), "w") as f:
        f.write("1\n{:.3f} {:.3f} E {:.3f}\n".format(XLL + (2 * nx // 3) * dx,
                                                  YLL + ny * dx - 0.5, ny * dx))
    return os.path.join(folder, "run.par")


def test_boann_dg2_eddy_viscosity_smooths_a_roughness_step():
    """DG2 on a channel whose north half is smooth (n 0.02) and south half rough (n 0.06): with
    the Wu viscosity the (peak) velocity jump across the roughness step is smaller (0.83 m/s with
    none, 0.74 with C3D 6, 0.67 with 12 when written); the steady discharge through a cross-section stays the inflow
    (within 1 %), and the mass check closes. `visc off` writes the same files as no word."""
    _need_cpu_build()
    from boann.hydro import engine_dg2
    d = tempfile.mkdtemp(prefix="boann_visc_ch_")
    try:
        jump = {}
        for tag, ex in (("none", ()), ("off", ("visc off",)), ("c6", ("visc wu",)),
                        ("c12", ("visc wu 12",))):
            f = os.path.join(d, tag)
            st = engine_dg2.run_par(_two_roughness_channel(f, ex), backend="cpu")
            assert abs(st["mass_error_m3"]) < 1e-4 * st["injected_m3"], (tag, st)
            v = np.loadtxt(os.path.join(f, "results", "run.maxVc"), skiprows=6)
            col = v[:, 40]
            jump[tag] = float(col[7] - col[8])     # the two cells either side of the n step
            q = np.loadtxt(os.path.join(f, "results", "run.discharge"), skiprows=1)
            assert abs(q[-1, 1] / (16 * 5.0) - 1.0) < 0.01, (tag, q[-1])
        a = np.loadtxt(os.path.join(d, "none", "results", "run.max"), skiprows=6)
        b = np.loadtxt(os.path.join(d, "off", "results", "run.max"), skiprows=6)
        assert np.array_equal(a, b)
        assert jump["none"] > 0.5, jump
        assert jump["c6"] < 0.93 * jump["none"] and jump["c12"] < 0.95 * jump["c6"], jump
    finally:
        shutil.rmtree(d, True)


def _two_lanes(folder, wall, south=0.8, extra=("visc wu 6 0.5",), dx=5.0, nx=24, turn=False,
               backend="cpu"):
    """A closed box of two lanes, three rows each: water sloshing along the north one (1.0 to 1.4 m
    deep), `south` m of still water in the south one, and between them `wall`: "levee" (a breakline
    2 m high), "low" (one 0.2 m high), "weir" (a structure crest of 2 m), "shut", "open" or "crack" (a
    gate, 1 mm off its sill). turn: the box turned over its diagonal, the wall along a column (x faces).
    Returns the final and the peak grids {ext: array}, always with the lanes as rows."""
    from boann.hydro import engine_dg2
    os.makedirs(folder, exist_ok=True)
    z = np.zeros((6, nx))
    h0 = np.full(z.shape, float(south))
    h0[:3] = 1.2 - 0.2 * np.tanh((np.arange(nx) - nx / 2.0) / 3.0)
    line = [[-5.0, 3 * dx], [nx * dx + 5.0, 3 * dx]]
    if turn:
        z, h0, line = z.T, h0.T, [[3 * dx, nx * dx + 5.0], [3 * dx, -5.0]]
    write_asc(os.path.join(folder, "run.dem.asc"), z, 0.0, 0.0, dx)
    write_asc(os.path.join(folder, "run.start"), h0, 0.0, 0.0, dx)
    kind, props = {"levee": ("breakline", {"crest_z": 2.0}), "low": ("breakline", {"crest_z": 0.2}),
                   "weir": ("structure", {"type": "weir", "name": "w", "crest_z": 2.0}),
                   "shut": ("structure", {"type": "gate", "name": "g", "sill": 0.0, "opening": 0.0}),
                   "open": ("structure", {"type": "gate", "name": "g", "sill": 0.0, "opening": 1.0}),
                   "crack": ("structure", {"type": "gate", "name": "g", "sill": 0.0, "opening": 0.001}),
                   }[wall]
    _line_file(os.path.join(folder, "line.geojson"), (props, line))
    lines = ["DEMfile run.dem.asc", "startfile run.start", "resroot run", "dirroot results",
             "sim_time 60", "initial_tstep 5.0", "massint 60", "saveint 60", "fpfric 0.03",
             kind + "file line.geojson"] + list(extra)
    par = os.path.join(folder, "run.par")
    with open(par, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    engine_dg2.run_par(par, backend=backend)
    out = {e: np.loadtxt(os.path.join(folder, "results", "run" + e), skiprows=6)
           for e in ("-0001.wd", ".maxVc", ".max", ".maxDV")}
    return {e: a.T for e, a in out.items()} if turn else out


def test_boann_dg2_eddy_viscosity_stops_at_a_levee_and_a_closed_gate():
    """No mixing between two waters a crest or a closed gate keeps apart: beside a lane of sloshing
    water, across a dry levee, a dry weir or a shut gate, the still lane stays still, and the moving
    lane runs to the last bit as it does beside a dry lane (no flux and no velocity gradient across
    the face; it once took the still water for a neighbour and set it moving at 0.1 m/s). Over a
    crest under water, and through an open gate, the lanes still act on each other. The same with the
    wall along a column, whose faces are x faces: the turned grids are the unturned ones."""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="boann_visc_wall_")
    try:
        bad = []
        for wall in ("levee", "weir", "shut"):
            wet = _two_lanes(os.path.join(d, wall), wall)
            dry = _two_lanes(os.path.join(d, wall + "_dry"), wall, south=0.0)
            v = float(wet[".maxVc"][3:].max())
            assert float(wet[".maxVc"][:3].max()) > 0.3, wet[".maxVc"]
            if v != 0.0:
                bad.append("{}: the still lane moved at {:.3f} m/s".format(wall, v))
            moved = [e for e in wet if not np.array_equal(wet[e][:3], dry[e][:3])]
            if moved:
                bad.append("{}: the moving lane feels the still water: {} by up to {:.4f}".format(
                    wall, moved, max(float(np.abs(wet[e][:3] - dry[e][:3]).max()) for e in moved)))
            turned = _two_lanes(os.path.join(d, wall + "_x"), wall, turn=True)
            off = max(float(np.abs(wet[e] - turned[e]).max()) for e in wet)
            if float(turned[".maxVc"][3:].max()) != 0.0 or off > 0.002:
                bad.append("{} along a column: the still lane moved at {:.3f} m/s, and the grids are {:.4f} "
                           "off those of the wall along a row".format(
                               wall, float(turned[".maxVc"][3:].max()), off))
        assert not bad, "\n".join(bad)
        for wall in ("low", "open"):
            assert float(_two_lanes(os.path.join(d, wall), wall)[".maxVc"][3:].max()) > 0.05, wall
    finally:
        shutil.rmtree(d, True)


def test_boann_dg2_eddy_viscosity_through_a_cracked_gate_is_a_crack():
    """A gate 1 mm off its sill between a sloshing lane and still water 0.8 m deep: with `visc wu` the
    still lane moves no more than the leak alone moves it. (It once took the viscous flux of the whole
    depth from the first mm on: 0.17 m/s against 0.01 without visc.)"""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="boann_visc_crack_")
    try:
        for turn in (False, True):
            on, off = (float(_two_lanes(os.path.join(d, "{}{}".format(turn, k)), "crack", extra=ex,
                                        turn=turn)[".maxVc"][3:].max())
                       for k, ex in enumerate((("visc wu 6 0.5",), ())))
            assert 0.0 < off < 0.03 and on < 1.5 * off, "the still lane beside a gate 1 mm open moved at " \
                "{:.3f} m/s with visc, {:.3f} without".format(on, off)
    finally:
        shutil.rmtree(d, True)


def test_boann_ice_n_visc_refusals():
    """visc on ACC, FV1, FV2, NIT, sub-grid FV and the quadtree FV1; depth-varying n on FV2, NIT,
    sub-grid FV and both quadtree solvers; bad visc / ndepth values; nclassfile without
    ndepthfile."""
    _need_cpu_build()
    from boann.hydro import (engine_acc9, engine_accq, engine_fv,
                                                  engine_fv2, engine_fv2h, engine_fvq, engine_nit,
                                                  engine_subfv)
    from boann.hydro.cases import valley_deck
    from boann.hydro.deckio import EngineError
    d = tempfile.mkdtemp(prefix="boann_inv_ref_")
    try:
        cases = [((engine_acc9.run_par, ()), "visc wu", "eddy viscosity"),
                 ((engine_fv.run_par, ()), "visc wu", "eddy viscosity"),
                 ((engine_fv2.run_par, ()), "visc wu", "eddy viscosity"),
                 ((engine_fv2h.run_par, ()), "visc wu", "eddy viscosity"),
                 ((engine_nit.run_par, ("subgrid 2",)), "visc wu", "eddy viscosity"),
                 ((engine_subfv.run_par, ("subgrid 2",)), "visc wu", "eddy viscosity"),
                 ((engine_fvq.run_par, ()), "visc wu", "eddy viscosity"),
                 ((engine_nit.run_par, ("subgrid 2",)), "ndepth 0.1 0.08 1 0.04", "with depth"),
                 ((engine_subfv.run_par, ("subgrid 2",)), "ndepth 0.1 0.08 1 0.04", "with depth"),
                 ((engine_fvq.run_par, ()), "ndepth 0.1 0.08 1 0.04", "with depth"),
                 ((engine_accq.run_par, ()), "ndepth 0.1 0.08 1 0.04", "with depth"),
                 ((engine_acc9.run_par, ()), "visc wu -1", "negative"),
                 ((engine_acc9.run_par, ()), "visc smagorinsky", "wu"),
                 ((engine_acc9.run_par, ()), "ndepth 1 0.08 0.5 0.04", "Y1 < Y2"),
                 ((engine_acc9.run_par, ()), "ndepth 0.1 0.08 1", "four numbers"),
                 ((engine_acc9.run_par, ()), "nclassfile x.asc", "go together"),
                 ((engine_fv2h.run_par, ()), "ndepth 0.1 0.08 1 0.04", "with depth"),
                 ((engine_fv2.run_par, ()), "ndepth 0.1 0.08 1 0.04", "with depth"),
                 # 16.2.1: FV2's and fv2h's refusal named FV2 among the solvers to use instead
                 ((engine_fv2.run_par, ()), "ndepth 0.1 0.08 1 0.04", "Use ACC, FV1 or DG2"),
                 ((engine_fv2h.run_par, ()), "ndepth 0.1 0.08 1 0.04", "Use ACC, FV1 or DG2")]
        for k, ((run, extra), word, msg) in enumerate(cases):
            par = valley_deck(os.path.join(d, str(k)), ny=12, nx=16, sim_s=60.0,
                              extra=list(extra) + [word])
            try:
                run(par, backend="cpu")
            except EngineError as e:
                assert msg in str(e), (k, word, e)
            else:
                raise AssertionError("not refused: {} {}".format(k, word))
    finally:
        shutil.rmtree(d, True)


def _gpu_backends():
    """The GPU backends this machine has: metal on macOS, opencl where a device is listed."""
    from boann.hydro import backends as be
    out = []
    if be.metal_available()[0]:
        out.append("metal")
    try:
        from boann.hydro import opencl_backend as ob
        if ob.opencl_available()[0]:
            out.append("opencl")
    except Exception:
        pass
    return out


def test_boann_ice_n_visc_gpu_matches_cpu_build():
    """Metal / OpenCL (float32) against the CPU build: depth-varying n strips under an ice cover
    on ACC, FV1 and DG2, and the DG2 Wu viscosity channel; depths within 5 mm."""
    gpus = _gpu_backends()
    if not gpus:
        raise Skip("no Metal or OpenCL GPU here")
    _need_cpu_build()
    from boann.hydro import engine_dg2
    d = tempfile.mkdtemp(prefix="boann_inv_gpu_")
    try:
        for be in gpus:
            for name, run, extra in _engines():
                res = {}
                for b in ("cpu", be):
                    f = os.path.join(d, be, name, b)
                    par = _strip(f, rows=2, sim=2 * 3600.0,
                                 extra=extra + ("ndepth {} {} {} {}".format(*CURVE),
                                                "icefile ice.geojson", "ice_thickness 0.3",
                                                "ice_n 0.03"))
                    _ice_file(f, 0.3, 0.03)
                    st = run(par, backend=b)
                    res[b] = np.loadtxt(os.path.join(f, "results", "run.max"), skiprows=6)
                assert st["backend"] == be, (be, name, st["backend"])
                dmax = float(np.abs(res["cpu"] - res[be]).max())
                assert dmax < 0.005, (be, name, dmax)
            res = {}
            for b in ("cpu", be):
                f = os.path.join(d, be, "visc", b)
                st = engine_dg2.run_par(_two_roughness_channel(f, ("visc wu",), sim=1800.0),
                                        backend=b)
                res[b] = np.loadtxt(os.path.join(f, "results", "run.max"), skiprows=6)
            assert st["backend"] == be, (be, st["backend"])
            dmax = float(np.abs(res["cpu"] - res[be]).max())
            assert dmax < 0.005, (be, "visc", dmax)
    finally:
        shutil.rmtree(d, True)


def test_boann_ndepthfile_keeps_its_first_class():
    """16.1.6: a table with no header row lost its first class without a word when the file began
    with a byte-order mark (as Notepad and Excel write) or its first row had a slip in it: the
    row was taken for a header, and the class ran on the deck's n. A byte-order mark is not part
    of the row, and only a first row that names its class column is a header."""
    rows = "1 0.2 0.16 2.0 0.06\n2 0.3 0.20 1.5 0.05\n"
    want = {1: (0.2, 0.16, 2.0, 0.06), 2: (0.3, 0.20, 1.5, 0.05)}
    d = tempfile.mkdtemp(prefix="boann_ndepth_")
    try:
        p = os.path.join(d, "n.txt")

        def table(text, bom=False):
            with open(p, "w", encoding="utf-8-sig" if bom else "utf-8") as f:
                f.write(text)
            return roughness.read_table(p)

        assert table(rows) == want
        assert table(rows, bom=True) == want                      # lost class 1
        assert table("CLASS Y1 N1 Y2 N2\n" + rows) == want
        assert table("CLASS Y1 N1 Y2 N2\n" + rows, bom=True) == want
        assert table("class,y1,n1,y2,n2\n" + rows.replace(" ", ",")) == want
        assert table("# Manning's n by depth\n\nCLASS Y1 N1 Y2 N2\n" + rows) == want
        for bad in (rows.replace("0.16", "0.l6"),                 # a slip in row 1: lost class 1
                    rows.replace("1 0.2", "1 y1"),
                    "CLASS Y1 N1 Y2 N2\nCLASS Y1 N1 Y2 N2\n" + rows,     # one header only
                    rows + "three 0.2 0.1 2.0 0.05\n"):
            try:
                table(bad)
            except roughness.RoughnessError as e:
                assert "not numbers" in str(e), (bad, e)
            else:
                raise AssertionError("read {!r}".format(bad))
    finally:
        shutil.rmtree(d, ignore_errors=True)
