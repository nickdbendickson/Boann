"""Boann 12.4.0: culvert links (engine_accq.py and engine_fvq.py) and bridges (engine_accq.py) on
the quadtree. The uniform ACC's and FV1's culvert link and the uniform ACC's bridge face update are
copied word for word into kernels_accq.metal / kernels_fvq.metal; every culvert patch and level
cell and both cells of every bridge face are kept fine.

Culvert gates: a mesh of fine cells only runs a culvert deck to the uniform engine's bits (the
closed box, and the ACC flat channel with its water-level tail); on the X1 valley (a road fill
with a box culvert, 4 m cells, the default mesh with coarse cells away from the fill) the culvert's
flow is the uniform engine's, the flooded area within CSI 0.98 and the volume kept; a block map
read back that makes the culvert's cells coarse is made fine there rather than run.

Bridge gates (ACC): the B1 channel on a mesh of fine cells only is the uniform ACC bit for bit;
with coarse cells away from the bridge (1 m cells, 2 m leaves upstream and downstream) the steady
pools upstream and downstream of the bridge are the uniform ACC's within 1 cm in pressure flow and
overtopping (theta 0.7: at theta 1 the uniform ACC itself rings on this 14 m2/s inflow, 2 m cells
blow up at the held corner, so the gate compares the damped scheme).

Bridge gates (FV1, Boann 13.9.0; `fvq` refuses water-level edges, so the B1 channel ends in a free
outfall): on a mesh of fine cells only it is the uniform FV1 bit for bit; on a sloped B1 channel
at 1 m with coarse cells away from the bridge the steady depths along the channel are the uniform
FV1's within 5 cm in pressure flow.
"""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import culvert_cases as cc
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_accq as eaq
from boann.hydro import engine_fv as efv
from boann.hydro import engine_fvq as efq
from boann.hydro import qtmesh
from test_boann_accq import _need_cpu_build
from common import Skip


def _quiet(*_a, **_k):
    pass


def _res(par, ext):
    return os.path.join(os.path.dirname(par), "res", "run" + ext)


def _read(par, ext):
    with open(_res(par, ext), "rb") as f:
        return f.read()


def _fine_levels(par):
    z = np.loadtxt(os.path.join(os.path.dirname(par), "dem.asc"), skiprows=6, ndmin=2)
    return np.zeros(qtmesh.tiles_of(*z.shape), int)


def _pair(make, uniform, quad, levels=None):
    return _pair_files(make, uniform, quad, (".max", ".maxVc", ".culvert"), levels)


def _pair_files(make, uniform, quad, exts, levels=None):
    d = tempfile.mkdtemp(prefix="qtcv_")
    try:
        pu = make(os.path.join(d, "u"))
        su = uniform(pu, backend="cpu", log=_quiet)
        pq = make(os.path.join(d, "q"))
        kw = {} if levels is None else {"levels": levels(pq)}
        sq = quad(pq, backend="cpu", log=_quiet, **kw)
        out = {}
        for ext in exts:
            out[ext] = (_read(pu, ext), _read(pq, ext))
        cu = cq = None
        if ".culvert" in exts:
            cu = np.loadtxt(_res(pu, ".culvert"), skiprows=1, ndmin=2)
            cq = np.loadtxt(_res(pq, ".culvert"), skiprows=1, ndmin=2)
        mu = np.loadtxt(_res(pu, ".max"), skiprows=6)
        mq = np.loadtxt(_res(pq, ".max"), skiprows=6)
        return su, sq, out, (cu, cq), (mu, mq)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _same_bits(out, what):
    for ext, (a, b) in out.items():
        if a != b:
            raise AssertionError("{}: {} differs from the uniform engine's".format(what, ext))


def test_boann_qt_culvert_all_fine_is_the_uniform_engine_bit_for_bit():
    """G0 with culverts: the closed box (ACC and FV1) and the ACC flat channel (water-level tail),
    on a mesh of fine cells only, write the uniform engine's .max, .maxVc and .culvert."""
    _need_cpu_build()
    box = lambda f: cc.u2_box(f, dx=1.0, sim=1200.0)                       # noqa: E731
    chan = lambda f: cc.g1_channel(f, 1.0, sim=600.0, massint=10.0,        # noqa: E731
                                   extra=["theta 0.7"])
    for name, make, uni, quad in (("ACC box", box, e9.run_par, eaq.run_par),
                                  ("ACC channel", chan, e9.run_par, eaq.run_par),
                                  ("FV1 box", box, efv.run_par, efq.run_par)):
        su, sq, out, _c, _m = _pair(make, uni, quad, levels=_fine_levels)
        _same_bits(out, name)
        if su["steps"] != sq["steps"]:
            raise AssertionError("{}: steps {} vs {}".format(name, su["steps"], sq["steps"]))


def _x1(f):
    return cc.x1_valley(f, dx=4.0, sim=3.5 * 3600.0)


def test_boann_qt_culvert_x1_valley_matches_the_uniform_engine():
    """X1 valley, 4 m cells, the default mesh (coarse cells away from the fill and the culvert):
    the culvert's flow series within 1 cm3/s rms of the uniform engine's (its cells are fine, so
    the pools it reads are the same), the flooded area (> 5 cm) within CSI 0.98, the volume kept
    (ACC float64 to 1e-6 m3; FV1 float32 to 1e-5 of the inflow)."""
    _need_cpu_build()
    for name, uni, quad in (("ACC", e9.run_par, eaq.run_par), ("FV1", efv.run_par, efq.run_par)):
        su, sq, _o, (cu, cq), (mu, mq) = _pair(_x1, uni, quad)
        sizes = sq["quadtree"]["cells_by_size"]
        if len(sizes) < 2:
            raise AssertionError("{}: the mesh has one level: {}".format(name, sizes))
        n = min(len(cu), len(cq))
        rms = float(np.sqrt(np.mean((cu[:n, 1] - cq[:n, 1]) ** 2)))
        if rms > 0.01 or cq[:, 1].max() < 5.0:
            raise AssertionError("{}: culvert Q rms {} (peak {})".format(name, rms,
                                                                        cq[:, 1].max()))
        wu, wq = mu > 0.05, mq > 0.05
        csi = float((wu & wq).sum()) / float((wu | wq).sum())
        if csi < 0.98:
            raise AssertionError("{}: CSI {}".format(name, csi))
        tol = 1e-6 if name == "ACC" else 1e-5 * sq["injected_m3"]
        if abs(sq["mass_error_m3"]) > tol:
            raise AssertionError("{}: volume error {}".format(name, sq["mass_error_m3"]))
        if not sq.get("culverts"):
            raise AssertionError("{}: no culvert summary in the stats".format(name))


def test_boann_qt_culvert_cells_are_kept_fine_on_a_coarse_block_map():
    """A block map read back (or a test's levels) that puts the culvert's cells in coarse cells is
    made fine there, then the 2:1 rule; the run goes on and its culvert passes water."""
    _need_cpu_build()
    for quad in (eaq.run_par, efq.run_par):
        d = tempfile.mkdtemp(prefix="qtcv_")
        try:
            par = cc.x1_valley(d, dx=4.0, sim=3.05 * 3600.0)
            lv = np.full(qtmesh.tiles_of(50, 150), 2, int)
            s = quad(par, backend="cpu", log=_quiet, levels=lv)
            if 1 not in s["quadtree"]["cells_by_size"]:
                raise AssertionError("no fine cells: {}".format(s["quadtree"]))
            c = np.loadtxt(_res(par, ".culvert"), skiprows=1, ndmin=2)
            if not c[:, 1].max() > 0.0:
                raise AssertionError("the culvert passed no water")
        finally:
            shutil.rmtree(d, ignore_errors=True)


def _b1(q, tail, sim, dx=1.0):
    def make(f):
        return cc.b1_channel(f, dx=dx, q=q, tail=tail, sim=sim,
                             extra=["qt_point_radius 10", "saveint {:g}".format(sim),
                                    "theta 0.7"])
    return make


def _pools(par):
    res = os.path.join(os.path.dirname(par), "res")
    wd = sorted(f for f in os.listdir(res) if f.endswith(".wd"))[-1]
    h = np.loadtxt(os.path.join(res, wd), skiprows=6)
    nx = h.shape[1]
    return float(h[:, int(0.30 * nx):int(0.45 * nx)].mean()), \
        float(h[:, int(0.55 * nx):int(0.70 * nx)].mean())


def test_boann_qt_bridge_all_fine_is_the_uniform_acc_bit_for_bit():
    """G0 with a bridge: the B1 channel (pressure flow) on a mesh of fine cells only writes the
    uniform ACC's .max and .maxVc, in the same steps."""
    _need_cpu_build()
    su, sq, out, _c, _m = _pair_files(_b1(160.0, 2.0, 600.0, dx=2.0), e9.run_par, eaq.run_par,
                                      (".max", ".maxVc"), levels=_fine_levels)
    _same_bits(out, "ACC bridge")
    if su["steps"] != sq["steps"]:
        raise AssertionError("steps {} vs {}".format(su["steps"], sq["steps"]))


def test_boann_qt_bridge_pools_match_the_uniform_acc():
    """The B1 channel at 1 m with 2 m leaves away from the bridge: in pressure flow (160 m3/s,
    tail 2 m) and overtopping (280 m3/s, tail 3.5 m) the pools upstream and downstream of the
    bridge at 40 min are the uniform ACC's within 1 cm; bridge stats written."""
    _need_cpu_build()
    for q, tail in ((160.0, 2.0), (280.0, 3.5)):
        d = tempfile.mkdtemp(prefix="qtbr_")
        try:
            pu = _b1(q, tail, 2400.0)(os.path.join(d, "u"))
            e9.run_par(pu, backend="cpu", log=_quiet)
            pq = _b1(q, tail, 2400.0)(os.path.join(d, "q"))
            sq = eaq.run_par(pq, backend="cpu", log=_quiet)
            if len(sq["quadtree"]["cells_by_size"]) < 2:
                raise AssertionError("one level: {}".format(sq["quadtree"]))
            (uu, du), (uq, dq) = _pools(pu), _pools(pq)
            if abs(uu - uq) > 0.01 or abs(du - dq) > 0.01:
                raise AssertionError("q {}: pools {} / {} vs uniform {} / {}".format(
                    q, uq, dq, uu, du))
            if not sq.get("bridges"):
                raise AssertionError("no bridge summary in the stats")
        finally:
            shutil.rmtree(d, ignore_errors=True)


def _b1_fv(deck_top, sim=300.0, dx=1.0, free=False):
    """The B1 channel for `fvq` (it refuses water-level edges): closed at the east end, 0.3 m deep
    at the start, 40 m3/s in, a bridge with its low chord at 0.6 m, so the pool upstream of the
    bridge stands 24 cm above the one downstream by 5 min in pressure flow (deck_top 12); or a
    free outfall at the east end (free=True)."""
    def make(f):
        par = cc.b1_channel(f, dx=dx, q=40.0, tail=0.3, sim=sim, low_chord=0.6,
                            deck_top=deck_top,
                            extra=["qt_point_radius 10", "saveint {:g}".format(sim)])
        bci = os.path.join(f, "run.bci")
        with open(bci) as fh:
            lines = [ln for ln in fh.read().splitlines() if " HFIX " not in ln]
        if free:
            lines.append("E -1e9 1e9 FREE")
        with open(bci, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        return par
    return make


def test_boann_qt_fv1_bridge_all_fine_is_the_uniform_fv1_bit_for_bit():
    """G0 with an FV1 bridge (Boann 13.9.0): the B1 channel, closed and with a free outfall, on a
    mesh of fine cells only writes the uniform FV1's .max and .maxVc, in the same steps."""
    _need_cpu_build()
    for free in (False, True):
        su, sq, out, _c, _m = _pair_files(_b1_fv(12.0, sim=600.0, dx=2.0, free=free), efv.run_par,
                                          efq.run_par, (".max", ".maxVc"), levels=_fine_levels)
        _same_bits(out, "FV1 bridge (free outfall {})".format(free))
        if su["steps"] != sq["steps"]:
            raise AssertionError("steps {} vs {}".format(su["steps"], sq["steps"]))
        if not sq.get("bridges"):
            raise AssertionError("no bridge summary in the stats")


def test_boann_qt_fv1_bridge_pools_match_the_uniform_fv1():
    """The B1 channel (closed) at 1 m with 2 m leaves away from the bridge, on `fvq`: in pressure
    flow (deck 12 m; the bridge holds the upstream pool 24 cm over the downstream one) and
    overtopping (deck 3 m), the pools up- and downstream of the bridge at 5 min are the uniform
    FV1's within 1 cm, so is the head across the bridge; volume kept to 0.01 m3 of 12,000."""
    _need_cpu_build()
    for deck in (12.0, 3.0):
        d = tempfile.mkdtemp(prefix="qtbrf_")
        try:
            pu = _b1_fv(deck)(os.path.join(d, "u"))
            efv.run_par(pu, backend="cpu", log=_quiet)
            pq = _b1_fv(deck)(os.path.join(d, "q"))
            sq = efq.run_par(pq, backend="cpu", log=_quiet)
            if len(sq["quadtree"]["cells_by_size"]) < 2:
                raise AssertionError("one level: {}".format(sq["quadtree"]))
            (uu, du), (uq, dq) = _pools(pu), _pools(pq)
            if abs(uu - uq) > 0.01 or abs(du - dq) > 0.01 or abs((uu - du) - (uq - dq)) > 0.01:
                raise AssertionError("deck {}: pools {} / {} vs uniform {} / {}".format(
                    deck, uq, dq, uu, du))
            if deck == 12.0 and not uq - dq > 0.15:
                raise AssertionError("the bridge held back no head: {} / {}".format(uq, dq))
            if abs(sq["mass_error_m3"]) > 0.01:
                raise AssertionError("volume error {}".format(sq["mass_error_m3"]))
            if not sq.get("bridges"):
                raise AssertionError("no bridge summary in the stats")
        finally:
            shutil.rmtree(d, ignore_errors=True)


def qt_culvert_gpu_vs_cpu(backend):
    """The X1 valley (4 m) with its culvert on both quadtree engines, backend against the CPU build
    (ACC: the float64 build): the culvert's peak flow within 2 %, peak depth within 2 cm where
    either is wet; and the ACC and FV1 bridges (B1 pressure flow) pools within 1 cm. test_boann_opencl.py
    runs it on OpenCL, the Metal workflow on the Mac."""
    out = {}
    for name, quad in (("accq", eaq.run_par), ("fvq", efq.run_par)):
        res = {}
        for bk in ("cpu", backend):
            d = tempfile.mkdtemp(prefix="qtcvg_")
            try:
                par = _x1(d)
                s = quad(par, backend=bk, log=_quiet)
                if s["backend"] != bk:
                    raise AssertionError("{} ran on {}".format(name, s["backend"]))
                c = np.loadtxt(_res(par, ".culvert"), skiprows=1, ndmin=2)
                res[bk] = (float(c[:, 1].max()), np.loadtxt(_res(par, ".max"), skiprows=6))
            finally:
                shutil.rmtree(d, ignore_errors=True)
        (qa, ma), (qb, mb) = res["cpu"], res[backend]
        m = (ma != -9999.0) & (mb != -9999.0) & ((ma > 0.01) | (mb > 0.01))
        dh = float(np.abs(ma - mb)[m].max()) if m.any() else 0.0
        if abs(qa - qb) > 0.02 * max(qa, 1.0) or dh > 0.02:
            raise AssertionError("{} on {}: culvert peak {} vs {}, depth {}".format(
                name, backend, qb, qa, dh))
        out[name] = {"culvert_peak": (qa, qb), "max": dh}
    # the ACC bridge: B1 pressure flow, 2 m cells
    pools = {}
    for bk in ("cpu", backend):
        d = tempfile.mkdtemp(prefix="qtbrg_")
        try:
            par = _b1(160.0, 2.0, 1800.0, dx=2.0)(d)
            s = eaq.run_par(par, backend=bk, log=_quiet)
            if s["backend"] != bk:
                raise AssertionError("accq bridge ran on {}".format(s["backend"]))
            pools[bk] = _pools(par)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    du = abs(pools["cpu"][0] - pools[backend][0])
    dd = abs(pools["cpu"][1] - pools[backend][1])
    if du > 0.01 or dd > 0.01:
        raise AssertionError("accq bridge on {}: pools {} vs {}".format(backend, pools[backend],
                                                                       pools["cpu"]))
    out["accq_bridge"] = {"pools": pools}
    # the FV1 bridge (Boann 13.9.0): B1 closed, pressure flow, 1 m with 2 m leaves
    pools = {}
    for bk in ("cpu", backend):
        d = tempfile.mkdtemp(prefix="qtbrfg_")
        try:
            par = _b1_fv(12.0)(d)
            s = efq.run_par(par, backend=bk, log=_quiet)
            if s["backend"] != bk:
                raise AssertionError("fvq bridge ran on {}".format(s["backend"]))
            pools[bk] = _pools(par)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    du = abs(pools["cpu"][0] - pools[backend][0])
    dd = abs(pools["cpu"][1] - pools[backend][1])
    if du > 0.01 or dd > 0.01:
        raise AssertionError("fvq bridge on {}: pools {} vs {}".format(backend, pools[backend],
                                                                      pools["cpu"]))
    out["fvq_bridge"] = {"pools": pools}
    return out


def test_boann_qt_culvert_metal_matches_cpu_build():
    """Culverts on both quadtree engines on the Apple GPU (qt_culvert_gpu_vs_cpu)."""
    from boann.hydro import backends as mfb
    ok, why = mfb.metal_available()
    if not ok:
        raise Skip("no Metal GPU here ({})".format(why))
    _need_cpu_build()
    print("  quadtree culverts Metal vs CPU: {}".format(qt_culvert_gpu_vs_cpu("metal")))
