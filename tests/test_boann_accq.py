"""Boann ACC on a quadtree (boann/hydro/kernels_accq.metal, engine_accq.py; Boann
quadtree design phase Q5, 2026-12-07):

the kernel copies of the uniform ACC's functions are word for word kernels_acc9.metal's (the face
and edge updates with the face distance in place of p.dx); a mesh of fine cells only runs the
uniform ACC's deck bit for bit (gate G0: free and water-level edges, NoData hole, inflow point,
point level, rain, breakline, gauges, theta < 1, 1-D friction); a lake stays at rest across level
jumps (G2); the volume balances on four levels (G3); a subcritical dam break down a valley stays
within the uniform 5 m ACC's band in fewer cells and steps (G4); a level jump in a channel keeps
the peak between the fine and the coarse uniform runs (G5); what the quadtree ACC does not run yet
is refused; the float32 build (the GPUs' arithmetic) and the Metal GPU (here) / OpenCL
(test_boann_opencl.py) stay within the uniform ACC's GPU tolerances of the float64 build."""
import os
import re
import shutil
import tempfile
import types

import numpy as np

from boann.hydro import acc9_backend as ab
from boann.hydro import backends as mfb
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_accq as eq
from boann.hydro import qtmesh
from test_boann_fvq import _deck, _results, _valley
from common import Skip

HERE = os.path.dirname(os.path.abspath(mfb.__file__))
COPIED = ("a9_max", "a9_min", "a9_inv73", "a9_series", "a9_crest_cap", "a9_stepping", "a9_begin",
          "a9_end", "a9_speed", "a9_theta", "a9_limit", "a9_step", "a9_keep",
          "a9_add", "a9_hat", "a9_level",
          # Boann 12.4.0: culvert links and bridges
          "a9_ctab", "a9_patch_eta", "a9_patch_water", "a9_share_off", "a9_shared",
          "a9_share_ask", "a9_share_was_cut", "a9_share_lacks", "a9_share_short", "a9_share",
          "a9_share_book", "a9_room", "a9_culverts", "a9_bface", "a9_bridge")
COPIED_BLOCKS = (("#ifndef MF_CPU", "#define A9_ROWS 1"),
                 ("// edge kinds (spec: Edge kinds)", "#define A9_RW 8 "),
                 ("#define A9_CREST_C", "#define A9_CREST_M"),
                 ("// -- culverts (Boann culvert design", "#define A9_CBLK 24u"),
                 ("#define A9_BBLK 12u", "#define A9_NOFACE 0xFFFFFFFFu"))
MIXED = np.array([[0, 1, 2, 3, 2, 1], [1, 1, 2, 2, 2, 1], [2, 2, 2, 1, 1, 0],
                  [3, 2, 1, 0, 0, 0]])


def _quiet(*_a, **_k):
    pass


def _need_cpu_build():
    if mfb.prebuilt_available(ab.ACCQ_SPEC) and mfb.prebuilt_available(ab.ACC9_SPEC):
        return
    if not mfb.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")


def _func(lines, name):
    for i, ln in enumerate(lines):
        if re.match(r"^inline \w+ %s\(" % name, ln):
            if ln.rstrip().endswith("}"):
                return ln
            k = i
            while lines[k] != "}":
                k += 1
            return "\n".join(lines[i:k + 1])
    raise AssertionError("no function {}".format(name))


def _block(lines, first, last):
    i = next(k for k, ln in enumerate(lines) if ln.startswith(first))
    k = next(k for k in range(i, len(lines)) if lines[k].startswith(last))
    return "\n".join(lines[i:k + 1])


def test_boann_accq_kernel_copies_match_the_uniform_acc():
    """kernels_accq.metal's copy of the uniform ACC's functions and constants is word for word;
    its face and edge updates are the uniform ones with the face distance dxf for p.dx."""
    with open(os.path.join(HERE, "kernels_acc9.metal"), encoding="utf-8") as f:
        a9 = f.read().split("\n")
    with open(os.path.join(HERE, "kernels_accq.metal"), encoding="utf-8") as f:
        aq = f.read().split("\n")
    for name in COPIED:
        if _func(a9, name) != _func(aq, name):
            raise AssertionError("kernels_accq.metal's {} differs from kernels_acc9.metal's".format(
                name))
    for first, last in COPIED_BLOCKS:
        if _block(a9, first, last) != _block(aq, first, last):
            raise AssertionError("kernels_accq.metal's block from {!r} differs".format(first))
    for name, sig in (("a9_face", "real nf2, real dt"), ("a9_edge", "real n2c, real dt")):
        want = _func(a9, name).replace(sig + ", constant Params& p)",
                                       sig + ", real dxf, constant Params& p)")
        want = want.replace("/ p.dx;", "/ dxf;").replace("inline real {}(".format(name),
                                                          "inline real a9q_{}(".format(name[3:]))
        if want != _func(aq, "a9q_" + name[3:]):
            raise AssertionError("kernels_accq.metal's a9q_{} is not {} with dxf".format(
                name[3:], name))


def _mass_rows(text):
    return [[float(v) for v in ln.split()] for ln in text.strip().split("\n")[1:]]


def _same_as_uniform(kw, bci_extra=None):
    z, h = _valley()
    ny, nx = z.shape
    out = {}
    for name in ("acc", "accq"):
        d = tempfile.mkdtemp(prefix="accq0_")
        try:
            par = _deck(d, z, h, **kw)
            if bci_extra:
                with open(os.path.join(d, "run.bci"), "a") as f:
                    f.write(bci_extra)
            if name == "acc":
                s = e9.run_par(par, backend="cpu", log=_quiet)
            else:
                s = eq.run_par(par, backend="cpu", log=_quiet,
                               levels=np.zeros(qtmesh.tiles_of(ny, nx), int))
            out[name] = (_results(d), s)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    (a, sa), (b, sb) = out["acc"], out["accq"]
    for k in a:
        if k == "mass":
            # the edge totals are summed per face rather than per cell: the same to rounding
            ra, rb = _mass_rows(a[k]), _mass_rows(b[k])
            if len(ra) != len(rb) or not np.allclose(ra, rb, rtol=1e-9, atol=1e-4):
                raise AssertionError("the .mass files differ:\n{}\n{}".format(a[k][-300:],
                                                                           b[k][-300:]))
        elif k == "discharge":
            if a[k] != b[k]:
                raise AssertionError("the .discharge files differ")
        elif not np.array_equal(a[k], b[k]):
            raise AssertionError("{}: max difference {}".format(k, np.abs(a[k] - b[k]).max()))
    if sa["steps"] != sb["steps"]:
        raise AssertionError("steps {} vs {}".format(sa["steps"], sb["steps"]))
    return sa, sb


def test_boann_accq_all_fine_mesh_is_the_uniform_acc_bit_for_bit():
    """Gate G0: a quadtree of fine cells only runs the uniform ACC's deck to the same bits: free
    edge, NoData hole, inflow point, rain, breakline and gauge; then theta 0.7, 1-D friction, a
    water-level (HFIX) edge, a point level and a north-facing gauge."""
    _need_cpu_build()
    z, _h = _valley()
    ny = z.shape[0]
    dx = 5.0
    sa, sb = _same_as_uniform(dict(
        source=(45 * dx + 2.5, (ny - 30) * dx - 2.5), rain=20.0,
        gauge=(48 * dx, (ny - 10) * dx, "E", 30.0),
        line=([[22 * dx, 0.5], [22 * dx + 3, (ny - 0.5) * dx]], 1.4)))
    if not sa.get("breaklines") or not sb.get("breaklines"):
        raise AssertionError("the breakline did not run")
    sa, sb = _same_as_uniform(dict(extra=("theta 0.7", "1dfriction"),
                                   gauge=(48 * dx, (ny - 10) * dx, "N", 30.0)),
                              "W 0 100 HFIX 1.9\nN 0 1e9 FREE\nP 112.5 52.5 HFIX 1.2\n")
    if not (sb["inflow_m3"] > 1000.0 and sb["outflow_m3"] > 1000.0):
        raise AssertionError("the level edge did not run: {}".format(sb))


def test_boann_accq_lake_stays_at_rest_across_level_jumps():
    """Gate G2: a lake over a bumpy bed on a mesh of every level and every jump stays at rest."""
    _need_cpu_build()
    ny, nx = 64, 96
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.5 * np.sin(xx / 5.0) * np.cos(yy / 7.0) + 0.01 * xx
    h = np.maximum(3.0 - z, 0.0)
    d = tempfile.mkdtemp(prefix="accq2_")
    try:
        par = _deck(d, z, h, free="")
        s = eq.run_par(par, backend="cpu", log=_quiet, levels=qtmesh.balance(MIXED))
        r = _results(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    if s["quadtree"]["cells_by_size"].get(8, 0) < 1:
        raise AssertionError("no level-3 cells: {}".format(s["quadtree"]))
    if r["maxVc"].max() != 0.0:
        raise AssertionError("the lake moved: peak speed {}".format(r["maxVc"].max()))
    if np.abs(z + r["wd1"] - 3.0).max() > 6e-4:
        raise AssertionError("the level moved by {}".format(np.abs(z + r["wd1"] - 3.0).max()))


def test_boann_accq_deep_pool_does_not_ring():
    """15.0.0: 2 cm waves on 5 m of still water over cells of every size, a snapshot a minute, stay
    centimetres at theta 1 and 0.7 (they reached metres)."""
    _need_cpu_build()
    ny, nx = 32, 48
    x, y = (np.arange(nx) + 0.5) / nx, (np.arange(ny) + 0.5) / ny
    a = 0.02 * np.cos(np.pi * 10 * x)[None, :] * np.cos(np.pi * 6 * y)[:, None]
    lev = np.zeros(qtmesh.tiles_of(ny, nx), int)
    lev[:, 1:] = 1
    for theta in ("theta 1", "theta 0.7"):
        d = tempfile.mkdtemp(prefix="accqr_")
        try:
            par = _deck(d, np.zeros((ny, nx)), 5.0 + a, free="", sim=1200.0,
                        extra=(theta, "saveint 60"))
            eq.run_par(par, backend="cpu", log=_quiet, levels=qtmesh.balance(lev))
            r = _results(d)
        finally:
            shutil.rmtree(d, ignore_errors=True)
        if not r["max"].max() < 5.2:
            raise AssertionError("{}: peak depth {}".format(theta, r["max"].max()))


def _with_points(par, bci, bdy):
    """The deck with these point boundaries and their series."""
    d = os.path.dirname(par)
    for name, text in (("run.bci", bci), ("run.bdy", bdy)):
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            f.write(text)
    with open(par, "a", encoding="utf-8") as f:
        f.write("bdyfile run.bdy\n")
    return par


def test_boann_accq_interleaved_events_do_not_pump_a_deep_pool():
    """15.0.0: an inflow into a deep pool over cells of three sizes, a snapshot a minute and series
    knots every 10 s from 3 s or every 20 s from 7 s, which interleave: the pool rises by the inflow
    (13 cm) and no more, with the dry-tile skip on or off, bit for bit: the tiles are drawn again only
    between two full steps. And 2 cm waves beside a pit whose level swings the wave limit stay
    centimetres."""
    _need_cpu_build()
    from test_boann_acc9 import _swing_deck
    ny, nx, dx, sim = 64, 96, 20.0, 1800.0
    z = np.full((ny, nx), 24.0)
    z[16:48, :64] = 10.0
    z[:, 64:] = 10.0 + 0.02 * np.arange(32)       # a dry reach the inflow of its own floods
    z[:, 64] = 24.0
    h = np.where((z == 10.0) & (np.arange(nx) < 64), 10.0, 0.0)
    lev = np.zeros(qtmesh.tiles_of(ny, nx), int)
    lev[:, 2:4] = (1, 2)
    lev = qtmesh.balance(lev)
    bci = "P 410 670 QVAR in\nP 1910 670 QVAR in\n"
    redraw, late = eq.Engine.redraw, []

    def watched(self):
        if float(self.bk.arrays["st"][ab.S_PART]) > 0.0:
            raise AssertionError("tiles drawn again inside a full step")
        late.append(self.k_left)
        return redraw(self)
    for first, every in ((3.0, 10.0), (7.0, 20.0)):
        t = [0.0] + list(np.arange(first, sim + every, every))
        bdy = "x\nin\n{} seconds\n".format(len(t)) + "".join(
            "{:g} {:g}\n".format(3.0 + 3e-4 * (i % 2), x) for i, x in enumerate(t))
        got = []
        for skip in ("1", "0"):
            d = tempfile.mkdtemp(prefix="accqe_")
            try:
                par = _with_points(_deck(d, z, h, free="", sim=sim, dx=dx, extra=(
                    "theta 1", "saveint 60", "qt_dryskip " + skip)), bci, bdy)
                eq.Engine.redraw = watched
                s = eq.run_par(par, backend="cpu", log=_quiet, levels=lev)
                got.append(_results(d)["max"])
            finally:
                eq.Engine.redraw = redraw
                shutil.rmtree(d, ignore_errors=True)
            top = float((got[-1] + z)[16:48, :64].max())
            if not top < 20.3:
                raise AssertionError((first, skip, top))
            if not abs(s["mass_error_m3"]) < 1e-9 * h.sum() * dx * dx:
                raise AssertionError(s)
        if not np.array_equal(got[0], got[1]):
            raise AssertionError("the dry-tile skip moved a result")
    if len(late) < 20:
        raise AssertionError("the skip hardly ran: {} redraws".format(len(late)))
    for swing in (0.6, 4.0):
        z, h, bci, bdy = _swing_deck(60.0, swing, 3600.0)
        d = tempfile.mkdtemp(prefix="accqs_")
        try:
            par = _with_points(_deck(d, z, h, free="", sim=3600.0, dx=10.0,
                                     extra=("theta 1", "saveint 60")), bci, bdy)
            eq.run_par(par, backend="cpu", log=_quiet,
                       levels=np.zeros(qtmesh.tiles_of(*z.shape), int))
            top = float(_results(d)["max"][:, :21].max())
        finally:
            shutil.rmtree(d, ignore_errors=True)
        if not top < 5.1:
            raise AssertionError((swing, top))


def test_boann_accq_dense_events_do_not_damp_a_resolved_wave():
    """15.0.0: a long wave on a rising pool over cells of two sizes keeps its height with a rain knot
    every 2 s, closer together than the step, as it does without."""
    _need_cpu_build()
    from test_boann_acc9 import _seiche_deck, _wave_left
    got = []
    for every in (0, 2):
        z, h, rain, sim, period, height = _seiche_deck(every, 12, 32, 16, 64)
        lev = np.zeros(qtmesh.tiles_of(*z.shape), int)
        lev[:, 1] = 1
        d = tempfile.mkdtemp(prefix="accqd_")
        try:
            par = _deck(d, z, h, free="", sim=float(sim), dx=90.0,
                        extra=("theta 1", "saveint {}".format(round(period / 8)), "fpfric 0.0001",
                               "rainfall run.rain"))
            with open(os.path.join(d, "run.rain"), "w", encoding="utf-8") as f:
                f.write(rain)
            eq.run_par(par, backend="cpu", log=_quiet, levels=qtmesh.balance(lev))
            got.append(_wave_left(os.path.join(d, "res"), height, 9))
        finally:
            shutil.rmtree(d, ignore_errors=True)
    if not (got[0] > 0.8 and abs(got[1] - got[0]) < 0.05):
        raise AssertionError(got)


def test_boann_accq_volume_balances_on_four_levels():
    """Gate G3: inflow, rain and a free edge on a mesh of four levels: the volume in the cells is
    the start plus inflow and rain less outflow (float64: to 1e-9 of the water in)."""
    _need_cpu_build()
    ny, nx, dx = 64, 96, 5.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.003 * (nx - xx) * dx + 0.2 * np.sin(yy / 4.0)
    d = tempfile.mkdtemp(prefix="accq3_")
    try:
        par = _deck(d, z, np.zeros_like(z), free="E", sim=1200.0,
                    source=(10 * dx + 2.5, 30 * dx + 2.5), rain=50.0)
        s = eq.run_par(par, backend="cpu", log=_quiet, levels=qtmesh.balance(MIXED))
    finally:
        shutil.rmtree(d, ignore_errors=True)
    if not (s["outflow_m3"] > 10.0 and s["rain_m3"] > 100.0 and s["injected_m3"] > 1000.0):
        raise AssertionError("the case did not exercise the balance: {}".format(s))
    if abs(s["mass_error_m3"]) > 1e-9 * s["injected_m3"]:
        raise AssertionError("volume error {:.3g} m3 of {:.4g} injected".format(
            s["mass_error_m3"], s["injected_m3"]))


def _compare(a, b):
    wa, wb = a["max"] > 0.05, b["max"] > 0.05
    csi = (wa & wb).sum() / float((wa | wb).sum())
    both = wa & wb
    dh = float(np.abs(a["max"] - b["max"])[both].mean())
    arr = (a["inittm"] > 0) & (b["inittm"] > 0)
    dt_min = float(np.abs(a["inittm"] - b["inittm"])[arr].mean()) * 60.0
    return csi, dh, dt_min


def test_boann_accq_dam_break_stays_in_the_uniform_band():
    """Gate G4: a dam break down a bumpy valley (5 m cells, Manning n 0.08 so the flow stays in
    the local-inertial range; quadtree from the bed at 0.25 m) against the uniform 5 m ACC:
    flooded-area CSI >= 0.95, mean peak-depth difference <= 6 cm, mean arrival difference
    <= 0.5 min, in fewer cells and steps (measured 2026-12-07: CSI 0.977, 4.0 cm, 0.27 min,
    3.8x fewer cells, 2270 vs 3188 steps). On steep fast flow (n 0.035 here) the uniform ACC
    rings (cells at 40 m/s) and the quadtree's level jumps damp that, so its peaks come out lower
    than the uniform ACC's: use FV1 / fvq for those."""
    _need_cpu_build()
    ny, nx, dx = 96, 320, 5.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.004 * (nx - xx) * dx + 0.02 * np.abs(yy - 48) * dx \
        + 0.4 * np.sin(xx / 9.0) * np.sin(yy / 6.0)
    h = np.where(xx < 40, np.maximum(z[48, 0] + 4 - z, 0), 0.0)
    out = {}
    for name in ("acc", "accq"):
        d = tempfile.mkdtemp(prefix="accq4_")
        try:
            par = _deck(d, z, h, sim=1800.0, extra=("qt_tol 0.25", "fpfric 0.08"))
            run = e9.run_par if name == "acc" else eq.run_par
            s = run(par, backend="cpu", log=_quiet)
            out[name] = (_results(d), s)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    (a, sa), (b, sb) = out["acc"], out["accq"]
    csi, dh, dt_min = _compare(a, b)
    red = sb["quadtree"]["reduction"]
    if csi < 0.95 or dh > 0.06 or dt_min > 0.5 or red < 3.0 or sb["steps"] >= sa["steps"]:
        raise AssertionError("CSI {:.3f}, depth {:.3f} m, arrival {:.2f} min, {}x fewer cells, "
                             "steps {} vs {}".format(csi, dh, dt_min, red, sb["steps"],
                                                     sa["steps"]))
    if abs(sb["mass_error_m3"]) > 1e-9 * sb["final_volume_m3"] + 1e-6:
        raise AssertionError("volume error {}".format(sb["mass_error_m3"]))


def test_boann_accq_level_jump_stays_between_fine_and_coarse():
    """Gate G5: a dam break down a channel through a jump from fine to 2x and to 4x cells: the
    peak depth downstream of the jump stays between the all-fine and the all-coarse runs (within
    2.5 cm, behind the front's tip), the flood reaches between them (within 2 cells), and upstream
    of the jump the peak is the all-fine run's."""
    _need_cpu_build()
    ny, nx = 16, 256
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.002 * (nx - xx) * 5.0
    h = np.where(xx < 32, np.maximum(z[0, 0] + 3 - z, 0), 0.0)
    T = qtmesh.tiles_of(ny, nx)
    cols = np.arange(T[1])[None, :] + np.zeros(T, int)
    meshes = {"fine": np.zeros(T, int), "c2": np.ones(T, int), "c4": np.full(T, 2),
              "j2": np.where(cols < 8, 0, 1), "j4": qtmesh.balance(np.where(cols < 8, 0, 2))}
    peak = {}
    for k, lv in meshes.items():
        d = tempfile.mkdtemp(prefix="accq5_")
        try:
            par = _deck(d, z, h, sim=900.0, free="E", extra=("fpfric 0.1",))
            eq.run_par(par, backend="cpu", log=_quiet, levels=lv)
            peak[k] = _results(d)["max"][8]
        finally:
            shutil.rmtree(d, ignore_errors=True)
    up, down = slice(40, 120), slice(136, 256)
    for j, c in (("j2", "c2"), ("j4", "c4")):
        if not np.allclose(peak[j][up], peak["fine"][up], atol=0.011):
            raise AssertionError("{} upstream of the jump differs from the fine run".format(j))
        f_, c_, j_ = peak["fine"][down], peak[c][down], peak[j][down]
        # behind the front's tip (the tip's peak is its arrival, compared by the reach below)
        # band 2.5 cm (13.0.0, was 2 cm): friction on the new discharge raised the all-coarse run
        # 6 mm and the jump run 2 mm at column 164 (12.4.0: j4 0.488 vs c4 0.505, 1.7 cm under;
        # 13.0.0: 0.490 vs 0.511, 2.1 cm)
        body = np.minimum(f_, c_) >= 0.5
        bad = body & ((j_ < np.minimum(f_, c_) - 0.025) | (j_ > np.maximum(f_, c_) + 0.025))
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise AssertionError("{} at column {}: {:.3f} outside the fine {:.3f} / coarse "
                                 "{:.3f}".format(j, 136 + i, j_[i], f_[i], c_[i]))
        reach = [int((v > 0.05).sum()) for v in (f_, c_, j_)]
        if not min(reach[:2]) - 2 <= reach[2] <= max(reach[:2]) + 2:
            raise AssertionError("{} reaches {} cells past the jump, fine {} / coarse {}".format(
                j, reach[2], reach[0], reach[1]))


def test_boann_accq_dry_tile_skip_changes_no_bit():
    """Boann 13.7.0: the quadtree ACC's dry-tile skip (on by default) writes the same bits as the
    skip off on the same batches (the kernels' skip switched off): peak depth, speed, arrival,
    snapshots, mass and gauge rows, steps; on a valley with coarse cells, a wet front crossing dry
    tiles, an inflow point far from the start water and a water-level edge (tiles that always
    run); against `qt_dryskip 0` (other batch ends) within 1 mm and 0.001 h."""
    _need_cpu_build()
    ny, nx, dx = 96, 320, 5.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.004 * (nx - xx) * dx + 0.02 * np.abs(yy - 48) * dx \
        + 0.4 * np.sin(xx / 9.0) * np.sin(yy / 6.0)
    # a 2 m wall: under fvq's 4 m wall the ACC's first minutes are chaotic (any rounding change,
    # such as other batch ends, moves a few peaks by 0.1-0.5 m, with or without the skip)
    h = np.where(xx < 40, np.maximum(z[48, 0] + 2 - z, 0), 0.0)
    out = {}
    setup = eq.Engine._skip_setup

    def kernels_off(self, *x):
        setup(self, *x)
        self.p.skip = 0                     # same chunks, every tile run
    for word in ("1", "chunks", "0"):
        d = tempfile.mkdtemp(prefix="accqskip_")
        try:
            par = _deck(d, z, h, sim=900.0,
                        extra=("qt_tol 0.25", "qt_dryskip " + ("0" if word == "0" else "1")),
                        source=(250 * dx + 2.5, 20 * dx + 2.5),
                        gauge=(200 * dx, (ny - 48) * dx, "E", 60.0))
            with open(os.path.join(d, "run.bci"), "a") as f:
                f.write("E 200 300 HFIX {:.3f}\n".format(float(z[48, -1]) + 0.3))
            if word == "chunks":
                eq.Engine._skip_setup = kernels_off
            try:
                s = eq.run_par(par, backend="cpu", log=_quiet)
            finally:
                eq.Engine._skip_setup = setup
            out[word] = (_results(d), s)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    (a, sa), (b, sb), (c, sc) = out["1"], out["chunks"], out["0"]
    if not sa["dry_skip"]["on"] or sb["dry_skip"]["on"] or sc["dry_skip"]["on"]:
        raise AssertionError((sa["dry_skip"], sb["dry_skip"], sc["dry_skip"]))
    for k in a:
        if k in ("mass", "discharge"):
            if a[k] != b[k]:
                raise AssertionError("the .{} files differ".format(k))
        elif not np.array_equal(a[k], b[k]):
            raise AssertionError("{}: max difference {}".format(k, np.abs(a[k] - b[k]).max()))
    if sa["steps"] != sb["steps"]:
        raise AssertionError("steps {} vs {}".format(sa["steps"], sb["steps"]))
    if sa["quadtree"]["reduction"] <= 1.0:
        raise AssertionError("no coarse cells: {}".format(sa["quadtree"]))
    if not sa["inflow_m3"] > 100.0:
        raise AssertionError("the level edge did not fill: {}".format(sa["inflow_m3"]))
    for k in ("max", "mxe", "wd1", "wd2"):
        if np.abs(a[k] - c[k]).max() > 0.001:
            raise AssertionError("{} against qt_dryskip 0: {}".format(k, np.abs(a[k] - c[k]).max()))
    if np.abs(a["inittm"] - c["inittm"]).max() > 0.001:
        raise AssertionError("arrival against qt_dryskip 0")
    if not 0.0 < sa["dry_skip"]["mean_active_share"] < 0.97:
        raise AssertionError("the skip ran {} of the tiles".format(sa["dry_skip"]))


def test_boann_accq_refuses_what_it_does_not_run_yet():
    """A structurefile is refused with a message, never run without it. Run-on infiltration now
    runs per fine cell on the quadtree and is no longer refused (test_boann_qt_losses.py; culverts
    and bridges run since Boann 12.4.0: test_boann_qt_structures.py; an in-terrain breach since
    Boann 13.6.0: test_boann_qt_breach.py; the other losses since 13.8.0: test_boann_qt_losses.py)."""
    runs = types.SimpleNamespace(structures=None, culverts=[], bridges=[], breach=None,
                                 losses=types.SimpleNamespace(runon=True))
    eq.refuse(runs)  # run-on is no longer refused: this must not raise
    bad = types.SimpleNamespace(structures=object(), culverts=[], bridges=[], breach=None,
                                losses=types.SimpleNamespace(runon=False))
    try:
        eq.refuse(bad)
        raise AssertionError("the quadtree ACC ran a deck with a structurefile")
    except eq.EngineError as e:
        if "structurefile" not in str(e):
            raise AssertionError(str(e))


def test_boann_accq_is_a_cli_solver():
    from boann.hydro import cli
    for w in ("accq", "acc-quadtree", "acc9q"):
        if cli.solver_key(w) != "accq":
            raise AssertionError(w)
    if cli.solver_versions().get("accq", ("", ""))[1] != eq.VERSION:
        raise AssertionError("boann version does not list the quadtree ACC")


def accq_gpu_vs_cpu(backend):
    """The quadtree ACC on backend against the float64 CPU build: a dam break down a bumpy valley
    on a mesh of three levels with a free edge, rain and an inflow point. The uniform ACC's GPU
    tolerances (1 cm peak depth, 0.1 m/s peak speed, 0.01 h arrival where the peak clears 1 cm,
    steps within 0.5%) and the volume kept. test_boann_opencl.py runs it on OpenCL."""
    ny, nx, dx = 48, 160, 5.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.004 * (nx - xx) * dx + 0.02 * np.abs(yy - 24) * dx \
        + 0.3 * np.sin(xx / 9.0) * np.sin(yy / 6.0)
    h = np.where(xx < 24, np.maximum(z[24, 0] + 3 - z, 0), 0.0)
    out = {}
    for bk in ("cpu", backend):
        d = tempfile.mkdtemp(prefix="accqg_")
        try:
            par = _deck(d, z, h, sim=900.0, extra=("qt_tol 0.25", "fpfric 0.08",
                                                   "qt_point_radius 20"),
                        rain=20.0, source=(100 * dx + 2.5, 20 * dx + 2.5))
            s = eq.run_par(par, backend=bk, log=_quiet)
            out[bk] = (_results(d), s)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    (a, sa), (b, sb) = out["cpu"], out[backend]
    if sb["backend"] != backend:
        raise AssertionError("ran on {}".format(sb["backend"]))
    if len(sb["quadtree"]["cells_by_size"]) < 3:
        raise AssertionError("the mesh has fewer than three levels: {}".format(sb["quadtree"]))
    if abs(sa["steps"] - sb["steps"]) > max(3, sa["steps"] // 200):
        raise AssertionError("steps {} vs {}".format(sa["steps"], sb["steps"]))
    worst = {}
    for ext, tol in (("max", 0.01), ("maxVc", 0.1), ("inittm", 0.01)):
        x, y = a[ext], b[ext]
        m = (x != -9999.0) & (y != -9999.0)
        if ext == "inittm":
            m &= a["max"] >= 0.01
        dd = float(np.abs(x - y)[m].max()) if m.any() else 0.0
        worst[ext] = dd
        if dd > tol:
            raise AssertionError("{} on {}: {} > {}".format(ext, backend, dd, tol))
    if abs(sb["mass_error_m3"]) > 1e-4 * max(sb["injected_m3"], 1.0):
        raise AssertionError("volume error {}".format(sb["mass_error_m3"]))
    return worst, sa["steps"], sb["steps"]


def test_boann_accq_float32_rain_keeps_its_volume():
    """15.0.0: the quadtree ACC too adds all the rain in float32 (test_boann_acc9.py has the why)."""
    _need_cpu_build()
    from test_boann_acc9 import _rain_pool
    z, h = _rain_pool(32, 32)
    for extra, most in (((), 5e-4), (("losses scs", "cn 80"), 4e-3)):
        d = tempfile.mkdtemp(prefix="accqr_")
        try:
            par = _deck(d, z, h, dx=90.0, sim=7200.0, rain=20.0, extra=("saveint 7",) + extra)
            s = eq.run_par(par, backend="cpu32", log=_quiet)
            assert abs(s["mass_error_m3"]) < most * s["rain_m3"], (
                extra, s["mass_error_m3"], s["rain_m3"])
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_accq_float32_build_matches_float64():
    """The float32 CPU build (the GPUs' arithmetic) within the GPU tolerances of the float64
    build."""
    _need_cpu_build()
    print("  accq cpu32 vs CPU: {}".format(accq_gpu_vs_cpu("cpu32")))


def test_boann_accq_metal_matches_cpu_build():
    """The quadtree ACC on the Apple GPU within the uniform ACC's GPU tolerances of the float64
    CPU build."""
    ok, why = mfb.metal_available()
    if not ok:
        raise Skip("no Metal GPU here ({})".format(why))
    _need_cpu_build()
    print("  accq Metal vs CPU: {}".format(accq_gpu_vs_cpu("metal")))
