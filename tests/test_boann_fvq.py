"""Boann quadtree FV1 (boann/hydro/qtmesh.py, kernels_fvq.metal, engine_fvq.py;
Boann quadtree design phase Q2, 2026-12-07):

the kernel copies of the uniform FV1's face, edge and series functions are word for word
kernels_fv.metal's; the mesh keeps the 2:1 rule, covers every valid fine cell once, closes every
cell side with faces of the right length and keeps NoData, the grid's edge, breaklines and gauges
on fine tiles; a mesh of fine cells only runs the uniform FV1's deck bit for bit (gate G0: free
edge, NoData hole, inflow point, rain, breakline, gauge); a lake stays at rest across level jumps
(G2); the volume balances on a mesh of four levels with inflow, rain and a free edge (G3); a
dam break down a valley on the quadtree stays within the band of the uniform 5 m run
(G4, measured 2026-12-07: CSI 0.96, mean peak-depth difference 4 cm) in fewer steps; the deck
inputs the quadtree does not run yet are refused; the Metal GPU (here) and OpenCL
(test_boann_opencl.py) runs stay within the uniform FV1's GPU tolerances of the CPU build (G8)."""
import glob
import json
import os
import re
import shutil
import tempfile
import types

import numpy as np

from boann.hydro import backends as mfb
from boann.hydro import engine_fv as ef
from boann.hydro import engine_fvq as eq
from boann.hydro import qtmesh
from boann.hydro.cases import read_asc
from boann.hydro.culvert_cases import _asc
from common import Skip

HERE = os.path.dirname(os.path.abspath(mfb.__file__))
COPIED = ("mf_vel", "mf_mm", "mf_froude", "mf_srm_bed", "mf_srm", "mf_crest", "mf_hllc",
          "mf_ghost_wall", "mf_free_un", "mf_ghost_level", "mf_series", "mf_free_und",
          "mf_edge_face", "mf_crest_cap",
          # Boann 12.4.0: the culvert link
          "mf_ctab", "mf_patch_eta", "mf_patch_depth", "mf_culvert_clear", "mf_pump",
          "mf_culvert_rate", "mf_culvert_apply",
          # Boann 13.9.0: the bridge face
          "mf_bface", "mf_bridge_cap", "mf_bdrag")
COPIED_LINES = ("#define MF_NODATA", "#define MF_TEPS", "#define MF_HVEL", "#define MF_SLOPE_EPS",
                "#define MF_N ", "#define MF_S ", "#define MF_E ", "#define MF_W ",
                "#define MF_SRM_D0", "#define MF_SRM_D1", "#define MF_SRM_F0", "#define MF_SRM_F1",
                "#define MF_WL_NONE", "#define MF_WL_CUT", "struct F3 ", "struct SRM ",
                "struct Gh ", "#define MF_CREST_C", "#define MF_CREST_M",
                "#define MF_OK_BX", "#define MF_BBLK", "#define MF_BSWITCH", "#define MF_NOFACE",
                "struct BF ")


def _quiet(*_a, **_k):
    pass


def _need_cpu_build():
    if mfb.prebuilt_available(mfb.FVQ_SPEC) and mfb.prebuilt_available(mfb.FV_SPEC):
        return
    if os.name == "nt":
        raise Skip("the engine's CPU build is not made on Windows (a release ships it prebuilt)")
    if not mfb.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")


def _func(lines, name):
    for i, ln in enumerate(lines):
        if re.match(r"^inline \w+ %s\(" % name, ln):
            k = i
            while lines[k] != "}":
                k += 1
            return "\n".join(lines[i:k + 1])
    raise AssertionError("no function {}".format(name))


def _line(lines, prefix):
    for ln in lines:
        if ln.startswith(prefix):
            return ln
    raise AssertionError("no line {!r}".format(prefix))


def test_boann_fvq_kernel_copies_match_the_uniform_fv1():
    """kernels_fvq.metal's copy of the uniform FV1's functions is word for word (a fix to one
    must reach the other)."""
    with open(os.path.join(HERE, "kernels_fv.metal"), encoding="utf-8") as f:
        fv = f.read().split("\n")
    with open(os.path.join(HERE, "kernels_fvq.metal"), encoding="utf-8") as f:
        fq = f.read().split("\n")
    for name in COPIED:
        if _func(fv, name) != _func(fq, name):
            raise AssertionError("kernels_fvq.metal's {} differs from kernels_fv.metal's".format(
                name))
    for pre in COPIED_LINES:
        if _line(fv, pre) != _line(fq, pre):
            raise AssertionError("kernels_fvq.metal's {!r} line differs".format(pre))


def _check_mesh(m, valid):
    ny, nx = valid.shape
    # every valid fine cell in exactly one leaf; NoData in none
    cover = np.zeros((ny, nx), int)
    for i in range(m.nc):
        s = m.size[i]
        cover[m.r0[i]:m.r0[i] + s, m.c0[i]:m.c0[i] + s] += 1
    if not np.array_equal(cover, valid.astype(int)):
        raise AssertionError("the leaves do not cover the valid cells once each")
    # 2:1 over the eight neighbours
    if not np.array_equal(qtmesh.balance(m.level), m.level):
        raise AssertionError("the mesh breaks the 2:1 rule")
    # each side's faces add up to the side
    for i in range(m.nc):
        for sd in range(4):
            fs = m.cface[m.coff[4 * i + sd]:m.coff[4 * i + sd + 1]]
            if int(m.flen[fs].sum()) != int(m.size[i]):
                raise AssertionError("cell {} side {}: faces {} for a side of {}".format(
                    i, sd, int(m.flen[fs].sum()), int(m.size[i])))
    # an interior face's two cells really touch along it
    for k in np.flatnonzero(m.kind == qtmesh.K_IN):
        L, R = m.fcell[k]
        if m.axis[k] == 0:
            ok = m.c0[L] + m.size[L] == m.c0[R] == m.fc[k]
        else:
            ok = m.r0[L] + m.size[L] == m.r0[R] == m.fr[k]
        if not ok:
            raise AssertionError("face {} does not sit between its cells".format(k))


def test_boann_fvq_mesh_rules():
    """2:1 rule, cover, closed sides; NoData, the edge past the last tile, a breakline and a
    gauge keep their tiles fine."""
    ny, nx = 70, 100                      # not a multiple of 16: the last tiles reach past
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.01 * xx + 0.2 * np.sin(xx / 7.0)
    valid = np.ones((ny, nx), bool)
    valid[20:23, 40:45] = False
    lv = qtmesh.balance(np.full(qtmesh.tiles_of(ny, nx), 3))
    try:
        qtmesh.Mesh(z, valid, z * 0 + 0.03, z * 0, 5.0, lv)
        raise AssertionError("a coarse tile over NoData was accepted")
    except qtmesh.MeshError:
        pass
    crest = {(0, 50 * (nx + 1) + 70): 3.0}
    cells = qtmesh.crest_cells(crest, nx) + qtmesh.gauge_cells(
        [(30 * 5.0, (ny - 10) * 5.0, "E", 10.0)], ny, nx, 5.0, 0.0, 0.0)
    lv = qtmesh.auto_levels(z, valid, 0.5, cells=cells)
    m = qtmesh.Mesh(z, valid, z * 0 + 0.03, z * 0, 5.0, lv, crest=crest)
    _check_mesh(m, valid)
    for r, c in cells + [(21, 42), (ny - 1, nx - 1)]:
        if m.level[r // 16, c // 16] != 0:
            raise AssertionError("tile of cell {} is not fine".format((r, c)))
    if not (m.size > 2).any():
        raise AssertionError("the test mesh has no coarse cells: {}".format(m.stats()))
    if int((m.crest > m.NOCREST).sum()) != 1:
        raise AssertionError("the breakline face did not reach the mesh")
    # a hand-made mesh of every level, every jump
    lv = qtmesh.balance(np.array([[0, 1, 2, 3, 2, 1], [1, 1, 2, 2, 2, 1], [2, 2, 2, 1, 1, 0],
                                  [3, 2, 1, 0, 0, 0]]))
    z = np.zeros((64, 96))
    _check_mesh(qtmesh.Mesh(z, z == 0, z + 0.03, z, 5.0, lv), z == 0)


def _deck(d, z, h, dx=5.0, sim=600.0, free="E", extra=(), source=None, rain=None,
          gauge=None, line=None):
    ny, nx = z.shape
    _asc(os.path.join(d, "dem.asc"), np.where(np.isfinite(z), z, -9999.0), dx)
    _asc(os.path.join(d, "start.asc"), h, dx)
    lines = ["DEMfile dem.asc", "startfile start.asc", "sim_time {:g}".format(sim),
             "saveint {:g}".format(sim / 2), "massint 60", "fpfric 0.035", "dirroot res",
             "resroot run", "bcifile run.bci"] + list(extra)
    with open(os.path.join(d, "run.bci"), "w") as f:
        for e in free:
            f.write("{} -1e9 1e9 FREE\n".format(e))
        if source is not None:
            f.write("P {:.3f} {:.3f} QVAR inflow\n".format(*source))
    if source is not None:
        lines.append("bdyfile run.bdy")
        with open(os.path.join(d, "run.bdy"), "w") as f:
            f.write("test inflow\ninflow\n3 seconds\n{:.6f} 0\n{:.6f} 300\n0 600\n".format(
                2.0 / dx, 6.0 / dx))
    if rain is not None:
        with open(os.path.join(d, "run.rain"), "w") as f:
            f.write("rain\n2 hours\n{0} 0\n{0} 1\n".format(rain))
        lines.append("rainfall run.rain")
    if gauge is not None:
        with open(os.path.join(d, "run.gauge"), "w") as f:
            f.write("1\n{:.3f} {:.3f} {} {:.3f}\n".format(*gauge))
        lines.append("gaugefile run.gauge")
    if line is not None:
        with open(os.path.join(d, "bl.geojson"), "w") as f:
            json.dump({"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": {"crest_z": line[1]},
                 "geometry": {"type": "LineString", "coordinates": line[0]}}]}, f)
        lines.append("breaklinefile bl.geojson")
    path = os.path.join(d, "run.par")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def _results(d):
    out = {e: read_asc(os.path.join(d, "res", "run." + e))
           for e in ("max", "maxVc", "maxDV", "inittm", "maxtm", "mxe")}
    for k, p in enumerate(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))):
        out["wd{}".format(k)] = read_asc(p)
    for ext in ("mass", "discharge"):
        p = os.path.join(d, "res", "run." + ext)
        if os.path.isfile(p):
            with open(p) as f:
                out[ext] = f.read()
    return out


def _valley(ny=40, nx=56, dx=5.0):
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.002 * xx * dx + 0.3 * np.exp(-((xx - 30) ** 2 + (yy - 20) ** 2) / 30.0)
    z[5:8, 40:44] = np.nan
    h = np.where(xx < 15, np.maximum(2.0 - np.nan_to_num(z), 0), 0.0)
    return z, h


def test_boann_fvq_fine_depths_keep_each_leafs_volume():
    """qtmesh.depth_fine (review fix 2026-12-07): a wet coarse leaf's fine depths sum to its own
    volume whether or not its level clears every fine bed under it (a shallow leaf on rough
    ground pours its water into the low fine cells instead of writing them deep by up to the
    relief tolerance); a level that clears every bed is unchanged; nothing negative."""
    rng = np.random.default_rng(1)
    ny, nx = 32, 48
    z = rng.normal(0.0, 0.2, (ny, nx))
    lv = np.zeros(qtmesh.tiles_of(ny, nx), int)
    lv[0, 1], lv[1, 1], lv[0, 2], lv[1, 2] = 1, 2, 1, 1
    m = qtmesh.Mesh(z, np.ones((ny, nx), bool), np.full((ny, nx), 0.03), np.zeros((ny, nx)),
                    1.0, qtmesh.balance(lv), 16)
    if len(m.stats()["cells_by_size"]) < 2:
        raise AssertionError(m.stats())
    h = np.abs(rng.normal(0.1, 0.1, m.nc))
    hf = m.depth_fine(h, m.z, z, 1e-3)
    if (hf < 0.0).any():
        raise AssertionError("negative fine depth")
    shallow = deep = 0
    for leaf in np.flatnonzero((m.size > 1) & (h > 1e-3)):
        cells = m.own == leaf
        if abs(hf[cells].sum() - h[leaf] * m.size[leaf] ** 2) > 1e-9:
            raise AssertionError("leaf {}: fine depths {} vs volume {}".format(
                leaf, hf[cells].sum(), h[leaf] * m.size[leaf] ** 2))
        if m.z[leaf] + h[leaf] >= z[cells].max():
            deep += 1
            if not np.allclose(hf[cells], m.z[leaf] + h[leaf] - z[cells], atol=1e-12):
                raise AssertionError("a level clearing every bed moved")
        else:
            shallow += 1
    if not shallow or not deep:
        raise AssertionError("the case should hold both kinds of leaf ({}, {})".format(
            shallow, deep))


def test_boann_fvq_all_fine_mesh_is_the_uniform_fv1_bit_for_bit():
    """Gate G0: a quadtree of fine cells only runs the uniform FV1's deck to the same bits, with
    a free edge, a NoData hole, an inflow point, rain, a breakline and a gauge."""
    _need_cpu_build()
    z, h = _valley()
    ny, nx = z.shape
    dx = 5.0
    kw = dict(source=(45 * dx + 2.5, (ny - 30) * dx - 2.5), rain=20.0,
              gauge=(48 * dx, (ny - 10) * dx, "E", 30.0),
              line=([[22 * dx, 0.5], [22 * dx + 3, (ny - 0.5) * dx]], 1.4))
    out = {}
    for name in ("fv", "fvq"):
        d = tempfile.mkdtemp(prefix="fvq0_")
        try:
            par = _deck(d, z, h, **kw)
            if name == "fv":
                s = ef.run_par(par, backend="cpu", log=_quiet)
            else:
                s = eq.run_par(par, backend="cpu", log=_quiet,
                               levels=np.zeros(qtmesh.tiles_of(ny, nx), int))
            out[name] = (_results(d), s)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    (a, sa), (b, sb) = out["fv"], out["fvq"]
    if not sa.get("breaklines") or not sb.get("breaklines"):
        raise AssertionError("the breakline did not run")
    for k in a:
        if k in ("mass", "discharge"):
            if a[k] != b[k]:
                raise AssertionError("the .{} files differ:\n{}\n{}".format(k, a[k][-400:],
                                                                         b[k][-400:]))
        elif not np.array_equal(a[k], b[k]):
            raise AssertionError("{}: max difference {}".format(k, np.abs(a[k] - b[k]).max()))
    if sa["steps"] != sb["steps"]:
        raise AssertionError("steps {} vs {}".format(sa["steps"], sb["steps"]))


def test_boann_fvq_lake_stays_at_rest_across_level_jumps():
    """Gate G2: a lake over a bumpy bed on a mesh of every level and every jump stays at rest:
    no velocity at all, the level within the output's rounding."""
    _need_cpu_build()
    ny, nx, dx = 64, 96, 5.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.5 * np.sin(xx / 5.0) * np.cos(yy / 7.0) + 0.01 * xx
    h = np.maximum(3.0 - z, 0.0)
    lv = qtmesh.balance(np.array([[0, 1, 2, 3, 2, 1], [1, 1, 2, 2, 2, 1], [2, 2, 2, 1, 1, 0],
                                  [3, 2, 1, 0, 0, 0]]))
    d = tempfile.mkdtemp(prefix="fvq2_")
    try:
        par = _deck(d, z, h, free="")
        s = eq.run_par(par, backend="cpu", log=_quiet, levels=lv)
        r = _results(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)
    if s["quadtree"]["cells_by_size"].get(8, 0) < 1:
        raise AssertionError("no level-3 cells: {}".format(s["quadtree"]))
    if r["maxVc"].max() != 0.0:
        raise AssertionError("the lake moved: peak speed {}".format(r["maxVc"].max()))
    eta = z + r["wd1"]
    if np.abs(eta - 3.0).max() > 6e-4:
        raise AssertionError("the level moved by {}".format(np.abs(eta - 3.0).max()))


def test_boann_fvq_volume_balances_on_four_levels():
    """Gate G3: inflow, rain and a free edge on a mesh of four levels: the volume in the cells is
    the start plus inflow and rain less outflow, to float32 rounding."""
    _need_cpu_build()
    ny, nx, dx = 64, 96, 5.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.003 * (nx - xx) * dx + 0.2 * np.sin(yy / 4.0)
    h = np.zeros_like(z)
    lv = qtmesh.balance(np.array([[0, 1, 2, 3, 2, 1], [1, 1, 2, 2, 2, 1], [2, 2, 2, 1, 1, 0],
                                  [3, 2, 1, 0, 0, 0]]))
    out = {}
    for name in ("fv", "fvq"):
        d = tempfile.mkdtemp(prefix="fvq3_")
        try:
            par = _deck(d, z, h, free="E", sim=1200.0, source=(10 * dx + 2.5, 30 * dx + 2.5),
                        rain=50.0)
            out[name] = (ef.run_par(par, backend="cpu", log=_quiet) if name == "fv" else
                         eq.run_par(par, backend="cpu", log=_quiet, levels=lv))
        finally:
            shutil.rmtree(d, ignore_errors=True)
    s, su = out["fvq"], out["fv"]
    if not (s["outflow_m3"] > 10.0 and s["rain_m3"] > 100.0 and s["injected_m3"] > 1000.0):
        raise AssertionError("the case did not exercise the balance: {}".format(s))
    # the uniform FV1's own float32 bookkeeping error on this deck is the yardstick
    # (2026-12-07: uniform 0.156 m3, quadtree 0.126 m3 of 4,660 m3 in)
    lim = max(1.5 * abs(su["mass_error_m3"]), 1e-5 * s["injected_m3"])
    if abs(s["mass_error_m3"]) > lim:
        raise AssertionError("volume error {:.3g} m3 of {:.4g} injected (uniform {:.3g})".format(
            s["mass_error_m3"], s["injected_m3"], su["mass_error_m3"]))


def test_boann_fvq_dam_break_stays_in_the_uniform_band():
    """Gate G4: a dam break down a bumpy valley (5 m cells, quadtree from the bed at 0.25 m)
    against the uniform 5 m FV1: flooded-area CSI >= 0.95, mean peak-depth difference <= 6 cm,
    mean arrival difference <= 0.5 min, in fewer cells and fewer steps (measured 2026-12-07:
    CSI 0.965, 3.6 cm, 0.1 min, 3.8x fewer cells, 3065 vs 5379 steps)."""
    _need_cpu_build()
    ny, nx, dx = 96, 320, 5.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.004 * (nx - xx) * dx + 0.02 * np.abs(yy - 48) * dx \
        + 0.4 * np.sin(xx / 9.0) * np.sin(yy / 6.0)
    h = np.where(xx < 40, np.maximum(z[48, 0] + 4 - z, 0), 0.0)
    out = {}
    for name in ("fv", "fvq"):
        d = tempfile.mkdtemp(prefix="fvq4_")
        try:
            par = _deck(d, z, h, sim=1800.0, extra=("qt_tol 0.25",))
            run = ef.run_par if name == "fv" else eq.run_par
            s = run(par, backend="cpu", log=_quiet)
            out[name] = (_results(d), s)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    (a, sa), (b, sb) = out["fv"], out["fvq"]
    wa, wb = a["max"] > 0.05, b["max"] > 0.05
    csi = (wa & wb).sum() / float((wa | wb).sum())
    both = wa & wb
    dh = float(np.abs(a["max"] - b["max"])[both].mean())
    arr = (a["inittm"] > 0) & (b["inittm"] > 0)
    dt_min = float(np.abs(a["inittm"] - b["inittm"])[arr].mean()) * 60.0
    red = sb["quadtree"]["reduction"]
    if csi < 0.95 or dh > 0.06 or dt_min > 0.5 or red < 3.0 or sb["steps"] >= sa["steps"]:
        raise AssertionError("CSI {:.3f}, depth {:.3f} m, arrival {:.2f} min, {}x fewer cells, "
                             "steps {} vs {}".format(csi, dh, dt_min, red, sb["steps"],
                                                     sa["steps"]))
    if abs(sb["mass_error_m3"]) > 1e-4 * sb["final_volume_m3"] + 0.05:
        raise AssertionError("volume error {}".format(sb["mass_error_m3"]))


def test_boann_fvq_dry_tile_skip_changes_no_bit():
    """Boann 13.7.0: the dry-tile skip (on by default) writes the same bits as the skip off on the
    same batches (the skip's batches end at each redraw; the kernels' skip switched off):
    peak depth, speed, arrival, snapshots, mass and gauge rows, steps; on the G4 valley (coarse
    cells, a wet front crossing dry tiles), with an inflow point far from the start water (a tile
    that always runs) and a free edge. Against `qt_dryskip 0` (64-step batches) the float32
    batch clocks add up in other pieces: within 2 mm and 0.001 h."""
    _need_cpu_build()
    ny, nx, dx = 96, 320, 5.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.004 * (nx - xx) * dx + 0.02 * np.abs(yy - 48) * dx \
        + 0.4 * np.sin(xx / 9.0) * np.sin(yy / 6.0)
    h = np.where(xx < 40, np.maximum(z[48, 0] + 4 - z, 0), 0.0)
    out = {}
    setup = eq.Engine._skip_setup

    def kernels_off(self, *x):
        setup(self, *x)
        self.p.skip = 0                     # same chunks, every tile run
    for word in ("1", "chunks", "0"):
        d = tempfile.mkdtemp(prefix="fvqskip_")
        try:
            par = _deck(d, z, h, sim=900.0,
                        extra=("qt_tol 0.25", "qt_dryskip " + ("0" if word == "0" else "1")),
                        source=(250 * dx + 2.5, 20 * dx + 2.5),
                        gauge=(200 * dx, (ny - 48) * dx, "E", 60.0))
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
    for k in ("max", "mxe", "wd1", "wd2"):
        if np.abs(a[k] - c[k]).max() > 0.002:
            raise AssertionError("{} against qt_dryskip 0: {}".format(k, np.abs(a[k] - c[k]).max()))
    if np.abs(a["inittm"] - c["inittm"]).max() > 0.001:
        raise AssertionError("arrival against qt_dryskip 0")
    if not 0.0 < sa["dry_skip"]["mean_active_share"] < 0.97:
        raise AssertionError("the skip ran {} of the tiles".format(sa["dry_skip"]))
    for k in a:
        if k in ("mass", "discharge"):
            if a[k] != b[k]:
                raise AssertionError("the .{} files differ".format(k))
        elif not np.array_equal(a[k], b[k]):
            raise AssertionError("{}: max difference {}".format(k, np.abs(a[k] - b[k]).max()))
    if sa["steps"] != sb["steps"]:
        raise AssertionError("steps {} vs {}".format(sa["steps"], sb["steps"]))


def test_boann_fvq_plane_relief_coarsens_an_even_slope_not_its_ditch():
    """Boann 13.7.0, `qt_relief plane`: on a 5 % slope the mean rule keeps every tile fine (an
    8-cell leaf's beds stand 0.875 m off its mean), the plane rule takes the coarsest level, and
    a 0.4 m ditch cut across the slope keeps its own tile fine under both. The TOML [mesh] keys
    relief = "plane" and dry_skip = false write qt_relief plane / qt_dryskip 0."""
    from boann.hydro import tomldeck
    ny, nx, dx = 64, 64, 5.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.05 * xx * dx + 0.01 * yy * dx
    z[20, 3:13] -= 0.4                               # the ditch, inside tile (1, 0)
    valid = np.ones_like(z, bool)
    mean = qtmesh.levels_by_relief(z, valid, 0.10, 3, 16)
    plane = qtmesh.levels_by_relief(z, valid, 0.10, 3, 16, plane=True)
    if mean.max() != 0:
        raise AssertionError("mean rule coarsened the slope: {}".format(mean))
    if plane[1, 0] != 0 or (np.delete(plane.ravel(), 4) != 3).any():
        raise AssertionError("plane rule: {}".format(plane))
    d = tempfile.mkdtemp()
    try:
        case = os.path.join(d, "case.toml")
        with open(case, "w") as f:
            f.write('[domain]\ndem = "dem.asc"\n[time]\nsim_time = 60\n'
                    '[mesh]\nkind = "quadtree"\nrelief = "plane"\ndry_skip = false\n')
        text = "\n".join("{} {}".format(k, v) for k, v in tomldeck.read_case(case)[0])
        for word in ("qt_relief plane", "qt_dryskip 0"):
            if word not in text:
                raise AssertionError((word, text))
    finally:
        shutil.rmtree(d, True)


def test_boann_fvq_refuses_what_it_does_not_run_yet():
    """Run-on infiltration and water-level edges are refused with a message, never run without
    them (culverts run since Boann 12.4.0 and bridges since 13.9.0: test_boann_qt_structures.py;
    an in-terrain breach since Boann 13.6.0: test_boann_qt_breach.py; the other losses since
    13.8.0: test_boann_qt_losses.py)."""
    z = np.zeros((20, 20))
    h = np.zeros((20, 20))
    for word in ("runon",):
        deck = types.SimpleNamespace(culverts=[], bridges=["x"], breach=None, bounds=None,
                                     losses=types.SimpleNamespace(runon=True))
        try:
            eq.refuse(deck)
            raise AssertionError("the quadtree ran a deck with a {}".format(word))
        except eq.EngineError as e:
            if word not in str(e):
                raise AssertionError(str(e))
    d = tempfile.mkdtemp(prefix="fvqr_")
    try:
        with open(os.path.join(d, "run.bci"), "w") as f:
            f.write("W -1e9 1e9 HFIX 1.0\n")
        par = _deck(d, z, h, free="")
        with open(os.path.join(d, "run.bci"), "w") as f:
            f.write("W -1e9 1e9 HFIX 1.0\n")
        try:
            eq.run_par(par, backend="cpu", log=_quiet)
            raise AssertionError("the quadtree ran a water-level edge")
        except eq.EngineError as e:
            if "water-level" not in str(e):
                raise AssertionError(str(e))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_fvq_is_a_cli_solver():
    from boann.hydro import cli
    for w in ("fvq", "quadtree", "fv1q"):
        if cli.solver_key(w) != "fvq":
            raise AssertionError(w)
    if cli.solver_versions().get("fvq", ("", ""))[1] != eq.VERSION:
        raise AssertionError("boann version does not list the quadtree solver")


def fvq_gpu_vs_cpu(backend):
    """The quadtree FV1 on backend against the CPU build: a dam break down a bumpy valley on a
    mesh of three levels with a free edge, rain and an inflow point. The uniform FV1's GPU
    tolerances (1 cm peak depth, 0.1 m/s peak speed, 0.01 h arrival where the peak clears 1 cm,
    steps within 0.5%) and the volume kept. test_boann_opencl.py runs it on OpenCL."""
    ny, nx, dx = 48, 160, 5.0
    yy, xx = np.mgrid[0:ny, 0:nx]
    z = 0.004 * (nx - xx) * dx + 0.02 * np.abs(yy - 24) * dx \
        + 0.3 * np.sin(xx / 9.0) * np.sin(yy / 6.0)
    h = np.where(xx < 24, np.maximum(z[24, 0] + 3 - z, 0), 0.0)
    out = {}
    for bk in ("cpu", backend):
        d = tempfile.mkdtemp(prefix="fvqg_")
        try:
            par = _deck(d, z, h, sim=900.0, extra=("qt_tol 0.25", "qt_point_radius 20"),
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


def test_boann_fvq_metal_matches_cpu_build():
    """Gate G8 on the Apple GPU: the quadtree FV1 on Metal within the uniform FV1's GPU
    tolerances of the CPU build."""
    ok, why = mfb.metal_available()
    if not ok:
        raise Skip("no Metal GPU here ({})".format(why))
    _need_cpu_build()
    print("  fvq Metal vs CPU: {}".format(fvq_gpu_vs_cpu("metal")))
