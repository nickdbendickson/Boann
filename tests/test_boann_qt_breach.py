"""Boann 13.6.0: an in-terrain breach on the quadtree (engine_fvq.py, engine_accq.py). The uniform
engines' notch is used word for word (fvdeck.TerrainBreach for FV1, bc9.Breach for ACC); every
breach cell is kept fine, so the notch lowers that cell's own bed between batches as on the uniform
grid.

Gates: a mesh of fine cells only runs a breach deck to the uniform engine's bits (peak depth,
peak water level, final bed, mass and, for FV1, the pool file; the quadtree ACC's pool file sums
the same faces in another order, so it is held to 1e-9). On a mesh of 20 m cells with the breach
cells fine (a 10 m pool behind a ridge and a basin below it), the breach cells are fine, the final
bed is the notch law, volume is kept, the pool file's outflow integrated over time is the water
that left the pool, and the flooded area and pool outflow peak are the uniform engine's (CSI >=
0.95, peak within 10 %)."""
import json
import os
import re
import shutil
import tempfile

import numpy as np

from boann.hydro import backends as mfb
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_accq as eaq
from boann.hydro import engine_fv as efv
from boann.hydro import engine_fvq as efq
from boann.hydro import qtmesh
from boann.hydro.cases import write_asc
from boann.hydro.opencl_backend import HostArrays
from test_boann_accq import _need_cpu_build
from common import Skip


def _quiet(*_a, **_k):
    pass


def _deck(folder, z, h, cells, pool, spec, sim_s, dx=10.0):
    os.makedirs(folder, exist_ok=True)
    write_asc(os.path.join(folder, "run.dem.asc"), z, 0.0, 0.0, dx, fmt="%.6f")
    write_asc(os.path.join(folder, "run.start"), h, 0.0, 0.0, dx, fmt="%.6f")
    write_asc(os.path.join(folder, "run.pool.asc"), pool, 0.0, 0.0, dx, fmt="%.0f")
    sp = dict(spec, version=1, cells=cells, pool_mask="run.pool.asc")
    with open(os.path.join(folder, "run.breach.json"), "w", encoding="utf-8") as f:
        json.dump(sp, f)
    lines = ["DEMfile run.dem.asc", "resroot run", "dirroot results", "qt_dryskip 0",
             "sim_time {:.1f}".format(sim_s), "initial_tstep 1.0", "massint 10.0",
             "saveint {:.1f}".format(sim_s + 10.0), "fpfric 0.04", "startfile run.start",
             "acceleration", "breachfile run.breach.json"]
    par = os.path.join(folder, "run.par")
    with open(par, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return par


def _ridge():
    """test_boann_terrain_breach's closed 12 x 16 basin: a ridge at column 8 holds 1.5 m of water
    on the west"""
    ny, nx, dx = 12, 16, 10.0
    z = np.full((ny, nx), 10.0)
    z[:, 8] = 12.0
    z[0, :] = z[-1, :] = z[:, 0] = z[:, -1] = 14.0
    h = np.zeros_like(z)
    h[1:-1, 1:8] = 1.5
    pool = np.zeros_like(z)
    pool[1:-1, 1:8] = 1.0
    cells = [[r, 8, (r - ny // 2) * dx] for r in range(1, ny - 1)]
    spec = dict(start_s=1.1, formation_s=20.0, invert_start_m=12.0, invert_final_m=10.0,
                bottom_width_final_m=30.0, side_slope_h=1.0, update_s=3.0)
    return z, h, cells, pool, spec, 45.0


def _valley():
    """48 x 64 cells of 10 m, walled: a flat pool (bed 10 m, 2.5 m deep) west of a ridge at
    column 28 (crest 13 m), a basin falling east from 9.5 m to 8 m below it"""
    ny, nx = 48, 64
    z = np.full((ny, nx), 10.0)
    z[:, 29:] = 9.5 - 1.5 * (np.arange(29, nx) - 29) / (nx - 30)
    z[:, 28] = 13.0
    z[0, :] = z[-1, :] = z[:, 0] = z[:, -1] = 16.0
    h = np.zeros_like(z)
    h[1:-1, 1:28] = 2.5
    pool = np.zeros_like(z)
    pool[1:-1, 1:28] = 1.0
    cells = [[r, 28, (r - ny // 2) * 10.0] for r in range(1, ny - 1)]
    spec = dict(start_s=0.0, formation_s=600.0, invert_start_m=13.0, invert_final_m=10.0,
                bottom_width_final_m=60.0, side_slope_h=1.0, update_s=30.0)
    return z, h, cells, pool, spec, 1800.0


def _out(folder):
    res = os.path.join(folder, "results")
    out = {}
    for ext in (".max", ".mxe", ".bed", ".mass", ".pool"):
        p = os.path.join(res, "run" + ext)
        if os.path.exists(p):
            with open(p, "rb") as f:
                out[ext] = f.read()
    return out


def _pool_rows(folder):
    rows = []
    for ln in open(os.path.join(folder, "results", "run.pool"), encoding="utf-8"):
        if ln.strip() and not ln.startswith(("time", "t_s")):
            rows.append(tuple(float(x) for x in ln.split(",")))
    return np.array(rows)


def _grid(blob):
    return np.loadtxt(blob.decode().splitlines()[6:], ndmin=2)


class _OwnMemory(mfb.CpuBackend):
    """The CPU build standing in for a GPU with its own memory: the kernels work on one set of
    grids and the engine on another, moved by the copies-on-demand rule of OpenCLBackend and of
    MetalBackend's private grids (up: what the engine looked up since the last batch; down: the
    state words, and any other grid the kernels write when it is next looked up)."""

    def allocate(self, layout):
        self._kernels = super().allocate(layout)
        with open(self.spec.kernel_source, encoding="utf-8") as f:
            ro = {int(i) for i in re.findall(r"device const \w+\* *\w+ B\((\d+)\)", f.read())}
        self._writable = {n for k, (n, _d, _c) in enumerate(layout) if k not in ro}
        self._host = {n: a.copy() for n, a in self._kernels.items()}
        self._stale, self._touched = set(), set(self._host)
        self.arrays = HostArrays(self, self._host)
        return self.arrays

    def _host_wants(self, name):
        if name in self._stale:
            self._host[name][:] = self._kernels[name]
            self._stale.discard(name)
        self._touched.add(name)

    def run_batch(self, params, nsteps, chunk=0):
        for n in self._touched | {"st"}:
            self._kernels[n][:] = self._host[n]
        mine, self.arrays = self.arrays, self._kernels
        try:
            super().run_batch(params, nsteps, chunk)
        finally:
            self.arrays = mine
        self._host["st"][:] = self._kernels["st"]
        self._touched, self._stale = set(), self._writable - {"st"}


def _in_own_memory(fn):
    was = mfb.CpuBackend
    mfb.CpuBackend = _OwnMemory
    try:
        return fn()
    finally:
        mfb.CpuBackend = was


def _run(kind, case, levels=None):
    z, h, cells, pool, spec, sim = case
    d = tempfile.mkdtemp(prefix="qtbr_{}_".format(kind))
    try:
        par = _deck(d, z, h, cells, pool, spec, sim)
        if kind == "fv":
            s = efv.run_par(par, backend="cpu", log=_quiet)
        elif kind == "acc":
            s = e9.run_par(par, backend="cpu", log=_quiet)
        elif kind == "fvq":
            s = efq.run_par(par, backend="cpu", log=_quiet, levels=levels)
        else:
            s = eaq.run_par(par, backend="cpu", log=_quiet, levels=levels)
        return _out(d), s, _pool_rows(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _fine(case):
    return np.zeros(qtmesh.tiles_of(*case[0].shape), int)


def test_boann_qt_breach_all_fine_fvq_is_the_uniform_fv1_bit_for_bit():
    """Gate G0 with a breach: peak depth, peak water level, final bed, mass and pool files of
    the quadtree FV1 on fine cells only are the uniform FV1's, byte for byte (dry-tile skip off:
    its chunks move the batch ends, and the pool file writes a row at a batch end once update_s
    has passed; the skip's own gate is test_boann_fvq.py)."""
    _need_cpu_build()
    case = _ridge()
    a, sa, _ = _run("fv", case)
    b, sb, _ = _run("fvq", case, _fine(case))
    for k in (".max", ".mxe", ".bed", ".mass", ".pool"):
        if a.get(k) != b.get(k):
            raise AssertionError("the {} files differ".format(k))
    if sa["breach"] != sb["breach"] or sa["steps"] != sb["steps"]:
        raise AssertionError((sa["breach"], sb["breach"], sa["steps"], sb["steps"]))


def test_boann_qt_breach_all_fine_accq_is_the_uniform_acc_bit_for_bit():
    """Gate G0 with a breach on the ACC: the same peak depth, peak water level, final bed and
    mass files; the pool file's outflow sums the same faces in the leaves' order (1e-9)."""
    _need_cpu_build()
    case = _ridge()
    a, sa, pa = _run("acc", case)
    b, sb, pb = _run("accq", case, _fine(case))
    for k in (".max", ".mxe", ".bed", ".mass"):
        if a.get(k) != b.get(k):
            raise AssertionError("the {} files differ".format(k))
    if pa.shape != pb.shape or np.abs(pa - pb).max() > 1e-9 * max(1.0, np.abs(pa).max()):
        raise AssertionError("pool files differ:\n{}\n{}".format(pa[:4], pb[:4]))
    if sa["steps"] != sb["steps"]:
        raise AssertionError((sa["steps"], sb["steps"]))


def test_boann_qt_breach_on_coarse_cells_matches_the_uniform_engine():
    """20 m leaves everywhere but the breach cells' tiles: the final bed is the notch law, volume
    is kept, the pool outflow integrated over time is the water that left the pool, and the
    flooded area and peak pool outflow are the uniform engine's (FV1 and ACC)."""
    _need_cpu_build()
    case = _valley()
    z, h, cells, pool, spec, sim = case
    lv = np.ones(qtmesh.tiles_of(*z.shape), int)
    for uni, quad in (("fv", "fvq"), ("acc", "accq")):
        a, sa, pa = _run(uni, case)
        b, sb, pb = _run(quad, case, lv)
        qt = sb["quadtree"]
        if qt["cells_by_size"].get(2, 0) < 100 or qt["leaf_cells"] >= z.size:
            raise AssertionError("the mesh did not coarsen: {}".format(qt))
        bed_a, bed_b = _grid(a[".bed"]), _grid(b[".bed"])
        if not np.array_equal(bed_a, bed_b):
            raise AssertionError("{}: final beds differ by {}".format(quad, np.abs(bed_a - bed_b).max()))
        if abs(bed_b[24, 28] - 10.0) > 1e-3 or (bed_b[1:-1, 28] <= 10.0 + 1e-3).sum() != 7:
            raise AssertionError("{}: the notch did not reach its final invert".format(quad))
        vol0 = float(h.sum()) * 100.0
        if abs(sb["mass_error_m3"]) > 1e-4 * vol0:
            raise AssertionError("{}: volume error {}".format(quad, sb["mass_error_m3"]))
        # pool: what the outflow column says left = the drop in the pool's water
        t, v, q = pb[:, 0], pb[:, 1], pb[:, 2]
        if not (np.diff(t) > 0).all():
            raise AssertionError("{}: pool times go backwards".format(quad))
        if quad == "fvq":               # interval means: outflow over (t_k-1, t_k]
            left = float(np.sum(q[1:] * np.diff(t)))
        else:                           # instantaneous at each row: the trapezoid rule
            left = float(np.sum(0.5 * (q[1:] + q[:-1]) * np.diff(t)))
        drop = v[0] - v[-1]
        if abs(left - drop) > 0.03 * drop:
            raise AssertionError("{}: pool outflow {:.0f} m3 vs pool drop {:.0f} m3".format(
                quad, left, drop))
        da, db = _grid(a[".max"]), _grid(b[".max"])
        wa, wb = da >= 0.1, db >= 0.1
        csi = (wa & wb).sum() / max(1, (wa | wb).sum())
        if csi < 0.95:
            raise AssertionError("{}: CSI {:.3f} against {}".format(quad, csi, uni))
        peak_a, peak_b = pa[:, 2].max(), pb[:, 2].max()
        if abs(peak_b - peak_a) > 0.10 * peak_a:
            raise AssertionError("{}: peak pool outflow {:.1f} vs {:.1f} m3/s".format(
                quad, peak_b, peak_a))


def _same_in_own_memory(case, what, sizes):
    """both quadtree engines on case: every result file and the breach's record the same, byte
    for byte, whether the kernels share the engine's memory or have their own"""
    lv = np.ones(qtmesh.tiles_of(*case[0].shape), int)
    out = {}
    for quad in ("fvq", "accq"):
        a, sa, pa = _run(quad, case, lv)
        b, sb, _pb = _in_own_memory(lambda q=quad: _run(q, case, lv))
        if sorted(sa["quadtree"]["cells_by_size"]) != sizes:
            raise AssertionError("{}: mesh {}".format(quad, sa["quadtree"]))
        for k in ("breach", "breach_trigger"):
            if sa.get(k) != sb.get(k):
                raise AssertionError("{}, {}: {} is {} in shared memory, {} in its own".format(
                    quad, what, k, sa.get(k), sb.get(k)))
        for k in (".bed", ".max", ".mxe", ".mass", ".pool"):
            if a[k] != b[k]:
                worst = "" if k in (".mass", ".pool") else " by up to {:.3f} m".format(
                    np.abs(_grid(a[k]) - _grid(b[k])).max())
                raise AssertionError("{}, {}: the {} files differ{} when the kernels have their "
                                     "own memory".format(quad, what, k, worst))
        out[quad] = (sa, pa)
    return out


def test_boann_qt_breach_reaches_kernels_with_their_own_memory():
    """The lowered bed is uploaded, and the depths and maxima the breach reads are read back, on
    a device with its own memory: engine_fvq's _BreachView held the grids it got before the first
    batch, so the notch never opened on such a GPU while .bed still showed it (review #64)."""
    _need_cpu_build()
    out = _same_in_own_memory(_valley(), "fixed start", [1, 2])
    for quad, (_s, pool) in out.items():
        if not pool[:, 2].max() > 50.0:
            raise AssertionError("{}: the breach let nothing out: {}".format(quad, pool[:, 2]))


def test_boann_qt_breach_level_trigger_with_kernels_own_memory():
    """A level trigger met only once the water has run to the ridge (dry at the start) starts the
    breach at the same check, on the same levels, on a device with its own memory (review #64: the
    depths it checked were those of the last mass row, not of now)."""
    _need_cpu_build()
    z, h, cells, pool, spec, sim = _ridge()
    h[:] = 0.0
    h[1:-1, 1:4] = 3.0
    spec = dict(spec, trigger_level_m=11.0)
    out = _same_in_own_memory((z, h, cells, pool, spec, sim), "level trigger", [1])
    for quad, k in (("fvq", "breach"), ("accq", "breach_trigger")):
        t = out[quad][0][k]["triggered_at_s"]
        if t is None or not t > spec["start_s"]:
            raise AssertionError("{}: triggered at {}".format(quad, t))


def qt_breach_gpu_vs_cpu(backend):
    """The 20 m leaf valley with its breach on both quadtree engines, backend against the CPU
    build: the same final bed, peak depth within 3 cm where either is wet and the peak pool
    outflow within 2 %. The Metal workflow runs it on the Mac, test_boann_opencl.py on OpenCL."""
    case = _valley()
    lv = np.ones(qtmesh.tiles_of(*case[0].shape), int)
    out = {}
    for quad, run in (("fvq", efq.run_par), ("accq", eaq.run_par)):
        res = {}
        for bk in ("cpu", backend):
            z, h, cells, pool, spec, sim = case
            d = tempfile.mkdtemp(prefix="qtbrg_")
            try:
                par = _deck(d, z, h, cells, pool, spec, sim)
                s = run(par, backend=bk, log=_quiet, levels=lv)
                if s["backend"] != bk:
                    raise AssertionError("{} ran on {}".format(quad, s["backend"]))
                o = _out(d)
                res[bk] = (_grid(o[".bed"]), _grid(o[".max"]), _pool_rows(d)[:, 2].max())
            finally:
                shutil.rmtree(d, ignore_errors=True)
        (ba, ma, qa), (bb, mb, qb) = res["cpu"], res[backend]
        m = (ma != -9999.0) & (mb != -9999.0) & ((ma > 0.01) | (mb > 0.01))
        dh = float(np.abs(ma - mb)[m].max()) if m.any() else 0.0
        if np.abs(ba - bb).max() > 1e-3 or dh > 0.03 or abs(qa - qb) > 0.02 * max(qa, 1.0):
            raise AssertionError("{} on {}: bed {}, depth {}, pool peak {} vs {}".format(
                quad, backend, np.abs(ba - bb).max(), dh, qb, qa))
        out[quad] = {"max": dh, "pool_peak": (qa, qb)}
    return out


def test_boann_qt_breach_metal_matches_cpu_build():
    """An in-terrain breach on both quadtree engines on the Apple GPU (qt_breach_gpu_vs_cpu)."""
    from boann.hydro import backends as mfb
    ok, why = mfb.metal_available()
    if not ok:
        raise Skip("no Metal GPU here ({})".format(why))
    _need_cpu_build()
    print("  quadtree breach Metal vs CPU: {}".format(qt_breach_gpu_vs_cpu("metal")))
