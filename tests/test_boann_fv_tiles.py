"""Boann FV1 / FV2 / DG2 dry-tile skip on the GPU. Same shape as the ACC skip
(tests/test_boann_gpu_tiles.py): tiles of 8 x 8, redrawn every chunk, a ring around each seed.
A cell left out stays exactly dry, which is what the whole window computes there, so every result
file and every stat is the same bit for bit with the skip off. The cloud has no Metal GPU, so the
CPU build runs the same tile kernels (on by default; DAMSAFETY_MF_CPU_TILES=0 turns it off). On a Mac the GPU is checked too.

FV1: one faces-and-cont sweep per step, so water moves one cell a step (R = 1) and a 1-tile ring
with a chunk of 8 is enough (9 > 8). FV2 and DG2 do two stages a step and their slopes read one
more neighbour (R = 2, stencil 2), so the chunk is 3 (8 < 9); fv2h moves one cell a step and
reads one more, so its chunk is 7."""
import os
import re
import shutil
import tempfile

import numpy as np

from boann.hydro import backends as mfb
from boann.hydro import engine_fv as fve
from boann.hydro.cases import valley_deck, write_asc
from test_boann_dry_skip import _files, _need_cpu_build, diagonal_deck
from test_boann_rain import _deck as rain_deck
from common import Skip

# name, order, chunk, cells of influence per step, extra stencil cells the ring must cover
SOLVERS = (("fv", 1, fve.SKIP_CHUNK_FV, 1, 0),
           ("fv2", 2, fve.SKIP_CHUNK_FV2, 2, 2),
           ("fv2h", "one", fve.SKIP_CHUNK_FV2H, 1, 1),
           ("dg2", 3, fve.SKIP_CHUNK_DG2, 2, 2))
_SPEC = {"fv": mfb.FV_SPEC, "fv2": mfb.FV2_SPEC, "fv2h": mfb.FV2H_SPEC, "dg2": mfb.DG2_SPEC}
_LAYOUT = {"fv": mfb.fv_buffer_layout, "fv2": mfb.fv2_buffer_layout,
           "fv2h": mfb.fv2h_buffer_layout,
           "dg2": mfb.dg2_buffer_layout}
_KERNEL = {"fv": mfb.FV_KERNEL_SOURCE, "fv2": mfb.FV2_KERNEL_SOURCE,
           "fv2h": mfb.FV2_KERNEL_SOURCE,
           "dg2": mfb.DG2_KERNEL_SOURCE}
_TON = {"fv": 27, "fv2": 29, "fv2h": 29, "dg2": 29}          # buffer index of ton (ACC is 24)
ENVS = ("DAMSAFETY_MF_SKIP", "DAMSAFETY_MF_CPU_TILES", "DAMSAFETY_MF_TILES")
STATS = ("steps", "batches", "injected_m3", "outflow_m3", "final_volume_m3", "clipped_m3",
         "mass_error_m3", "rain_m3")


def _src(name):
    with open(_KERNEL[name], encoding="utf-8") as f:
        return f.read()


def _define(src, what):
    m = re.search(r"#define {} (\d+)u".format(what), src)
    assert m, what
    return int(m.group(1))


def _run(par, order, backend, **env):
    keep = {k: os.environ.get(k) for k in ENVS}
    try:
        for k in ENVS:
            os.environ.pop(k, None)
        os.environ.update(env)
        one = order == "one"                      # fv2h: order 2 in one stage
        return fve.run_par(par, backend=backend, order=2 if one else order, one_stage=one)
    finally:
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _same(fa, fb, sa, sb, what):
    for ext in fa:
        assert fa[ext] == fb[ext], "run.{} differs with {}".format(ext, what)
    for k in STATS:
        if k in sa or k in sb:
            assert sa.get(k) == sb.get(k), (what, k, sa.get(k), sb.get(k))


def _need_metal():
    ok, why = mfb.metal_available()
    if not ok:
        raise Skip("no Metal GPU here ({})".format(why))


def _cases(d):
    """Two decks, like the ACC tile test's but smaller, because the shock-capturing solvers take
    many more sub-steps: a diagonal valley (open edges, a NoData hole the flood reaches) and a
    valley most of whose window is dry ground. Kept small so the CPU-build byte-identity test fits
    the fast-checks lane's few-minute budget; the skip still turns off most of the window (the
    valley cell_steps ratio stays well under 0.6) and water still reaches the NoData wall."""
    return (("diag", lambda f: diagonal_deck(f, ny=90, nx=210, sim_s=3600.0)),
            ("valley", lambda f: valley_deck(f, ny=150, nx=225, dx=8.0, sim_s=900.0)))


def test_boann_fv_tiles_kernels_match_the_backend():
    """Tile size, state word and ring agree with the backend in every solver that has the skip;
    the tile kernels are in the spec; no layout goes past 30 buffers plus Params; the ring covers
    the chunk."""
    assert mfb.TILE == 8 and mfb.S_TILES == 18
    for name, _order, chunk, reach, stencil in SOLVERS:
        src = _src(name)
        assert "#define MF_TILE {}u".format(mfb.TILE) in src, name
        assert "#define S_TILES {}".format(mfb.S_TILES) in src, name
        ring = _define(src, "MF_TILE_RING")
        spec = _SPEC[name]
        for k in tuple(k + name.replace("fv2h", "fv2") for k in ("k_tclear_", "k_tseed_", "k_tgrow_")):
            assert "kernel void {}(".format(k) in src and k in spec.kernels, (name, k)
        assert spec.tile_plan is not None, name
        lay = _LAYOUT[name](40, 70, 1, 1, 2)
        assert len(lay) <= 30, (name, len(lay))          # Params is the next slot, index <= 30
        names = [n for n, _, _ in lay]
        assert names[-2:] == ["tseed", "ton"], (name, names[-2:])
        assert mfb.tile_count(17, 33) == 3 * 5
        # an off tile starts this many cells from a seed; the chunk must not reach it
        assert ring * mfb.TILE + 1 > chunk * reach + stencil, (name, ring, chunk, reach, stencil)
        p = mfb.Params()
        p.wr, p.wc, p.rain = 40, 70, 0
        assert mfb._tiles_on(spec, p, chunk), name
        assert not mfb._tiles_on(spec, p, 0), name
    # FV2 and DG2 layouts stay inside the cap even before they grow the tile buffers
    assert len(mfb.fv2_buffer_layout(8, 8, 1, 1, 2)) <= 30
    assert len(mfb.dg2_buffer_layout(8, 8, 1, 1, 2)) <= 30
    # FV1's ton is the buffer the CPU tile runner reads
    names = [n for n, _, _ in mfb.fv_buffer_layout(4, 4, 1, 1, 2)]
    assert names.index("ton") == _TON["fv"]
    fv2_names = [n for n, _, _ in mfb.fv2_buffer_layout(4, 4, 1, 1, 2)]
    assert fv2_names.index("h0") == 24 and fv2_names.index("hs") == 27, fv2_names
    assert fv2_names.index("ton") == _TON["fv2"]
    assert len(fv2_names) == 30                      # Params at 30, the Metal cap
    dg2_names = [n for n, _, _ in mfb.dg2_buffer_layout(4, 4, 1, 1, 2)]
    assert dg2_names.index("Uh0") == 24 and dg2_names.index("ton") == _TON["dg2"], dg2_names
    assert len(dg2_names) == 30                      # Params at 30, the Metal cap
    # rain turns FV1's skip off (its Params carries the rain word, as the ACC engine's does)
    p = mfb.Params()
    p.wr, p.wc, p.rain = 40, 70, 1
    assert not mfb._tiles_on(mfb.FV_SPEC, p, fve.SKIP_CHUNK_FV)


def test_boann_fv_tiles_give_the_same_answer_bit_for_bit_on_the_cpu_build():
    """The GPU's tile kernels on the CPU build match the whole window bit for bit, and leave
    cells out. The diagonal deck's NoData hole is a reflecting wall inside a tile the flood
    reaches."""
    _need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        for name, order, _chunk, _reach, _stencil in SOLVERS:
            for case, mk in _cases(d):
                fa = os.path.join(d, name + "_" + case + "_tiles")
                fb = os.path.join(d, name + "_" + case + "_full")
                sa = _run(mk(fa), order, "cpu")
                sb = _run(mk(fb), order, "cpu", DAMSAFETY_MF_SKIP="0",
                          DAMSAFETY_MF_CPU_TILES="0")
                what = "{} dry-tile skip ({})".format(name, case)
                _same(_files(fa), _files(fb), sa, sb, what)
                assert sa["injected_m3"] > 0.0, (what, sa)
                assert sa["cell_steps"] < sb["cell_steps"], (what, sa["cell_steps"],
                                                             sb["cell_steps"])
                if case == "valley":
                    assert sa["cell_steps"] < 0.6 * sb["cell_steps"], (name, sa["cell_steps"],
                                                                        sb["cell_steps"])
                    print("valley {} cell_steps {} / {} = {:.3f}".format(
                        name, sa["cell_steps"], sb["cell_steps"],
                        sa["cell_steps"] / float(sb["cell_steps"])), flush=True)
                else:
                    assert sa["outflow_m3"] > 0.0, (what, sa)
                    h = np.loadtxt(os.path.join(fa, "results", "run.max"), skiprows=6)
                    hole = h[h.shape[0] // 2 - 1:h.shape[0] // 2 + 2,
                             h.shape[1] // 2 + 6:h.shape[1] // 2 + 9]
                    assert hole.size and np.all(hole == -9999.0), (name, hole)
                    around = h[h.shape[0] // 2 - 4:h.shape[0] // 2 + 5,
                               h.shape[1] // 2 + 2:h.shape[1] // 2 + 13]
                    wet = around[around != -9999.0]
                    assert wet.size and wet.max() > 0.0, (name, "water never reached the NoData wall")
    finally:
        shutil.rmtree(d, True)


def test_boann_fv_tiles_cpu_loop_calls_every_thread_that_works():
    """With the skip on, the CPU build calls only the threads of the marked tiles and of the tiles
    whose faces touch them (mf_shim.h mf_tile_runs). Two cases the decks above do not hold: the
    three kernels the eddy viscosity adds to a DG2 step, which go through the same loop, and grids
    whose sides are one cell past a whole number of tiles or one short of it, so the last tile is
    a single column or the closing face is a tile's first thread. Each matches the whole window
    bit for bit."""
    _need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        runs = [("dg2", 3, 64, 97, ["visc wu 6 0.5"])]
        runs += [(name, order, ny, nx, []) for name, order in (("fv", 1), ("fv2h", "one"))
                 for ny, nx in ((65, 113), (63, 95))]
        for name, order, ny, nx, extra in runs:
            tag = "{}_{}x{}".format(name, ny, nx)
            fa, fb = os.path.join(d, tag + "_tiles"), os.path.join(d, tag + "_full")
            mk = lambda f: valley_deck(f, ny=ny, nx=nx, dx=8.0, sim_s=600.0, extra=extra)  # noqa: E731
            sa = _run(mk(fa), order, "cpu")
            sb = _run(mk(fb), order, "cpu", DAMSAFETY_MF_SKIP="0", DAMSAFETY_MF_CPU_TILES="0")
            _same(_files(fa), _files(fb), sa, sb, "CPU tile loop " + tag)
            assert sa["injected_m3"] > 0.0 and sa["final_volume_m3"] > 0.0, (tag, sa)
            assert sa["cell_steps"] < sb["cell_steps"], (tag, sa["cell_steps"], sb["cell_steps"])
    finally:
        shutil.rmtree(d, True)


def test_boann_fv_tiles_reach_stays_inside_the_ring():
    """One wet cell on dry sloping ground. After 1, 2, 4 and 8 steps the nonzero state is no
    farther than R cells per step. That measured reach is what the ring and the chunk cover."""
    _need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        ny, nx = 48, 48
        yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
        z = 100.0 + 0.04 * xx + 0.02 * yy
        r0, c0 = ny // 2, nx // 2
        for name, order, chunk, reach, stencil in SOLVERS:
            seen = {}
            for nsteps in (1, 2, 4, 8):
                h0 = np.zeros((ny, nx))
                h0[r0, c0] = 1.5
                folder = os.path.join(d, "{}_{}".format(name, nsteps))
                os.makedirs(folder, exist_ok=True)
                write_asc(os.path.join(folder, "run.dem.asc"), z, 0.0, 0.0, 10.0)
                write_asc(os.path.join(folder, "run.start"), h0, 0.0, 0.0, 10.0)
                par = os.path.join(folder, "run.par")
                with open(par, "w") as f:
                    f.write("\n".join([
                        "DEMfile run.dem.asc", "resroot run", "dirroot results",
                        "startfile run.start", "sim_time 100000", "initial_tstep 1.0",
                        "massint 100000", "saveint 100010", "fpfric 0.03"]) + "\n")
                bk = mfb.make_backend("cpu", spec=_SPEC[name])
                try:
                    eng = fve.Engine(fve.Deck(par), bk)
                    out = eng.batch(0.0, 1.0e9, nsteps, False)
                    assert out["steps"] == nsteps, (name, nsteps, out["steps"])
                    h = eng.h2()
                    changed = h != 0.0
                    if name == "dg2":
                        uh = eng.a["Uh"].reshape(ny, nx, 3)
                        uhu = eng.a["Uhu"].reshape(ny, nx, 3)
                        uhv = eng.a["Uhv"].reshape(ny, nx, 3)
                        changed = ((uh != 0.0) | (uhu != 0.0) | (uhv != 0.0)).any(axis=2)
                    else:
                        changed = changed | (eng.a["hu"].reshape(ny, nx) != 0.0) \
                            | (eng.a["hv"].reshape(ny, nx) != 0.0)
                    ys, xs = np.nonzero(changed)
                    dist = int(max(np.maximum(np.abs(ys - r0), np.abs(xs - c0)))) if len(ys) else 0
                finally:
                    bk.close()
                seen[nsteps] = dist
                assert dist <= reach * nsteps, (name, nsteps, dist, reach)
                assert dist >= 1, (name, nsteps, dist)
            print("reach {} (R={}, chunk {}, stencil {}): {}".format(
                name, reach, chunk, stencil, seen), flush=True)
            far = max(seen.values())
            assert far <= reach * 8, (name, seen)
    finally:
        shutil.rmtree(d, True)


def test_boann_fv_tiles_are_off_when_it_rains():
    """FV1 rain wets every cell: the skip runs the whole window and the answer does not move.
    FV2 and DG2 refuse a deck with rain, so this is FV1 only."""
    _need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        yy, xx = np.mgrid[0:40, 0:60].astype(float)
        z = 100.0 + 0.01 * xx + 0.005 * yy
        fa, fb = os.path.join(d, "tiles"), os.path.join(d, "full")
        sa = _run(rain_deck(fa, z, free="E", sim=1800), 1, "cpu")
        sb = _run(rain_deck(fb, z, free="E", sim=1800), 1, "cpu", DAMSAFETY_MF_SKIP="0",
                  DAMSAFETY_MF_CPU_TILES="0")
        _same(_files(fa), _files(fb), sa, sb, "FV1 rain and the tiles")
        assert sa["cell_steps"] == sb["cell_steps"], (sa["cell_steps"], sb["cell_steps"])
        assert sa.get("rain_m3", 0.0) > 0.0, sa
    finally:
        shutil.rmtree(d, True)


def test_boann_fv_tiles_give_the_same_answer_bit_for_bit_on_the_gpu():
    """Mac only: the GPU with the skip on and off, bit for bit, and the skip leaves cells out."""
    _need_metal()
    d = tempfile.mkdtemp()
    try:
        for name, order, _c, _r, _s in SOLVERS:
            for case, mk in _cases(d):
                fa = os.path.join(d, name + "_" + case + "_on")
                fb = os.path.join(d, name + "_" + case + "_off")
                sa = _run(mk(fa), order, "metal")
                sb = _run(mk(fb), order, "metal", DAMSAFETY_MF_TILES="0")
                assert sa["backend"] == sb["backend"] == "metal"
                _same(_files(fa), _files(fb), sa, sb, "GPU {} ({})".format(name, case))
                assert sa["cell_steps"] < sb["cell_steps"], (name, case, sa["cell_steps"],
                                                             sb["cell_steps"])
    finally:
        shutil.rmtree(d, True)
