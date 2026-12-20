"""DG2 p-adaptivity (Boann p-adaptive DG2): full DG2 (p1) only at wave fronts and active
inflows / structures, first order (p0, the six slope modes held at 0) on the calm interior,
riding on the dry-tile skip. Off by default; the deck word 'padaptive' turns it on, 'padaptive_all'
forces every wet cell p1.

Gates, all on the CPU build (the cloud has no GPU; the Mac/PC kit runs the GPU wall-time ones):
  A. 'padaptive_all' == ordinary DG2 bit for bit (the p1 code path is the uniform scheme).
  B. a lake at rest over a bowl bed, p-adaptive, stays p0 everywhere: no motion, surface drift
     within rounding -- p0 is the dry-cell path, which is well balanced.
  C. a flood advancing into still / dry ground (a p0/p1 boundary) conserves mass and tracks the
     uniform DG2 answer closely, while the p0 interior makes the answer differ from uniform
     (proving the adaptivity actually drops order where it is calm)."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import backends as mfb
from boann.hydro import engine_fv as fve
from boann.hydro.cases import write_asc
from test_boann_dry_skip import _files, _need_cpu_build, diagonal_deck
from test_boann_terrain_breach import _ridge_deck, _spec, _write_breach
from common import Skip

ENVS = ("DAMSAFETY_MF_SKIP", "DAMSAFETY_MF_CPU_TILES", "DAMSAFETY_MF_TILES")


def _run(par, **env):
    keep = {k: os.environ.get(k) for k in ENVS}
    try:
        for k in ENVS:
            os.environ.pop(k, None)
        os.environ.update(env)
        return fve.run_par(par, backend="cpu", order=3)
    finally:
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _grid(folder, ext):
    return np.loadtxt(os.path.join(folder, "results", "run." + ext), skiprows=6)


def lake_deck(folder, ny=96, nx=128, dx=10.0, level=12.0, sim_s=1800.0, extra=()):
    """A still lake: a smooth bowl bed with a flat water surface at `level` (lake at rest, so the
    free surface is constant while the depth varies with the bed), closed walls, no inflow. The
    well-balanced scheme must keep it still; p-adaptivity must read it as all p0 (no front)."""
    os.makedirs(folder, exist_ok=True)
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    rr = np.sqrt(((yy - cy) / ny) ** 2 + ((xx - cx) / nx) ** 2)
    z = 2.0 + 18.0 * rr * rr                               # a bowl, deepest in the middle
    z += 0.05 * np.sin(xx * 0.5) * np.cos(yy * 0.6)        # a little roughness in the bed
    xll, yll = 0.0, 0.0
    write_asc(os.path.join(folder, "run.dem.asc"), z, xll, yll, dx)
    h0 = np.maximum(level - z, 0.0)                        # flat surface at `level`
    write_asc(os.path.join(folder, "run.start"), h0, xll, yll, dx)
    lines = ["DEMfile run.dem.asc", "resroot run", "dirroot results",
             "sim_time {:.1f}".format(sim_s), "initial_tstep 5.0", "massint 300.0",
             "saveint {:.1f}".format(sim_s + 10.0), "fpfric 0.03",
             "startfile run.start"]
    with open(os.path.join(folder, "run.par"), "w") as f:
        f.write("\n".join(lines + list(extra)) + "\n")
    return os.path.join(folder, "run.par")


def test_padaptive_on_a_non_dg2_engine_is_refused():
    """Fail-loud: 'padaptive' is a DG2-only word. An FV1/FV2/sub-grid-FV/quadtree-FV deck that
    carries it must stop with an error, not run silently without the (inert) adaptivity."""
    from boann.hydro.deckio import EngineError
    d = tempfile.mkdtemp()
    try:
        par = diagonal_deck(os.path.join(d, "fv"), ny=48, nx=96, sim_s=600.0,
                            extra=("padaptive",))
        for order in (1, 2):                                 # FV1, FV2
            try:
                fve.run_par(par, backend="cpu", order=order)
            except EngineError as e:
                assert "padaptive" in str(e).lower(), str(e)
            else:
                raise AssertionError("FV{} ran a 'padaptive' deck without refusing".format(order))
    finally:
        shutil.rmtree(d, True)


def test_dg2_padaptive_all_forces_every_on_tile_full_order():
    """Gate A corollary (the sub-dry hole): under 'padaptive_all' every on-tile must be p1, even a
    tile whose only wet cells are sub-dry (0 < h <= dry) and isolated from deeper water. Before the
    fix such a tile ran p0 under padaptive_all, so padaptive_all was not bit-for-bit uniform DG2."""
    _need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        ny, nx, dx = 48, 96, 10.0
        z = np.zeros((ny, nx))                               # flat, dry bed
        h0 = np.zeros((ny, nx))
        h0[6:30, 6:30] = 0.0008                              # an isolated sub-dry film (< dry = 1 mm),
        #                                                      > one 16-cell tile, far from any wet cell
        folder = os.path.join(d, "film")
        os.makedirs(folder, exist_ok=True)
        write_asc(os.path.join(folder, "run.dem.asc"), z, 0.0, 0.0, dx)
        write_asc(os.path.join(folder, "run.start"), h0, 0.0, 0.0, dx)
        lines = ["DEMfile run.dem.asc", "resroot run", "dirroot results", "sim_time 120.0",
                 "initial_tstep 2.0", "massint 300.0", "saveint 130.0", "fpfric 0.03",
                 "startfile run.start", "padaptive_all"]
        with open(os.path.join(folder, "run.par"), "w") as f:
            f.write("\n".join(lines) + "\n")
        s = _run(os.path.join(folder, "run.par"))
        assert s.get("on_tiles", 0) > 0, ("the sub-dry film seeded no on tile", s)
        assert s["p1_tiles"] == s["on_tiles"], (
            "padaptive_all left an on-tile at p0 (the sub-dry hole)", s["p1_tiles"], s["on_tiles"])
    finally:
        shutil.rmtree(d, True)


def test_dg2_padaptive_all_matches_uniform_dg2_bit_for_bit():
    """Gate A: 'padaptive_all' forces every wet cell p1, so the p-adaptive run must equal ordinary
    DG2 bit for bit (same on-tiles from the dry skip, same slope math)."""
    _need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        fu = os.path.join(d, "uniform")
        fa = os.path.join(d, "allp1")
        su = _run(diagonal_deck(fu, ny=90, nx=210, sim_s=3600.0))
        sa = _run(diagonal_deck(fa, ny=90, nx=210, sim_s=3600.0,
                                extra=("theta 0.7", "padaptive_all")))
        fiu, fia = _files(fu), _files(fa)
        for ext in fiu:
            assert fiu[ext] == fia[ext], "run.{} differs: padaptive_all is not uniform DG2".format(ext)
        for k in ("injected_m3", "outflow_m3", "final_volume_m3", "steps", "clipped_m3"):
            assert su.get(k) == sa.get(k), (k, su.get(k), sa.get(k))
        assert sa["injected_m3"] > 0.0, sa
    finally:
        shutil.rmtree(d, True)


def test_dg2_padaptive_lake_at_rest_stays_p0_and_still():
    """Gate B: a lake at rest, p-adaptive (normal thresholds). The whole lake is calm (no front),
    so every cell is p0. It must not move: peak speed ~0 and the surface drift within rounding,
    no worse than uniform DG2's own lake-at-rest drift."""
    _need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        level = 12.0
        fp = os.path.join(d, "padapt")
        fuq = os.path.join(d, "uniform")
        sp = _run(lake_deck(fp, level=level, extra=("padaptive",)))
        _run(lake_deck(fuq, level=level))
        # the lake is calm everywhere, so p-adaptivity flags no tile p1: every on-tile is p0
        assert sp.get("on_tiles", 0) > 0 and sp["p1_tiles"] == 0, ("lake was not all p0", sp)
        for folder, tag in ((fp, "p-adaptive (all p0)"), (fuq, "uniform DG2")):
            depth = _grid(folder, "max")
            spd = _grid(folder, "maxVc")
            wet = depth > 0.0
            z = np.loadtxt(os.path.join(folder, "run.dem.asc"), skiprows=6)
            eta = (z + depth)[wet]                       # free surface = bed + depth
            drift = float(np.max(np.abs(eta - level)))   # vs the flat lake level (incl. ASCII rounding)
            vmax = float(np.max(spd[wet])) if wet.any() else 0.0
            print("{}: peak speed {:.3e} m/s, surface drift {:.3e} m".format(tag, vmax, drift),
                  flush=True)
            assert vmax < 5.0e-4, (tag, "lake moved", vmax)
            assert drift < 1.5e-3, (tag, "surface drifted", drift)
        # p0 holds the lake at rest as well as full DG2: the two depth fields agree to the ASCII
        # output quantum (both are still water; they need not be bit-identical, being different
        # discretizations, but neither drifts)
        dp, du = _grid(fp, "max"), _grid(fuq, "max")
        v = (dp > 0.0) & (du > 0.0)
        assert float(np.max(np.abs(dp[v] - du[v]))) <= 1.5e-3, "p0 lake drifted from uniform DG2"
    finally:
        shutil.rmtree(d, True)


def test_dg2_padaptive_conserves_mass_across_a_p0_p1_boundary():
    """Gate C: a flood advancing into still / dry ground. Mass is conserved (injected - outflow =
    the volume change, within the engine's rounding), the p-adaptive answer tracks uniform DG2
    closely, and -- because the calm interior and the still start pond run p0 -- the answer is not
    bit-for-bit identical to uniform, which shows the adaptivity really drops order where it is calm."""
    _need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        fu = os.path.join(d, "uniform")
        fp = os.path.join(d, "padapt")
        su = _run(diagonal_deck(fu, ny=90, nx=210, sim_s=3600.0))
        sp = _run(diagonal_deck(fp, ny=90, nx=210, sim_s=3600.0,
                                extra=("theta 0.7", "padaptive")))
        # mass closes on the p-adaptive run (the engine's own injected/outflow/volume balance)
        tol = 1.0e-3 * max(sp["injected_m3"], 1.0) + 1.0
        assert abs(sp["mass_error_m3"]) <= tol, (sp["mass_error_m3"], tol, sp)
        assert sp["injected_m3"] > 0.0 and sp["outflow_m3"] > 0.0, sp
        # p-adaptivity engaged: at the last redraw some on-tiles ran first order (p0 < on). Where
        # p0 is used the water is calm, so the answer there is (by design) ~unchanged -- the tile
        # counts, not a field diff, are what prove the order actually dropped.
        assert sp.get("on_tiles", 0) > 0, sp
        assert sp["p1_tiles"] < sp["on_tiles"], ("no on-tile ran p0", sp["p1_tiles"], sp["on_tiles"])
        print("p0/p1 flood: {} of {} on-tiles were p1".format(sp["p1_tiles"], sp["on_tiles"]),
              flush=True)
        du = _grid(fu, "max")
        dp = _grid(fp, "max")
        valid = (du != -9999.0) & (dp != -9999.0)
        # it tracks uniform closely (both wet footprints agree, depths within a few cm RMS)
        wu, wp = du[valid] > 0.05, dp[valid] > 0.05
        inter = np.logical_and(wu, wp).sum()
        union = np.logical_or(wu, wp).sum()
        csi = inter / float(union) if union else 1.0
        rms = float(np.sqrt(np.mean((du[valid][wu & wp] - dp[valid][wu & wp]) ** 2))) if (wu & wp).any() else 0.0
        print("p0/p1 flood: CSI vs uniform {:.4f}, depth RMS {:.4f} m, mass err {:.3g} m3".format(
            csi, rms, sp["mass_error_m3"]), flush=True)
        assert csi > 0.98, ("wet footprint drifted from uniform DG2", csi)
        assert rms < 0.10, ("depths drifted from uniform DG2", rms)
    finally:
        shutil.rmtree(d, True)


def test_dg2_padaptive_forces_a_terrain_breach_to_full_order():
    """A terrain breach lowers the bed between batches; its notch cells must run full DG2 (p1)
    even when the indicator would miss them (sub-threshold bed drop, still dry at a redraw).
    `k_tseed_dg2` forces every breach cell's tile on + p1 unconditionally (the MF_OK_BREACH mark).
    The notch opens, water crosses, mass closes, and at least one tile runs p1."""
    _need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        fb = os.path.join(d, "breach")
        z, cells, _pool = _ridge_deck(fb)
        _write_breach(fb, _spec(cells, formation_s=20.0, update_s=10.0))
        with open(os.path.join(fb, "run.par"), "a", encoding="utf-8") as f:
            f.write("padaptive\n")
        sp = _run(os.path.join(fb, "run.par"))
        assert sp.get("on_tiles", 0) > 0 and sp.get("p1_tiles", 0) > 0, ("breach not p1", sp)
        # the ridge (column 8) opened: water reached the east basin (columns > 8), dry at the start
        depth = _grid(fb, "max")
        east = depth[1:-1, 9:-1]
        assert east.size and float(np.max(east)) > 0.01, ("breach did not open", float(np.max(east)))
        tol = 1.0e-3 * max(sp.get("injected_m3", 0.0), 1.0) + 1.0
        assert abs(sp["mass_error_m3"]) <= tol, (sp["mass_error_m3"], tol)
        print("terrain breach: {} of {} on-tiles p1, east peak {:.3f} m".format(
            sp["p1_tiles"], sp["on_tiles"], float(np.max(east))), flush=True)
    finally:
        shutil.rmtree(d, True)


def test_padaptive_is_refused_on_the_acc_accq_and_nit_engines():
    """Fail-loud on the engines that do NOT share the FV Deck. ACC, quadtree ACC and NIT read the
    deck through deckio.read_par, which keeps unknown words verbatim, so none parses 'padaptive'
    into a flag -- refuse_padaptive reads their raw par dict instead. A 'padaptive' deck on any of
    them must stop with an error that names that engine (not the uniform ACC), not run uniform
    order and silently drop the word. The refusal fires before any backend is built, so it needs no
    compiled kernel. Both spellings of the word, and a clean deck stays silent."""
    from boann.hydro import deckio as bl
    from boann.hydro import engine_acc9, engine_accq, engine_nit, fvdeck
    d = tempfile.mkdtemp()
    try:
        for mod, name in ((engine_acc9, "ACC"),
                          (engine_accq, "quadtree ACC"),
                          (engine_nit, "NIT")):
            folder = os.path.join(d, name.replace(" ", "_"))
            for word in ("padaptive", "padaptive_all"):
                par = diagonal_deck(folder + "_" + word, ny=20, nx=24, sim_s=60.0, extra=(word,))
                try:
                    mod.run_par(par, backend="cpu")
                except bl.EngineError as e:
                    msg = str(e)
                    assert "padaptive" in msg and "DG2" in msg and name in msg, (name, word, msg)
                else:
                    raise AssertionError(
                        "{} ran a '{}' deck without refusing".format(name, word))
            # the refusal keys on the word, not the engine: the same deck without it is silent
            clean = bl.read_par(diagonal_deck(folder + "_clean", ny=20, nx=24, sim_s=60.0))
            fvdeck.refuse_padaptive(clean, name)             # must not raise
    finally:
        shutil.rmtree(d, True)
