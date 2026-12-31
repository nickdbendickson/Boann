"""Sub-grid FV on a large fine grid (Boann 17.1.1): the tables, the level from the volume and the
downscaling are worked through some rows of cells at a time, the deck's grids are let go once the
engine has them, and a result grid is read back in pieces. None of it may move a number."""
import glob
import hashlib
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import backends as be
from boann.hydro import engine_subfv as es
from boann.hydro import outputs
from boann.hydro import precision as pr
from boann.hydro import subfv_backend as sb
from boann.hydro import subgrid as sg
from boann.hydro.culvert_cases import _asc
from common import need_cpu_build


def _quiet(*_a, **_k):
    pass


def _ground(ny, nx, seed=5):
    """A rough valley floor falling east with a channel along it and equal heights here and there
    (ties: a cell's sub-cells are ranked in a stable order)."""
    rng = np.random.default_rng(seed)
    x = np.arange(nx)
    z = 20.0 - 0.01 * x + np.abs(np.arange(ny)[:, None] - ny / 2.0) * 0.05
    return np.round(z + rng.normal(0.0, 0.1, (ny, nx)), 1)


class _Chunk:
    """subgrid.AT_ONCE (and outputs.READ_AT_ONCE) set small for a while."""

    def __init__(self, mod, name, value):
        self.mod, self.name, self.value = mod, name, value

    def __enter__(self):
        self.was = getattr(self.mod, self.name)
        setattr(self.mod, self.name, self.value)

    def __exit__(self, *exc):
        setattr(self.mod, self.name, self.was)


def test_subfv_memory_tables_are_the_same_some_rows_at_a_time():
    r, ny, nx = 4, 9, 13
    z = _ground(ny * r, nx * r)
    n = 0.03 + 0.02 * np.random.default_rng(1).random(z.shape)
    whole = sg.build_from_fine(z, n, 8.0, r)
    with _Chunk(sg, "AT_ONCE", 3 * nx * r * r):            # three rows of cells at a time
        rows = sg.build_from_fine(z, n, 8.0, r, csum=False)
        assert len(list(sg.row_chunks(ny, nx * r * r))) == 3
    assert rows.csum is None
    # the reference: each cell's sub-cells sorted, their mean roughness, as 17.1.0 built them
    blk = z.reshape(ny, r, nx, r).transpose(0, 2, 1, 3).reshape(ny, nx, r * r)
    nbl = n.reshape(ny, r, nx, r).transpose(0, 2, 1, 3).reshape(ny, nx, r * r)
    for t in (whole, rows):
        assert t.s.tobytes() == np.sort(blk, axis=-1).tobytes()
        assert t.ncell.tobytes() == nbl.mean(-1).tobytes()
        assert t.zbed.tobytes() == blk.min(-1).tobytes()
        assert t.zbank.tobytes() == blk.max(-1).tobytes()
    assert whole.csum.tobytes() == np.cumsum(whole.s, axis=-1).tobytes()
    for a, b in ((whole.zfx, rows.zfx), (whole.nf2y, rows.nf2y)):
        assert a.tobytes() == b.tobytes()


def test_subfv_memory_level_and_downscaling_are_the_same_some_rows_at_a_time():
    r, ny, nx = 4, 9, 13
    z = _ground(ny * r, nx * r, seed=8)
    t = sg.build_from_fine(z, np.full(z.shape, 0.04), 8.0, r)
    rng = np.random.default_rng(2)
    V = np.where(rng.random((ny, nx)) < 0.3, 0.0, rng.random((ny, nx)) * 40.0)
    V[0, 0] = -1.0                                         # below nothing: as dry
    eta = sg.invert_eta(V, t.s, t.csum, t.asub)
    # the reference: 17.1.0's own lines
    m = r * r
    V0 = np.maximum(V, 0.0)
    Vb = t.asub * (np.arange(m) * t.s - (t.csum - t.s))
    k = np.clip((Vb <= V0[..., None]).sum(-1) - 1, 0, m - 1)
    ref = (V0 / t.asub + np.take_along_axis(t.csum, k[..., None], -1)[..., 0]) / (k + 1)
    assert eta.tobytes() == ref.tobytes()
    arr = rng.random(ny * nx * m).astype(np.float32)
    blk = z.reshape(ny, r, nx, r).transpose(0, 2, 1, 3).reshape(ny, nx, m)
    rank = np.empty((ny, nx, m), dtype=np.int64)
    np.put_along_axis(rank, np.argsort(blk, axis=-1, kind="stable"),
                      np.broadcast_to(np.arange(m), (ny, nx, m)), axis=-1)
    fine = np.take_along_axis(arr.astype(np.float64).reshape(ny, nx, m), rank, axis=-1)
    fine = fine.reshape(ny, nx, r, r).transpose(0, 2, 1, 3).reshape(ny * r, nx * r)
    up = np.repeat(np.repeat(eta, r, axis=0), r, axis=1)
    for at in (sg.AT_ONCE, 2 * nx * m, 1):
        with _Chunk(sg, "AT_ONCE", at):
            assert sg.invert_eta(V, t.s, None, t.asub).tobytes() == ref.tobytes()
            assert sg.invert_eta(V, t.s, t.csum, t.asub).tobytes() == ref.tobytes()
            assert sg.fine_arrival(arr, z, ny, nx, r).tobytes() == fine.tobytes()
    assert sg.fine_depth(eta, z, r).tobytes() == np.maximum(up - z, 0.0).tobytes()
    assert eta[0, 0] == t.zbed[0, 0]
    # the volume the level gives back is the volume it was made from
    back = sg.cell_volume(eta, t.s, t.asub)
    assert np.allclose(back, V0, rtol=1e-12, atol=1e-9)


def _deck(d, r, ny=37, nx=90, start=True):
    """A flood down a valley on a fine grid that is no whole multiple of r, with a NoData corner,
    a roughness grid and standing water at the start."""
    z = _ground(ny, nx, seed=11)
    z[:5, :7] = -9999.0
    _asc(os.path.join(d, "dem.asc"), z, 2.0)
    rng = np.random.default_rng(4)
    _asc(os.path.join(d, "n.asc"), np.round(0.03 + 0.03 * rng.random(z.shape), 4), 2.0)
    h0 = np.zeros(z.shape)
    h0[10:25, 40:60] = np.maximum(0.0, 19.9 - z[10:25, 40:60])
    _asc(os.path.join(d, "start.asc"), h0, 2.0)
    with open(os.path.join(d, "run.bci"), "w", encoding="utf-8") as f:
        f.write("E -1e9 1e9 FREE\n")
        for j in range(14, 23):
            f.write("P {:.3f} {:.3f} QVAR q\n".format(1.0, (ny - j - 0.5) * 2.0))
    with open(os.path.join(d, "run.bdy"), "w", encoding="utf-8") as f:
        f.write("valley\nq\n2 seconds\n0.2 0\n0.2 99999\n")
    lines = ["DEMfile dem.asc", "bcifile run.bci", "bdyfile run.bdy", "manningfile n.asc",
             "sim_time 240", "saveint 120", "massint 30", "fpfric 0.04", "initial_tstep 1",
             "z_units metres", "xy_units metres", "dirroot res", "resroot run",
             "subgrid {}".format(r)] + (["startfile start.asc"] if start else [])
    par = os.path.join(d, "run.par")
    with open(par, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return par


def _files(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "res", "run*"))):
        with open(p, "rb") as f:
            out[os.path.basename(p)] = hashlib.sha256(f.read()).hexdigest()
    return out


def test_subfv_memory_a_run_writes_the_same_files_whatever_the_rows_at_a_time():
    need_cpu_build()
    for r in (4, 3):
        got = []
        for at in (sg.AT_ONCE, 200, 1):
            d = tempfile.mkdtemp(prefix="sfm_")
            try:
                par = _deck(d, r)
                with _Chunk(sg, "AT_ONCE", at):
                    st = es.run_par(par, backend="cpu", log=_quiet)
                got.append(_files(d))
            finally:
                shutil.rmtree(d, ignore_errors=True)
            assert st["injected_m3"] > 0.0 and st["initial_volume_m3"] > 0.0
            assert abs(st["mass_error_m3"]) < 1e-2
        assert len(got[0]) >= 10, sorted(got[0])
        assert got[0] == got[1] == got[2]


def test_subfv_memory_the_run_lets_the_decks_grids_go_and_an_engine_alone_keeps_them():
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="sfm_")
    try:
        par = _deck(d, 4)
        made = []
        for lean in (False, True):
            deck = es.Deck(par)
            z = deck.z.copy()
            bk = be.make_backend("cpu", spec=sb.SUBFV_SPEC, log=_quiet,
                                 prec=pr.wanted(None, deck.par))
            try:
                eng = es.Engine(deck, bk, lean=lean)
                if lean:
                    assert deck.z is None and deck.n is None and deck.h0 is None
                else:
                    assert deck.z is not None and deck.n is not None and deck.h0 is not None
                # the engine's own ground is the deck's wherever the deck has ground
                assert np.array_equal(eng.dem_fine[:deck.ny, :deck.nx][deck.valid], z[deck.valid])
                assert eng.t.csum is None and eng.t.zfx is None
                made.append({k: np.array(v).tobytes() for k, v in eng.a.items()})
            finally:
                bk.close()
        assert made[0].keys() == made[1].keys()
        for k in made[0]:
            assert made[0][k] == made[1][k], k
    finally:
        shutil.rmtree(d, ignore_errors=True)


HDR = "ncols 5\nnrows 3\nxllcorner 0\nyllcorner 0\ncellsize 2\nNODATA_value -9999\n"


def test_subfv_memory_a_result_grid_read_in_pieces_is_the_same_grid():
    d = tempfile.mkdtemp(prefix="sfm_")
    try:
        p = os.path.join(d, "g.asc")
        rng = np.random.default_rng(9)
        a = np.round(rng.normal(0.0, 50.0, (3, 5)), 3)
        a[1, 2] = -9999.0
        text = "\n".join(" ".join("{:.3f}".format(v) for v in row) for row in a)
        for tail in ("\n", "", "\n\n  \n"):
            with open(p, "w", encoding="utf-8") as f:
                f.write(HDR + text + tail)
            for at in (outputs.READ_AT_ONCE, 64, 7, 1):
                with _Chunk(outputs, "READ_AT_ONCE", at):
                    g, xll, yll, dx, nd = outputs.read_grid_raw(p)
                    assert g.tobytes() == a.tobytes() and (xll, yll, dx, nd) == (0, 0, 2, -9999)
                    g = outputs.read_grid(p)[0]
                    assert np.isnan(g[1, 2]) and np.array_equal(np.delete(g.ravel(), 7),
                                                               np.delete(a.ravel(), 7))
        # a body that does not hold the header's count, or holds a word that is no number, stops
        # with the same words whatever the size of the pieces
        for body, word in ((text.rsplit(" ", 1)[0], "14 values for 3 x 5"),
                           (text + " 1.0", "16 values for 3 x 5"), ("", "0 values for 3 x 5"),
                           (text.replace(" ", " x ", 1), "could not convert")):
            with open(p, "w", encoding="utf-8") as f:
                f.write(HDR + body + "\n")
            for at in (outputs.READ_AT_ONCE, 5):
                with _Chunk(outputs, "READ_AT_ONCE", at):
                    try:
                        outputs.read_grid_raw(p)
                    except ValueError as e:
                        assert word in str(e), (word, str(e))
                    else:
                        raise AssertionError("read a grid with a bad body: " + word)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_subfv_memory_post_run_with_no_products_still_names_a_grid_it_cannot_read():
    d = tempfile.mkdtemp(prefix="sfm_")
    try:
        os.makedirs(os.path.join(d, "res"))
        par = os.path.join(d, "run.par")
        with open(par, "w", encoding="utf-8") as f:
            f.write("DEMfile dem.asc\nsim_time 10\ndirroot res\nresroot run\n"
                    "z_units metres\nxy_units metres\n")
        _asc(os.path.join(d, "dem.asc"), np.zeros((3, 5)), 2.0)
        good = HDR + "\n".join(" ".join("0.500" for _ in range(5)) for _ in range(3)) + "\n"
        with open(os.path.join(d, "res", "run.max"), "w", encoding="utf-8") as f:
            f.write(good)
        with open(os.path.join(d, "res", "run.maxVc"), "w", encoding="utf-8") as f:
            f.write(good.rsplit(" ", 1)[0] + "\n")          # one value short
        stats = {"mass_error_m3": 0.0, "injected_m3": 1.0}
        run = outputs.post_run(par, dict(stats), solver="subfv", products="none")
        bad = [w for w in run["warnings"] if "could not read the .maxVc grid" in w]
        assert len(bad) == 1 and "14 values for 3 x 5" in bad[0], run["warnings"]
        assert not [w for w in run["warnings"] if "could not read the .max grid" in w]
        # and with a product asked for the grids are still there to make it from
        run = outputs.post_run(par, dict(stats), solver="subfv", products="geojson")
        assert os.path.isfile(os.path.join(d, "res", "run_extent.geojson"))
    finally:
        shutil.rmtree(d, ignore_errors=True)
