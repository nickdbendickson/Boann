"""A breach pool mask over NoData cells on the quadtree FV1 (Boann audit #42, 2026-12-19):
engine_fvq._PoolDepth mapped every NoData fine cell under the mask to leaf 0 (own = -1 clamped
to 0), so the top-left leaf's count rose, it could be marked in-pool, and its water -- a corner
of the grid unrelated to the pool -- was added to the .pool file's volume and outflow, while
the uniform engine (depth 0 at NoData) reported the pool alone. fvdeck's mask reader also keeps
only the DEM's valid cells now, so both engines see the same pool cells. No compiler needed."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import engine_fvq as eq
from boann.hydro import fvdeck
from boann.hydro import qtmesh
from test_boann_qt_breach import _deck, _ridge


def test_boann_qt_pool_depth_ignores_nodata_under_the_mask():
    ny, nx, dx = 16, 32, 5.0                  # two tiles: a coarse one west, a fine one east
    z = np.zeros((ny, nx))
    valid = np.ones((ny, nx), bool)
    valid[5:8, 20] = False                    # a three-cell hole inside the pool
    lv = qtmesh.balance(np.array([[1, 0]]))
    m = qtmesh.Mesh(z, valid, z + 0.03, z, dx, lv)
    assert m.own[0, 0] == 0 and m.size[0] == 2, (m.own[0, 0], m.size[0])   # leaf 0: NW corner
    assert (m.own[5:8, 20] == qtmesh.OWN_NODATA).all()
    mask = np.zeros((ny, nx), bool)
    mask[4:9, 19:23] = True                   # the pool, hole included
    pool_idx = np.flatnonzero(mask.ravel())
    h = np.zeros(m.nc)
    h[0] = 2.0                                # water in the corner leaf, far from the pool
    h[m.own[4, 19]] = 0.5                     # and in one fine pool cell
    pd = eq._PoolDepth(h, m, pool_idx)
    got = float(pd[pool_idx].sum(dtype=np.float64))
    # the pool holds 0.5 m x one cell; the corner leaf's 2 m x 4 cells must not be in it
    assert abs(got - 0.5) < 1e-12, got
    assert pd.w.shape == pool_idx.shape and (pd.w[~valid.ravel()[pool_idx]] == 0.0).all()
    # the sum is the uniform engine's: fine-cell depths over the mask's valid cells
    fine = np.where(valid, m.to_fine(h), 0.0)
    assert abs(got - float(fine[mask].sum())) < 1e-12, (got, float(fine[mask].sum()))


def test_boann_qt_pool_mask_keeps_only_valid_cells():
    z, h, cells, pool, spec, sim = _ridge()
    z = z.copy()
    z[3:5, 3] = -9999.0                       # a NoData hole in the pool
    d = tempfile.mkdtemp(prefix="boann_pool_nodata_")
    try:
        par = _deck(d, z, h, cells, pool, spec, sim)
        deck = fvdeck.Deck(par)
        idx = deck.breach.pool_idx
        hole = {3 * z.shape[1] + 3, 4 * z.shape[1] + 3}
        assert not hole & set(int(i) for i in idx), sorted(hole & set(int(i) for i in idx))
        assert idx.size == int(pool.astype(bool).sum()) - 2, (idx.size, int(pool.sum()))
    finally:
        shutil.rmtree(d, ignore_errors=True)
