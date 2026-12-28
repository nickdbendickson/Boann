"""boann/hydro/downscale.py on its own (`boann downscale`): a fine DEM that reaches past the
coarse grid. NIT's own use of it (nitdownscale, the two grids covering the same ground) is tested
in test_boann_nit.py."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import downscale as ds
from boann.hydro.cases import read_asc, write_asc


def _grids():
    """A 4 x 4 coarse grid of 10 m cells, all of it under water at 5 m, on a fine 1 m DEM that
    reaches 10 m past it on every side. The fine ground is flat at 4 m, so by level alone the
    water would stand everywhere."""
    wse = np.full((4, 4), 5.0)
    z = np.full((60, 60), 4.0)
    geo = dict(xll_c=100.0, ytop_c=240.0, dxc=10.0, xll_f=90.0, ytop_f=250.0, dxf=1.0)
    on = np.zeros(z.shape, bool)
    on[10:50, 10:50] = True
    return wse, z, geo, on


def test_boann_downscale_leaves_the_ground_past_the_coarse_grid_dry():
    """16.1.6: bilinear and costgrow ran the edge cells' level on over every fine pixel past the
    coarse grid's edge, as far as the fine DEM went: flood on ground the model never covered
    (here 3 600 m2 wet from a 1 600 m2 model). No level is laid where there is no coarse cell."""
    wse, z, geo, on = _grids()
    for method in ds.METHODS:
        depth, level, info = ds.downscale(wse, z, method=method, grow_cells=3.0, **geo)
        assert not (depth[~on] > 0).any(), (method, int((depth[~on] > 0).sum()))
        assert not np.isfinite(level[~on]).any(), method
        assert np.allclose(depth[on], 1.0) and np.allclose(level[on], 5.0), method
        assert info["wet_area_m2"] == 1600.0 and abs(info["volume_m3"] - 1600.0) < 1e-9, info
    # a dry coarse cell beside the wet ones still takes the grown level (costgrow), on the grid
    wse[:, 3] = np.nan
    z[:, 40:50] = 4.5
    depth, _level, info = ds.downscale(wse, z, method="costgrow", grow_cells=1.0, **geo)
    assert (depth[10:50, 40:50] > 0).any() and not (depth[~on] > 0).any(), info
    # the two grids over the same ground (as NIT lays them): every pixel takes its level
    wse, z, geo, on = _grids()
    geo.update(xll_f=100.0, ytop_f=240.0)
    for method in ds.METHODS:
        depth, _level, info = ds.downscale(wse, z[:40, :40], method=method, **geo)
        assert np.allclose(depth, 1.0) and info["wet_area_m2"] == 1600.0, (method, info)


def test_boann_downscale_command_keeps_to_the_coarse_grid():
    """The same through `boann downscale COARSE FINE_DEM OUT --coarse-dem DEM`."""
    wse, z, geo, on = _grids()
    d = tempfile.mkdtemp(prefix="boann_downscale_")
    try:
        f = lambda n: os.path.join(d, n)
        write_asc(f("c.max"), np.full((4, 4), 1.0), 100.0, 200.0, 10.0, fmt="%.3f")
        write_asc(f("c.dem.asc"), np.full((4, 4), 4.0), 100.0, 200.0, 10.0, fmt="%.3f")
        write_asc(f("fine.asc"), z, 90.0, 190.0, 1.0, fmt="%.3f")
        for method in ds.METHODS:
            rc = ds.main([f("c.max"), f("fine.asc"), f("out.asc"), "--coarse-dem", f("c.dem.asc"),
                          "--method", method, "--wse-out", f("wse.asc")])
            assert rc == 0, method
            depth = read_asc(f("out.asc"))
            assert np.allclose(depth[on], 1.0, atol=1e-3), method
            assert not (np.nan_to_num(depth[~on]) > 0).any(), (method, np.nanmax(depth[~on]))
    finally:
        shutil.rmtree(d, ignore_errors=True)
