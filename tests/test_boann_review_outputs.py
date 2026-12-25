"""Regression tests for four findings of the 2026-12-24 review, on what Boann writes and conditions.

- downscale (#5): pixels of the fine DEM outside the coarse grid are no data, not the edge cell's level;
  those inside come out as if the DEM ended at the coarse grid's edge.
- tracker (#10): the water surface in _points.csv and _results.nc stands on the bed as an in-terrain
  breach has cut it, in real runs of ACC, FV1, FV2 and DG2, also on a GPU with copied grids.
- condition freeze (#11): a freeze raster that is offset from the DEM, or in another coordinate system,
  is refused; one a rounded header number off, or in the same system under another name, is not.
- condition units (#12): a DEM in feet gives the carves, refusals and margins of the same ground in
  metres, and is written back in feet; one in degrees is refused; one in metres is untouched."""
import contextlib
import io
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import cli
from boann.hydro import downscale as ds
from boann.hydro.cases import read_asc, write_asc
from boann.hydro.deckio import NODATA
from common import Skip, need_cpu_build, need_osgeo

FT = 0.3048


# --- #5: downscale ---------------------------------------------------------------------------

def _coarse_and_fine():
    """A 6 x 8 coarse surface of 30 m cells, half of them dry, inside a rough fine DEM of 10 m pixels
    that runs 12 pixels past it on every side."""
    rng = np.random.default_rng(5)
    w = 100.0 + rng.uniform(0.0, 2.0, (6, 8))
    w[rng.uniform(size=w.shape) < 0.5] = np.nan
    w[0, 0] = w[5, 7] = 101.0                    # wet corners: their level ran off the grid
    z = 100.0 + rng.uniform(-2.0, 3.0, (6 * 3 + 24, 8 * 3 + 24))
    return w, z


def test_boann_downscale_gives_no_level_outside_the_coarse_grid():
    w, z = _coarse_and_fine()
    inside = np.zeros(z.shape, bool)
    inside[12:-12, 12:-12] = True
    for method in ds.METHODS:
        kw = dict(xll_c=1000.0, ytop_c=2000.0, dxc=30.0, dxf=10.0, method=method, grow_cells=3.0)
        h, wse, _i = ds.downscale(w, z, xll_f=880.0, ytop_f=2120.0, **kw)
        assert not np.isfinite(wse[~inside]).any() and not h[~inside].any(), (
            "{}: {} pixels outside the coarse grid were given water".format(
                method, int((h[~inside] > 0).sum())))
        # inside: what the DEM cut at the coarse grid's edge gives, to the bit
        hc, wc, _i = ds.downscale(w, z[12:-12, 12:-12], xll_f=1000.0, ytop_f=2000.0, **kw)
        assert np.array_equal(h[12:-12, 12:-12], hc) and hc.max() > 0.1, method
        assert np.array_equal(wse[12:-12, 12:-12], wc, equal_nan=True), method


def test_boann_downscale_keeps_the_rim_half_cell():
    """The outer half of the edge cells lies past the outermost centres and has their level."""
    lev = ds.bilinear(np.array([[2.0, 4.0]]), 0.0, 4.0, 4.0, (6, 10), -1.0, 5.0, 1.0)
    row = [np.nan, 2.0, 2.0, 2.25, 2.75, 3.25, 3.75, 4.0, 4.0, np.nan]
    want = np.full((6, 10), np.nan)
    want[1:5] = row
    assert np.array_equal(lev, want, equal_nan=True), lev


def test_boann_downscale_command_writes_no_data_outside_and_says_so():
    d = tempfile.mkdtemp(prefix="boann_ds_out_")
    try:
        p = lambda n: os.path.join(d, n)                                         # noqa: E731
        write_asc(p("wse.asc"), np.full((3, 3), 5.0), 0.0, 0.0, 30.0)
        write_asc(p("dem.asc"), np.full((9, 21), 1.0), 0.0, 0.0, 10.0)           # 120 m past it
        for method in ds.METHODS:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                assert ds.main([p("wse.asc"), p("dem.asc"), p("h.asc"), "--method", method,
                                "--wse-out", p("w.asc")]) == 0
            h, w = read_asc(p("h.asc")), read_asc(p("w.asc"))
            assert np.all(h[:, :9] == 4.0) and np.all(w[:, :9] == 5.0), method
            assert np.all(h[:, 9:] == NODATA) and np.all(w[:, 9:] == NODATA), (method, h[0])
            assert "108 pixels" in out.getvalue() and "outside" in out.getvalue(), out.getvalue()
        write_asc(p("far.asc"), np.full((9, 9), 1.0), 5000.0, 0.0, 10.0)
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            assert ds.main([p("wse.asc"), p("far.asc"), p("no.asc")]) == 1
        assert "does not lie on the coarse grid" in err.getvalue() and not os.path.exists(p("no.asc"))
    finally:
        shutil.rmtree(d, ignore_errors=True)
