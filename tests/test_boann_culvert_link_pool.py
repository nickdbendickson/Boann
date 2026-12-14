"""A culvert under a road fill, as a Boann culvert link and as an open cut through the fill.

A 600 x 200 m valley falls 0.4 % east; a 3 m road fill, 12 m wide at its crest, crosses it at
x = 300 m (2:1 side slopes); 6 m3/s runs in at the west end for 40 minutes (ACC, CPU build).
With the culvert as a link (`culvertfile`) the box carries a limited flow (HDS-5: well over
1 m3/s by the end) and the pool upstream of the fill stands higher than the level an open cut
through the fill lets it reach. Ported from DWR_Plugins' test_boann_culvert_links
(runner_boann_link_holds_the_pool_a_cut_drains), with the deck written here instead of by the
Runner; the Runner's structure-to-culvert-link planning is not part of Boann."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import cli
from boann.hydro.culvert_cases import _asc
from common import need_cpu_build

DX = 4.0
LENGTH, WIDTH = 600.0, 200.0
FILL_TOP = 10.0 - 0.004 * 300.0 + 3.0
FILL_X = 300.0


def _valley(fill=True):
    """The bed (row 0 is the north edge) of the valley, with the road fill when asked."""
    nx, ny = int(LENGTH / DX), int(WIDTH / DX)
    xc = (np.arange(nx) + 0.5) * DX
    yc = WIDTH - (np.arange(ny) + 0.5) * DX
    X, Y = np.meshgrid(xc, yc)
    z = 10.0 - 0.004 * X + 1.0 * np.minimum(np.abs(Y - 100.0) / 100.0, 1.0)
    if fill:
        dist = np.abs(X - FILL_X)
        top = np.clip(FILL_TOP - np.maximum(dist - 6.0, 0.0) * 0.5, None, FILL_TOP)
        z = np.maximum(z, np.where(dist <= 14.0, top, -np.inf))
    return z


def _cut(z):
    """The fill with an open cut through its middle rows, down to the bed the valley has there."""
    bed = _valley(fill=False)
    ny = z.shape[0]
    rows = [ny // 2 - 1, ny // 2]
    out = z.copy()
    out[rows, :] = np.where(np.abs((np.arange(z.shape[1]) + 0.5) * DX - FILL_X) <= 14.0,
                            bed[rows, :], z[rows, :])
    return out


def _deck(folder, z, culvert):
    os.makedirs(folder)
    ny, nx = z.shape
    _asc(os.path.join(folder, "dem.asc"), z, DX)
    _asc(os.path.join(folder, "start.asc"), np.zeros_like(z), DX)
    with open(os.path.join(folder, "run.bci"), "w") as f:
        f.write("E 0 {:g} FREE\nP {:g} {:g} QVAR inflow\n".format(WIDTH, 0.5 * DX + 2.0,
                                                                  0.5 * WIDTH))
    with open(os.path.join(folder, "run.bdy"), "w") as f:
        f.write("link test\ninflow\n2 seconds\n{0:.6f} 0\n{0:.6f} 2500\n".format(6.0 / DX))
    lines = ["DEMfile dem.asc", "startfile start.asc", "bcifile run.bci", "bdyfile run.bdy",
             "sim_time 2400", "saveint 2400", "massint 60", "initial_tstep 1", "fpfric 0.03",
             "dirroot res", "resroot run"]
    if culvert:
        thalweg = 10.0 - 0.004 * 300.0
        with open(os.path.join(folder, "run.culvert"), "w") as f:
            f.write("c1 286 100 314 100 shape=box span=1.2 rise=0.9 inv_up={:.6f} inv_dn={:.6f} "
                    "length=28 n=0.012\n".format(thalweg + 0.004 * 14.0, thalweg - 0.004 * 14.0))
        lines.append("culvertfile run.culvert")
    par = os.path.join(folder, "run.par")
    with open(par, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return par


def _pool(par, z):
    """(the highest level the cell 14 m upstream of the fill reached, the culvert series or None)."""
    d = os.path.dirname(par)
    cli.run(par, solver="acc", backend="cpu", quiet=True)
    depth = np.loadtxt(os.path.join(d, "res", "run.max"), skiprows=6)
    ny = z.shape[0]
    r, c = ny // 2, int(286.0 / DX)
    series = os.path.join(d, "res", "run.culvert")
    q = np.loadtxt(series, skiprows=1, ndmin=2) if os.path.exists(series) else None
    return float(depth[r, c] + z[r, c]), q


def test_boann_culvert_link_holds_the_pool_a_cut_drains():
    """With the culvert as a link the box carries over 1 m3/s and the pool upstream of the fill
    stands at least 0.25 m above the level the open cut lets it reach."""
    need_cpu_build()
    z = _valley()
    d = tempfile.mkdtemp(prefix="link_pool_")
    try:
        link_wse, q = _pool(_deck(os.path.join(d, "link"), z, True), z)
        zc = _cut(z)
        cut_wse, q_cut = _pool(_deck(os.path.join(d, "cut"), zc, False), zc)
        assert q is not None and q_cut is None
        assert np.nanmax(q[:, 1]) > 1.0, np.nanmax(q[:, 1])
        assert link_wse > cut_wse + 0.25, (link_wse, cut_wse)
    finally:
        shutil.rmtree(d, ignore_errors=True)
