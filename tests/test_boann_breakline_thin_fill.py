"""A breakline holds a breach behind a road fill thinner than the model cell.

The fine ground is a valley falling 0.2 % east with a 2 m road fill, 4 m wide, across it at
x = 300 m. The 10 m model DEM is the mean of the fine ground in each cell, so the fill is averaged
into 0.8 m of relief and a flood runs across it. A 15 m3/s breach for 30 minutes spreads over the
valley: without a breakline the flood crosses the fill; with a breakline along the fill's crest
(its crest from the fine ground) every engine that takes breaklines keeps it upstream: the
downstream peak volume is under 5 % of the run without the line. Ported from DWR_Plugins'
test_v3153_boann_breaklines (runner_breakline_holds_a_breach_behind_a_thin_fill), with the deck
written here and the crest taken from the fine ground directly; the Runner's crest-raster
sampling and layer plumbing are not part of Boann."""
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import cli
from boann.hydro.culvert_cases import _asc
from common import need_cpu_build

DX = 10.0
NX, NY = 60, 20
FILL_X, FILL_W, FILL_H = 300.0, 4.0, 2.0
# sub-grid FV at r = 2: the line snaps to a coarse face 20 m apart; at its default r = 4 the faces
# are 40 m apart and the line snaps 19 m from the fill, leaving a strip of cells the metric counts
# as downstream
ENGINES = ("acc", "fv", "fv2", "fv2h", "dg2", "fvq", "accq", "subfv")


def _ground(x, y):
    z = 10.0 - 0.002 * x + 0.5 * np.minimum(np.abs(y - 100.0) / 100.0, 1.0)
    return z + np.where(np.abs(x - FILL_X) <= 0.5 * FILL_W, FILL_H, 0.0)


def _model_dem():
    """The model DEM: the mean of the fine (1 m) ground in each 10 m cell, row 0 the north edge."""
    xc = np.arange(int(NX * DX)) + 0.5
    yc = NY * DX - (np.arange(int(NY * DX)) + 0.5)
    X, Y = np.meshgrid(xc, yc)
    return _ground(X, Y).reshape(NY, 10, NX, 10).mean(axis=(1, 3))


def _crest_line():
    """A line 1 m east of the fill's centre across the valley, with the fill's top as its z."""
    ys = np.linspace(-5.0, NY * DX + 5.0, 9)
    xs = np.full(ys.shape, FILL_X + 1.0)
    zs = _ground(xs, np.clip(ys, 0.0, NY * DX))
    return [[float(x), float(y), float(z)] for x, y, z in zip(xs, ys, zs)]


def _deck(folder, line, extra=()):
    os.makedirs(folder)
    z = _model_dem()
    _asc(os.path.join(folder, "dem.asc"), z, DX)
    _asc(os.path.join(folder, "start.asc"), np.zeros_like(z), DX)
    with open(os.path.join(folder, "run.bci"), "w") as f:
        f.write("E 0 {:g} FREE\nP {:g} {:g} QVAR breach\n".format(NY * DX, 5.0, 0.5 * NY * DX))
    with open(os.path.join(folder, "run.bdy"), "w") as f:
        f.write("breach\nbreach\n2 seconds\n{0:.6f} 0\n{0:.6f} 2000\n".format(15.0 / DX))
    lines = ["DEMfile dem.asc", "startfile start.asc", "bcifile run.bci", "bdyfile run.bdy",
             "sim_time 1800", "saveint 1800", "massint 60", "initial_tstep 1", "fpfric 0.03",
             "dirroot res", "resroot run"] + list(extra)
    if line:
        with open(os.path.join(folder, "run.breakline"), "w") as f:
            json.dump({"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": {"name": "road fill"},
                 "geometry": {"type": "LineString", "coordinates": _crest_line()}}]}, f)
        lines.append("breaklinefile run.breakline")
    par = os.path.join(folder, "run.par")
    with open(par, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return par


def _downstream_volume(par):
    m = np.loadtxt(os.path.join(os.path.dirname(par), "res", "run.max"), skiprows=6)
    cols = np.arange(NX) * DX + 0.5 * DX > FILL_X + 10.0
    return float(m[:, cols].sum()) * DX * DX


def test_boann_breakline_holds_a_breach_behind_a_thin_fill():
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="thin_fill_")
    try:
        failed = []
        for solver in ENGINES:
            vol = {}
            for on in (False, True):
                par = _deck(os.path.join(d, "{}_{}".format(solver, on)), on,
                            ("subgrid 2",) if solver == "subfv" else ())
                s = cli.run(par, solver=solver, backend="cpu", quiet=True)
                if on and not s.get("breaklines"):
                    failed.append("{}: no breakline summary in the stats".format(solver))
                vol[on] = _downstream_volume(par)
            if not vol[False] > 100.0 or not vol[True] < 0.05 * vol[False]:
                failed.append("{}: downstream volume without / with the line: {:.0f} / {:.0f}"
                              .format(solver, vol[False], vol[True]))
        assert not failed, "; ".join(failed)
    finally:
        shutil.rmtree(d, ignore_errors=True)
