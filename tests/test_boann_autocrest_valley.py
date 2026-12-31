"""Automatic crests (autocrest.py, Boann 17.1.0) on a valley with a flood coming down it, sub-grid
FV: a bank that runs through a coarse cell, which holds nothing back without the option, and a
berm the deck's ground shows at half its height, read on 1 m ground."""
import glob
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import engine_subfv as es
from boann.hydro.cases import read_asc
from boann.hydro.culvert_cases import _asc
from common import need_cpu_build

DX, NX, NY, SLOPE = 2.0, 96, 16, 0.002          # 192 m x 32 m, falling east, open at the east end


def _quiet(*_a, **_k):
    pass


def _ground(dx=DX):
    nx, ny = int(round(NX * DX / dx)), int(round(NY * DX / dx))
    x = (np.arange(nx) + 0.5) * dx
    return np.tile(10.0 + SLOPE * (NX * DX - x), (ny, 1)), x


def _bank(z, x, x0, x1, height):
    """z with a bank `height` above the ground over x0 <= x < x1, right across the valley."""
    out = z.copy()
    out[:, (x >= x0) & (x < x1)] += height
    return out


def _run(z, q, t_in, sim, extra=(), files=None):
    """(stats, the last depth grid, the peak depth file's bytes): q m3/s in over the west column
    for t_in s, then nothing."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="acv_")
    try:
        for name, (a, dx) in (files or {}).items():
            _asc(os.path.join(d, name), a, dx)
        _asc(os.path.join(d, "dem.asc"), z, DX)
        with open(os.path.join(d, "run.bci"), "w", encoding="utf-8") as f:
            f.write("E -1e9 1e9 FREE\n")
            for j in range(NY):
                f.write("P {:.3f} {:.3f} QVAR q\n".format(0.5 * DX, (j + 0.5) * DX))
        with open(os.path.join(d, "run.bdy"), "w", encoding="utf-8") as f:
            f.write("valley\nq\n4 seconds\n{0:.6f} 0\n{0:.6f} {1}\n0 {1}\n0 99999\n".format(
                q / NY / DX, t_in))
        lines = ["DEMfile dem.asc", "bcifile run.bci", "bdyfile run.bdy",
                 "sim_time {}".format(sim), "saveint {}".format(sim), "massint 60", "fpfric 0.04",
                 "initial_tstep 1", "z_units metres", "xy_units metres", "dirroot res",
                 "resroot run"] + list(extra)
        par = os.path.join(d, "run.par")
        with open(par, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        st = es.run_par(par, backend="cpu", log=_quiet)
        h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
        with open(os.path.join(d, "res", "run.max"), "rb") as f:
            return st, h, f.read()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_autocrest_bank_inside_a_sub_grid_cell_holds():
    """A 4 m bank, 2 m high, with no opening, over x 82 to 86 m: inside one 8 m cell (r = 4) and
    one 16 m cell (r = 8). Without the option the flood runs through it. With it, read on the deck's
    own DEM, nothing passes and the grid keeps every m3 that came in."""
    z, x = _ground()
    zb = _bank(z, x, 82.0, 86.0, 2.0)
    for r in (4, 8):
        sub = "subgrid {}".format(r)
        east = x >= 80.0 + 2.0 * r * DX                 # past the cell the bank is in and the next
        st0, h0, _ = _run(zb, 2.0, 300.0, 600.0, [sub])
        assert "breaklines" not in st0
        assert st0["outflow_m3"] > 0.2 * st0["injected_m3"], (r, st0["outflow_m3"])
        assert float(h0[:, east].max()) > 0.01, r
        st1, h1, _ = _run(zb, 2.0, 300.0, 600.0, [sub, "autocrest dem.asc"])
        assert st1["breaklines"]["faces"] == NY // r, st1["breaklines"]
        assert st1["outflow_m3"] == 0.0 and float(h1[:, east].max()) == 0.0, (r, st1["outflow_m3"])
        assert abs(st1["final_volume_m3"] - st1["injected_m3"]) < 1e-3 * st1["injected_m3"], st1
        assert abs(st1["injected_m3"] - 600.0) < 6.0, st1["injected_m3"]


def test_boann_autocrest_reads_a_thin_berm_on_finer_ground():
    """A berm 1 m wide and 1.5 m high in 1 m ground is 0.75 m high in the 2 m deck made from it.
    2,700 m3 behind it stand about 1.1 m deep: over the deck's berm, under the real one. Read on
    the deck's DEM the crest lets the pond over; read on the 1 m ground it holds all of it."""
    z1, x1 = _ground(1.0)
    z1 = _bank(z1, x1, 83.0, 84.0, 1.5)
    z2 = z1.reshape(NY, 2, NX, 2).mean(axis=(1, 3))
    st2, _h, _ = _run(z2, 9.0, 300.0, 900.0, ["subgrid 4", "autocrest dem.asc"])
    assert st2["outflow_m3"] > 0.1 * st2["injected_m3"], st2["outflow_m3"]
    st1, h1, _ = _run(z2, 9.0, 300.0, 900.0, ["subgrid 4", "autocrest lidar1m.asc"],
                      files={"lidar1m.asc": (z1, 1.0)})
    assert st1["outflow_m3"] == 0.0 and float(h1[:, 48:].max()) == 0.0, st1["outflow_m3"]
    assert abs(st1["final_volume_m3"] - st1["injected_m3"]) < 1e-3 * st1["injected_m3"], st1


def test_boann_autocrest_leaves_open_ground_and_low_rises_alone():
    """Ground with no fill gets no crest and the same peak depths, and so does a rise lower than
    autocrest_rise."""
    z, x = _ground()
    _s, _h, plain = _run(z, 2.0, 300.0, 300.0, ["subgrid 4"])
    st, _h, on = _run(z, 2.0, 300.0, 300.0, ["subgrid 4", "autocrest dem.asc"])
    assert "breaklines" not in st and on == plain
    low = _bank(z, x, 82.0, 86.0, 0.3)
    _s, _h, lowbase = _run(low, 2.0, 300.0, 300.0, ["subgrid 4"])
    st, _h, lowon = _run(low, 2.0, 300.0, 300.0,
                         ["subgrid 4", "autocrest dem.asc", "autocrest_rise 0.5"])
    assert "breaklines" not in st and lowon == lowbase
    st, _h, lowup = _run(low, 2.0, 300.0, 300.0, ["subgrid 4", "autocrest dem.asc"])
    assert st["breaklines"]["faces"] == NY // 4 and lowup != lowbase, st["breaklines"]
