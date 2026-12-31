"""Boann 17.1.0: automatic crests on sub-grid FV (`subgrid_crests 1`, engine_subfv.py).

A coarse cell has one water level, so a bank that runs through a cell holds no water back: on a
1.6 km valley on 2 m ground a 6 m bank with no opening let 72 % of the pond through at r = 8, and
at r = 4 wherever it fell inside one cell. With the word the run puts the level water must reach
to cross the cell on the nearer face (NIT's hidden-barrier scan), and reads it on the deck's
`breaklinedem` where that is finer than the deck's DEM. Off by default: a deck without the word,
or with `subgrid_crests 0`, writes the files it wrote before."""
import glob
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import deckio
from boann.hydro import engine_subfv as es
from boann.hydro import tomldeck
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


def _deck(d, z, q, t_in, sim, extra=()):
    """The valley deck: q m3/s in over the west column for t_in s, then nothing. The .par path."""
    _asc(os.path.join(d, "dem.asc"), z, DX)
    with open(os.path.join(d, "run.bci"), "w", encoding="utf-8") as f:
        f.write("E -1e9 1e9 FREE\n")
        for j in range(NY):
            f.write("P {:.3f} {:.3f} QVAR q\n".format(0.5 * DX, (j + 0.5) * DX))
    with open(os.path.join(d, "run.bdy"), "w", encoding="utf-8") as f:
        f.write("valley\nq\n4 seconds\n{0:.6f} 0\n{0:.6f} {1}\n0 {1}\n0 99999\n".format(
            q / NY / DX, t_in))
    lines = ["DEMfile dem.asc", "bcifile run.bci", "bdyfile run.bdy", "sim_time {}".format(sim),
             "saveint {}".format(sim), "massint 60", "fpfric 0.04", "initial_tstep 1",
             "z_units metres", "xy_units metres", "dirroot res", "resroot run"] + list(extra)
    path = os.path.join(d, "run.par")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return path


def _run(z, q, t_in, sim, extra=(), files=None):
    """(stats, the last depth grid, the peak depth file's bytes) of the valley deck."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="sfc_")
    try:
        for name, (a, dx) in (files or {}).items():
            _asc(os.path.join(d, name), a, dx)
        st = es.run_par(_deck(d, z, q, t_in, sim, extra), backend="cpu", log=_quiet)
        h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
        with open(os.path.join(d, "res", "run.max"), "rb") as f:
            peak = f.read()
        return st, h, peak
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _bank(z, x, x0, x1, height):
    """z with a bank `height` above the ground over x0 <= x < x1, right across the valley."""
    on = (x >= x0) & (x < x1)
    out = z.copy()
    out[:, on] += height
    return out


def test_boann_subfv_bank_inside_a_coarse_cell_holds_with_subgrid_crests():
    """A 4 m bank, 2 m high, with no opening, over x 82 to 86 m: inside one 8 m cell (r = 4) and
    one 16 m cell (r = 8). Without the word the pond runs through it; with it nothing passes, the
    grid keeps every m3 that came in, and the crest stands on one face per coarse row."""
    z, x = _ground()
    zb = _bank(z, x, 82.0, 86.0, 2.0)
    for r in (4, 8):
        sub = "subgrid {}".format(r)
        east = x >= 80.0 + 2.0 * r * DX                 # past the cell the bank is in and the next
        st0, h0, _ = _run(zb, 2.0, 300.0, 600.0, [sub])
        assert st0["auto_crests"] == "off", st0["auto_crests"]
        assert st0["outflow_m3"] > 0.2 * st0["injected_m3"], (r, st0["outflow_m3"])
        assert float(h0[:, east].max()) > 0.01, r
        st1, h1, _ = _run(zb, 2.0, 300.0, 600.0, [sub, "subgrid_crests 1"])
        rec = st1["auto_crests"]
        assert rec["faces_raised"] == NY // r and rec["cells_with_hidden_barrier"] == NY // r, rec
        assert abs(rec["largest_leak_m"] - 2.0) < 0.05 and rec["pixels_per_cell"] == r, rec
        assert rec["subedges_raised"] == NY, rec
        assert st1["outflow_m3"] == 0.0 and float(h1[:, east].max()) == 0.0, (r, st1["outflow_m3"])
        assert abs(st1["final_volume_m3"] - st1["injected_m3"]) < 1e-3 * st1["injected_m3"], st1
        assert abs(st1["injected_m3"] - 600.0) < 6.0, st1["injected_m3"]


def test_boann_subfv_crests_read_on_a_finer_breaklinedem():
    """A berm 1 m wide and 1.5 m high in 1 m ground is 0.75 m high in the 2 m deck made from it.
    2,700 m3 behind it stand about 1.1 m deep: over the deck's berm, under the real one. With the
    crests from the deck's DEM the pond runs over; from the 1 m `breaklinedem` it holds all of it."""
    z1, x1 = _ground(1.0)
    z1 = _bank(z1, x1, 83.0, 84.0, 1.5)
    z2 = z1.reshape(NY, 2, NX, 2).mean(axis=(1, 3))
    fine = {"lidar1m.asc": (z1, 1.0)}
    words = ["subgrid 4", "subgrid_crests 1"]
    st2, _h, _ = _run(z2, 9.0, 300.0, 900.0, words)
    assert "deck's DEM" in st2["auto_crests"]["read_on"], st2["auto_crests"]
    assert st2["outflow_m3"] > 0.1 * st2["injected_m3"], st2["outflow_m3"]
    st1, h1, _ = _run(z2, 9.0, 300.0, 900.0, words + ["breaklinedem lidar1m.asc"], files=fine)
    rec = st1["auto_crests"]
    assert "lidar1m.asc" in rec["read_on"] and rec["pixels_per_cell"] == 8, rec
    assert abs(rec["largest_leak_m"] - 1.5) < 0.05, rec
    assert st1["outflow_m3"] == 0.0 and float(h1[:, 48:].max()) == 0.0, st1["outflow_m3"]
    assert abs(st1["final_volume_m3"] - st1["injected_m3"]) < 1e-3 * st1["injected_m3"], st1
    # a breaklinedem no finer than the deck's DEM is not read for the scan, and the record says so
    st3, _h, _ = _run(z2, 9.0, 300.0, 900.0, words + ["breaklinedem same.asc"],
                      files={"same.asc": (z2, DX)})
    assert "no finer" in st3["auto_crests"]["read_on"], st3["auto_crests"]
    assert st3["outflow_m3"] == st2["outflow_m3"], (st3["outflow_m3"], st2["outflow_m3"])


def test_boann_subfv_crests_are_off_by_default_and_leave_open_ground_alone():
    """Without the word, and with `subgrid_crests 0`, the run writes the same peak depths, bank or
    none. With it, ground without a hidden barrier has no face raised and the same peak depths,
    and a rise lower than `subgrid_crestheight` is left alone."""
    z, x = _ground()
    zb = _bank(z, x, 82.0, 86.0, 2.0)
    _s, _h, base = _run(zb, 2.0, 300.0, 300.0, ["subgrid 4"])
    st, _h, off = _run(zb, 2.0, 300.0, 300.0, ["subgrid 4", "subgrid_crests 0"])
    assert st["auto_crests"] == "off" and off == base
    _s, _h, plain = _run(z, 2.0, 300.0, 300.0, ["subgrid 4"])
    st, _h, on = _run(z, 2.0, 300.0, 300.0, ["subgrid 4", "subgrid_crests"])
    assert st["auto_crests"]["faces_raised"] == 0 and on == plain, st["auto_crests"]
    low = _bank(z, x, 82.0, 86.0, 0.3)
    _s, _h, lowbase = _run(low, 2.0, 300.0, 300.0, ["subgrid 4"])
    st, _h, lowon = _run(low, 2.0, 300.0, 300.0,
                         ["subgrid 4", "subgrid_crests 1", "subgrid_crestheight 0.5"])
    assert st["auto_crests"]["faces_raised"] == 0 and lowon == lowbase, st["auto_crests"]
    st, _h, lowup = _run(low, 2.0, 300.0, 300.0, ["subgrid 4", "subgrid_crests 1"])
    assert st["auto_crests"]["faces_raised"] == NY // 4 and lowup != lowbase, st["auto_crests"]


def test_boann_subfv_crest_words_are_checked_and_written_from_a_toml_case():
    """A crest height that is no height stops the run before the solve, and so does a breaklinedem
    so fine that a coarse cell is more than 64 of its pixels wide. In a TOML case the switch is
    written on, and off as `subgrid_crests 0`."""
    need_cpu_build()
    z, _x = _ground()
    for bad in ("-0.1", "high", "nan"):
        try:
            _run(z, 2.0, 60.0, 60.0, ["subgrid 4", "subgrid_crests 1",
                                      "subgrid_crestheight " + bad])
        except es.EngineError as e:
            assert "subgrid_crestheight" in str(e), e
        else:
            raise AssertionError("subgrid_crestheight {} ran".format(bad))
    small = z[:8, :16]
    try:
        _run(z, 2.0, 60.0, 60.0, ["subgrid 8", "subgrid_crests 1", "breaklinedem fine.asc"],
             files={"fine.asc": (np.repeat(np.repeat(small, 10, 0), 10, 1), 0.2)})
    except es.EngineError as e:
        assert "64" in str(e) and "fine.asc" in str(e), e
    else:
        raise AssertionError("a coarse cell 80 breaklinedem pixels wide ran")
    import test_boann_toml as tt
    tmp = tempfile.mkdtemp(prefix="sfc_toml_")
    try:
        tt.valley_deck(tmp, sim_s=900.0)
        toml = os.path.join(tmp, "case.toml")
        for value, want in (("true", True), ("false", "0"), ("1", "1"), ("0", "0")):
            with open(toml, "w") as f:
                f.write(tt.CASE.format(solver="subfv") + "subgrid_crests = {}\n".format(value))
            par = os.path.join(tmp, "case.par")
            tomldeck.write_par(toml, par)
            got = deckio.read_par(par)["subgrid_crests"]
            assert got == want or got is want, (value, got)
            assert es.Deck(par).crests is (value in ("true", "1")), value
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
