"""The one-stage FV2 (solver fv2h, MUSCL-Hancock): its copies of FV1's update, its layout, the cells that
take no half step, and its answer against FV2's."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import backends as be
from boann.hydro import cases, engine_fv
from boann.hydro.cases import compact_deck, valley_deck
from common import grid, kernel_source, need_cpu_build


def _kernel(src, name):
    s = src.replace("\r\n", "\n")
    s = s[s.index("kernel void {}(".format(name)):]
    return s[:s.index("\n}\n")]


def test_boann_fv2h_update_and_step_end_are_fv1s():
    """k_cont_fv2h, k_end_fv2h and k_begin_fv2h are FV1's text; only where the + side's momentum lies, and the
    Courant number of a step that a point source cuts short, differ."""
    fv, f2 = kernel_source("kernels_fv.metal"), kernel_source("kernels_fv2.metal")
    want = _kernel(fv, "k_cont_fv")
    for a, b in (("k_cont_fv(MF_ARGS_FV)", "k_cont_fv2h(MF_ARGS_FV2)"), ("- fxs[fx]", "- hu0[fx]"),
                 ("- fys[i]", "- hv0[i]"), ("(k_faces_fv, mf_srm)", "(k_faces_fv2h, mf_side)"),
                 ("(fxs, fys)", "(hu0, hv0)")):
        assert want.count(a) == 1, a
        want = want.replace(a, b)
    assert _kernel(f2, "k_cont_fv2h") == want
    want = _kernel(fv, "k_end_fv").replace("k_end_fv(MF_ARGS_FV)", "k_end_fv2h(MF_ARGS_FV2)")
    assert _kernel(f2, "k_end_fv2h") == want
    want = _kernel(fv, "k_begin_fv").replace("k_begin_fv(MF_ARGS_FV)", "k_begin_fv2h(MF_ARGS_FV2)")
    assert _kernel(f2, "k_begin_fv2h") == want.replace("un, cfl, p.dx, p.g)", "un, 0.5f * cfl, p.dx, p.g)")
    a, b = (s[s.index("inline float mf_src_fall("):] for s in (fv.replace("\r\n", "\n"), f2.replace("\r\n", "\n")))
    assert a[:a.index("\n}\n")] == b[:b.index("\n}\n")]


def test_boann_fv2h_layout_is_fv2s_slots():
    """The same 30 slots in the same order as FV2's (one argument list), the unused ones 1 long."""
    for kw in ({}, {"rain": True}, {"loss": True, "rain": True}):
        a = be.fv2_buffer_layout(20, 30, 2, 3, 9, 4, n_culv_src=5, n_cblock=7, **kw)
        b = {n: c for n, _t, c in be.fv2h_buffer_layout(20, 30, 2, 3, 9, 4, n_culv_src=5, n_cblock=7, **kw)}
        assert [x[0] for x in a] == list(b)
        assert (b["h0"], b["hs"], b["hu0"], b["hv0"]) == (1, 1, 20 * 31, 21 * 30)
        assert b["vmax"] == (3 if "rain" in kw else 2) * 600
        assert all(b[n] == c for n, _t, c in a if n not in ("h0", "hs", "hu0", "hv0", "vmax")), kw


def _runs(mk):
    """{scheme: (stats, highest depth)} of FV2 and fv2h on the deck mk(folder) writes."""
    out = {}
    d = tempfile.mkdtemp(prefix="boann_fv2h_")
    try:
        for one in (False, True):
            f = os.path.join(d, str(one))
            st = engine_fv.run_par(mk(f), backend="cpu", order=2, one_stage=one)
            out[st["scheme"]] = st, grid(f, "max")
    finally:
        shutil.rmtree(d, True)
    return out["fv2"], out["fv2h"]


def test_boann_fv2h_source_cell_is_as_deep_as_fv2s():
    """The cell the inflow enters and its neighbours take no half step: with one, the source cell stood a
    third too deep, by the length of the step."""
    need_cpu_build()
    (_, a), (_, b) = _runs(lambda f: compact_deck(f, ny=120, nx=160, dx=5.0, peak_cms=1200.0, sim_s=120.0))
    at = np.unravel_index(a.argmax(), a.shape)
    assert a[at] > 1.0 and abs(b[at] - a[at]) < 0.05 * a[at], (a[at], b[at])


def test_boann_fv2h_answers_as_fv2():
    """A flood down a valley: the same flooded cells and depths as FV2 to a few per cent, the water kept."""
    need_cpu_build()
    (sa, a), (sb, b) = _runs(lambda f: valley_deck(f, sim_s=1800.0))
    wa, wb = a > 0.1, b > 0.1
    assert (wa & wb).sum() >= 0.97 * (wa | wb).sum(), ((wa & wb).sum(), (wa | wb).sum())
    assert np.quantile(np.abs(a - b)[wa | wb], 0.95) < 0.05
    assert abs(sb["mass_error_m3"]) < 1e-3 * sb["injected_m3"] and sb["clipped_m3"] == 0.0, sb
    assert abs(sb["steps"] - sa["steps"]) < 0.05 * sa["steps"]


def _run_one(z, h0, dx, bci, sim_s, n=0.03, bdy=None, tstep=1.0):
    """(stats, highest depth) of fv2h on bed z from depths h0 with the .bci (and .bdy) lines given."""
    d = tempfile.mkdtemp(prefix="boann_fv2h_")
    try:
        cases.write_asc(os.path.join(d, "run.dem.asc"), z, 0.0, 0.0, dx)
        cases.write_asc(os.path.join(d, "run.start"), h0, 0.0, 0.0, dx)
        lines = ["DEMfile run.dem.asc", "resroot run", "dirroot results", "startfile run.start",
                 "sim_time {}".format(sim_s), "initial_tstep {}".format(tstep), "massint {}".format(sim_s),
                 "saveint {}".format(sim_s), "fpfric {}".format(n), "bcifile run.bci"]
        with open(os.path.join(d, "run.bci"), "w") as f:
            f.write(bci)
        if bdy:
            lines.append("bdyfile run.bdy")
            with open(os.path.join(d, "run.bdy"), "w") as f:
                f.write(bdy)
        with open(os.path.join(d, "run.par"), "w") as f:
            f.write("\n".join(lines) + "\n")
        st = engine_fv.run_par(os.path.join(d, "run.par"), backend="cpu", order=2, one_stage=True)
        return st, grid(d, "max").copy()
    finally:
        shutil.rmtree(d, True)


def test_boann_fv2h_fast_water_leaves_a_free_edge_without_a_spike():
    """3 m of water let go down a slope of 0.4: at the FREE edge as deep as on a grid that goes on past it. With
    the outflow raised to the normal-depth speed while the water still sped up it stood 10.7 m deep there."""
    need_cpu_build()
    got = []
    for nx in (60, 80):
        x = (np.arange(nx) + 0.5) * 5.0
        z, h0 = np.tile(1000.0 - 0.4 * x, (3, 1)), np.tile(np.where(x < 150.0, 3.0, 0.0), (3, 1))
        got.append(_run_one(z, h0, 5.0, "E 0 15 FREE\n", 60)[1][:, 54:60])
    assert np.abs(got[0] - got[1]).max() < 0.05 * got[1].max(), got


def test_boann_fv2h_a_level_beside_a_free_reach_takes_in_what_it_does_alone():
    """A FREE reach on a side changes nothing for the cells under a water level on that side: they took a FREE
    edge's slope too, and up to 5 times the water came in."""
    need_cpu_build()
    z = np.full((20, 40), -3.0)
    z[:, :4] = (1.0, 0.0, -1.0, -2.0)
    h0 = np.maximum(1.0 - z, 0.0)
    level = "W 0 100 HFIX 1.5\n"
    (a, ha), (b, hb) = (_run_one(z, h0, 5.0, t, 200) for t in (level, level + "W 0 5 FREE\n"))
    assert abs(b["injected_m3"] - a["injected_m3"]) < 0.05 * a["injected_m3"], (a["injected_m3"], b["injected_m3"])
    assert hb[:, 0].max() < 1.0 and abs(hb.max() - ha.max()) < 0.05, (hb[:, 0].max(), ha.max(), hb.max())


def test_boann_fv2h_an_inflow_on_a_steep_free_edge_makes_no_water():
    """100 m3/s in the last cell of a 30 % slope: FV1's step limit, without which as much water was made as came in."""
    need_cpu_build()
    z = np.tile(1000.0 - 3.0 * (np.arange(24) + 0.5), (15, 1))
    st, _ = _run_one(z, np.zeros_like(z), 10.0, "E 0 150 FREE\nP 235 75 QVAR q\n", 60, n=0.035,
                     bdy="c\nq\n2 seconds\n10 0\n10 1e5\n", tstep=10.0)
    assert st["injected_m3"] > 5000.0 and st["clipped_m3"] < 1e-3 * st["injected_m3"], st


def test_boann_fv2h_lake_at_rest_stays_at_rest():
    """Still water over a bumpy bed, some of it dry: no flow starts."""
    need_cpu_build()
    rng = np.random.default_rng(3)
    z = 3.0 * rng.random((24, 30))
    d = tempfile.mkdtemp(prefix="boann_fv2h_")
    try:
        cases.write_asc(os.path.join(d, "run.dem.asc"), z, 0.0, 0.0, 10.0)
        cases.write_asc(os.path.join(d, "run.start"), np.maximum(2.0 - z, 0.0), 0.0, 0.0, 10.0)
        par = os.path.join(d, "run.par")
        with open(par, "w") as f:
            f.write("\n".join(["DEMfile run.dem.asc", "resroot run", "dirroot results", "startfile run.start",
                               "sim_time 600", "initial_tstep 1.0", "massint 600", "saveint 600",
                               "fpfric 0.03"]) + "\n")
        engine_fv.run_par(par, backend="cpu", order=2, one_stage=True)
        assert grid(d, "maxVc").max() < 2e-3, float(grid(d, "maxVc").max())
        assert np.abs(grid(d, "max") - np.maximum(2.0 - z, 0.0)).max() < 1e-3
    finally:
        shutil.rmtree(d, True)
