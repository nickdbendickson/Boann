"""Boann 13.3.0 losses (losses.py): run-on infiltration, frozen ground, snowmelt input and soil
recovery, on ACC, FV1 and NIT. All off unless the deck asks.

Checked on the CPU builds: run-on against a fine explicit integration of Green-Ampt with the water
standing on the cell as supply (closed box), cells wet at the start keep their water, the three
frozen classes and a thaw, a melt-rate series limited per cell by the snow water equivalent and
degree-day melt against their closed forms, both recovery rules against their closed forms, the
mass check with run-on, a restart that resumes bit for bit, and the refusals."""
import math
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import engine as mfe
from boann.hydro import losses
from common import need_cpu_build, need_metal
from test_boann_losses import RAIN, _engines, _scs_q, _write_grid
from test_boann_rain import _deck, _res, _write_rain

GA_SANDY_LOAM = ("ga_ks 10.9", "ga_psi 110.1", "ga_dtheta 0.3")     # Rawls et al. 1983
K_SL, S_SL = 10.9 * losses.MM_PER_H, 0.1101 * 0.3
GA_LOAM = ("ga_ks 3.4", "ga_psi 88.9", "ga_dtheta 0.3")
K_L, S_L = 3.4 * losses.MM_PER_H, 0.0889 * 0.3


def _supply_ga(K, S, rain, t_end, dt=0.5):
    """Green-Ampt with the water standing on the ground as supply, integrated explicitly with a
    short step: each step soaks in min(capacity x dt, rain x dt + standing water). rain(t) m/s.
    Returns (F, standing water) at t_end."""
    F, h, t = 0.0, 0.0, 0.0
    while t < t_end - 1e-9:
        step = min(dt, t_end - t)
        sup = rain(t + 0.5 * step) * step
        Fm = F + 0.5 * min(K * step, sup + h)
        cap = K * (1.0 + S / Fm) * step if Fm > 0.0 else math.inf
        took = min(cap, sup + h)
        F += took
        h += sup - took
        t += step
    return F, h


def _write_series(path, pairs, unit="hours"):
    with open(path, "w") as f:
        f.write("series\n{} {}\n".format(len(pairs), unit))
        for v, t in pairs:
            f.write("{} {}\n".format(v, t))


def test_boann_losses_runon_matches_a_fine_integration():
    """36 mm/h for 1 h on a closed flat box of loam with run-on: the water left standing
    after the rain keeps soaking in at the Green-Ampt capacity, as a fine explicit integration of
    the same supply-limited equation says (within the 60 s interval split), every engine."""
    need_cpu_build()
    z = np.full((10, 14), 50.0)
    area = z.size * 100.0
    i = 36.0 * losses.MM_PER_H
    F_ref, h_ref = _supply_ga(K_L, S_L, lambda t: i if t < 3600.0 else 0.0, 3 * 3600.0)
    assert h_ref > 0.0                       # still water standing at the end
    F_rain = _supply_ga(K_L, S_L, lambda t: i if t < 3600.0 else 0.0, 3600.0)[0]
    for name, run, extra in _engines():
        d = tempfile.mkdtemp(prefix="loss_runon_" + name + "_")
        try:
            st = run(_deck(d, z, rain=RAIN, sim=3 * 3600,
                           extra=extra + ("losses greenampt", "runon") + GA_LOAM),
                     backend="cpu")
            lost = st["loss_m3"] / area
            assert abs(lost - F_ref) < 0.01 * F_ref, (name, lost, F_ref)
            assert st["runon_m3"] / area > 0.5 * (F_ref - F_rain), (name, st["runon_m3"])
            assert abs(st["mass_error_m3"]) < 1e-4 * st["rain_gross_m3"], (name, st)
            assert abs(st["final_volume_m3"] / area - h_ref) < 0.01 * (h_ref + F_ref), (name, st)
            assert np.allclose(_res(d, "infil"), lost, atol=2e-4), name
        finally:
            shutil.rmtree(d, True)


def test_boann_losses_runon_spares_cells_wet_at_the_start():
    """No rain; a pond at the start on the west half of a closed flat box spreads east. With
    run-on, the cells that start wet (a river, a reservoir) give nothing to the ground; the cells
    the water reaches do, and the balance closes."""
    need_cpu_build()
    z = np.full((8, 16), 50.0)
    h0 = np.zeros(z.shape)
    h0[:, :8] = 0.4
    for name, run, extra in _engines():
        d = tempfile.mkdtemp(prefix="loss_runon_wet_" + name + "_")
        try:
            p = _deck(d, z, rain=((0.0, 0.0), (0.0, 2.0)), sim=2 * 3600,
                      extra=extra + ("losses greenampt", "runon", "startfile h0.asc")
                      + GA_SANDY_LOAM)
            _write_grid(os.path.join(d, "h0.asc"), h0)
            st = run(p, backend="cpu")
            inf = _res(d, "infil")
            assert np.all(inf[:, :8] == 0.0), (name, inf[:, :8].max())
            assert inf[:, 9:].min() > 0.005, (name, inf[:, 9:].min())
            vol0 = h0.sum() * 100.0
            assert abs(st["final_volume_m3"] + st["runon_m3"] - vol0) < 1e-4 * vol0, (name, st)
            assert abs(st["mass_error_m3"]) < 1e-4 * vol0, (name, st)
        finally:
            shutil.rmtree(d, True)


def test_boann_losses_frozen_ground_classes_and_thaw():
    """36 mm on frozen ground: restricted takes none, limited takes its cap, unlimited takes it
    all; restricted until 0.5 h then CN 75 loses what the curve number gives a new storm of the
    rain after the thaw."""
    need_cpu_build()
    z = np.full((6, 8), 50.0)
    area = z.size * 100.0
    P = 0.036
    p2 = P * (0.9999 - 0.5) / 0.9999
    want = {("frozen restricted",): 0.0,
            ("frozen limited", "frozen_cap 10"): 0.010,
            ("frozen unlimited",): P,
            ("losses scs", "cn 75", "frozen restricted", "frozen_until 0.5"):
                p2 - _scs_q(p2, 75.0)}
    for name, run, extra in _engines():
        for words, lost_want in want.items():
            d = tempfile.mkdtemp(prefix="loss_frozen_" + name + "_")
            try:
                st = run(_deck(d, z, rain=RAIN, sim=int(1.5 * 3600), extra=extra + words),
                         backend="cpu")
                lost = st["loss_m3"] / area
                assert abs(lost - lost_want) < 2e-3 * P, (name, words, lost, lost_want)
                assert abs(st["mass_error_m3"]) < 1e-4 * P * area, (name, words, st)
                assert st["losses"]["frozen"] in words[-1] + words[0] + "".join(words), name
            finally:
                shutil.rmtree(d, True)


def test_boann_losses_snowmelt_series_limited_by_swe():
    """A melt-rate series of 10 mm/h for 2 h and no rain on a closed flat box: the west half has
    5 mm of snow water equivalent, the east half 50 mm. The ground gets 5 mm west and 20 mm east,
    the snow left is 0 and 30 mm, and with no losses all of it is on the grid, every engine."""
    need_cpu_build()
    z = np.full((6, 10), 50.0)
    swe = np.full(z.shape, 50.0)
    swe[:, :5] = 5.0
    want = np.where(swe < 20.0, swe, 20.0) * 1e-3
    for name, run, extra in _engines():
        d = tempfile.mkdtemp(prefix="loss_snow_" + name + "_")
        try:
            p = _deck(d, z, rain=((0.0, 0.0), (0.0, 3.0)), sim=3 * 3600,
                      extra=extra + ("snowmelt melt.txt", "swefile swe.asc"))
            s = open(p).read().replace("rainfall run.rain\n", "")
            open(p, "w").write(s)
            _write_series(os.path.join(d, "melt.txt"), ((10.0, 0.0), (10.0, 2.0), (0.0, 2.0001),
                                                        (0.0, 3.0)))
            _write_grid(os.path.join(d, "swe.asc"), swe)
            st = run(p, backend="cpu")
            total = want.sum() * 100.0
            assert abs(st["melt_m3"] - total) < 2e-3 * total, (name, st["melt_m3"], total)
            assert abs(st["final_volume_m3"] - total) < 2e-3 * total, (name, st)
            assert abs(st["loss_m3"]) < 1e-6 * total, (name, st["loss_m3"])
            left = _res(d, "swe")
            assert np.allclose(left, swe * 1e-3 - want, atol=1e-4), (name, left)
        finally:
            shutil.rmtree(d, True)


def test_boann_losses_degree_day_melt_and_rain_together():
    """Air temperature -5 to +5 deg C over 2 h (degree-day factor 24 mm per deg C per day, base
    0) melts 2.5 mm; with 36 mm/h of rain for the first hour and CN 75 the ground gets rain +
    melt and the curve number takes its share of both."""
    need_cpu_build()
    z = np.full((6, 8), 50.0)
    area = z.size * 100.0
    melt = 2.5e-3
    for name, run, extra in _engines():
        d = tempfile.mkdtemp(prefix="loss_dd_" + name + "_")
        try:
            p = _deck(d, z, rain=RAIN, sim=3 * 3600,
                      extra=extra + ("losses scs", "cn 75", "snow_tempfile temp.txt",
                                     "snow_ddf 24"))
            _write_series(os.path.join(d, "temp.txt"), ((-5.0, 0.0), (5.0, 2.0), (5.0, 3.0)))
            st = run(p, backend="cpu")
            # +5 deg C held after 2 h: one more hour at 5 mm/day per deg C -> 5 mm/h x 1 h / 24
            m_all = melt + 5.0 * 24.0 / 24.0 * 1e-3
            assert abs(st["melt_m3"] / area - m_all) < 2e-3 * m_all, (name, st["melt_m3"] / area)
            P = 0.036 + m_all
            q = _scs_q(P, 75.0)
            assert abs(st["final_volume_m3"] / area - q) < 3e-3 * P, (name, st, q)
            assert abs(st["mass_error_m3"]) < 1e-4 * P * area, (name, st)
        finally:
            shutil.rmtree(d, True)


def test_boann_losses_recovery_rules_match_their_closed_forms():
    """Two 30 min bursts of 36 mm/h 6 h apart, on the Losses object itself: with scs_dry_h 3 each
    burst is its own storm; with ga_recover_h 2 the soil's infiltrated depth falls by e^-3 between
    them (the second burst then loses what Green-Ampt gives from that depth)."""
    v = np.ones((1, 1), bool)
    i = 36.0 * losses.MM_PER_H
    ts = np.array([0.0, 1800.0, 1800.001, 6.5 * 3600, 6.5 * 3600 + 0.001, 7 * 3600,
                   7 * 3600 + 0.001, 8 * 3600])
    rate = np.array([i, i, 0.0, 0.0, i, i, 0.0, 0.0])

    def drive(lo, t_end=8 * 3600):
        lo.grid_series((ts, rate))
        t = 0.0
        while t < t_end:
            t1 = lo.next_time(t)
            lo.plan(t, t1)
            lo.commit(losses.rain_depth(ts, rate, t, t1))
            lo.end_interval()
            t = t1
        return float(lo.lost[0, 0])

    P1 = i * 1800.0
    a = losses.ScsLosses(np.full((1, 1), 75.0), v, 0.2, 60.0)
    a.scs_dry = 3 * 3600.0
    got = drive(a)
    want = 2.0 * (P1 - _scs_q(P1, 75.0))
    assert abs(got - want) < 1e-7, (got, want)
    b = losses.ScsLosses(np.full((1, 1), 75.0), v, 0.2, 60.0)
    got_b = drive(b)
    assert abs(got_b - (2 * P1 - _scs_q(2 * P1, 75.0))) < 1e-7, got_b

    K = np.full((1, 1), K_SL)
    S = np.full((1, 1), S_SL)
    c = losses.GreenAmptLosses(K, np.full((1, 1), 0.1101), np.full((1, 1), 0.3), v, 60.0)
    c.ga_recover = 2 * 3600.0
    lost = drive(c)
    F1 = float(losses.ga_interval(np.zeros((1, 1)), i, 1800.0, K, S)[0, 0])
    # the dry spell runs from the first interval end after the burst (1800 s) to 6.5 h
    Fr = F1 * math.exp(-(6.5 * 3600 - 1800.0) / (2 * 3600.0))
    F2 = float(losses.ga_interval(np.full((1, 1), Fr), i, 1800.0, K, S)[0, 0])
    want_c = F1 + (F2 - Fr)
    assert abs(lost - want_c) < 2e-3 * want_c, (lost, want_c)
    d = losses.GreenAmptLosses(K, np.full((1, 1), 0.1101), np.full((1, 1), 0.3), v, 60.0)
    assert drive(d) < lost                   # without recovery the second burst loses less


def test_boann_losses_new_words_resume_bit_for_bit():
    """Run-on, recovery and snowmelt resumed from a restart file write the same files as the
    uninterrupted run, ACC, FV1 and NIT."""
    need_cpu_build()
    from boann.hydro import cli
    from boann.hydro.cases import valley_deck
    from test_boann_rain import _compare
    tmp = tempfile.mkdtemp(prefix="boann_loss2_restart_")
    try:
        for solver, ex in (("acc", ()), ("fv", ()), ("nit", ("subgrid 2",))):
            ex = list(ex) + ["rainfall run.rain", "losses greenampt", "ga_ks 3.4", "ga_psi 88.9",
                             "ga_dtheta 0.3", "lossint 90", "runon", "ga_recover_h 1",
                             "snowmelt melt.txt", "swe 8"]
            a = valley_deck(os.path.join(tmp, solver, "A"), sim_s=5400.0, extra=ex)
            b = valley_deck(os.path.join(tmp, solver, "B"), sim_s=5400.0,
                            extra=ex + ["restartint 2000"])
            for par in (a, b):
                _write_rain(os.path.join(os.path.dirname(par), "run.rain"),
                            ((30.0, 0.0), (30.0, 0.5), (0.0, 0.51), (0.0, 2.0)))
                _write_series(os.path.join(os.path.dirname(par), "melt.txt"),
                              ((6.0, 0.0), (6.0, 2.0)))
            cli.run(a, solver=solver, backend="cpu", quiet=True, products="none")
            cli.run(b, solver=solver, backend="cpu", quiet=True, products="none")
            ra = os.path.join(tmp, solver, "A", "results")
            rb = os.path.join(tmp, solver, "B", "results")
            assert not _compare(ra, rb), (solver, _compare(ra, rb))
            keep = os.path.join(tmp, solver, "ck.npz")
            shutil.copy(os.path.join(rb, "run.restart.npz"), keep)
            for n in os.listdir(rb):
                if n.startswith("run.max") or n in ("run.infil", "run.swe"):
                    os.remove(os.path.join(rb, n))
            cli.run(b, solver=solver, backend="cpu", quiet=True, products="none",
                    restart_from=keep)
            diff = _compare(ra, rb)
            assert not diff, (solver, "resumed run differs", diff)
            for n in ("run.infil", "run.swe"):
                assert os.path.isfile(os.path.join(rb, n)), (solver, n)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_losses_new_words_refuse_a_bad_deck():
    need_cpu_build()
    z = np.full((6, 6), 50.0)
    for extra, msg in ((("losses scs", "cn 70", "runon"), "needs losses greenampt"),
                       (("runon",), "needs losses greenampt"),
                       (("frozen solid",), "restricted, limited or unlimited"),
                       (("frozen limited",), "frozen_cap"),
                       (("snow_tempfile t.txt",), "snow_ddf"),
                       (("swe 10",), "snowmelt"),
                       (("losses scs", "cn 70", "scs_dry_h -1"), "scs_dry_h")):
        d = tempfile.mkdtemp()
        try:
            _write_series(os.path.join(d, "t.txt"), ((0.0, 0.0), (1.0, 1.0)))
            try:
                mfe.run_par(_deck(d, z, rain=RAIN, sim=600, extra=extra), backend="cpu")
            except mfe.EngineError as e:
                assert msg in str(e), (extra, e)
            else:
                raise AssertionError("ran with {}".format(extra))
        finally:
            shutil.rmtree(d, True)


def test_boann_losses_toml_new_keys_write_the_deck_words():
    from boann.hydro import tomldeck
    d = tempfile.mkdtemp()
    try:
        case = os.path.join(d, "case.toml")
        cases = (('method = "greenampt"\nks = 10.9\npsi = 110.1\ndtheta = 0.3\nrunon = true\n'
                  'recovery_hours = 2\nfrozen = "limited"\nfrozen_cap = 12\nfrozen_until = 5\n'
                  'snowmelt_file = "melt.txt"\nswe_file = "swe.asc"\n',
                  ("losses greenampt", "runon", "ga_recover_h 2", "frozen limited",
                   "frozen_cap 12", "frozen_until 5", "melt.txt", "swe.asc")),
                 ('method = "scs"\ncn = 70\ndry_hours = 6\nsnow_temp_file = "t.txt"\nddf = 3\n'
                  'tbase = 0.5\nswe = 40\nrunon = false\n',
                  ("losses scs", "cn 70", "scs_dry_h 6", "t.txt", "snow_ddf 3", "snow_tbase 0.5",
                   "swe 40")))
        for body, want in cases:
            with open(case, "w") as f:
                f.write('[domain]\ndem = "dem.asc"\n[time]\nsim_time = 3600\n'
                        '[sources]\nrain = "storm.rain"\n[losses]\n' + body)
            lines = tomldeck.read_case(case)[0]
            text = "\n".join("{} {}".format(k, "" if v is None else v) for k, v in lines)
            for word in want:
                assert word in text, (word, text)
            words = [k for k, _v in lines]
            if "runon = false" in body:
                assert "runon" not in words, text
            else:
                assert "snowmelt" in words and "swefile" in words, words
        assert "snow_tempfile" in words and "swe" in words, words
    finally:
        shutil.rmtree(d, True)


def test_boann_losses_runon_gpu_matches_cpu_build():
    """Apple GPU (float32) vs the CPU build: run-on with snowmelt on the open-edge slope, ACC,
    FV1 and NIT: lost volume within 0.1 % and peak depths within 5 mm."""
    need_metal()
    need_cpu_build()
    from test_boann_rain import _slope
    for name, run, extra in _engines():
        d = tempfile.mkdtemp(prefix="loss2_gpu_" + name + "_")
        try:
            ex = extra + ("losses greenampt", "runon", "snowmelt melt.txt") + GA_SANDY_LOAM
            out = {}
            for be in ("cpu", "metal"):
                f = os.path.join(d, be)
                p = _deck(f, _slope(), free="E", extra=ex)
                _write_series(os.path.join(f, "melt.txt"), ((5.0, 0.0), (5.0, 3.0)))
                out[be] = run(p, backend=be)
            sa, sb = out["cpu"], out["metal"]
            assert sb["backend"] == "metal", (name, sb["backend"])
            assert abs(sa["loss_m3"] - sb["loss_m3"]) < 1e-3 * sa["loss_m3"], (name, sa, sb)
            dmax = np.abs(_res(os.path.join(d, "cpu"), "max") - _res(os.path.join(d, "metal"),
                                                                     "max"))
            assert dmax.max() < 0.005, (name, dmax.max())
        finally:
            shutil.rmtree(d, True)
