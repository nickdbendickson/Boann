"""Boann 14.13.0: an in-terrain breach started by a water level held for a duration
(breach_trigger.py; trigger_level_m / trigger_duration_s in the breach file).

Gates, on the uniform FV1 and ACC and on the quadtree FV1 and ACC (test_boann_qt_breach's
ridge: a 1.5 m pool, surface 11.5 m, against a 12 m crest):
  * a trigger met at the first check (zero duration) is the fixed start_s breach, byte for byte;
  * a trigger never met leaves the bed as it was and says so (triggered_at_s None);
  * a duration holds the breach off to the first check that has stood that long, and the run is
    then the fixed breach started at that time (same final bed, peak depths within 1 cm);
  * a bad trigger is refused, and the rule itself resets when the level drops.
"""
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import breach_trigger as btr
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_fv as efv
from test_boann_accq import _need_cpu_build
from test_boann_qt_breach import _deck, _fine, _grid, _out, _ridge, _run

KINDS = ("fv", "acc", "fvq", "accq")


def _case(**k):
    z, h, cells, pool, spec, sim = _ridge()
    spec = dict(spec)
    spec.update(k)
    return z, h, cells, pool, spec, sim


def _go(kind, case):
    return _run(kind, case, _fine(case) if kind in ("fvq", "accq") else None)


def _trig(kind, stats):
    return stats["breach"] if kind in ("fv", "fvq") else stats["breach_trigger"]


def test_breach_trigger_rule_holds_and_resets():
    tr = btr.LevelTrigger(11.0, 6.0)
    seq = [(0, 10.0), (3, 11.2), (6, 11.4), (9, 10.9), (12, 11.0), (15, 11.3), (18, 11.6)]
    fired = [t for t, lv in seq if tr.observe(t, lv)]
    assert fired == [18], fired             # 3..6 broken at 9; 12, 15, 18 = 6 s held
    assert tr.stats()["triggered_at_s"] == 18 and tr.stats()["peak_checked_level_m"] == 11.6
    assert not tr.observe(21, 12.0)          # fires once
    assert btr.LevelTrigger.from_spec({"start_s": 0}) is None
    for bad in ({"trigger_duration_s": 5}, {"trigger_level_m": "high"},
                {"trigger_level_m": float("nan")}, {"trigger_level_m": 11, "trigger_duration_s": -1}):
        try:
            btr.LevelTrigger.from_spec(bad)
        except btr.TriggerError:
            continue
        raise AssertionError("accepted {}".format(bad))
    r, c = btr.watch_cells([0, 2], [0, 2], np.ones((3, 3), bool))
    assert sorted(zip(r.tolist(), c.tolist())) == [(0, 0), (0, 1), (1, 0), (1, 2), (2, 1), (2, 2)]
    assert btr.surface([0.0, 0.5], [12.0, 11.0]) == 11.5
    assert btr.surface([0.0], [12.0]) == -float("inf")


def test_breach_trigger_met_at_once_is_the_fixed_breach_bit_for_bit():
    """The crest cells are dry; the pool beside them stands at 11.5 m, so an 11 m trigger with no
    duration fires at start_s and every output file is the plain breach file's."""
    _need_cpu_build()
    for kind in KINDS:
        a, sa, _ = _go(kind, _case())
        b, sb, _ = _go(kind, _case(trigger_level_m=11.0))
        for k in (".max", ".mxe", ".bed", ".mass", ".pool"):
            if a.get(k) != b.get(k):
                raise AssertionError("{}: the {} files differ".format(kind, k))
        tr = _trig(kind, sb)
        if abs(tr["triggered_at_s"] - 1.1) > 1e-9 or abs(tr["peak_checked_level_m"] - 11.5) > 1e-3:
            raise AssertionError((kind, tr))


def test_breach_trigger_never_met_leaves_the_bed():
    _need_cpu_build()
    for kind in KINDS:
        z, h = _ridge()[:2]
        b, sb, _ = _go(kind, _case(trigger_level_m=11.8))
        tr = _trig(kind, sb)
        if tr["triggered_at_s"] is not None:
            raise AssertionError((kind, tr))
        if np.abs(_grid(b[".bed"]) - z).max() > 1e-3:
            raise AssertionError("{}: the bed moved".format(kind))
        if _grid(b[".max"])[1:-1, 9:-1].max() > 1e-6:
            raise AssertionError("{}: water crossed the ridge".format(kind))
        from boann.hydro import outputs as o
        w = [m for m in o.manifest_warnings(sb, 0.0, None) if "level trigger" in m]
        if len(w) != 1 or "NOT cut" not in w[0]:
            raise AssertionError("{}: run.json warnings do not flag the unfired trigger: {}"
                                 .format(kind, w))


def test_breach_trigger_warning_only_when_configured_and_unfired():
    from boann.hydro import outputs as o

    def warn(stats):
        return [m for m in o.manifest_warnings(stats, 0.0, None) if "level trigger" in m]
    base = {"trigger_level_m": 11.8, "trigger_duration_s": 60.0, "peak_checked_level_m": 11.5}
    for key in ("breach", "breach_trigger"):
        if len(warn({key: dict(base, triggered_at_s=None)})) != 1:
            raise AssertionError(key)
        if warn({key: dict(base, triggered_at_s=120.0)}):
            raise AssertionError("fired trigger warned: " + key)
    if warn({"breach": {"updates": 3}}) or warn({}):
        raise AssertionError("a fixed-start breach must not warn")
    nowet = warn({"breach": dict(base, triggered_at_s=None, peak_checked_level_m=None)})
    if len(nowet) != 1 or "no wet cell" not in nowet[0]:
        raise AssertionError(nowet)


def test_breach_trigger_duration_starts_the_breach_late():
    """11 m held for 9 s: checks at 1.1, 4.1, 7.1, 10.1 s -> starts at 10.1 s; the run is the
    breach file with start_s 10.1 (its steps also land on the three earlier checks)."""
    _need_cpu_build()
    for kind in KINDS:
        a, sa, _ = _go(kind, _case(start_s=10.1))
        b, sb, _ = _go(kind, _case(trigger_level_m=11.0, trigger_duration_s=9.0))
        tr = _trig(kind, sb)
        if abs(tr["triggered_at_s"] - 10.1) > 1e-9:
            raise AssertionError((kind, tr))
        if not np.array_equal(_grid(a[".bed"]), _grid(b[".bed"])):
            raise AssertionError("{}: final beds differ".format(kind))
        dmax = np.abs(_grid(a[".max"]) - _grid(b[".max"])).max()
        if dmax > 0.01:
            raise AssertionError("{}: peak depths differ by {:.4f} m".format(kind, dmax))
        early, _, _ = _go(kind, _case())         # the hold must show: 0.26 m (FV1), 0.63 m (ACC)
        if np.abs(_grid(early[".max"]) - _grid(b[".max"])).max() < 0.05:
            raise AssertionError("{}: the 9 s hold changed nothing".format(kind))


def test_breach_trigger_on_fv2_and_dg2_is_the_fixed_breach():
    """FV2 and DG2 go through the same TerrainBreach: a trigger met at once is the plain file."""
    _need_cpu_build()
    for order in (2, 3):
        got = []
        for case in (_case(), _case(trigger_level_m=11.0)):
            z, h, cells, pool, spec, sim = case
            d = tempfile.mkdtemp(prefix="brtrig_o{}_".format(order))
            try:
                par = _deck(d, z, h, cells, pool, spec, 20.0)
                st = efv.run_par(par, backend="cpu", order=order)
                got.append((_out(d), st["breach"].get("triggered_at_s")))
            finally:
                shutil.rmtree(d, ignore_errors=True)
        if got[0][0] != got[1][0] or got[1][1] != 1.1:
            raise AssertionError("order {}: {}".format(order, got[1][1]))


def test_breach_trigger_bad_values_are_refused_by_both_engine_families():
    _need_cpu_build()
    z, h, cells, pool, spec, sim = _ridge()
    for bad in ({"trigger_duration_s": 5.0}, {"trigger_level_m": "x"},
                {"trigger_level_m": 11.0, "trigger_duration_s": -2.0}):
        for run in (lambda p: efv.run_par(p, backend="cpu", order=1),
                    lambda p: e9.run_par(p, backend="cpu", log=lambda *a, **k: None)):
            d = tempfile.mkdtemp(prefix="brtrig_bad_")
            try:
                par = _deck(d, z, h, cells, pool, dict(spec, **bad), sim)
                try:
                    run(par)
                except Exception as e:      # EngineError / DeckError
                    if "trigger" not in str(e):
                        raise AssertionError("wrong refusal: {}".format(e))
                    continue
                raise AssertionError("accepted {}".format(json.dumps(bad)))
            finally:
                shutil.rmtree(d, ignore_errors=True)


def test_breach_trigger_first_met_at_sim_time_is_recorded_by_every_solver():
    """Checks at 3, 6, ..., 45 s and a 42 s hold: the rule is first met at the last check, the
    run's end. Every engine records it there (the FV family checks it after its last step, as
    the ACC engines' last bed update does)."""
    _need_cpu_build()
    for kind in KINDS:
        _b, sb, _ = _go(kind, _case(start_s=3.0, trigger_level_m=11.0, trigger_duration_s=42.0))
        tr = _trig(kind, sb)
        if tr["triggered_at_s"] is None or abs(tr["triggered_at_s"] - 45.0) > 1e-9:
            raise AssertionError((kind, tr))


def _rain_deck(folder, case, rain, melt=None, dx=10.0):
    """The breach deck without its pool file (the FV family refuses one with rain), rain on."""
    z, h, cells, pool, spec, sim = case
    par = _deck(folder, z, h, cells, pool, spec, sim, dx)
    p = os.path.join(folder, "run.breach.json")
    with open(os.path.join(folder, "run.rain"), "w", encoding="utf-8") as f:
        f.write("c\n2 hours\n{} 0\n{} 1\n".format(*np.broadcast_to(rain, 2)))
    with open(par, "a", encoding="utf-8") as f:
        f.write("rainfall run.rain\n")
        if melt is not None:
            f.write("snowmelt run.melt\n")
    with open(os.path.join(folder, "run.melt"), "w", encoding="utf-8") as f:
        f.write("c\n2 hours\n{0} 0\n{0} 1\n".format(melt or 0.0))
    return par, p


def _rain_run(kind, case, rain=5.0, melt=None):
    from boann.hydro import engine_accq as eaq
    from boann.hydro import engine_dg2 as dg2
    from boann.hydro import engine_fv2 as fv2
    from boann.hydro import engine_fv2h as fv2h
    from boann.hydro import engine_fvq as efq
    d = tempfile.mkdtemp(prefix="btr_rain_")
    try:
        par, spec = _rain_deck(d, case, rain, melt)
        if kind not in ("acc", "accq"):
            with open(spec, encoding="utf-8") as f:
                s = json.load(f)
            del s["pool_mask"]
            with open(spec, "w", encoding="utf-8") as f:
                json.dump(s, f)
        eng = {"fv": efv, "acc": e9, "fvq": efq, "accq": eaq, "fv2": fv2, "fv2h": fv2h, "dg2": dg2}[kind]
        kw = {"levels": _fine(case)} if kind in ("fvq", "accq") else {}
        st = eng.run_par(par, backend="cpu", log=lambda *_a, **_k: None, **kw)
        return _trig("fv" if kind in ("fv2", "fv2h", "dg2") else kind, st), _out(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)


RAIN_KINDS = KINDS + ("fv2", "fv2h", "dg2")


def test_breach_trigger_is_not_met_by_rain_on_a_dry_crest():
    """The pool stands 0.5 m under the 12 m crest while rain wets the crest and the 14 m walls
    beside it: a film there is no pool level (it fired at the first check until 14.16.1, and
    against a 12.5 m trigger from the wall cells). A trigger the pool does reach still fires."""
    _need_cpu_build()
    for kind in RAIN_KINDS:
        for level in (12.0, 12.5):
            tr, out = _rain_run(kind, _case(start_s=0.0, trigger_level_m=level))
            assert tr["triggered_at_s"] is None, (kind, level, tr)
            assert abs(tr["peak_checked_level_m"] - 11.5) < 0.05, (kind, level, tr)
            assert _grid(out[".bed"])[6, 8] == 12.0, (kind, level)
        tr, _o = _rain_run(kind, _case(start_s=0.0, trigger_level_m=11.4))
        assert tr["triggered_at_s"] == 0.0, (kind, tr)


def test_breach_trigger_is_met_by_overtopping_with_rain_on():
    """Pool 0.1 m over the crest: met at once with rain on, as without it."""
    _need_cpu_build()
    z, h, cells, pool, spec, sim = _case(start_s=0.0, trigger_level_m=12.0)
    h = np.where(h > 0, 2.1, h)
    for kind in RAIN_KINDS:
        tr, _o = _rain_run(kind, (z, h, cells, pool, spec, sim))
        assert tr["triggered_at_s"] == 0.0, (kind, tr)


def _level(z, h, cells, rain=0.0, dx=1.0):
    z, h = np.asarray(z, float), np.asarray(h, float)
    r, c = zip(*cells)
    w = btr.Watch(r, c, np.isfinite(z), dx, rain)
    return w.surface(h[w.rows, w.cols], z[w.rows, w.cols])


NONE = -float("inf")


def test_breach_trigger_with_rain_reads_standing_water_at_the_breach():
    # one section across a bank, columns: pool, face, crest (3 cells), face, ground
    z = np.array([[8.0, 11.0, 12.0, 12.0, 12.0, 10.0, 8.0]])
    crest = [(0, 3)]                                     # the middle of a wide crest is listed
    pool = np.full(z.shape, 0.02)
    pool[0, :2] = 3.5, 0.5
    assert _level(z, pool, crest) == NONE                         # pool at 11.5, rain on the crest
    assert abs(_level(z, pool, crest, rain=float("inf")) - 12.02) < 1e-9    # no rain: any wet cell
    assert abs(_level(z, pool, [(0, 2)]) - 11.5) < 1e-9           # the pool against the breach cell
    over = pool.copy()
    over[0, :5] = 4.2, 1.2, 0.18, 0.14, 0.1                       # overtopping: read on the crest
    assert abs(_level(z, over, crest) - 12.18) < 1e-9
    # a small body counts from 0.3 m deep, on the crest or on a higher neighbour, and not below it
    for bed in (12.0, 13.0):
        zz = np.where(np.arange(7) == 2, bed, z)
        for depth, level in ((0.29, NONE), (0.3, bed + 0.3)):
            h = np.where(np.arange(7) == 2, depth, 0.02) * np.ones(z.shape)
            assert abs(_level(zz, h, crest) - level) < 1e-9 or _level(zz, h, crest) == level
    # NoData beside the pool, breach cells to the grid's edge, dry ground
    edge = np.array([[np.nan, 8.0, 12.0]])
    assert _level(edge, [[0.0, 2.0, 0.01]], [(0, 2)]) == 10.0
    assert _level(z, np.zeros(z.shape), crest) == NONE


def test_breach_trigger_with_rain_reads_shallow_water_that_is_wide():
    def bank(river, crest, land, depth, over=0.01, film=0.01, dx=10.0, shore=8, ny=5, ends=0.0):
        """River side `shore` cells wide, a crest cell (`ends` higher at both ends), land side."""
        z = np.tile(np.r_[np.full(shore, river), crest, np.full(6, land)], (ny, 1))
        z[[0, -1], shore] += ends
        h = np.full(z.shape, film)
        h[:, :shore], h[:, shore] = depth, over
        return _level(z, h, [(r, shore) for r in range(ny)], dx=dx)
    for land in (8.0, 11.85):
        for ends in (0.0, 0.6):                 # neither the land side nor a higher end matters
            assert abs(bank(11.85, 12.0, land, 0.20, 0.05, ends=ends) - 12.05) < 1e-9 + ends
            assert abs(bank(11.85, 12.0, land, 0.14, ends=ends) - 11.99) < 1e-9
    assert abs(bank(9.0, 12.0, 8.0, 0.05) - 9.05) < 1e-9
    assert bank(9.0, 12.0, 8.0, 0.049) == NONE                    # a film
    # the same water over 40 m2 is a puddle; joined to 0.3 m of water it is the river
    assert bank(11.85, 12.0, 8.0, 0.20, 0.02, dx=1.0) == NONE
    z = np.array([[11.0] + [11.85] * 4 + [12.0, 8.0]])
    h = np.array([[1.05] + [0.2] * 4 + [0.02, 0.01]])
    assert abs(_level(z, h, [(0, 5)]) - 12.05) < 1e-9
    # five cells at least, however large they are
    assert bank(11.85, 12.0, 8.0, 0.2, 0.02, dx=30.0, shore=4, ny=1) == NONE
    assert abs(bank(11.85, 12.0, 8.0, 0.2, 0.02, dx=30.0, shore=5, ny=1) - 12.05) < 1e-9


def test_breach_trigger_with_rain_follows_a_wide_body_over_a_thin_sheet():
    def level(z, h, col):                       # the section over three rows, breach in the middle
        return _level(np.tile(z, (3, 1)), np.tile(h, (3, 1)), [(1, col)], dx=10.0)
    # a crest 120 m wide, listed on its land side, a sheet under 0.05 m over it
    z = np.array([[8.0] * 12 + [12.0] * 12 + [8.0] * 4])
    sheet = 0.045 - 0.003 * np.arange(12)
    h = np.r_[np.full(12, 4.05), sheet, np.full(4, 0.01)][None]
    assert abs(level(z, h, 23) - (12.0 + sheet[10])) < 1e-9
    h[0, :12] = 3.9                             # the pool under the crest: the sheet is rain
    assert level(z, h, 23) == NONE
    # the head never rises: a crest climbing by less than the film a cell is no ladder
    up = np.r_[np.full(12, 8.0), 11.99 + 0.015 * np.arange(8)][None]
    h = np.r_[np.full(12, 4.0), np.full(8, 0.02)][None]
    assert level(up, h, 18) == NONE
    # so is a small pool from 1 m deep, not a shallower one
    z = np.array([[11.0, 12.0, 12.0, 12.0, 12.0, 8.0]])
    for deep, want in ((1.04, 12.02), (0.99, NONE)):
        h = np.array([[deep, 0.03, 0.02, 0.02, 0.02, 0.01]])
        got = _level(np.where(z == 11.0, 12.04 - deep, z), h, [(0, 3)])
        assert got == want or abs(got - want) < 1e-9
    # a field pond 0.06 m deep over 1200 m2 by the crest's end: rain's film on the crest does not
    # join it to the breach, a sheet of 0.01 m does
    z = np.array([[12.1] * 4 + [12.0] * 6])
    for film, want in ((0.001, NONE), (0.009, NONE), (0.01, 12.01)):
        got = level(z, np.array([[0.06] * 4 + [film] * 6]), 8)
        assert got == want or abs(got - want) < 1e-9
    # a hollow beside the crest, 0.35 m deep and small, drains over it in a film: no pool
    z = np.array([[8.0] * 12 + [12.0, 12.0, 12.0, 11.85, 12.0]])
    h = np.r_[np.full(12, 1.0), 0.01, 0.01, 0.02, 0.35, 0.02][None]
    assert level(z, h, 13) == NONE


def test_breach_trigger_numbers_bodies_as_a_flood_fill_does():
    rng = np.random.default_rng(3)
    for _ in range(20):
        z = 11.0 + rng.choice([0.0, 0.1, 0.4], (14, 17), p=[0.6, 0.3, 0.1])
        h = np.where(rng.random(z.shape) < 0.62, 0.2 * rng.random(z.shape) + 0.05, 0.01)
        h[rng.random(z.shape) < 0.03] = 0.35
        w = btr.Watch([7], [8], np.ones(z.shape, bool), 9.0, 0.0)      # wide: 13 cells
        standing, wide = (a.reshape(z.shape) for a in w._bodies(h.ravel(), z.ravel()))
        some, eta, seen = h >= 0.05, z + h, np.zeros(z.shape, bool)
        for r, c in zip(*np.nonzero(some)):
            if seen[r, c]:
                continue
            body, todo = [], [(r, c)]
            seen[r, c] = True
            while todo:
                q = todo.pop()
                body.append(q)
                for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    p = (q[0] + a, q[1] + b)
                    if (0 <= p[0] < 14 and 0 <= p[1] < 17 and some[p] and not seen[p]
                            and eta[p] > z[q] and eta[q] > z[p]):
                        seen[p] = True
                        todo.append(p)
            for p in body:
                assert wide[p] == (len(body) >= 13)
                assert standing[p] == (len(body) >= 13 or max(h[q] for q in body) >= 0.3)
        assert w.wide == 13 and not standing[~some].any()


def test_breach_trigger_is_read_as_without_rain_until_rain_falls():
    inf = float("inf")
    assert btr.falls_from(None) == inf and btr.falls_from(([0, 9], [0, 0])) == inf
    assert btr.falls_from(([0, 9], [1, 0])) == -inf and btr.falls_from(([0, 5, 9], [0, 0, 1])) == 5
    w = btr.Watch([0], [1], np.ones((1, 3), bool), 1.0, 100.0)
    h, z = np.array([0.1, 0.0, 0.0]), np.array([10.0, 11.0, 9.0])
    assert abs(w.surface(h, z, 100.0) - 10.1) < 1e-9 and w.surface(h, z, 100.1) == -inf
    # ACC reads the start from the series its kernels add, rain and melt together
    d = tempfile.mkdtemp(prefix="btr_start_")
    try:
        par, _s = _rain_deck(d, _case(start_s=0.0, trigger_level_m=10.03), 0.0, 5.0)
        for rain, melt in (("0 0\n0 600\n5 600\n5 7200", "0 0\n0 7200"),
                           ("0 0\n0 7200", "0 0\n0 900\n5 900\n5 7200")):
            for name, rows in (("rain", rain), ("melt", melt)):
                with open(os.path.join(d, "run." + name), "w", encoding="utf-8") as f:
                    f.write("c\n{} seconds\n{}\n".format(rows.count("\n") + 1, rows))
            deck = e9.Deck(par)
            on = btr.falls_from((deck.rain.t, deck.rain.v))
            assert deck.breach.watch.rain == on and on <= 900.0
    finally:
        shutil.rmtree(d, ignore_errors=True)
    # whole runs: a rain or melt word with nothing falling leaves the reading as it was
    _need_cpu_build()
    z, h, cells, pool, spec, sim = _case(start_s=0.0, trigger_level_m=10.03)
    h = np.where(h > 0, 0.04, h)                    # a pool too shallow to count once it rains
    case = (z, h, cells, pool, spec, sim)
    for kind in ("acc", "accq", "fv", "fvq"):
        for rain, melt, met in ((0.0, None, True), (0.0, 0.0, True), (5.0, None, False),
                                (0.0, 5.0, False)):
            tr, _o = _rain_run(kind, case, rain, melt)
            assert (tr["triggered_at_s"] is not None) == met, (kind, rain, melt, tr)


def test_breach_trigger_with_rain_sees_a_low_bank_overtopped_whatever_the_crest_ends():
    """Ground 0.2 m under a 12 m crest whose listed ends climb to 12.6 m, the land side 4 m lower:
    the pool 0.05 m over the crest is met at once with rain on as without it, on every solver
    (rules that took the bank's height from the ground or crest around it missed this)."""
    _need_cpu_build()
    z, h, cells, pool, spec, sim = _case(start_s=0.0, trigger_level_m=12.0)
    z = z.copy()
    z[1:-1, 1:8], z[1:-1, 9:-1] = 11.8, 8.0
    z[[1, 2, 9, 10], 8] = 12.6, 12.2, 12.2, 12.6
    h = np.where(h > 0, 0.25, h)
    for kind in RAIN_KINDS:
        for mm_h in (0.0, 5.0):
            tr, _o = _rain_run(kind, (z, h, cells, pool, spec, sim), mm_h)
            assert tr["triggered_at_s"] == 0.0, (kind, mm_h, tr)


def test_breach_trigger_below_the_riverside_ground_fires():
    """A trigger set under the bed of the pool, the land side lower still, is met at once: with
    rain on or off a lower trigger never turns the breach off."""
    _need_cpu_build()
    z, h, cells, pool, spec, sim = _case(start_s=0.0, trigger_level_m=9.9)
    z = z.copy()
    z[1:-1, 9:-1] = 8.0
    for kind in RAIN_KINDS:
        for mm_h in (0.0, 5.0):
            tr, _o = _rain_run(kind, (z, h, cells, pool, spec, sim), mm_h)
            assert tr["triggered_at_s"] == 0.0, (kind, mm_h, tr)


def _pool_dam(folder, free, rain, sim, extra, start_s=3.0, update_s=10.0, dx=30.0, depth=20.0):
    """A deep pool `free` m under a dam crest at 20 m, with a plateau at 21 m that drains into it.
    Snapshots a minute, and a breach whose trigger is the crest, checked every update_s from start_s:
    two series of events that interleave."""
    ny, nx = 30, 31
    z = np.full((ny, nx), 21.0)
    z[10:20] = 20.0 - depth
    z[10:20, 20] = 20.0
    h = np.zeros_like(z)
    h[10:20, 1:20] = depth - free
    z[0] = z[-1] = 40.0
    z[:, 0] = z[:, -1] = 40.0
    h[z == 40.0] = 0.0
    cells = [[r, 20, (r - 12) * dx] for r in range(12, 18)]
    spec = dict(version=1, start_s=start_s, formation_s=600.0, invert_start_m=20.0,
                invert_final_m=19.0, bottom_width_final_m=20.0, side_slope_h=1.0,
                update_s=update_s, trigger_level_m=20.0, trigger_duration_s=0.0, cells=cells)
    par = _deck(folder, z, h, cells, np.zeros_like(h), spec, sim, dx)
    with open(os.path.join(folder, "run.rain"), "w", encoding="utf-8") as f:
        f.write("c\n2 hours\n{0} 0\n{0} 100\n".format(rain))
    with open(par, "a", encoding="utf-8") as f:
        f.write("rainfall run.rain\nsaveint 60\ninitial_tstep 10\n" + extra)
    return par, z


def _dam_run(kind, free, rain, sim, extra="", **k):
    from boann.hydro import engine_accq as eaq
    from boann.hydro import qtmesh
    d = tempfile.mkdtemp(prefix="btr_dam_")
    try:
        par, z = _pool_dam(d, free, rain, sim, extra, **k)
        kw = {"levels": np.zeros(qtmesh.tiles_of(*z.shape), int)} if kind == "accq" else {}
        st = (eaq if kind == "accq" else e9).run_par(par, backend="cpu",
                                                     log=lambda *_a, **_k: None, **kw)
        return st["breach_trigger"], (_grid(_out(d)[".max"]) + z)[10:20, 1:20].max()
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_breach_trigger_is_not_met_by_a_deep_pool_the_time_step_sets_ringing():
    """15.0.0: a 10 m pool 0.6 m under the crest, light rain, the trigger checked every 10 s from 3 s
    (or 20 s from 7 s) and a snapshot a minute. The pool rises 3 cm. Steps cut at those events pumped
    its short waves over the crest (fired at 993 s), and steps made equal up to the next one still did
    (9293 s): the dam was breached by a flood that never came."""
    _need_cpu_build()
    for kind in ("acc", "accq"):
        for start, every in ((3.0, 10.0), (7.0, 20.0)):
            tr, top = _dam_run(kind, 0.6, 5.0, 12000.0, start_s=start, update_s=every, dx=90.0,
                               depth=10.0)
            assert tr["triggered_at_s"] is None, (kind, start, tr)
            assert abs(tr["peak_checked_level_m"] - 19.4) < 0.1 and top < 19.5, (kind, tr, top)


def test_breach_trigger_is_met_when_a_deep_pool_really_overtops():
    """The same dam with the pool 0.1 m under the crest and 50 mm/h: the runoff lifts it over, and the
    breach starts when it does at cfl 0.3 (within two checks), not before the rain alone could fill it."""
    _need_cpu_build()
    want, _top = _dam_run("acc", 0.1, 50.0, 5400.0, "cfl 0.3\n")
    assert want["triggered_at_s"] is not None and want["triggered_at_s"] > 900.0, want
    for kind in ("acc", "accq"):
        tr, _top = _dam_run(kind, 0.1, 50.0, 5400.0)
        assert tr["triggered_at_s"] is not None, (kind, tr)
        assert abs(tr["triggered_at_s"] - want["triggered_at_s"]) <= 20.0, (kind, tr, want)


def test_breach_trigger_is_met_however_often_it_is_checked():
    """15.0.0: a 5.4 km reservoir, 10 m deep, whose water swings 0.4 m as the inflow lifts it: the crest
    is overtopped after 33 minutes (42 up to 17.1.7, whose waves ran as on 10 m of water). The breach
    starts then with a check every 1, 2 or 60 s. A held step whose half-way step came round again at each
    check damped the swing away, and the dam was never breached with a check every 1 or 2 s."""
    _need_cpu_build()
    from boann.hydro import engine_accq as eaq
    from boann.hydro import qtmesh
    dx, crest = 90.0, 20.8
    z = np.full((14, 66), 40.0)
    z[4:10, 1:65] = 10.0
    z[4:10, 61] = crest
    h = np.zeros_like(z)
    h[4:10, 1:61] = 10.0 + 0.4 * np.cos(2 * np.pi * (np.arange(60) + 0.5) / 20)
    cells = [[r, 61, (r - 5) * dx] for r in range(5, 9)]
    got = {}
    for kind, every, extra in (("acc", 60.0, "cfl 0.3\n"), ("acc", 60.0, ""), ("acc", 1.0, ""),
                               ("acc", 2.0, ""), ("acc", 2.0, "cfl 0.3\n"), ("accq", 2.0, "")):
        spec = dict(version=1, start_s=0.0, formation_s=600.0, invert_start_m=crest,
                    invert_final_m=crest - 1.0, bottom_width_final_m=20.0, side_slope_h=1.0,
                    update_s=every, trigger_level_m=crest, trigger_duration_s=0.0, cells=cells)
        d = tempfile.mkdtemp(prefix="btr_often_")
        try:
            par = _deck(d, z, h, cells, np.zeros_like(h), spec, 2700.0, dx)
            q = 600.0 / 3.6e6 * 60 * dx            # 0.6 m/h over the reservoir, at six cells
            with open(os.path.join(d, "run.bci"), "w", encoding="utf-8") as f:
                f.write("".join("P {:g} {:g} QVAR in\n".format(30.5 * dx, (13.5 - r) * dx)
                                for r in range(4, 10)))
            with open(os.path.join(d, "run.bdy"), "w", encoding="utf-8") as f:
                f.write("x\nin\n2 seconds\n{0:.9g} 0\n{0:.9g} 1e7\n".format(q))
            with open(par, "a", encoding="utf-8") as f:
                f.write("bcifile run.bci\nbdyfile run.bdy\ninitial_tstep 10\nfpfric 0.01\n" + extra)
            kw = {"levels": np.zeros(qtmesh.tiles_of(*z.shape), int)} if kind == "accq" else {}
            st = (eaq if kind == "accq" else e9).run_par(par, backend="cpu",
                                                         log=lambda *_a, **_k: None, **kw)
            got[kind, every, extra] = st["breach_trigger"]["triggered_at_s"]
        finally:
            shutil.rmtree(d, ignore_errors=True)
    for (kind, every, extra), t in got.items():
        assert t is not None and abs(t - 1968.0) <= 10.0 + (every if every > 2.0 else 0.0), got


def _reservoir_rain(backend):
    """12.5 mm/h on a closed reservoir 90 m deep: a trigger 0.02 m above it is met after 96 minutes."""
    from boann.hydro import engine_accq as eaq
    from boann.hydro import engine_fv as ef
    from boann.hydro import engine_fvq as efq
    from boann.hydro import qtmesh
    z, h = np.zeros((10, 10)), np.full((10, 10), 90.0)
    cells = [[5, 5, 0.0]]
    spec = dict(version=1, start_s=10.0, formation_s=600.0, invert_start_m=95.0, invert_final_m=94.0,
                bottom_width_final_m=30.0, side_slope_h=1.0, update_s=300.0, trigger_level_m=90.02,
                trigger_duration_s=0.0, cells=cells)
    runs = {"acc": e9.run_par, "accq": eaq.run_par, "fvq": efq.run_par,
            "fv": ef.run_par, "fv2": lambda p, **k: ef.run_par(p, order=2, **k),
            "fv2h": lambda p, **k: ef.run_par(p, order=2, one_stage=True, **k),
            "dg2": lambda p, **k: ef.run_par(p, order=3, **k)}
    for kind, run in runs.items():
        if kind[:2] in ("fv", "dg") and backend == "cpu32":
            continue                            # they compute in float32 on every backend
        d = tempfile.mkdtemp(prefix="btr_deep_")
        try:
            par = _deck(d, z, h, cells, np.ones_like(h), spec, 7200.0, 30.0)
            if kind[:2] in ("fv", "dg"):        # they take no pool mask in the rain
                with open(os.path.join(d, "run.breach.json"), "w", encoding="utf-8") as f:
                    json.dump(spec, f)
            with open(os.path.join(d, "run.rain"), "w", encoding="utf-8") as f:
                f.write("c\n2 seconds\n12.5 0\n12.5 1e7\n")
            with open(par, "a", encoding="utf-8") as f:
                f.write("rainfall run.rain\nfpfric 0.03\n")
            kw = {"levels": np.zeros(qtmesh.tiles_of(*z.shape), int)} if kind.endswith("q") else {}
            st = run(par, backend=backend, log=lambda *_a, **_k: None, **kw)
            rise = (st["final_volume_m3"] - st["initial_volume_m3"]) / (h.size * 900.0)
            assert abs(rise - 0.025) < 5e-5, (kind, backend, rise)
            tr = st.get("breach_trigger") or st["breach"]
            assert tr["triggered_at_s"] in (5710.0, 6010.0), (kind, backend, tr)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_breach_trigger_is_met_by_rain_on_a_deep_reservoir_in_float32():
    """15.0.0: in float32 ACC and its quadtree lost all rain on more than 64 m of water. A reservoir 90 m
    deep rose 0 m in 300 mm of it, and its breach never fired, with no warning of either. 16.0.0: the
    same in FV1, FV2, DG2 and the quadtree FV1."""
    _need_cpu_build()
    for backend in ("cpu", "cpu32"):
        _reservoir_rain(backend)


def test_breach_trigger_is_met_by_rain_on_a_deep_reservoir_through_opencl():
    """the same on a GPU's build"""
    from test_boann_acc9 import _need_opencl
    _need_cpu_build()
    _need_opencl()
    _reservoir_rain("opencl")


def test_breach_trigger_is_met_by_rain_on_a_deep_reservoir_on_metal():
    """the same on an Apple GPU"""
    from test_boann_acc9 import _need_metal
    _need_metal()
    _reservoir_rain("metal")


def test_breach_trigger_duration_is_met_a_rounding_before_its_end():
    """15.0.0: a check may land a rounding of the clock before its own time (engine_acc9.event_clock). The
    level has then stood for the duration all the same, not one bed update more."""
    tr = btr.LevelTrigger(5.0, 3600.0)
    t = 33.3333333333 * 3600.0
    assert not tr.observe(116400.0, 5.1)
    assert t - 116400.0 < 3600.0 - 1e-7 and tr.observe(t, 5.1) and tr.fired_at == t
    tr = btr.LevelTrigger(5.0, 3600.0)
    assert not tr.observe(116400.0, 5.1) and not tr.observe(119999.9, 5.1) and tr.observe(120000.0, 5.1)
