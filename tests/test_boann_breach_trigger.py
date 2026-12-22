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
        eng = {"fv": efv, "acc": e9, "fvq": efq, "accq": eaq, "fv2": fv2, "dg2": dg2}[kind]
        kw = {"levels": _fine(case)} if kind in ("fvq", "accq") else {}
        st = eng.run_par(par, backend="cpu", log=lambda *_a, **_k: None, **kw)
        return _trig("fv" if kind in ("fv2", "dg2") else kind, st), _out(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)


RAIN_KINDS = KINDS + ("fv2", "dg2")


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


def test_breach_trigger_with_rain_reads_water_joined_to_standing_water():
    none = -float("inf")
    # one section across a bank, columns: pool, face, crest (3 cells), face, ground
    z = np.array([[8.0, 11.0, 12.0, 12.0, 12.0, 10.0, 8.0]])
    crest = [(0, 3)]                                     # the middle of a wide crest is listed
    pool = np.full(z.shape, 0.02)
    pool[0, :2] = 3.5, 0.5
    assert _level(z, pool, crest) == none                         # pool at 11.5, rain on the crest
    assert abs(_level(z, pool, crest, rain=float("inf")) - 12.02) < 1e-9       # no rain: every wet cell
    over = pool.copy()
    over[0, :5] = 4.2, 1.2, 0.18, 0.14, 0.1                       # overtopping: read on the crest
    assert abs(_level(z, over, crest) - 12.18) < 1e-9
    # a crest that rises by less than the film from cell to cell is no ladder for the pool: its
    # head comes no higher than its own surface
    up = np.array([[8.0, 11.49, 11.505, 11.52, 11.535, 11.55, 11.565]])
    wet = np.full(up.shape, 0.02)
    wet[0, 0] = 3.5
    assert _level(up, wet, [(0, 5)]) == none
    # a stream above the crest on the abutment, two cells off, is not the pool
    side = np.array([[9.0, 9.0, 9.0], [11.0, 12.0, 11.0], [13.0, 13.0, 13.0], [13.5, 13.5, 13.5]])
    hs = np.full(side.shape, 0.01)
    hs[0], hs[3] = 1.0, 0.6
    assert _level(side, hs, [(1, 1)]) == 10.0
    hs[2] = 0.02                            # nor is a film on the higher neighbour
    assert _level(side, hs, [(1, 1)]) == 10.0
    hs[2] = 0.4                             # but 0.3 m on a neighbour counts at any height
    assert abs(_level(side, hs, [(1, 1)]) - 13.4) < 1e-9
    side[2], hs[2] = 14.0, 0.02             # a stream the higher neighbour is not above, either
    assert _level(side, hs, [(1, 1)]) == 10.0
    # deep water on the breach cells themselves
    assert abs(_level(z, [[3.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0]], crest) - 12.5) < 1e-9
    # NoData beside the pool, breach cells to the grid's edge, dry ground
    edge = np.array([[np.nan, 8.0, 12.0]])
    assert _level(edge, [[0.0, 2.0, 0.01]], [(0, 2)]) == 10.0
    assert _level(z, np.zeros(z.shape), crest) == none


def test_breach_trigger_with_rain_reads_shallow_water_beside_a_low_bank():
    none = -float("inf")

    def bank(river, crest, land, depth, over=0.01, film=0.01, dx=10.0, shore=8, ny=5):
        """River side `shore` cells wide, a crest cell, the land side."""
        z = np.tile(np.r_[np.full(shore, river), crest, np.full(6, land)], (ny, 1))
        h = np.full(z.shape, film)
        h[:, :shore], h[:, shore] = depth, over
        return _level(z, h, [(r, shore) for r in range(ny)], dx=dx)
    # the ground beside the bank is 0.15 m below the crest and the land side 4 m: overtopping counts
    assert abs(bank(11.85, 12.0, 8.0, 0.20, 0.05) - 12.05) < 1e-9
    assert abs(bank(11.85, 12.0, 8.0, 0.14) - 11.99) < 1e-9       # below the crest: its own level
    assert bank(11.85, 12.0, 8.0, 0.07) == none                   # under half the bank: a film
    assert abs(bank(11.6, 12.0, 11.6, 0.25) - 11.85) < 1e-9       # half of 0.4 m is enough
    assert bank(11.6, 12.0, 11.6, 0.15) == none
    assert bank(9.0, 12.0, 9.0, 0.25) == none                     # 0.3 m, not half of 3 m
    assert abs(bank(9.0, 12.0, 9.0, 0.35) - 9.35) < 1e-9
    assert bank(11.88, 12.0, 8.0, 0.045, film=0.045) == none      # 0.06 m: a film
    # the same water over 40 m2 is a rut of the crest; joined to 0.3 m of water it is the river
    assert bank(11.85, 12.0, 8.0, 0.20, 0.05, dx=1.0) == none
    z = np.array([[11.0] + [11.85] * 4 + [12.0, 8.0]])
    h = np.array([[1.05] + [0.2] * 4 + [0.05, 0.01]])
    assert abs(_level(z, h, [(0, 5)]) - 12.05) < 1e-9
    # a wide crest, listed on its land side: the overtopping sheet carries the pool's level
    z = np.array([[8.0] * 4 + [12.0] * 12 + [8.0] * 4])
    h = np.array([[4.1] * 4 + [0.1 - 0.005 * k for k in range(12)] + [0.02] * 4])
    assert abs(_level(z, h, [(0, 15)], dx=10.0) - 12.05) < 1e-9
    # patches in a random field are numbered as a flood fill numbers them
    rng = np.random.default_rng(3)
    for _ in range(20):
        z = np.full((14, 17), 11.0)
        z[7, 8] = 12.0
        h = np.where(rng.random(z.shape) < 0.55, 0.4 * (rng.random(z.shape) < 0.03) + 0.28, 0.01)
        z = np.where(z < 12.0, 11.5, z)
        w = btr.Watch([7], [8], np.ones(z.shape, bool), 9.0, 0.0)      # wide: 13 cells
        got = w._standing(h.ravel(), z.ravel()).reshape(z.shape)
        some = (h >= 0.3) | ((h >= 0.25) & (z < 12.0))      # the crest itself needs 0.3 m
        want, seen = np.zeros(z.shape, bool), np.zeros(z.shape, bool)
        for r, c in zip(*np.nonzero(some)):
            if seen[r, c]:
                continue
            patch, todo = [], [(r, c)]
            seen[r, c] = True
            while todo:
                a, b = todo.pop()
                patch.append((a, b))
                for p in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                    if 0 <= p[0] < 14 and 0 <= p[1] < 17 and some[p] and not seen[p]:
                        seen[p] = True
                        todo.append(p)
            if len(patch) >= 13 or max(h[p] for p in patch) >= 0.3:
                for p in patch:
                    want[p] = True
        assert w.wide == 13 and np.array_equal(got, want)


def test_breach_trigger_is_read_as_without_rain_until_rain_falls():
    inf = float("inf")
    assert btr.falls_from(None) == inf and btr.falls_from(([0, 9], [0, 0])) == inf
    assert btr.falls_from(([0, 9], [1, 0])) == -inf and btr.falls_from(([0, 5, 9], [0, 0, 1])) == 5
    w = btr.Watch([0], [1], np.ones((1, 3), bool), 1.0, 100.0)
    h, z = np.array([0.1, 0.0, 0.0]), np.array([10.0, 11.0, 9.0])
    assert abs(w.surface(h, z, 100.0) - 10.1) < 1e-9 and w.surface(h, z, 100.1) == -inf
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
