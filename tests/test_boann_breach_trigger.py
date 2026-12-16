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
