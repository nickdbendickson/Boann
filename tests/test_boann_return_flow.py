"""Boann 13.3.0 return flow (losses.py: return_frac, return_k_h): the share of the soaked-in water
that comes back onto the grid through a linear store, on ACC, FV1 and NIT. Off unless the deck
asks; with it off a run writes the same files as before.

Checked on the CPU builds: the store's balance (what came back + what is left = the share of what
soaked in), the store's exact exponential drain after the rain, the closed-box volume and the mass
check, a two-burst storm whose flow between the bursts rises with return flow, the restart, and
the refusals."""
import math
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import losses, outputs
from common import need_cpu_build
from test_boann_losses import RAIN, _engines
from test_boann_rain import _deck, _slope

B, K_H = 0.4, 2.0
RET = ("return_frac {}".format(B), "return_k_h {}".format(K_H))


def test_boann_return_flow_store_balance_and_drain():
    """CN 70 under 36 mm in 1 h on a closed flat box. Whatever came back plus what is still in
    the store is B x what soaked in; after the rain the store drains as exp(-dt / K) exactly
    (two runs, 1.5 h and 4 h); the box holds the net rain plus the return; the mass check
    closes."""
    need_cpu_build()
    z = np.full((8, 10), 50.0)
    area = z.size * 100.0
    for name, run, extra in _engines():
        d = tempfile.mkdtemp(prefix="ret_box_" + name + "_")
        try:
            out = {}
            for sim in (5400, 14400):
                st = run(_deck(os.path.join(d, str(sim)), z, rain=RAIN, sim=sim,
                               extra=extra + ("losses scs", "cn 70") + RET), backend="cpu")
                out[sim] = st
                assert st["return_m3"] > 0.0, (name, st)
                tot = st["return_m3"] + st["soil_store_m3"]
                assert abs(tot - B * st["loss_m3"]) < 1e-6 * st["loss_m3"] + 1e-6, (name, st)
                assert abs(st["mass_error_m3"]) < 1e-4 * st["rain_gross_m3"], (name, st)
                assert abs(st["final_volume_m3"] - (st["rain_gross_m3"] - st["loss_m3"]
                                                    + st["return_m3"])) \
                    < 1e-4 * st["rain_gross_m3"], (name, st)
                assert st["losses"]["return_k_s"] == K_H * 3600.0
            s1, s2 = out[5400]["soil_store_m3"], out[14400]["soil_store_m3"]
            want = s1 * math.exp(-(14400 - 5400) / (K_H * 3600.0))
            assert abs(s2 - want) < 1e-5 * s1, (name, s1, s2, want)
            assert abs(out[5400]["loss_m3"] - out[14400]["loss_m3"]) < 1e-6 * area
        finally:
            shutil.rmtree(d, True)


def test_boann_return_flow_lifts_the_flow_between_two_bursts():
    """Two 1 h bursts of 30 mm/h, 3 h apart, on a sloping plane with a free east edge, CN 75.
    With return flow the outflow in the gap is higher, the total outflow is higher, and the
    extra outflow is no more than what came back."""
    need_cpu_build()
    rain = ((30.0, 0.0), (30.0, 0.9999), (0.0, 1.0), (0.0, 3.9999), (30.0, 4.0), (30.0, 4.9999),
            (0.0, 5.0), (0.0, 8.0))
    for name, run, extra in _engines():
        d = tempfile.mkdtemp(prefix="ret_two_" + name + "_")
        try:
            res = {}
            for tag, ex in (("off", ()), ("on", ("return_frac 0.5", "return_k_h 1.5"))):
                f = os.path.join(d, tag)
                st = run(_deck(f, _slope(), free="E", rain=rain, sim=8 * 3600,
                               extra=extra + ("losses scs", "cn 75") + ex), backend="cpu")
                m = outputs.read_mass(os.path.join(f, "results", "run.mass"))
                gap = (m[:, 0] > 2.5 * 3600) & (m[:, 0] < 3.9 * 3600)
                res[tag] = (st, float(m[gap, 8].mean()))
            (s0, q0), (s1, q1) = res["off"], res["on"]
            assert s1["return_m3"] > 0.0 and "return_m3" not in s0, name
            assert q1 > q0 * 1.2 + 1e-6, (name, q0, q1)
            more = s1["outflow_m3"] - s0["outflow_m3"]
            assert 0.0 < more <= s1["return_m3"] * 1.001, (name, more, s1["return_m3"])
            # (float32 FV1 on this plane: about 1e-4 of the rain without return flow too)
            assert abs(s1["mass_error_m3"]) < 5e-4 * s1["rain_gross_m3"], (name, s1)
        finally:
            shutil.rmtree(d, True)


def test_boann_return_flow_lands_on_deep_water_in_float32():
    """15.0.0: what comes back in a loss interval is a few micrometres, less than half the spacing of
    float32 numbers at 150 m, and every interval of it was rounded away and booked nowhere (at 70 m a
    tenth too much came back, or a quarter of it). It is owed to the cell until it lands."""
    need_cpu_build()
    from boann.hydro import engine_accq as eq
    from boann.hydro import engine_fv, engine_fvq, engine_nit
    from boann.hydro import engine_acc9 as e9
    from test_boann_acc9 import Case
    from test_boann_accq import MIXED
    from boann.hydro import qtmesh
    lev = {"levels": qtmesh.balance(MIXED)}
    ny, nx = (n * qtmesh.TILE for n in MIXED.shape)
    engines = [("acc", e9.run_par, {"backend": "cpu32"}, ""), ("accq", eq.run_par, dict(lev, backend="cpu32"), ""),
               ("nit", engine_nit.run_par, {"backend": "cpu", "precision": "f32"}, "subgrid 2\n"),
               ("fv1", engine_fv.run_par, {"backend": "cpu"}, ""),
               ("fvq", engine_fvq.run_par, dict(lev, backend="cpu"), "")]
    z = np.zeros((ny, nx))
    area = z.size * 90.0 ** 2
    for depth, mm, lossint in ((150.0, 1.0, 60), (70.0, 3.0, 10)):
        rises = []
        for name, run, kw, extra in [("float64", e9.run_par, {"backend": "cpu"}, "")] + engines:
            c = Case(z, dx=90.0, start=z + depth, n=0.03, sim=21600.0,
                     rain="c\n4 seconds\n{0} 0\n{0} 10800\n0 10800\n0 1e6\n".format(mm),
                     extra=extra + "losses greenampt\nga_ks 5\nga_psi 110\nga_dtheta 0.3\nreturn_frac 0.8\n"
                                   "return_k_h 48\nlossint {}\n".format(lossint))
            try:
                s = run(c.par, **kw)
            finally:
                c.close()
            rise = (s["final_volume_m3"] - s.get("initial_volume_m3", s.get("start_volume_m3"))) / area
            assert abs(s["return_m3"] / area - rise) < 1e-7, (name, depth, s["return_m3"] / area, rise)
            whole = (s["return_m3"] + s["soil_store_m3"]) / (0.8 * s["loss_m3"])
            assert abs(whole - 1.0) < 1e-6, (name, depth, whole)
            rises.append((name, rise))
        want = rises[0][1]
        assert 5e-5 < want < 1e-3, want
        for name, rise in rises[1:]:
            # half a spacing of float32 numbers is still owed; an interval of FV's starts at a step past it
            far = 0.5 * float(np.spacing(np.float32(depth))) + (0.1 if name in ("fv1", "fvq") else 1e-3) * want
            assert abs(rise - want) < far, (name, depth, rise, want)


def test_boann_return_flow_zero_writes_the_same_files():
    """return_frac 0 is off: the run writes the same depth, mass and infiltration files as a
    deck without the words."""
    need_cpu_build()
    for name, run, extra in _engines():
        d = tempfile.mkdtemp(prefix="ret_zero_" + name + "_")
        try:
            for tag, ex in (("a", ()), ("b", ("return_frac 0", "return_k_h 3"))):
                run(_deck(os.path.join(d, tag), _slope(), free="E", sim=2 * 3600,
                          extra=extra + ("losses scs", "cn 75") + ex), backend="cpu")
            for ext in ("max", "mass", "infil"):
                a = open(os.path.join(d, "a", "results", "run." + ext), "rb").read()
                b = open(os.path.join(d, "b", "results", "run." + ext), "rb").read()
                if ext == "mass":
                    a, b = a.splitlines()[1:], b.splitlines()[1:]
                assert a == b, (name, ext)
        finally:
            shutil.rmtree(d, True)


def test_boann_return_flow_restart_resumes_bit_for_bit():
    """Return flow resumed from a restart file writes the same files as the uninterrupted run
    (the store is in the restart file), ACC, FV1 and NIT."""
    need_cpu_build()
    from boann.hydro import cli
    from boann.hydro.cases import valley_deck
    from test_boann_rain import _compare, _write_rain
    tmp = tempfile.mkdtemp(prefix="boann_ret_restart_")
    try:
        for solver, ex in (("acc", ()), ("fv", ()), ("nit", ("subgrid 2",))):
            ex = list(ex) + ["rainfall run.rain", "losses scs", "cn 70", "lossint 90",
                             "return_frac 0.5", "return_k_h 0.5"]
            a = valley_deck(os.path.join(tmp, solver, "A"), sim_s=5400.0, extra=ex)
            b = valley_deck(os.path.join(tmp, solver, "B"), sim_s=5400.0,
                            extra=ex + ["restartint 2000"])
            for par in (a, b):
                _write_rain(os.path.join(os.path.dirname(par), "run.rain"),
                            ((30.0, 0.0), (30.0, 0.5), (0.0, 0.51), (0.0, 2.0)))
            cli.run(a, solver=solver, backend="cpu", quiet=True, products="none")
            cli.run(b, solver=solver, backend="cpu", quiet=True, products="none")
            ra = os.path.join(tmp, solver, "A", "results")
            rb = os.path.join(tmp, solver, "B", "results")
            assert not _compare(ra, rb), (solver, _compare(ra, rb))
            keep = os.path.join(tmp, solver, "ck.npz")
            shutil.copy(os.path.join(rb, "run.restart.npz"), keep)
            for n in os.listdir(rb):
                if n.startswith("run.max") or n == "run.infil":
                    os.remove(os.path.join(rb, n))
            cli.run(b, solver=solver, backend="cpu", quiet=True, products="none",
                    restart_from=keep)
            diff = _compare(ra, rb)
            assert not diff, (solver, "resumed run differs", diff)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_return_flow_refusals():
    """return_frac outside [0, 1], return_frac without return_k_h, return_k_h alone, and return
    flow with no losses method are refused with a message."""
    v = np.ones((3, 3), bool)
    for par, word in (({"losses": "scs", "cn": "70", "return_frac": "1.5", "return_k_h": "2"},
                       "[0, 1]"),
                      ({"losses": "scs", "cn": "70", "return_frac": "0.5"}, "return_k_h"),
                      ({"losses": "scs", "cn": "70", "return_k_h": "2"}, "return_frac"),
                      ({"return_frac": "0.5", "return_k_h": "2"}, "losses method")):
        try:
            losses.from_par(par, ".", v.shape, v)
        except losses.EngineError as e:
            assert word in str(e), (par, e)
        else:
            raise AssertionError("not refused: {}".format(par))


def test_boann_return_flow_alone_is_water_the_run_held():
    """16.0.0: 3 mm/h on dry ground that takes 5 all soak in, and half of it comes back: the only water there.
    The volume error was held against the rain left on the grid, 3e-13 m3, and correct runs warned of errors of
    up to 511288218 %."""
    need_cpu_build()
    import json
    from boann.hydro import cli
    from test_boann_acc9 import Case
    y, x = np.mgrid[0:14, 0:14].astype(float)
    c = Case(30.0 * (0.05 * np.abs(x - 7.0) + 0.02 * y), dx=30.0, n=0.03, sim=3600.0,
             rain="c\n2 seconds\n3 0\n3 1e6\n",
             extra="losses greenampt\nga_ks 5\nga_psi 50\nga_dtheta 0.2\nreturn_frac 0.5\nreturn_k_h 0.3\n")
    try:
        for solver in ("acc", "accq", "nit", "fv", "fv2", "fv2h", "dg2", "fvq"):
            s = cli.run(c.par, solver=solver, backend="cpu", quiet=True, products="none")
            assert s["return_m3"] > 100.0 and s["rain_m3"] < 1e-3, (solver, s["return_m3"], s["rain_m3"])
            with open(os.path.join(c.d, "res", "run_run.json"), encoding="utf-8") as f:
                r = json.load(f)
            assert not [w for w in r["warnings"] if "volume error" in w], (solver, r["warnings"])
            assert abs(r["mass_balance"]["error_pct"]) < 1e-4, (solver, r["mass_balance"])
    finally:
        c.close()


def test_boann_return_flow_gets_all_of_the_runs_time():
    """16.2.1: FV1, FV2 and fv2h run the first step past a loss interval's end, and the next interval
    starts where that step ended; the store drained for the planned interval only, so the time
    between was dropped (return flow 2 % low at the default lossint on this slope, 41 % low at
    lossint 5). The store drains for the time that passed: what comes back does not depend on
    lossint, and is ACC's (whose steps end on the interval)."""
    need_cpu_build()
    z = _slope(ny=20, nx=30)
    rain = ((30.0, 0.0), (30.0, 1.0), (0.0, 1.01), (0.0, 3.0))
    d = tempfile.mkdtemp(prefix="ret_time_")
    try:
        back = {}
        for name, run, extra in _engines():
            if name not in ("acc", "fv1", "fv2", "fv2h"):
                continue
            for lossint in (60, 5):
                st = run(_deck(os.path.join(d, "{}_{}".format(name, lossint)), z, free="E",
                               rain=rain, sim=3 * 3600,
                               extra=extra + ("losses scs", "cn 75", "lossint {}".format(lossint))
                               + RET), backend="cpu")
                back[name, lossint] = st["return_m3"]
                tot = st["return_m3"] + st["soil_store_m3"]
                assert abs(tot - B * st["loss_m3"]) < 1e-6 * st["loss_m3"] + 1e-6, (name, st)
        want = back["acc", 60]
        assert want > 400.0, back
        for key, got in back.items():
            assert abs(got - want) < 3e-3 * want, (key, got, want, back)
    finally:
        shutil.rmtree(d, True)
