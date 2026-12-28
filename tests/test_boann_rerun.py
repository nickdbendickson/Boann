"""The same folder and the same command again, and the ways into a run beside `boann run` (Boann 14.19.1):
* an ensemble run twice took its members' own earlier results, or an inflow already scaled, for input;
* a TOML case's ensemble read the deck's paths from the wrong folder;
* an engine's run_par on a deck with a reservoirfile ran without the dam break;
* a resumed run took an earlier run's grids for its own, and did not notice that the depth snapshots
  from before the restart were gone or another run's;
* a reservoir case begun through reservoir.prepare could not be resumed with `boann run`;
* sampleint inf, or longer than the run, left the flood out of the arrival maps."""
import contextlib
import io
import json
import os
import shutil
import sys
import time
import types

import numpy as np

from boann.hydro import cli, deckwords, ensemble, outputs, reservoir, restart, roughness
from boann.hydro.cases import valley_deck
from boann.hydro.deckio import EngineError, read_par
from common import need_cpu_build, same_files
from test_boann_deck_edges import (SOLVERS, _deck, _grid_tailwater, _in_dir, _left, _run, _stops,
                                   _text)

TOML = """[domain]
dem = "{0}run.dem.asc"
roughness_file = "{0}run.n.asc"
start = "{0}run.start"
z_units = "metres"
xy_units = "metres"
crs = "{0}site.prj"
[time]
sim_time = 300.0
[sources]
bci = "{0}run.bci"
bdy = "{0}run.bdy"
[solver]
name = "acc"
"""


def _smaller(bdy, k=0.2):
    """The same hydrographs, k times as high."""
    with open(bdy) as f:
        rows = f.read().split("\n")
    for i, x in enumerate(rows):
        q = x.split()
        if i > 2 and len(q) == 2:
            rows[i] = "{!r} {}".format(float(q[0]) * k, q[1])
    with open(bdy, "w") as f:
        f.write("\n".join(rows))


def _peak(par):
    return float(np.nansum(outputs.read_grid(os.path.join(
        os.path.dirname(par), "results", "run.max"))[0]))


def _ens(case, out, *vary):
    js = ensemble.run(case, backend="cpu", quiet=True, out_dir=out, vary=vary)
    return js, [(read_par(m["case"]), _peak(m["case"])) for m in js["members"]]


def _cancelled(p, solver="acc", after=1, start=None, **kw):
    """Run p and stop it right after its restart file number `after`; returns that file."""
    save, path = restart.Checkpoints.save, []

    def stop(self, *a, **k):
        save(self, *a, **k)
        path[:] = [self.path]
        if self.written == after:
            raise KeyboardInterrupt
    restart.Checkpoints.save = stop
    try:
        (start or (lambda: _run(p, solver, **kw)))()
    except KeyboardInterrupt:
        return path[0]
    finally:
        restart.Checkpoints.save = save
    raise AssertionError("the run was not cancelled")


def _json(p):
    with open(os.path.join(os.path.dirname(p), "results", "run_run.json")) as f:
        return json.load(f)


def _said(p, solver="acc"):
    """What a run of p prints, line by line."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        cli.run(p, solver=solver, backend="cpu", products="none")
    return out.getvalue().split("\n")


def _names(js):
    return {os.path.basename(e["path"]) for e in js["outputs"]}


# -- ensemble ----------------------------------------------------------------------------------
def test_boann_rerun_the_same_ensemble_twice_gives_the_same_members():
    need_cpu_build()

    def go(d):
        p, out = _deck(os.path.join(d, "c")), os.path.join(d, "e")
        _run(p)                                 # the case's own snapshots, results/run-0001.wd ...
        first = None
        for _again in range(2):
            _js, got = _ens(p, out, "startfile=results/run-0001.wd,results/run-0002.wd")
            assert [os.path.normpath(g[0]["startfile"]) for g in got] == [
                os.path.join(d, "c", "results", n) for n in ("run-0001.wd", "run-0002.wd")]
            first = first or got
            assert got == first
        # an input named as the ensemble names its own scaled copy
        shutil.copy(os.path.join(d, "c", "run.bdy"), os.path.join(d, "c", "member.bdy"))
        peaks = [_ens(p, out, "bdyfile=member.bdy", "qscale=0.5")[1][0][1] for _k in range(2)]
        assert peaks[0] == peaks[1], peaks
        # only in the members' own results: the same stop the first time and the second
        os.remove(os.path.join(d, "c", "results", "run-0002.wd"))
        assert os.path.isfile(os.path.join(out, "m002_startfileresults_run-0002.wd", "results",
                                           "run-0002.wd"))
        _stops(lambda: _ens(p, out, "startfile=results/run-0001.wd,results/run-0002.wd"),
               ensemble.EnsembleError, "m002", "the ensemble writes itself", "results/run-0002.wd")
    _in_dir(go)


def test_boann_rerun_a_members_file_in_two_places_stops():
    def go(d):
        case, m = _deck(os.path.join(d, "c")), os.path.join(d, "e", "m")
        os.makedirs(m)
        mine, theirs = os.path.join(m, "run.bdy"), os.path.join(d, "c", "run.bdy")
        shutil.copy(theirs, mine)

        def write(**kw):
            return read_par(ensemble.write_member(case, dict(kw, name="m"), m))
        assert write(bdyfile="run.bdy")["bdyfile"] == mine          # the same file twice
        _smaller(mine)
        _stops(lambda: write(bdyfile="run.bdy"), ensemble.EnsembleError, mine, theirs, "member m")
        assert write(bdyfile=theirs)["bdyfile"] == theirs           # the full path says which
        assert write(nscale="2")["bdyfile"] == theirs               # the case's own line
        os.remove(theirs)
        assert write(bdyfile="run.bdy")["bdyfile"] == mine
        # two files of one text: the same input, unless the files they name beside each differ
        c = os.path.join(d, "c")

        def both(name, text, only=(m, c)):
            for k in only:
                with open(os.path.join(k, name), "w") as f:
                    f.write(text)
        for word, key in (("reservoirfile", "area"), ("breachfile", "pool_mask")):
            both("dam.json", '{"version": 1}')
            assert write(**{word: "dam.json"})[word] == os.path.join(m, "dam.json")
            both("dam.json", json.dumps({key: word + ".csv"}))
            both(word + ".csv", "300,0\n")
            assert write(**{word: "dam.json"})[word] == os.path.join(m, "dam.json")
            both(word + ".csv", "300,5\n", [c])
            _stops(lambda: write(**{word: "dam.json"}), ensemble.EnsembleError, "dam.json",
                   "the {} beside each differs".format(key))
            os.remove(os.path.join(m, word + ".csv"))
            _stops(lambda: write(**{word: "dam.json"}), ensemble.EnsembleError, "dam.json",
                   "the {} beside each differs".format(key))
        # a coordinate system's code or text is no file
        for crs in ("EPSG:32614", 'PROJCS["x",UNIT["metre",1]]'):
            with open(os.path.join(m, "EPSG:32614" if os.name != "nt" else "x"), "w") as f:
                f.write("no file of the user's")
            assert write(crs=crs)["crs"] == crs
    _in_dir(go)


def test_boann_rerun_a_toml_cases_ensemble_reads_the_files_the_case_names():
    need_cpu_build()
    prj = outputs.builtin_wkt(32614)

    def go(d):
        for k, (toml, inputs, out) in enumerate((
                ("case/case.toml", "case", "."),            # --out above the case
                ("case.toml", "in", "in"),                  # --out holds the inputs
                ("case.toml", ".", "ensemble"))):
            top = os.path.join(d, str(k))
            _deck(os.path.join(top, inputs), sim_s=300.0)
            with open(os.path.join(top, inputs, "site.prj"), "w") as f:
                f.write(prj)
            t = os.path.join(top, toml)
            with open(t, "w") as f:
                f.write(TOML.format("in/" if inputs == "in" else ""))
            if inputs == "in":                              # an older, smaller flood beside the case
                shutil.copy(os.path.join(top, "in", "run.bdy"), os.path.join(top, "run.bdy"))
                _smaller(os.path.join(top, "run.bdy"))
            js, got = _ens(t, os.path.join(top, out), "nscale=1,2")
            for par, _peak_sum in got:
                assert os.path.samefile(par["bdyfile"], os.path.join(top, inputs, "run.bdy")), par
            assert js["crs"]["epsg"] == 32614, (k, js["crs"])
            # a member's own value starts from the .toml's folder
            shutil.copy(os.path.join(top, inputs, "run.bdy"),
                        os.path.join(os.path.dirname(t), "own.bdy"))
            _js, got = _ens(t, os.path.join(top, out), "bdyfile=own.bdy")
            assert os.path.samefile(got[0][0]["bdyfile"],
                                    os.path.join(os.path.dirname(t), "own.bdy")), got[0][0]
    _in_dir(go)


# -- a reservoir and the engines ---------------------------------------------------------------
def _pool(d, lines=(), sim_s=1200.0, **more):
    """A pool whose breach pours onto the valley, its area table in a file; one pass."""
    p = _grid_tailwater(d, lines)
    q = os.path.join(d, "dam.json")
    with open(q) as f:
        spec = json.load(f)
    for k in ("tailwater", "tailwater_point", "passes", "tol"):
        spec.pop(k)
    with open(os.path.join(d, "area.csv"), "w") as f:
        f.write("".join("{},{}\n".format(*r) for r in spec["area"]))
    with open(q, "w") as f:
        json.dump(dict(spec, area="area.csv", **more), f)
    return p


def test_boann_rerun_no_engine_runs_a_reservoir_deck_without_its_dam_break():
    need_cpu_build()

    def go(d):
        for s in SOLVERS:
            f = os.path.join(d, s)
            p = _pool(f, ["subgrid 2"] if s in ("nit", "subfv") else [])
            run = cli.solver_module(s).run_par
            _stops(lambda: run(p, backend="cpu", log=None), EngineError, "reservoirfile", "dam.json",
                   "boann run", "reservoir.prepare")
            assert not os.path.exists(os.path.join(f, "results", "run.max")), s
            if s in ("acc", "fv", "nit"):
                derived, _summary = reservoir.prepare(p)
                a = run(derived, backend="cpu", log=None)["injected_m3"]
                b = _run(p, s)[0]["injected_m3"]
                assert a == b > 1000.0, (s, a, b)
    _in_dir(go)


def test_boann_rerun_the_reservoirs_files_are_in_run_json():
    need_cpu_build()

    def go(d):
        _st, js = _run(_pool(d))
        keys = [e["key"] for e in js["inputs"]]
        assert "reservoirfile" in keys and "reservoirfile area" in keys, keys
    _in_dir(go)


def test_boann_rerun_a_reservoir_run_changes_over_between_prepare_and_boann_run():
    need_cpu_build()

    def go(d):
        a = _pool(os.path.join(d, "a"))
        _run(a)
        b = _pool(os.path.join(d, "b"), ["restartint 1000"])
        res = os.path.join(d, "b", "results")
        acc = cli.solver_module("acc").run_par

        def derived(**kw):
            return acc(reservoir.prepare(b)[0], backend="cpu", log=None)

        def same():
            same_files(os.path.join(d, "a", "results"), res, skip=("_run.json", ".npz"))
        ck = _cancelled(b, start=derived)
        _st, js = _run(b, restart_from=ck)
        assert not js["warnings"], js["warnings"]
        same()
        restart.RESUME = _cancelled(b)
        try:
            derived()
        finally:
            restart.RESUME = None
        same()
        # another breach, or another table, is still another run
        with open(os.path.join(d, "b", "area.csv")) as f:
            was = f.read()
        ck = _cancelled(b, start=derived)
        with open(os.path.join(d, "b", "area.csv"), "w") as f:
            f.write(was.replace("60000", "90000"))
        _stops(lambda: _run(b, restart_from=ck), cli.CliError, "another reservoir outflow",
               "reservoir.prepare derived")
        ck2 = shutil.copy(_cancelled(b), os.path.join(d, "ck2.npz"))
        with open(os.path.join(d, "b", "area.csv"), "w") as f:
            f.write(was)
        restart.RESUME = ck2
        try:
            _stops(derived, restart.RestartError, "bdyfile", "has changed")
        finally:
            restart.RESUME = None
    _in_dir(go)


def test_boann_rerun_boanns_own_points_file_is_not_called_changed():
    need_cpu_build()

    def go(d):
        p = _grid_tailwater(d, ["restartint 1000", "pointfile pts.csv"])
        pts, dam = os.path.join(d, "pts.csv"), os.path.join(d, "dam.json")
        with open(pts, "w") as f:
            f.write("a,500100,5200240\n")
        with open(dam) as f:
            spec = json.load(f)
        spec["passes"] = 1
        with open(dam, "w") as f:
            json.dump(spec, f)
        ck = _cancelled(p, products="csv")
        with open(pts, "a") as f:
            f.write("b,500200,5200240\n")
        try:
            _run(p, products="csv", restart_from=ck)
        except cli.CliError as e:
            assert "pts.csv" in str(e) and ".reservoir.points" not in str(e), str(e)
        else:
            raise AssertionError("a changed pointfile was not noticed")
        # without a grid tailwater the points are the user's own file, and named
        p = _pool(d, ["restartint 1000", "pointfile pts.csv"])
        ck = _cancelled(p, products="csv")
        with open(pts, "a") as f:
            f.write("c,500300,5200240\n")
        _stops(lambda: _run(p, products="csv", restart_from=ck), cli.CliError, "pointfile", "pts.csv")
    _in_dir(go)


def test_boann_rerun_no_limiter_holds_for_every_pass():
    need_cpu_build()
    from boann.hydro import engine_dg2

    def go(d):
        p, real, seen = _grid_tailwater(d), engine_dg2.run_par, []

        def spy(*a, **k):
            seen.append(k.get("limiter"))
            return real(*a, **k)
        engine_dg2.run_par = spy
        try:
            _run(p, "dg2", limiter=False)
            assert len(seen) == 3 and set(seen) == {False}, seen
            seen[:] = []
            _run(p, "dg2")
            assert len(seen) == 3 and set(seen) == {None}, seen
        finally:
            engine_dg2.run_par = real
    _in_dir(go)


# -- a resumed run and the folder it goes on in ------------------------------------------------
def _flood(d, solver="acc", peak=120.0, lines=(), saveint=100):
    return valley_deck(d, ny=24, nx=36, sim_s=600.0, saveint=saveint, peak_cms=peak, extra=[
        "crs EPSG:26914", "z_units metres", "xy_units metres"] + list(lines) +
        (["subgrid 2"] if solver == "nit" else []))


def test_boann_rerun_a_resumed_run_names_an_earlier_runs_files():
    need_cpu_build()

    def go(d):
        old = ("run.coarse.max", "run.coarse.inittm", "run.ds.max", "run.infil", "run.bed",
               "run_coarse_peak_depth.tif", "run_infiltrated_depth.tif")
        nit = ["nitcoarse", "nitdownscale", "losses scs", "cn 80", "rainfall run.rain"]

        def small_flood():
            p = _flood(d, "nit", 60.0, nit, saveint=50)
            with open(os.path.join(d, "run.rain"), "w") as f:
                f.write("rain\n2 hours\n30 0\n30 1\n")
            _run(p, "nit", products="tif")
            shutil.copy(os.path.join(d, "results", "run.max"), os.path.join(d, "results", "run.bed"))

        def big_flood():
            return _flood(d, lines=["restartint 250"])

        def check(js, *more):
            w, = _left(js)
            for n in old + more:
                assert n in w, (n, w)
            for n in ("run.max", "run-0001.wd", "run-0006.wd", "run_peak_depth.tif", "run.mass"):
                assert n not in w, (n, w)
            assert not _names(js) & set(old), _names(js)
            assert {"run.max", "run_peak_depth.tif"} <= _names(js)
        # before the first session; the snapshots past this run's last are named too
        small_flood()
        p = big_flood()
        ck = shutil.copy(_cancelled(p, products="tif"), os.path.join(d, "ck.npz"))
        said = []
        cli.run(p, solver="acc", backend="cpu", products="tif", restart_from=ck, out=said.append)
        with open(os.path.join(d, "results", "run_run.json")) as f:
            js = json.load(f)
        check(js, "run-0007.wd to run-0012.wd (6 snapshots)")
        assert not [w for w in js["warnings"] if "before the restart" in w], js["warnings"]
        # the console's list leaves them out as well
        listed = [m for m in said if "warning" not in m]
        assert any("run.max" in m for m in listed) and not any(
            os.path.basename(m.split()[0]) in old for m in listed if m.split()), listed
        # and again from that run's own restart file, now that it has finished
        _st, js = _run(p, products="tif", restart_from=ck)
        check(js)
        # between the two sessions
        shutil.rmtree(os.path.join(d, "results"))
        ck = shutil.copy(_cancelled(big_flood(), products="tif"), ck)
        small_flood()
        _st, js = _run(big_flood(), products="tif", restart_from=ck)
        check(js)
        w, = [w for w in js["warnings"] if "before the restart" in w]
        assert "are not the ones this run wrote" in w and "run-0001.wd to run-0003.wd" in w, w
    _in_dir(go)


def test_boann_rerun_a_resumed_run_knows_its_own_files():
    """No warning on what the run's own sessions left: cancelled, finished, with fewer products, moved."""
    need_cpu_build()

    def go(d):
        for s in ("acc", "fv", "nit"):
            p = _flood(os.path.join(d, s), s, lines=["restartint 250"])
            for want in ("none", "tif,csv", "all"):
                ck = _cancelled(p, s, products="nc")
                _st, js = _run(p, s, products=want, restart_from=ck)
                assert not js["warnings"], (s, want, js["warnings"])
            # finished with every product, then resumed with none, twice: still the same run's
            full = _names(js)
            for _again in range(2):
                _st, js = _run(p, s, restart_from=ck)
                assert not js["warnings"] and _names(js) == full, (s, js["warnings"])
            new = os.path.join(d, s + "_moved")
            shutil.copytree(os.path.join(d, s), new)
            p = os.path.join(new, os.path.basename(p))
            _st, js = _run(p, s, restart_from=os.path.join(new, "results", os.path.basename(ck)))
            assert not js["warnings"] and _names(js) == full, (s, js["warnings"])
            # one of them no longer as the run wrote it
            with open(os.path.join(new, "results", "run_peak_depth.tif"), "ab") as f:
                f.write(b"x")
            _st, js = _run(p, s, restart_from=os.path.join(new, "results", os.path.basename(ck)))
            w, = _left(js)
            assert "(run_peak_depth.tif)" in w, w
    _in_dir(go)


def test_boann_rerun_a_later_resume_still_says_what_its_products_miss():
    """Sessions of one run: without samples, all products from the restart on, then none again."""
    need_cpu_build()

    def go(d):
        for s in ("acc", "fv", "nit"):
            f = os.path.join(d, s)
            p = _flood(f, s, lines=["restartint 250", "pointfile pts.csv"])
            with open(os.path.join(f, "pts.csv"), "w") as g:
                g.write("a,500100,5200240\n")
            ck = shutil.copy(_cancelled(p, s, start=lambda: cli.solver_module(s).run_par(
                p, backend="cpu", log=None)), os.path.join(f, "ck.npz"))

            def late(js):
                return {os.path.basename(e["path"]): e["begins_s"] for e in js["outputs"]
                        if "begins_s" in e}

            def says(js):
                return [w for w in js["warnings"] if "hold no samples from before" in w]
            _st, js = _run(p, s, products="all", restart_from=ck)
            want = late(js)
            assert {"run_arrival_0.3m.tif", "run_duration_0.3m.tif", "run_points.csv",
                    "run_results.nc"} <= set(want), (s, want)
            assert "run_peak_depth.tif" not in want and min(want.values()) >= 250.0, (s, want)
            assert len(js["warnings"]) == 2 and not says(js), (s, js["warnings"])   # tracker.py's
            for _again in range(2):
                _st, js = _run(p, s, restart_from=ck)
                w, = says(js)
                assert js["warnings"] == [w] and late(js) == want, (s, js["warnings"])
                assert "{:g} s".format(want["run_results.nc"]) in w, (s, w)
                assert all(n in w for n in want) and "run_peak_depth.tif" not in w, (s, w)
            # those it writes itself are named once, by its own warning
            _st, js = _run(p, s, products="tif,csv", restart_from=ck)
            w, = says(js)
            assert "(run_results.nc)" in w and len(js["warnings"]) == 2, (s, js["warnings"])
            assert late(js) == want, (s, late(js))
            # a run from the start makes whole ones
            _st, js = _run(p, s, products="all")
            assert not js["warnings"] and not late(js), (s, js["warnings"])
            _st, js = _run(p, s, restart_from=ck)
            assert not js["warnings"] and not late(js), (s, js["warnings"])
    _in_dir(go)


def test_boann_rerun_products_under_another_crs_are_not_this_results():
    need_cpu_build()

    def go(d):
        p = _deck(d, ["restartint 250"], drop=("crs",))
        prj = os.path.join(d, "run.dem.prj")

        def crs(epsg):
            with open(prj, "w") as f:
                f.write(outputs.builtin_wkt(epsg))
        crs(32614)
        ck = shutil.copy(_cancelled(p, products="tif,csv"), os.path.join(d, "ck.npz"))
        _run(p, products="tif,csv", restart_from=ck)
        crs(32615)
        _st, js = _run(p, restart_from=ck)
        w, = _left(js)
        assert js["crs"]["epsg"] == 32615 and "run_peak_depth.tif" in w and ".csv" not in w, w
        assert not [n for n in _names(js) if n.endswith(".tif")] and "run_mass.csv" in _names(js)
        # the GeoTIFFs' own warning stays with them
        with open(prj, "w") as f:
            f.write(outputs.builtin_wkt(32614).replace("32614", "102003").replace("EPSG", "ESRI"))
        _st, js = _run(p, products="tif", restart_from=ck)
        _st, again = _run(p, restart_from=ck)
        said = [[w for w in x["warnings"] if "GeoKey" in w] for x in (js, again)]
        assert len(said[0]) == 1 and said[0] == said[1], said
    _in_dir(go)


def test_boann_rerun_an_unfinished_netcdf_is_known_by_its_frames():
    need_cpu_build()

    def go(d):
        def flood(peak=120.0):
            return _flood(d, peak=peak, lines=["restartint 250"])
        p, nc = flood(), os.path.join(d, "results", "run_results.nc")
        ck = shutil.copy(_cancelled(p, products="nc"), os.path.join(d, "ck.npz"))
        own = shutil.copy(nc, os.path.join(d, "own.nc"))
        _st, js = _run(p, products="tif", restart_from=ck)
        assert os.path.isfile(nc) and not js["warnings"], js["warnings"]
        # cancelled again, by a session without the NetCDF
        ck2 = shutil.copy(_cancelled(p, products="tif", restart_from=ck), os.path.join(d, "ck2.npz"))
        _st, js = _run(p, products="tif", restart_from=ck2)
        assert not js["warnings"], js["warnings"]
        # another flood's: finished without a frame (accq), finished with some, and not finished
        for start in (lambda p: _run(p, "accq", products="nc"), lambda p: _run(p, products="nc"),
                      lambda p: _cancelled(p, products="nc")):
            start(flood(60.0))
            _st, js = _run(flood(), products="tif", restart_from=ck)
            w, = _left(js)
            assert "run_results.nc" in w and "run_results.nc" not in _names(js), w
        shutil.copy(own, nc)
        _st, js = _run(p, products="tif", restart_from=ck)
        assert not [w for w in js["warnings"] if "run_results.nc" in w], js["warnings"]
        # a run that never had one has none of its own
        ck3 = _cancelled(p, products="tif")
        _st, js = _run(p, products="tif", restart_from=ck3)
        w, = _left(js)
        assert "run_results.nc" in w, w
    _in_dir(go)


def test_boann_rerun_a_plugins_resume_calls_only_engine_grids_old():
    """Boann cannot tell a plugin's own earlier session from another run, but for the grids."""
    def go(d):
        p, res = _deck(d, ["restartfile state.bin"]), os.path.join(d, "results")
        os.makedirs(res)
        for n in ("run.max", "run-0001.wd", "run_peak_depth.tif"):
            with open(os.path.join(res, n), "w") as f:
                f.write("x")
            os.utime(os.path.join(res, n), (1e9, 1e9))
        mod = types.ModuleType("boann_rerun_plugin")
        mod.run_par = lambda *a, **k: {"mass_error_m3": 0.0}
        sys.modules[mod.__name__] = mod
        was = os.environ.get("DAMSAFETY_EXTERNAL_SOLVER")
        os.environ["DAMSAFETY_EXTERNAL_SOLVER"] = mod.__name__
        try:
            _st, js = _run(p, "external")
        finally:
            sys.modules.pop(mod.__name__)
            if was is None:
                del os.environ["DAMSAFETY_EXTERNAL_SOLVER"]
            else:
                os.environ["DAMSAFETY_EXTERNAL_SOLVER"] = was
        w, = _left(js)
        assert "(run.max)" in w, w
    _in_dir(go)


def test_boann_rerun_a_resume_misses_the_snapshots_before_it():
    need_cpu_build()

    def go(d):
        for s in ("acc", "fv", "fv2", "fv2h", "dg2", "nit"):
            f = os.path.join(d, s)
            p, res = _flood(f, s, lines=["restartint 250"]), os.path.join(f, "results")
            ck = shutil.copy(_cancelled(p, s), os.path.join(f, "ck.npz"))
            os.remove(os.path.join(res, "run-0001.wd"))
            shutil.copy(os.path.join(res, "run-0000.wd"), os.path.join(res, "run-0002.wd"))
            st, js = _run(p, s, restart_from=ck)
            assert len(st["snapshot_warnings"]) == 2, (s, st["snapshot_warnings"])
            gone, other = st["snapshot_warnings"]
            assert "not in the results folder any more: run-0001.wd." in gone, (s, gone)
            assert "not the ones this run wrote: run-0002.wd." in other, (s, other)
            assert gone in js["warnings"] and other in js["warnings"], (s, js["warnings"])
            assert not _left(js), (s, js["warnings"])
            # a later session of the same run still knows what they were
            ck = _cancelled(p, s, restart_from=ck)
            st, _js = _run(p, s, restart_from=ck)
            assert len(st["snapshot_warnings"]) == 2, (s, st["snapshot_warnings"])
    _in_dir(go)


def test_boann_rerun_snapshots_are_named_by_their_numbers():
    r = outputs.snapshot_ranges
    assert r(["run-0003.wd", "run-0001.wd", "run-0000.wd"]) == (
        "run-0000.wd to run-0001.wd (2 snapshots), run-0003.wd")
    assert r(["run-10000.wd", "run-9999.wd"]) == "run-9999.wd to run-10000.wd (2 snapshots)"
    assert r(["a-1-0004.wd"]) == "a-1-0004.wd"


def test_boann_rerun_a_clock_of_whole_seconds_calls_no_file_old():
    """There a file written again within the second looks as it was."""
    def go(d):
        root, now = os.path.join(d, "run"), int(time.time())
        for n, t in (("run.max", now), ("run.mxe", now - 60)):
            with open(os.path.join(d, n), "w") as f:
                f.write("x")
            os.utime(os.path.join(d, n), (t, t))
        assert set(outputs.run_files(root)) == {"run.mxe"}, outputs.run_files(root)
    _in_dir(go)


# -- the sampled maps --------------------------------------------------------------------------
def test_boann_rerun_a_sampleint_longer_than_the_run_is_the_default():
    need_cpu_build()

    def go(d):
        def maps(k, lines, s, sim=600.0):
            f = os.path.join(d, s, k)
            _st, js = _run(_deck(f, lines, solver=s, sim_s=sim), s, products="tif,nc")
            with open(os.path.join(f, "results", "run_arrival_0.3m.tif"), "rb") as g:
                size = os.path.getsize(os.path.join(f, "results", "run_results.nc"))
                return g.read(), js["sampling"], size, js["warnings"]
        for s in ("acc", "fv"):
            want = maps("a", ["saveint 0"], s)
            assert not want[3] and want[1]["samples"] > 5, want[1:]
            for k, v in enumerate(("inf", "1e9", "601")):
                got = maps("b" + str(k), ["saveint 0", "sampleint " + v, "ncint " + v], s)
                assert got[:3] == want[:3], (s, v, got[1:])
                w, = got[3]
                assert "longer than the run" in w and "sampleint ({} s)".format(v) in w, w
            assert not maps("c", ["saveint 0", "sampleint 600", "ncint 600"], s)[3]
            # the frames' default is saveint, for 0 too
            size = [maps("e" + n, ["ncint " + n] if n else [], s)[2] for n in ("0", "", "300", "100")]
            assert size[0] == size[1] == size[2] < size[3], (s, size)
            # the default itself is longer than a run of half a minute
            _a, sampling, _n, w = maps("d", ["saveint 0"], s, sim=30.0)
            assert sampling["samples"] > 2, sampling           # one, at t = 0, before
            # fv rightly says that 10 s steps read the flood's first 30 s low
            assert not [x for x in w if s == "acc" or "initial_tstep" not in x], w
        for w in ("saveint", "massint", "restartint"):      # there inf asks for something
            assert not deckwords.unread({"sim_time": "600", w: "inf"}), w
    _in_dir(go)


# -- faults the review of 14.19.1 found ----------------------------------------------------------
def test_boann_rerun_a_flood_between_two_mass_rows_is_no_volume_error():
    """The log holds the inflow at a row's instant: with one row after the flood, a rounding error
    was a billion per cent of no water. The engine's own count of the water is the measure."""
    need_cpu_build()

    def go(d):
        for s in ("fv", "fvq", "subfv", "dg2", "acc"):
            p = _deck(d, ["massint 0", "saveint 0"], solver=s, sim_s=900.0)
            with open(os.path.join(d, "run.bdy")) as f:
                name = [ln.split()[0] for ln in f.read().split("\n")[1:] if ln.strip()][0]
            with open(os.path.join(d, "run.bdy"), "w") as f:
                f.write("a short flood\n{}\n4 seconds\n0 0\n60 60\n0 120\n0 900\n".format(name))
            st, js = _run(p, s, products="csv")
            assert st["injected_m3"] > 0.0, s
            mb = js["mass_balance"]
            assert abs(mb["cumulative_error_pct_mass_log"] - mb["error_pct"]) < 0.05, (s, mb)
            assert not [w for w in js["warnings"] if "over 1%" in w], (s, js["warnings"])
            with open(os.path.join(d, "results", "run_mass.csv")) as f:
                last = float(f.read().split()[-1].split(",")[-1])
            assert abs(last - mb["cumulative_error_pct_mass_log"]) < 1e-4, (s, last)
    _in_dir(go)
    # a peak on a row, taken for its whole interval, hides no error; nor do errors of a flume that
    # the log rounds to nothing; and every row is a share of the same water
    m = np.zeros((2, 12))
    m[:, 0], m[0, [5, 6, 10]], m[1, 10] = (300.0, 600.0), (100.0, 50.0, -50.0), -50.0
    assert list(outputs._mass_series(m, 0.0, (-100.0, 1000.0))["pct"]) == [-5.0, -10.0]
    m[:, 10] = 0.0
    assert outputs._mass_series(m, 0.0, (-0.0012, 0.0016))["pct"][-1] < -70.0
    # a log of an external solver is all there is: what a passing gain of false water makes of it
    m = np.zeros((3, 12))
    m[:, 0], m[:, 5], m[:, 10] = (1, 2, 3), (100.0, 1100.0, 105.0), (0.0, 1000.0, -995.0)
    assert abs(outputs._mass_series(m, 100.0)["pct"][-1] - 5.0) < 1e-9


def test_boann_rerun_water_drained_at_a_point_level_is_outflow():
    """Booked as less inflow, it left a long run next to no water to measure its error against: a
    72 h run on a GPU warned of -1.7 % for 0.3 m3 in 20 million."""
    need_cpu_build()

    def go(d):
        for s in ("acc", "accq", "nit"):
            p = _deck(d, ["saveint 0", "massint 200"], solver=s, sim_s=1200.0)
            before, _js = _run(p, s)
            with open(os.path.join(d, "run.dem.asc")) as f:
                h = dict(ln.split()[:2] for ln in [next(f) for _k in range(6)])
            x, y, dx = float(h["xllcorner"]), float(h["yllcorner"]), float(h["cellsize"])
            z = outputs.read_grid(os.path.join(d, "run.dem.asc"))[0]
            row = int(np.argmin(z[:, 6]))
            with open(os.path.join(d, "run.bci"), "a") as f:
                f.write("\nP {} {} HFIX {}\n".format(
                    x + 6.5 * dx, y + (z.shape[0] - row - 0.5) * dx, float(z[row, 6]) - 5.0))
            st, _js = _run(p, s)
            assert st["outflow_m3"] > 0.05 * st["injected_m3"], (s, st["outflow_m3"])
            assert abs(st["injected_m3"] - before["injected_m3"]) < 1e-6 * st["injected_m3"], s
            assert abs(st["mass_error_m3"]) < 1e-6 * st["injected_m3"], (s, st["mass_error_m3"])
            log = outputs._mass_series(outputs.read_mass(os.path.join(d, "results", "run.mass")))
            assert abs(log["vout"][-1] / st["outflow_m3"] - 1.0) < 0.2, (s, log["vout"][-1])
            if s != "nit":                      # of two lines on a cell the last holds: no other water
                with open(os.path.join(d, "run.bci")) as f:
                    rows = f.read().rstrip("\n").split("\n")
                q = rows[-1].split()
                rows.insert(-1, " ".join(q[:-1] + [repr(float(q[-1]) + 7.0)]))
                with open(os.path.join(d, "run.bci"), "w") as f:
                    f.write("\n".join(rows) + "\n")
                two, _js = _run(p, s)
                for k in ("injected_m3", "outflow_m3", "final_volume_m3"):
                    assert abs(two[k] - st[k]) < 1e-9 * st["injected_m3"], (s, k, two[k], st[k])
        p = _deck(d, ["saveint 0", "massint 20"], solver="subfv", sim_s=1200.0)
        st, _js = _run(p, "subfv")
        log = outputs._mass_series(outputs.read_mass(os.path.join(d, "results", "run.mass")))
        assert st["outflow_m3"] > 0.0
        assert abs(log["vout"][-1] / st["outflow_m3"] - 1.0) < 1e-3, log["vout"][-1]
    _in_dir(go)


def test_boann_rerun_nscale_scales_the_curves_of_n_with_depth():
    def go(d):
        case = _deck(os.path.join(d, "c"), ["ndepth 0.1 0.10 1.0 0.04", "nclassfile cls.asc",
                                            "ndepthfile tab.txt"])
        shutil.copy(os.path.join(d, "c", "run.dem.asc"), os.path.join(d, "c", "cls.asc"))
        with open(os.path.join(d, "c", "tab.txt"), "w") as f:
            f.write("class y1 n1 y2 n2\n3, 0.1, 0.2, 1.0, 0.05   # wood\n1 0.2 0.08 2.0 0.03\n")
        out = os.path.join(d, "m")
        par = read_par(ensemble.write_member(case, {"name": "m", "nscale": "2"}, out))
        assert [float(v) for v in par["ndepth"].split()] == [0.1, 0.2, 1.0, 0.08]
        assert roughness.read_table(par["ndepthfile"]) == {1: (0.2, 0.16, 2.0, 0.06),
                                                           3: (0.1, 0.4, 1.0, 0.1)}
        par = read_par(ensemble.write_member(case, {"name": "m"}, out))
        assert par["ndepthfile"] == os.path.join(d, "c", "tab.txt")
        # an n of 1 or more, which no run takes, stops before the first member runs
        real, ran = cli.run, []
        cli.run = lambda *a, **k: ran.append(1)
        try:
            _stops(lambda: ensemble.run(case, vary=("nscale=1,6",), quiet=True, out_dir=out),
                   ensemble.EnsembleError, "m002_nscale6", "class 3", "from 0.2 to 1.2")
        finally:
            cli.run = real
        assert not ran
    _in_dir(go)


def test_boann_rerun_the_ensemble_says_what_its_members_warn_of():
    said = [("a", ["a series was read 2.1% off", "x"]), ("b", []),
            ("c", ["a series was read -30% off"])]
    assert ensemble._in_common(said) == [
        "2 of 3 members warn (a, c). Member c: a series was read -30% off",
        "1 of 3 members warn (a). Member a: x"]
    need_cpu_build()

    def go(d):
        p = _deck(os.path.join(d, "c"), ["rainfall r.rain", "initial_tstep 60"], drop=["startfile"])
        with open(os.path.join(d, "c", "r.rain"), "w") as f:
            f.write("rain\n6 seconds\n0 0\n0 70\n300 72\n300 80\n0 82\n0 600\n")
        js = ensemble.run(p, solver="fv", backend="cpu", quiet=True, out_dir=os.path.join(d, "e"),
                          vary=("nscale=0.9,1.1",))
        assert all(m["warnings"] for m in js["members"]), js["members"]
        assert [w for w in js["warnings"] if w.startswith("2 of 2 members warn (")], js["warnings"]
        js = ensemble.run(_deck(os.path.join(d, "c")), backend="cpu", quiet=True,
                          out_dir=os.path.join(d, "e2"), vary=("nscale=0.9,1.1",))
        assert not [w for w in js["warnings"] if "members warn" in w], js["warnings"]
        # a word every member replaces is no matter of the case's
        js = ensemble.run(_deck(os.path.join(d, "c"), ["sampleint 1800"]), backend="cpu", quiet=True,
                          out_dir=os.path.join(d, "e3"), vary=("sampleint=1200,60",))
        w = [w for w in js["warnings"] if "sampleint" in w]
        assert len(w) == 1 and w[0].startswith("1 of 2 members warn ("), w
        # and how long the run is, when they vary that, is theirs to say
        js = ensemble.run(_deck(os.path.join(d, "c"), ["sampleint 900"]), backend="cpu", quiet=True,
                          out_dir=os.path.join(d, "e4"), vary=("sim_time=600,1000",))
        w = [w for w in js["warnings"] if "sampleint" in w]
        assert len(w) == 1 and w[0].startswith("1 of 2 members warn ("), w
    _in_dir(go)


def test_boann_rerun_run_on_without_rain_resumes():
    need_cpu_build()

    def go(d):
        extra = ["losses greenampt", "ga_ks 10", "ga_psi 100", "ga_dtheta 0.2", "runon",
                 "restartint 200", "saveint 0"]
        for s in ("acc", "fv", "fv2", "fv2h", "dg2", "nit"):
            p = _deck(d, extra, solver=s)
            _run(p, s)
            whole = _peak(p)
            ck = _cancelled(p, s)
            _run(p, s, restart_from=ck)
            assert _peak(p) == whole, s
    _in_dir(go)


def test_boann_rerun_a_run_that_writes_over_its_start_file_says_so():
    """It cannot be resumed once it has: the cells dry at the start are read from that file."""
    need_cpu_build()

    def go(d):
        _run(_deck(d, ["saveint 100"]))
        keep, old = os.path.join(d, "keep.wd"), os.path.join(d, "results", "run-0002.wd")
        shutil.copy(old, keep)

        def go_on(start, *lines):
            shutil.copy(keep, old)
            p = _deck(d, ["saveint 100", "startfile " + start] + list(lines))
            said = _said(p)
            js = _json(p)
            assert ("writes over" in " ".join(js["warnings"])) == ("writes over" in " ".join(said))
            told = [x for x in said if "writes over" in x]
            assert len(told) in (0, 2), said                    # before the run and after it
            return bool(told)
        assert go_on("results/run-0002.wd", "restartint 150")
        assert not go_on("results/run-0002.wd")                 # no restart files, nothing to say
        assert not go_on("keep.wd", "restartint 150")
        shutil.copy(old, os.path.join(d, "results", "run-0077.wd"))
        assert not go_on("results/run-0077.wd", "restartint 150")       # past the run's end
        # nor when no restart file is written, or no snapshot, or the file is the start itself
        assert not go_on("results/run-0002.wd", "restartint 600")
        assert not go_on("results/run-0002.wd", "restartint 150", "depthoff")
        shutil.copy(old, os.path.join(d, "results", "run-0000.wd"))
        assert not go_on("results/run-0000.wd", "restartint 150")
        shutil.copy(keep, old)
        p = _deck(d, ["saveint 100", "restartint 150", "startfile results/run-0002.wd"])
        ck = _cancelled(p, after=2)             # past 200 s: run-0002.wd is this run's own now
        _stops(lambda: _run(p, restart_from=ck), cli.CliError, "startfile", "has changed",
               "a copy under another name")
        shutil.copy(keep, old)
        _st, js = _run(p, restart_from=ck)      # past 200 s: it does not write that one again
        assert not [w for w in js["warnings"] if "writes over" in w], js["warnings"]
        # FV1 takes its restart file at 200 s before that snapshot: the resumed run writes it
        shutil.copy(keep, old)
        p = _deck(d, ["saveint 100", "restartint 200", "startfile results/run-0002.wd"], solver="fv")
        ck = _cancelled(p, "fv")
        with open(keep) as f, open(old) as g:
            assert f.read() == g.read()
        _st, js = _run(p, "fv", restart_from=ck)
        assert [w for w in js["warnings"] if "writes over" in w], js["warnings"]
        # snapshot 0 of another solver: ACC writes the same depths in other words
        _run(_deck(d, ["saveint 100"], solver="fv"), "fv")
        _st, js = _run(_deck(d, ["saveint 100", "restartint 150", "startfile results/run-0000.wd"]))
        assert [w for w in js["warnings"] if "writes over" in w], js["warnings"]
    _in_dir(go)


def test_boann_rerun_a_run_of_passes_does_not_start_from_its_own_results():
    """The first pass wrote over the start file, and the final run started from other water."""
    need_cpu_build()

    def go(d):
        _run(_deck(d, ["saveint 100"]))
        res = os.path.join(d, "results")
        snap, keep = os.path.join(res, "run-0002.wd"), os.path.join(d, "keep.wd")
        shutil.copy(snap, keep)
        os.link(snap, os.path.join(d, "link.wd"))       # the same file by another name
        with open(snap) as f:
            before = f.read()
        for name, stops in (("results/run-0002.wd", True), ("results/run.max", True),
                            ("link.wd", True), ("keep.wd", False)):
            p = _grid_tailwater(d, ["saveint 300", "startfile " + name])
            if stops:
                _stops(lambda: _run(p), cli.CliError, "several passes", "a copy under another name")
                with open(snap) as f:
                    assert f.read() == before, name
            else:
                _run(p)
        # whatever else changes it between the passes is seen after the first
        real = restart.writes_over
        shutil.copy(keep, snap)
        p = _grid_tailwater(d, ["saveint 300", "startfile results/run-0002.wd"])
        restart.writes_over = lambda *a: (None, None)
        try:
            _stops(lambda: _run(p), cli.CliError, "the first wrote over it")
        finally:
            restart.writes_over = real
    _in_dir(go)


def test_boann_rerun_a_pass_leaves_no_points_file():
    need_cpu_build()

    def go(d):
        p = _grid_tailwater(d, ["flowlines lines.txt"])
        with open(os.path.join(d, "lines.txt"), "w") as f:
            f.write("L 500401 5200101 500401 5200401\n")
        both = {"run_points.csv", "run_flowlines.csv"}
        _run(p)
        assert not both & set(os.listdir(os.path.join(d, "results")))
        _st, js = _run(p, products="csv")
        assert both <= _names(js)
    _in_dir(go)


def test_boann_rerun_a_first_step_of_nothing_stops():
    need_cpu_build()

    def go(d):
        for s in ("acc", "accq", "fv", "subfv", "nit"):
            for v in ("0", "-1", "nan", "ten"):
                _stops(lambda: _run(_deck(d, ["initial_tstep " + v], solver=s), s), cli.CliError,
                       "initial_tstep", "over 0")
    _in_dir(go)
