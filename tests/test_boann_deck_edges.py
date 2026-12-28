"""Intervals of 0 or less in a deck, results left over from an earlier run, a member's input files,
and restart files where there are none (after Boann 14.16.2):
* `saveint 0` made FV1, FV2, DG2, fvq and subfv write depth snapshots at t = 0 until the disk was
  full, and `massint 0` rows of the mass log; `ncint 0` and `sampleint 0` took 0.1 s a simulated
  second; a massint of a millisecond ran the FV family with no water;
* a run in a used folder left the earlier run's products under its own name, unsaid, and put an
  old run.infil or run.bed into its GeoTIFFs and NetCDF;
* an ensemble member looked for a dozen kinds of input file in its own folder;
* a reservoir run of several passes went on from a restart file its own first pass had just written;
* accq, fvq and subfv took restartint / restartfile and did neither."""
import json
import os
import shutil
import tempfile

import numpy as np

from common import need_cpu_build
from boann.hydro import cli, deckio, deckwords, ensemble, outputs, tomldeck, tracker
from boann.hydro.cases import valley_deck
from boann.hydro.deckio import EngineError, read_par

SOLVERS = ("acc", "accq", "fv", "fv2", "fv2h", "dg2", "fvq", "subfv", "nit")


def _in_dir(fn):
    d = tempfile.mkdtemp(prefix="boann_edges_")
    try:
        return fn(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _deck(d, lines=(), sim_s=600.0, solver="acc", drop=()):
    p = valley_deck(d, ny=24, nx=36, sim_s=sim_s, saveint=300,
                    extra=["crs EPSG:26914", "z_units metres", "xy_units metres"] +
                    (["subgrid 2"] if solver in ("nit", "subfv") else []))
    names = {ln.split()[0].lower() for ln in lines} | set(drop)
    with open(p) as f:
        keep = [ln for ln in f if ln.strip() and ln.split()[0].lower() not in names]
    with open(p, "w") as f:
        f.writelines(keep + [ln + "\n" for ln in lines])
    return p


def _run(p, solver="acc", products="none", **kw):
    st = cli.run(p, solver=solver, backend="cpu", quiet=True, products=products, **kw)
    with open(os.path.join(os.path.dirname(p), "results", "run_run.json")) as f:
        return st, json.load(f)


def _stops(fn, kind, *says):
    try:
        fn()
    except kind as e:
        for s in says:
            assert s in str(e), (s, str(e))
        return
    raise AssertionError("no {} was raised".format(kind.__name__))


def _text(folder, name):
    with open(os.path.join(folder, "results", name)) as f:
        return f.read()


def test_boann_deck_edges_zero_saveint_and_massint_on_every_solver():
    need_cpu_build()

    class Endless(Exception):
        pass

    def go(d):
        write, count = deckio._write_asc, [0]

        def counted(p, *a, **k):
            count[0] += p.endswith(".wd")
            if count[0] > 20:
                raise Endless(p)
            return write(p, *a, **k)
        deckio._write_asc = counted
        try:
            for s in SOLVERS:
                a, b = os.path.join(d, s + "0"), os.path.join(d, s + "1")
                st, js = _run(_deck(a, ["saveint 0"], solver=s), s)
                assert count[0] == 0, (s, count)
                assert st["steps"] > 0 and not js["warnings"], (s, js["warnings"])
                # one row of the mass log at the end, with the run's own numbers
                _run(_deck(a, ["saveint 0", "massint 0"], solver=s), s)
                _run(_deck(b, ["saveint 0", "massint 600"], solver=s), s)
                assert len(outputs.read_mass(os.path.join(a, "results", "run.mass"))) == 1, s
                for n in ("run.mass", "run.max"):
                    assert _text(a, n) == _text(b, n), (s, n)
        finally:
            deckio._write_asc = write
    _in_dir(go)


def test_boann_deck_edges_an_interval_with_no_meaning_stops():
    need_cpu_build()

    def go(d):
        for w in deckwords.INTERVALS:
            for v in ("-1", "nan", "-inf", "5min"):
                p = _deck(d, ["{} {}".format(w, v)])
                for run in (lambda: _run(p), lambda: cli.solver_module("fv").run_par(
                        p, backend="cpu", log=None)):
                    _stops(run, (cli.CliError, EngineError), w, "or 0 for")
                assert not os.path.exists(os.path.join(d, "results", "run.max")), (w, v)
            assert deckwords.refusal(read_par(_deck(d, [w + " inf"]))) is None
            assert deckwords.refusal(read_par(_deck(d, [w + " 0"]))) is None
        # events a millisecond apart: the kernels ran none of the time between them
        for w in ("massint", "saveint"):
            _stops(lambda: _run(_deck(d, [w + " 0.001"], sim_s=20.0), "fv"), EngineError, w)
        st, _js = _run(_deck(d, ["massint 0.01"], sim_s=20.0), "fv")
        assert st["steps"] > 0 and st["injected_m3"] > 0.0
    _in_dir(go)


def test_boann_deck_edges_zero_sampleint_and_ncint_are_the_default():
    need_cpu_build()

    def go(d):
        a, b = os.path.join(d, "a"), os.path.join(d, "b")
        _st, ja = _run(_deck(a, ["sampleint 0", "ncint 0"], drop=("saveint",)), products="nc,csv")
        st, jb = _run(_deck(b, drop=("saveint",)), products="nc,csv")
        assert ja["sampling"] == jb["sampling"] and st["sample_interval_s"] == 60.0
        with open(os.path.join(a, "results", "run_results.nc"), "rb") as fa, \
                open(os.path.join(b, "results", "run_results.nc"), "rb") as fb:
            assert len(fa.read()) == len(fb.read())
        assert [w for w in ja["warnings"] if "gives 0 for ncint and sampleint" in w], ja["warnings"]
        assert not jb["warnings"], jb["warnings"]
    _in_dir(go)


def test_boann_deck_edges_sample_times_step_as_before():
    def before(nxt, step, t):
        while nxt <= t + 1e-9 * max(1.0, t):
            nxt += step
        return nxt
    rng = np.random.default_rng(3)
    for step in (0.1, 7.3, 60.0, 1.0 / 3.0):
        a = b = t = 0.0
        for dt in rng.uniform(0.0, 90.0, 3000):
            t += dt
            a, b = tracker.past(a, step, t), before(b, step, t)
            assert a == b, (step, t, a, b)
    # far behind: at once, and still the first one past t
    for step in (1e-6, 1e-3):
        n = tracker.past(0.0, step, 1e5)
        assert 1e5 < n <= 1e5 + 1.01 * step + 2e-4, (step, n)


def test_boann_deck_edges_bad_points_and_lines_stop_before_anything_opens():
    need_cpu_build()

    def go(d):
        made, real = [], outputs.NetcdfFrames
        outputs.NetcdfFrames = lambda *a, **k: made.append(1) or real(*a, **k)
        try:
            for s in ("acc", "fv", "nit"):
                for word, text, says in (
                        ("pointfile", "a 1 2\n", "point a"),
                        ("flowlines", "L 0 0 1 1\n", "leaves the grid"),
                        # inside one cell: no edge to measure at
                        ("flowlines", "L 500401 5200201 500402 5200202\n", "crosses no cell edge"),
                        ("flowlines", '{"type": "FeatureCollection", "features": '
                         '[{"type": "Feature", "geometry": null}]}', "feature 1 has no line")):
                    p = _deck(d, ["{} bad.txt".format(word)], solver=s)
                    with open(os.path.join(d, "bad.txt"), "w") as f:
                        f.write(text)
                    _stops(lambda: _run(p, s, products="nc"), ValueError, says)
                    assert not made, (s, text)
                    left = os.path.join(d, "results")
                    assert not os.path.isdir(left) or not os.listdir(left), (s, os.listdir(left))
        finally:
            outputs.NetcdfFrames = real
        # a line on a fine cell edge inside a coarse cell: NIT's own check, before its logs open
        _run(_deck(d, solver="nit"), "nit")
        was = _text(d, "run.mass")
        p = _deck(d, ["flowlines bad.txt"], solver="nit")
        with open(os.path.join(d, "bad.txt"), "w") as f:
            f.write("L 500020 5200240 500020 5200260\n")
        _stops(lambda: _run(p, "nit", products="nc"), ValueError)
        assert _text(d, "run.mass") == was
    _in_dir(go)


def _left(js):
    return [w for w in js["warnings"] if "did not write" in w]


def test_boann_deck_edges_an_earlier_runs_products_are_named():
    need_cpu_build()

    def go(d):
        p, res = _deck(d), os.path.join(d, "results")
        _st, js = _run(p, products="all")
        assert not _left(js), js["warnings"]
        # the same run again writes every one of them again
        _st, js = _run(p, products="all")
        assert not _left(js), js["warnings"]
        # other names' files, and files no run writes, are not this run's business
        for n in ("run2.max", "run_2_results.nc", "run.txt", "run_notes.csv", "other_results.nc"):
            with open(os.path.join(res, n), "w") as f:
                f.write("x")
        old = {}
        for n in ("run.infil", "run.bed"):         # as a run with losses and a breach leaves them
            shutil.copy(os.path.join(res, "run.max"), os.path.join(res, n))
        for n in os.listdir(res):
            with open(os.path.join(res, n), "rb") as f:
                old[n] = f.read()
        _st, js = _run(_deck(d, ["saveint 0"]), products="csv")
        w, = _left(js)
        for n in ("run.infil", "run.bed", "run_results.nc", "run_peak_depth.tif",
                  "run_hazard_arr.tif", "run_arrival_0.3m.tif", "run_extent.geojson",
                  "run-0000.wd to run-0002.wd (3 snapshots)"):
            assert n in w, (n, w)
        for n in ("run.max,", "run.mass", "run_mass.csv", "run2", "run_2", "run.txt", "notes",
                  "other", "_run.json", "restart"):
            assert n not in w, (n, w)
        for n in ("run.infil", "run_results.nc", "run_peak_depth.tif", "run2.max"):
            with open(os.path.join(res, n), "rb") as f:
                assert f.read() == old[n], n
        # nor are the old grids put into this run's products
        kept, close = [], outputs.NetcdfFrames.close
        outputs.NetcdfFrames.close = lambda self, *a, **k: kept.append(a) or close(self, *a, **k)
        try:
            _st, js = _run(_deck(d, ["saveint 0"]), products="tif,nc")
        finally:
            outputs.NetcdfFrames.close = close
        names = {os.path.basename(e["path"]) for e in js["outputs"]}
        assert "run.max" in names and "run_peak_depth.tif" in names
        assert not names & {"run.infil", "run.bed", "run_infiltrated_depth.tif",
                            "run_final_bed.tif"}, names
        fixed = set(kept[0][0])
        assert "peak_depth" in fixed and not fixed & {"infiltrated_depth", "final_bed"}, fixed
        assert outputs.EARLIER == {}
    _in_dir(go)


def test_boann_deck_edges_a_resumed_run_does_not_call_its_own_files_old():
    need_cpu_build()

    def go(d):
        p = _deck(d, ["restartint 400"])
        _run(p, products="all")
        ck = os.path.join(d, "results", "run.restart.npz")
        _st, js = _run(p, products="none", restart_from=ck)
        assert not _left(js), js["warnings"]
    _in_dir(go)


def test_boann_deck_edges_one_list_of_input_files():
    toml = {v.lower() for v in tomldeck.PATHS.values()} - {"qt_blockmap"}    # an output
    assert set(deckwords.FILES) == toml | {"crs"}, set(deckwords.FILES) ^ (toml | {"crs"})
    assert set(deckwords.FILES) <= deckwords.READ
    assert ensemble.FILE_KEYS == outputs.INPUT_KEYS == deckwords.FILES

    def go(d):
        os.makedirs(os.path.join(d, "c"))
        case = os.path.join(d, "c", "x.par")
        with open(case, "w") as f:
            f.write("sim_time 10\n" + "".join("{0} {0}.x\n".format(k) for k in deckwords.FILES))
        for k in deckwords.FILES:
            for n in (k + ".x", k + ".y"):
                with open(os.path.join(d, "c", n), "w") as f:
                    f.write(k)
        mem = read_par(ensemble.write_member(case, {"name": "m"}, os.path.join(d, "m")))
        for k in deckwords.FILES:
            if k == "restartfile":                 # another case's state
                assert k not in mem
                continue
            assert mem[k] == os.path.join(d, "c", k + ".x"), (k, mem.get(k))
            # a member's own file is read from the case's folder too
            own = read_par(ensemble.write_member(case, {"name": "n", k: k + ".y"},
                                                 os.path.join(d, "n")))
            assert own[k] == os.path.join(d, "c", k + ".y"), (k, own[k])
        named = {e["key"] for e in outputs.input_files(case, read_par(case))}
        assert named == set(deckwords.FILES) | {"case"}
        wkt = 'PROJCS["x",UNIT["metre",1]]'
        with open(case, "w") as f:
            f.write("sim_time 10\ncrs {}\n".format(wkt))
        assert read_par(ensemble.write_member(case, {"name": "m"}, os.path.join(d, "w")))[
            "crs"] == wkt
    _in_dir(go)


def test_boann_deck_edges_a_members_own_inflow_is_the_one_scaled():
    def go(d):
        case = _deck(os.path.join(d, "c"))
        flow = {n: v.max() for n, (_t, v) in deckio.read_bdy(os.path.join(d, "c", "run.bdy")).items()}
        with open(os.path.join(d, "c", "run.bdy")) as f:
            ln = f.read().split("\n")
        with open(os.path.join(d, "c", "big.bdy"), "w") as f:
            for x in ln:
                try:
                    q, t = x.split()
                    x = "{!r} {}".format(3.0 * float(q), float(t))
                except ValueError:
                    pass
                f.write(x + "\n")
        p = ensemble.write_member(case, {"name": "m", "bdyfile": "big.bdy", "qscale": "2"},
                                  os.path.join(d, "m"))
        got = {n: v.max() for n, (_t, v) in deckio.read_bdy(read_par(p)["bdyfile"]).items()}
        assert any(abs(got[n] - 6.0 * flow[n]) < 1e-6 * flow[n] for n in flow), (got, flow)
    _in_dir(go)


def _grid_tailwater(d, lines=()):
    """a pool whose tailwater is the grid's own level: three passes"""
    p = _deck(d, ["reservoirfile dam.json"] + list(lines), sim_s=2400.0)
    with open(os.path.join(d, "run.bci")) as f:
        keep = [ln for ln in f if not ln.startswith("P ")]
    with open(os.path.join(d, "run.bci"), "w") as f:
        f.writelines(keep)
    x, y = 500030.0, 5200000.0
    with open(os.path.join(d, "dam.json"), "w") as f:
        json.dump({"version": 1, "inject": [[x, y + 140.0], [x, y + 340.0]],
                   "area": [[295, 0], [300, 20000], [310, 60000]], "start_level": 308.5,
                   "crest": 309.0, "inflow_cms": 5.0, "tailwater": "Grid",
                   "tailwater_point": [x + 40.0, y + 240.0], "passes": 3, "tol": 1e-9,
                   "breach": {"mode": "overtopping", "bottom": 303.0, "start_h": 0.05,
                              "width": 20.0, "hours": 0.1}}, f)
    return p


def test_boann_deck_edges_a_run_of_several_passes_is_not_resumed():
    need_cpu_build()

    def go(d):
        p = _grid_tailwater(d, ["restartint 1000"])
        st, js = _run(p)
        assert st["reservoir_passes"] == 3
        assert [w for w in js["warnings"] if "restartint is of no use" in w], js["warnings"]
        ck = os.path.join(d, "results", "run.restart.npz")
        with open(ck, "rb") as f:
            was = f.read()
        _stops(lambda: _run(p, restart_from=ck), cli.CliError, "several passes")
        with open(p, "a") as f:
            f.write("restartfile results/run.restart.npz\n")
        _stops(lambda: _run(p), cli.CliError, "several passes")
        with open(ck, "rb") as f:
            assert f.read() == was, "a refused run wrote its restart file"
        _st, js = _run(_grid_tailwater(d))
        assert not [w for w in js["warnings"] if "restart" in w], js["warnings"]
    _in_dir(go)


def test_boann_deck_edges_an_ensemble_of_breaches_with_tailwater_from_the_grid():
    need_cpu_build()

    def go(d):
        p = _grid_tailwater(os.path.join(d, "c"))
        js = ensemble.run(p, vary=["res_width=10,30"], backend="cpu", quiet=True,
                          out_dir=os.path.join(d, "e"))
        assert js["members_used"] == 2, js
        peaks = [m["reservoir_peak_m3s"] for m in js["members"] if "reservoir_peak_m3s" in m]
        assert not peaks or peaks[0] < peaks[1], peaks
    _in_dir(go)


def test_boann_deck_edges_the_solvers_without_restart_files_say_so():
    need_cpu_build()

    def go(d):
        top = d
        for s in deckwords.NO_RESTART:
            d = os.path.join(top, s)
            p = _deck(d, ["restartint 200"], solver=s)
            _st, js = _run(p, s)
            assert [w for w in js["warnings"] if "writes no restart file" in w], (s, js["warnings"])
            said = []
            cli.solver_module(s).run_par(p, backend="cpu", log=said.append)
            assert [m for m in said if "writes no restart file" in m], (s, said)
            assert not os.path.exists(os.path.join(d, "results", "run.restart.npz"))
            _stops(lambda: _run(p, s, restart_from="x.npz"), cli.CliError, "--restart")
            p = _deck(d, ["restartfile x.npz"], solver=s)
            _stops(lambda: _run(p, s), cli.CliError, "restartfile works with")
            _stops(lambda: cli.solver_module(s).run_par(p, backend="cpu", log=None), EngineError,
                   "restart file")
            _st, js = _run(_deck(d, ["restartint 0"], solver=s), s)
            assert not js["warnings"], (s, js["warnings"])
        for s in ("acc", "fv", "nit"):
            _st, js = _run(_deck(d, ["restartint 200"], solver=s), s)
            assert not [w for w in js["warnings"] if "restart" in w], (s, js["warnings"])
        assert outputs.ACTIVE is None
    _in_dir(go)


def test_boann_deck_edges_a_members_own_file_comes_before_the_cases():
    """The same file name beside the case and in the members' folders: each member reads its own.
    A TOML case's folder counts, not that of the deck made from it."""
    def go(d):
        case = _deck(os.path.join(d, "c"))
        out = os.path.join(d, "e")
        for m in ("a", "b"):
            os.makedirs(os.path.join(out, m))
        shutil.copy(os.path.join(d, "c", "run.bdy"), os.path.join(out, "b", "run.bdy"))
        for m, want in (("a", os.path.join(d, "c")), ("b", os.path.join(out, "b"))):
            p = ensemble.write_member(case, {"name": m, "bdyfile": "run.bdy"}, os.path.join(out, m))
            assert read_par(p)["bdyfile"] == os.path.join(want, "run.bdy"), (m, read_par(p))
        # a grid only the member has, with nscale
        n = os.path.join(out, "b", "own.asc")
        shutil.copy(os.path.join(d, "c", "run.dem.asc"), n)
        p = ensemble.write_member(case, {"name": "b", "manningfile": "own.asc", "nscale": "2"},
                                  os.path.join(out, "b"))
        assert os.path.isfile(read_par(p)["manningfile"])
        far = os.path.join(d, "far")
        os.makedirs(far)
        shutil.copy(case, os.path.join(far, "case.par"))
        p = ensemble.write_member(os.path.join(far, "case.par"), {"name": "a", "bdyfile": "run.bdy"},
                                  os.path.join(out, "a"), base=os.path.join(d, "c"))
        assert read_par(p)["bdyfile"] == os.path.join(d, "c", "run.bdy")
    _in_dir(go)


def test_boann_deck_edges_an_input_in_the_results_folder_is_no_leftover():
    need_cpu_build()

    def go(d):
        _run(_deck(d, ["saveint 100"], sim_s=300.0))
        for way in ("results/run-0002.wd", "./results/run-0002.wd", "results/../results/run-0002.wd"):
            _st, js = _run(_deck(d, ["saveint 0", "startfile " + way], sim_s=300.0))
            left = _left(js)
            assert len(left) == 1 and "run-0000.wd" in left[0], (way, left)
            assert "run-0002.wd" not in left[0], (way, left)
            assert "run-0000.wd to run-0001.wd (2 snapshots), run-0003.wd)" in left[0], (way, left)
    _in_dir(go)


def test_boann_deck_edges_time_passed_over_is_said():
    """The FV kernels leave up to 2 ms before an event unrun: with events that close on a fine grid
    a share of the run's time, and of its inflow."""
    w = outputs.manifest_warnings({"skipped_s": 0.05, "sim_time_s": 10.0}, 0.0, outputs.Crs(epsg=26914))
    assert [x for x in w if "passed over" in x], w
    w = outputs.manifest_warnings({"skipped_s": 0.005, "sim_time_s": 10.0}, 0.0, outputs.Crs(epsg=26914))
    assert not [x for x in w if "passed over" in x], w
    need_cpu_build()

    def go(d):
        for s in ("fv", "fvq", "subfv"):
            st, _js = _run(_deck(d, ["massint 60"], solver=s, sim_s=300.0), s)
            assert 0.0 <= st["skipped_s"] <= 0.012, (s, st["skipped_s"])
    _in_dir(go)
