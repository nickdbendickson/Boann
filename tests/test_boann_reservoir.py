"""Boann 13.4.0: level-pool reservoir with a breach (reservoir.py), breach ensembles and ARR 2019
hazard classes (ensemble.py, hazard.py).

- boann_reservoir_routing_matches_analytic: a prism pool drained by a full rectangular breach at
  once (no side slope, no inflow) follows H(t) = (H0^-1/2 + C b t / (2 A))^-2, and the routed
  outflow volume equals the storage the pool lost.
- boann_reservoir_breach_laws: Froehlich (2008) fills width / time / side slope from Vw and hb;
  the opening grows linearly or along a half cosine; Villemonte drowning lowers the flow and
  stops it when the tailwater reaches the pool; a piping breach flows as an orifice first; an
  erosion breach grows faster with a larger kd; bad files are refused.
- boann_reservoir_run_puts_the_outflow_on_the_grid: `boann run` with a reservoirfile (ACC and
  FV1, CPU) writes the derived deck, the .reservoir.csv and the hazard GeoTIFF, and the grid
  takes in the routed volume; the TOML [sources] reservoir key runs the same deck.
- boann_reservoir_case_stopped_by_its_units_writes_nothing (Boann 14.1.0): a reservoir case
  whose coordinate system is in feet, or whose deck declares feet, stops before the routing
  writes its derived deck and .reservoir.csv.
- boann_reservoir_case_the_engine_stops_leaves_the_results_folder (Boann 14.1.0): the breakline
  unit checks run in the engine, after the derived deck is written, so the routed table goes
  into the results folder only once the run has finished; a case they stop leaves an earlier
  run's .reservoir.csv as it was, and writes none where there was none; so does one with
  tailwater "grid" (13.5.0, #695), stopped in its first pass's run.
- boann_reservoir_breach_ensemble: --sample with --dist draws Latin-hypercube members (one per
  stratum), res_* keys land in each member's reservoir copy (with absolute CSV paths), and the
  hazard probability maps fall as the class rises.
- boann_reservoir_grid_tailwater: with "tailwater": "grid" the run repeats, each pass routing
  against the level the last pass left at the tailwater point; the passes settle within tol,
  the final table carries that level, and a high breach bottom (no drowning) needs no change.
- boann_hazard_arr_classes: the ARR 2019 class limits."""
import json
import math
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import cli, deckio, ensemble, hazard, outputs, reservoir
from boann.hydro.cases import valley_deck
from boann.hydro.deckio import read_par
from common import Skip


def _need_cpu_build():
    from boann.hydro import backends as mfb
    if mfb.prebuilt_available():
        return
    if not mfb.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")


def _res(**kw):
    spec = {"version": 1, "inject": [0.0, 0.0], "area_m2": 1.0e5, "floor": 100.0,
            "start_level": 108.0, "crest": 108.0,
            "breach": {"mode": "overtopping", "bottom": 100.0, "width": 20.0, "hours": 0.0,
                       "side_slope": 0.0, "start_h": 0.0}}
    for k, v in kw.items():
        if k == "breach":
            spec["breach"].update(v)
        else:
            spec[k] = v
    return reservoir.Reservoir(spec, tempfile.gettempdir())


def test_boann_reservoir_routing_matches_analytic():
    r = _res(dt_s=1.0)
    tab = r.route(3600.0)
    A, b, H0 = 1.0e5, 20.0, 8.0
    C = reservoir.C_RECT
    t = tab["t_s"]
    exact = (H0 ** -0.5 + C * b * t / (2.0 * A)) ** -2.0
    err = np.max(np.abs((tab["level_m"] - 100.0) - exact))
    assert err < 1e-4, err
    q = tab["breach_m3s"]
    vol = float(np.sum(0.5 * (q[1:] + q[:-1]) * np.diff(t)))
    lost = tab["volume_m3"][0] - tab["volume_m3"][-1]
    assert abs(vol - lost) / lost < 2e-3, (vol, lost)
    assert abs(reservoir.C_RECT - 1.7049) < 1e-3 and abs(reservoir.C_TRI - 1.2680) < 1e-3


def test_boann_reservoir_breach_laws():
    # Froehlich 2008
    r = _res(breach={"width": "froehlich2008", "hours": "froehlich2008", "side_slope": None})
    vw, hb = 8.0e5, 8.0
    b_avg = 0.27 * 1.3 * vw ** 0.32 * hb ** 0.04
    assert abs(r.breach.z - 1.0) < 1e-12
    assert abs(r.breach.width - (b_avg - hb)) < 1e-9
    assert abs(r.breach.hours * 3600.0 - 63.2 * math.sqrt(vw / (9.80665 * hb * hb))) < 1e-6
    rp = _res(breach={"mode": "piping", "width": "froehlich2008", "hours": "froehlich2008",
                      "side_slope": None})
    assert abs(rp.breach.z - 0.7) < 1e-12
    assert abs(rp.breach.width - (0.27 * vw ** 0.32 * hb ** 0.04 - 0.7 * hb)) < 1e-9
    # growth: linear vs sine at a quarter of the formation
    for prog, want in (("linear", 0.25), ("sine", 0.5 * (1 - math.cos(math.pi * 0.25)))):
        g = _res(breach={"hours": 1.0, "progression": prog})
        g.breach.check_start(0.0, 108.0)
        assert abs(g.breach.frac(900.0) - want) < 1e-12
    # Villemonte drowning
    w = _res(tailwater=[[0.0, 100.0], [1.0e5, 100.0]])
    free = w.breach.q(10.0, 108.0)
    half = w.breach.q(10.0, 108.0, tw=104.0)
    assert abs(half - free * (1 - 0.5 ** 1.5) ** 0.385) < 1e-9
    assert w.breach.q(10.0, 108.0, tw=108.0) == 0.0
    # piping: orifice while the pool is above the pipe top
    p = _res(breach={"mode": "piping", "hours": 1.0, "start_h": 0.0, "pipe_level": 100.0})
    p.breach.check_start(0.0, 108.0)
    kind, zb, s, z, top = p.breach.opening(900.0, 108.0)
    assert kind == "pipe" and abs(s - 2.0) < 1e-9 and abs(top - 102.0) < 1e-9
    q = p.breach.q(900.0, 108.0)
    assert abs(q - 0.6 * 4.0 * math.sqrt(2 * 9.80665 * 7.0)) < 1e-9
    tab = p.route(7200.0)
    assert tab["bottom_width_m"][-1] > 19.9 and abs(tab["invert_m"][-1] - 100.0) < 1e-9
    # erosion: a larger kd breaches sooner
    peaks = []
    for kd in (2.0, 20.0):
        e = _res(start_level=108.2, inflow_cms=30.0,
                 breach={"mode": "erosion", "width": 40.0, "hours": None, "start_h": None,
                         "side_slope": 1.0, "kd_cm3_per_Ns": kd, "tau_c_Pa": 1.0})
        t = e.route(4 * 3600.0)
        peaks.append(t["t_s"][int(np.argmax(t["breach_m3s"]))])
        assert t["invert_m"][-1] < 108.0 and t["bottom_width_m"][-1] > 1.0
    assert peaks[1] < peaks[0], peaks
    # refusals
    for bad in ({"breach": {"bottom": 109.0}}, {"breach": {"mode": "slide"}},
                {"breach": {"mode": "erosion"}}, {"breach": {"weir_c": 3.0}},
                {"start_level": None}):
        try:
            _res(**bad)
        except reservoir.ReservoirError:
            pass
        else:
            raise AssertionError("accepted {}".format(bad))


def _case(tmp, extra_res=None, solver_line=None):
    case = valley_deck(os.path.join(tmp, "case"), gauge=False, sim_s=2 * 3600.0,
                       extra=["crs EPSG:26914"])
    base = os.path.dirname(case)
    x0, y0 = 500000.0 + 1.5 * 20.0, 5200000.0
    with open(os.path.join(base, "area.csv"), "w") as f:
        f.write("level,area\n300,0\n305,200000\n312,600000\n")
    spec = {"version": 1, "inject": [[x0, y0 + 300.0], [x0, y0 + 900.0]], "area": "area.csv",
            "start_level": 310.5, "crest": 311.0, "inflow_cms": 5.0,
            "breach": {"mode": "overtopping", "bottom": 304.0, "start_h": 0.1}}
    spec["breach"].update(extra_res or {})
    # the reservoir is the only inflow (the valley deck's own point inflow is dropped)
    with open(os.path.join(base, "run.bci")) as f:
        keep = [ln for ln in f if not ln.startswith("P ")]
    with open(os.path.join(base, "run.bci"), "w") as f:
        f.writelines(keep)
    with open(os.path.join(base, "dam.reservoir.json"), "w") as f:
        json.dump(spec, f)
    with open(case) as f:
        s = f.read()
    with open(case, "w") as f:
        f.write(s + "reservoirfile dam.reservoir.json\n")
    return case


def test_boann_reservoir_run_puts_the_outflow_on_the_grid():
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_res_")
    try:
        case = _case(tmp)
        base = os.path.dirname(case)
        with open(os.path.join(base, "run.bci"), "ab") as f:
            f.write("# Zuflu\u00df\n".encode("cp1252"))        # as an older Windows editor saves it (18.0.0)
        for solver in ("acc", "fv"):
            st = cli.run(case, solver=solver, backend="cpu", quiet=True)
            assert st["reservoir_mode"] == "overtopping" and st["reservoir_cells"] >= 25
            assert any("Froehlich" in n for n in st["reservoir_notes"])
            assert abs(st["reservoir_to_grid_m3"] - st["reservoir_outflow_m3"]) \
                < 1e-6 * st["reservoir_outflow_m3"]
            got = float(st.get("injected_m3") or 0.0)
            assert abs(got - st["reservoir_to_grid_m3"]) < 0.01 * st["reservoir_to_grid_m3"], \
                (solver, got, st["reservoir_to_grid_m3"])
            assert os.path.isfile(os.path.join(base, "results", "run.reservoir.csv"))
            assert os.path.isfile(os.path.join(base, "results", "run_hazard_arr.tif"))
            run = json.load(open(st["run_json"]))
            assert run["reservoir"]["peak_m3s"] > 100.0
        derived = read_par(os.path.join(base, "run.reservoir.par"))
        assert "reservoirfile" not in derived and derived["bcifile"] == "run.reservoir.bci"
        with open(os.path.join(base, "run.reservoir.bci")) as f:
            bci = f.read()
        assert "FREE" in bci and bci.count("QVAR reservoir_out") == st["reservoir_cells"]
        # the TOML key gives the same deck
        with open(os.path.join(base, "case.toml"), "w") as f:
            f.write('[domain]\ndem = "run.dem.asc"\nroughness = 0.05\ncrs = "EPSG:26914"\n'
                    '[time]\nsim_time = 3600.0\n[sources]\nreservoir = "dam.reservoir.json"\n'
                    '[output]\noutputs = "none"\n[solver]\nname = "acc"\n')
        st2 = cli.run(os.path.join(base, "case.toml"), backend="cpu", quiet=True)
        assert st2["reservoir_mode"] == "overtopping"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_reservoir_case_stopped_by_its_units_writes_nothing():
    tmp = tempfile.mkdtemp(prefix="boann_res_")
    try:
        for name, old, new, says in (
                ("crs", "crs EPSG:26914", "crs EPSG:2265", "the coordinate system (EPSG:2265)"),
                ("declared", "crs EPSG:26914", "crs EPSG:26914\nz_units feet",
                 "the deck's z_units 'feet' is feet")):
            case = _case(os.path.join(tmp, name))
            base = os.path.dirname(case)
            with open(case) as f:
                deck = f.read()
            assert deck.count(old) == 1, deck
            with open(case, "w") as f:
                f.write(deck.replace(old, new))
            try:
                cli.run(case, solver="acc", backend="cpu", quiet=True)
                raise AssertionError("ran: " + name)
            except cli.CliError as e:
                assert str(e).startswith(says), (name, str(e))
            left = [f for f in ("run.reservoir.par", "run.reservoir.bci", "run.reservoir.bdy",
                                os.path.join("results", "run.reservoir.csv"))
                    if os.path.exists(os.path.join(base, f))]
            assert not left, (name, left)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_reservoir_case_the_engine_stops_leaves_the_results_folder():
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_res_")
    try:
        case = _case(tmp)
        base = os.path.dirname(case)
        crest = 312.0 / 0.3048                      # the dam's crest given in feet
        with open(os.path.join(base, "dam.geojson"), "w") as f:
            json.dump({"type": "FeatureCollection", "features": [{
                "type": "Feature", "properties": {"name": "dam"},
                "geometry": {"type": "LineString", "coordinates": [
                    [500200.0, 5200010.0, crest], [500200.0, 5201190.0, crest]]}}]}, f)
        with open(case, "a") as f:
            f.write("breaklinefile dam.geojson\nz_units metres\nxy_units metres\n")
        rdir = os.path.join(base, "results")
        os.makedirs(rdir)
        table = os.path.join(rdir, "run.reservoir.csv")
        rf = os.path.join(base, "dam.reservoir.json")
        for grid_tw in (False, True):
            if grid_tw:
                # tailwater "grid" (13.5.0, #695): the stop comes in the first pass's run
                spec = json.load(open(rf))
                spec["tailwater"] = "grid"
                json.dump(spec, open(rf, "w"))
            with open(table, "w") as f:
                f.write("an earlier run's table\n")
            for earlier in (True, False):
                if not earlier:
                    os.remove(table)
                try:
                    cli.run(case, solver="acc", backend="cpu", quiet=True)
                except (cli.CliError, deckio.EngineError) as e:
                    assert "crest faces" in str(e) and "read as feet" in str(e), str(e)
                else:
                    raise AssertionError("ran with its crest in feet")
                assert os.path.isfile(os.path.join(base, "run.reservoir.par"))   # derived deck
                assert os.path.isfile(os.path.join(base, "run.reservoir.points")) == grid_tw
                if earlier:
                    with open(table) as f:
                        assert f.read() == "an earlier run's table\n"
                    assert os.listdir(rdir) == ["run.reservoir.csv"], os.listdir(rdir)
                else:
                    assert os.listdir(rdir) == [], os.listdir(rdir)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_reservoir_breach_ensemble():
    _need_cpu_build()
    d = ensemble.parse_dist(["res_width=tri:10,20,40", "res_hours=lognormal:0.5,0.4",
                             "res_mode=choice:overtopping,piping"])
    ms = ensemble.sample_members(d, 8, seed=3)
    w = sorted(float(m["res_width"]) for m in ms)
    # one draw per stratum of the triangular CDF
    for k, x in enumerate(w):
        u = ((x - 10) ** 2 / (30 * 10)) if x < 20 else 1 - (40 - x) ** 2 / (30 * 20)
        assert k / 8.0 - 1e-9 <= u <= (k + 1) / 8.0 + 1e-9, (k, x, u)
    assert ms == ensemble.sample_members(d, 8, seed=3)
    for bad in (["res_width=tri:3,2,1"], ["res_width=normal:1,2"], ["res_width"]):
        try:
            ensemble.parse_dist(bad)
        except ensemble.EnsembleError:
            pass
        else:
            raise AssertionError("accepted {}".format(bad))
    tmp = tempfile.mkdtemp(prefix="boann_resens_")
    try:
        case = _case(tmp)
        p = ensemble.write_member(case, {"name": "a", "res_width": "12", "res_mode": "piping",
                                         "res_start_level": "310"}, os.path.join(tmp, "a"))
        spec = json.load(open(read_par(p)["reservoirfile"]))
        assert spec["breach"]["width"] == 12.0 and spec["breach"]["mode"] == "piping"
        assert spec["start_level"] == 310.0 and os.path.isabs(spec["area"])
        out = os.path.join(tmp, "ens")
        rc = cli.main(["boann", "ensemble", case, "--solver", "acc", "--backend", "cpu",
                       "--sample", "3", "--dist", "res_width=uniform:10,40",
                       "--dist", "res_hours=uniform:0.3,1.5", "--out", out, "--quiet"])
        assert rc == 0, rc
        js = json.load(open(os.path.join(out, "ensemble.json")))
        assert [m["name"] for m in js["members"]] == ["s001", "s002", "s003"]
        assert all(m["reservoir_peak_m3s"] > 0 for m in js["members"])
        from test_boann_outputs import _read_tiff
        maps = []
        for k in (3, 4, 5, 6):
            a = _read_tiff(os.path.join(out, "ensemble_hazard_ge_H{}.tif".format(k)))[0]
            a = np.where(a == outputs.NODATA, 0.0, a.astype(np.float64))
            assert a.min() >= 0.0 and a.max() <= 1.0
            maps.append(a)
        for hi, lo in zip(maps[1:], maps[:-1]):
            assert np.all(hi <= lo + 1e-9)
        assert maps[0].max() > 0.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_reservoir_grid_tailwater():
    _need_cpu_build()
    a = (np.array([0.0, 10.0]), np.array([1.0, np.nan]))
    b = (np.array([0.0, 10.0]), np.array([3.0, 5.0]))
    r = reservoir.relax(a, b)
    assert r[1].tolist() == [2.0, 5.0]
    tmp = tempfile.mkdtemp(prefix="boann_restw_")
    try:
        case = _case(tmp, {"bottom": 307.3, "width": 60.0, "hours": 0.5})
        rf = os.path.join(os.path.dirname(case), "dam.reservoir.json")
        spec = json.load(open(rf))
        spec["tailwater"] = "grid"
        spec["passes"] = 5
        json.dump(spec, open(rf, "w"))
        st = cli.run(case, solver="acc", backend="cpu", quiet=True, products="none")
        pk = st["reservoir_pass_peaks_m3s"]
        assert st["reservoir_tailwater"] == "grid" and 2 <= len(pk) <= 5, pk
        assert pk[-1] < pk[0], pk                      # the grid's water drowns the breach
        assert abs(pk[-1] - pk[-2]) <= 0.01 * pk[-2] or len(pk) == 5, pk
        tab = np.genfromtxt(os.path.join(os.path.dirname(case), "results",
                                         "run.reservoir.csv"), delimiter=",", names=True)
        assert np.isfinite(tab["tailwater_m"]).any()
        assert abs(st["reservoir_to_grid_m3"] - st["reservoir_outflow_m3"]) \
            < 1e-6 * st["reservoir_outflow_m3"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_reservoir_grid_tailwater_point_above_the_pool_stops():
    """Boann 17.0.5: a dry tailwater point counts as its ground, so one on ground as high as the pool shut
    the breach in every pass after the first: no flood, no warning, and the passes seemed settled. The case
    now stops before anything is solved or written. Lower ground that by itself holds back a tenth of the
    flow or more is named in run.json; a point low enough is not."""
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_resg_")
    try:
        case = _case(tmp)
        base = os.path.dirname(case)
        rf = os.path.join(base, "dam.reservoir.json")
        spec = json.load(open(rf))
        spec["tailwater"] = "grid"
        x0, y0 = spec["inject"][0][0], spec["inject"][0][1] - 300.0

        def put(**kw):
            json.dump(dict(spec, **kw), open(rf, "w"))
        put(tailwater_point=[x0, y0 + 400.0])            # ground 312.1 m, the pool at most 310.5 m
        try:
            cli.run(case, solver="acc", backend="cpu", quiet=True, products="none")
        except cli.CliError as e:
            assert "312.1" in str(e) and "no flood" in str(e) and "tailwater_point" in str(e), e
        else:
            raise AssertionError("a tailwater point above the pool was run")
        assert not os.path.exists(os.path.join(base, "results")) and \
            not os.path.exists(os.path.join(base, "run.reservoir.par")), os.listdir(base)
        put(tailwater_point=[x0, y0 + 400.0], passes=1)  # one pass never reads the point
        assert reservoir.prepare(case, table_now=False)[1]["reservoir_peak_m3s"] > 500.0

        def notes():
            said = reservoir.prepare(case, table_now=False)[1].get("reservoir_warnings", ())
            return [w for w in said if "tailwater point" in w]
        put()                                            # the middle of the line: 307.9 m, bottom 304 m
        assert len(notes()) == 1 and "307.89 m" in notes()[0] and "holds back about 21 %" in notes()[0], notes()
        st = cli.run(case, solver="acc", backend="cpu", quiet=True, products="none")
        assert st["reservoir_peak_m3s"] > 250.0
        with open(os.path.join(base, "results", "run_run.json")) as f:
            assert notes()[0] in json.load(f)["warnings"]        # from the last pass too
        spec["breach"]["bottom"] = 307.3                 # 0.6 m under that ground: 6 %
        put()
        assert not notes(), notes()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_hazard_arr_classes():
    d = np.array([0.01, 0.2, 0.4, 1.0, 1.5, 3.0, 5.0, 0.2])
    v = np.array([3.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 2.5])
    c = hazard.arr_classes(d, v)
    assert c.tolist() == [0, 1, 2, 3, 4, 5, 6, 5], c.tolist()
    # the engine's own depth x speed peak wins over the product of the peaks
    c2 = hazard.arr_classes(np.array([0.4]), np.array([1.0]), np.array([0.2]))
    assert c2.tolist() == [2]


def _let_out(tab):
    q = tab["breach_m3s"] + tab["spillway_m3s"]
    return float(np.sum(0.5 * (q[1:] + q[:-1]) * np.diff(tab["t_s"])))


def test_boann_reservoir_empty_pool_lets_out_no_more_than_it_holds():
    """16.1.6: a pool is empty at the first level of its storage table. Where the breach bottom or
    a spillway rating reaches below that level the flow laws went on for ever on the head left
    there, and a 450 000 m3 pool let out 9.1 million m3 in a day with a mass balance of 0 %. An
    empty pool passes its inflow and no more, in every breach mode, and the run is told."""
    day = 24 * 3600.0
    table = [[304.0, 60000.0], [310.0, 120000.0]]             # 450 000 m3 below 309 m
    for mode, more in (("overtopping", {}), ("piping", {}),
                       ("erosion", {"kd_cm3_per_Ns": 200.0, "width": 40.0})):
        for q_in in (0.0, 5.0):
            r = _res(area=table, start_level=309.0, crest=308.8, inflow_cms=q_in,
                     breach=dict({"mode": mode, "bottom": 302.0, "width": 20.0, "hours": 0.5,
                                  "side_slope": 1.0}, **more))
            held = r.storage.volume(309.0)
            assert abs(held - 450000.0) < 1e-6, held
            tab = r.route(day)
            out, left = _let_out(tab), float(tab["volume_m3"][-1])
            # (the table's 2 s steps over an erosion breach's sharp peak: 0.3 %, as it is for a
            # table that reaches the breach bottom)
            tol = 1e-2 if mode == "erosion" else 1e-3
            assert abs(out - (held - left + q_in * day)) < tol * held, (mode, q_in, out, left)
            assert left < 1e-6 * held, (mode, q_in, left)             # it does empty
            assert abs(tab["breach_m3s"][-1] - q_in) < 1e-9, (mode, q_in, tab["breach_m3s"][-1])
            assert tab["level_m"][-1] == 304.0, (mode, tab["level_m"][-1])
            assert len(r.warnings) == 1 and "302 m" in r.warnings[0] \
                and "304 m" in r.warnings[0], r.warnings
    # a prism whose floor is above the breach bottom, and a spillway rating that still flows at
    # the pool's first level with the breach shut: the same
    r = _res(floor=105.0, start_level=108.0, breach={"bottom": 104.0})
    tab = r.route(day)
    assert abs(_let_out(tab) - 3.0e5) < 1e-3 * 3.0e5 and len(r.warnings) == 1, _let_out(tab)
    r = _res(spillway=[[99.0, 4.0], [108.0, 40.0]], breach={"start_h": 1e6})
    tab = r.route(day)
    assert abs(_let_out(tab) - 8.0e5) < 1e-3 * 8.0e5 and tab["spillway_m3s"][-1] == 0.0, tab
    assert len(r.warnings) == 1 and "the spillway still flows there" in r.warnings[0], r.warnings
    # a table that reaches the breach bottom is not warned about
    r = _res(area=[[302.0, 40000.0]] + table, start_level=309.0, crest=308.8,
             breach={"bottom": 302.0})
    assert not r.warnings                       # nor is a pool that has not been routed yet
    r.route(day)
    assert not r.warnings, r.warnings


def test_boann_reservoir_run_is_told_when_the_breach_reaches_below_the_table():
    """The warning reaches run.json, and the grid takes in no more than the pool held plus what
    flowed into it."""
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_res_low_")
    try:
        case = _case(tmp, extra_res={"bottom": 298.0, "width": 20.0, "hours": 0.25})
        st = cli.run(case, solver="acc", backend="cpu", quiet=True)
        held = np.interp(310.5, [300.0, 305.0, 312.0], [0.0, 500000.0, 3300000.0])
        assert st["reservoir_outflow_m3"] <= held + 5.0 * 7200.0 + 1e-3 * held, (st, held)
        assert len(st["reservoir_warnings"]) == 1
        with open(os.path.join(os.path.dirname(case), "results", "run_run.json")) as f:
            warned = json.load(f)["warnings"]
        assert any("breach (bottom 298 m)" in w and "level 300 m" in w for w in warned), warned
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_reservoir_stage_area_table_gives_the_trapezoid_volumes():
    """No test held the volume of a stage-area table: a factor in it would have passed, and with
    it a wrong dam-break hydrograph. At the table's levels the volume is the trapezoid sum; between
    them it is linear (the same curve as the stage-storage table with those volumes), and level()
    is its inverse."""
    table = [[300.0, 0.0], [305.0, 200000.0], [312.0, 600000.0]]
    a = _res(area=table, start_level=310.0, crest=311.0, breach={"bottom": 300.0}).storage
    s = _res(storage=[[300.0, 0.0], [305.0, 500000.0], [312.0, 3300000.0]], start_level=310.0,
             crest=311.0, breach={"bottom": 300.0}).storage
    want = {300.0: 0.0, 305.0: 0.5 * 5.0 * 200000.0,
            312.0: 0.5 * 5.0 * 200000.0 + 0.5 * 7.0 * (200000.0 + 600000.0),
            302.5: 250000.0, 308.5: 1900000.0}
    for level, vol in want.items():
        assert abs(a.volume(level) - vol) < 1e-6, (level, a.volume(level), vol)
        assert abs(s.volume(level) - vol) < 1e-6, (level, s.volume(level), vol)
        assert abs(a.level(vol) - level) < 1e-9, (vol, a.level(vol), level)
    # a prism: area x depth
    p = _res(area_m2=1.0e5, floor=100.0, start_level=108.0, crest=108.0).storage
    assert abs(p.volume(108.0) - 8.0e5) < 1e-6 and abs(p.level(4.0e5) - 104.0) < 1e-9
