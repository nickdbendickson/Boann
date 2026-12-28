"""Inputs that ran a different case from the one written, without a word:

- a level-pool reservoir whose storage table stops above the breach bottom went on discharging with
  no water left (reservoir.py);
- a TOML integer became 0.0 or 4.0 in the deck, and 0.0 is no "off" to a NIT flag; a false did not
  turn off a word that is on by default (tomldeck.py);
- a curve number, moisture deficit, Ks or suction head outside its range was clipped (losses.py);
- `boann ensemble` ran its members up to the first whose drawn value no run takes, then stopped with
  no maps (ensemble.py);
- `boann ensemble` with nscale turned a Manning grid's no-data cells into an n unless the grid's
  no-data value was -9999 (ensemble.py);
- on NIT `boann ensemble` left qscale out without a word where the .bci began with a byte-order mark."""
import filecmp
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import cli, deckio, deckwords, engine as mfe, engine_nit, ensemble, fvdeck, losses, tomldeck
from boann.hydro.cases import valley_deck, write_asc
from boann.hydro.deckio import read_par
from common import need_cpu_build
from test_boann_rain import _deck, _slope
from test_boann_reservoir import _case, _res


def _volume(q, t):
    return float(np.sum(0.5 * (q[1:] + q[:-1]) * np.diff(t)))


def _balance(r, hours):
    """(table, water let out, water the pool had and got, its last volume) of a routing."""
    tab = r.route(hours * 3600.0)
    t = tab["t_s"]
    assert np.all(np.diff(t) >= 0.0)
    return (tab, _volume(tab["breach_m3s"] + tab["spillway_m3s"], t),
            tab["volume_m3"][0] + _volume(tab["inflow_m3s"], t), tab["volume_m3"][-1])


def test_boann_review_an_empty_pool_lets_out_only_its_inflow():
    # the breach goes to 100 m: a table from 104 m with no water below it, one with 400,000 m3 below
    # it, and one whose first rows hold none, so that the pool's lowest level is 104 m again
    tables = {"no water below": {"area": [[104.0, 1e4], [110.0, 2e5]]},
              "400,000 m3 below": {"storage": [[104.0, 4e5], [108.0, 1e6]]},
              "rows of no water": {"storage": [[90.0, 0.0], [104.0, 0.0], [108.0, 1e6]]}}
    modes = ({"hours": 0.5}, {"mode": "piping", "hours": 0.5, "pipe_level": 101.0},
             {"mode": "erosion", "hours": None, "kd_cm3_per_Ns": 200.0, "side_slope": 1.0,
              "trigger_level": 106.0})
    spill = {"spillway": [[103.0, 0.0], [108.0, 50.0]]}
    for name, table in tables.items():
        for breach in modes if name == "400,000 m3 below" else modes[:1]:
            for more in ({}, spill) if breach is modes[0] else (spill,):
                # an eroding breach is cut once a step, so its table is right to first order in dt
                r = _res(dt_s=2.0 if breach.get("mode") == "erosion" else 10.0, inflow_cms=7.0, breach=breach, **dict(table, **more))
                r.storage = type(r.storage)(r.storage.z, r.storage.v)
                tab, out, had, left = _balance(r, 2.0)
                what = (name, breach, more, out, had)
                assert out <= had * 1.002, what                         # 0.2 %: the trapezoid sum
                assert left == 0.0 and abs(out - had) < 0.002 * had, what
                total = tab["breach_m3s"] + tab["spillway_m3s"]
                assert abs(total[-1] - 7.0) < 1e-9, (what, total[-1])
                assert total.max() > 200.0, what
                assert len(r.warnings) == 1 and "104 m" in r.warnings[0], r.warnings
    # the pool fills again once more comes in than flows out at the lowest level, and empties again
    r = _res(dt_s=10.0, inflow=[[0.0, 0.0], [1.0, 0.0], [1.5, 900.0], [2.0, 900.0], [2.5, 0.0]],
             breach={"hours": 0.0}, **tables["no water below"])
    tab, out, had, left = _balance(r, 4.0)
    assert left == 0.0 and abs(out - had) < 0.002 * had, (out, had)
    assert tab["level_m"][tab["t_s"] == 2.0 * 3600.0][0] > 105.0


def test_boann_review_a_table_down_to_the_breach_bottom_routes_as_before():
    # RK4 at dt with the volume held at the table's first row, as every version did it
    for more in ({}, {"inflow_cms": 7.0, "spillway": [[103.0, 0.0], [108.0, 50.0]]}):
        r = _res(dt_s=5.0, breach={"hours": 0.0}, **more)
        tab = r.route(3 * 3600.0)
        assert getattr(r, "empty_s", None) is None
        assert tab["t_s"].size == 3 * 720 + 1 and np.all(np.diff(tab["t_s"]) == 5.0)
        st, br, v = r.storage, r.breach, r.storage.volume(108.0)
        for k in range(tab["t_s"].size):
            assert tab["volume_m3"][k] == v, k

            def rate(tt, vv):
                lv = st.level(max(vv, 0.0))
                return r.q_in(tt) - (br.q(tt, lv) + r.q_spill(lv))
            t = 5.0 * k
            k1 = rate(t, v)
            k2 = rate(t + 2.5, v + 2.5 * k1)
            k3 = rate(t + 2.5, v + 2.5 * k2)
            k4 = rate(t + 5.0, v + 5.0 * k3)
            v = max(v + 5.0 / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4), 0.0)


def test_boann_review_an_empty_pool_in_a_run():
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        case = _case(tmp, {"hours": 0.2, "width": 60.0})
        base = os.path.dirname(case)
        with open(os.path.join(base, "area.csv"), "w") as f:
            f.write("level,area\n307,20000\n312,300000\n")              # the breach goes to 304 m
        with open(case) as f:
            deck = f.read()
        assert "sim_time 7200.0" in deck
        with open(case, "w") as f:
            f.write(deck.replace("sim_time 7200.0", "sim_time 2700.0"))
        st = cli.run(case, solver="acc", backend="cpu", quiet=True)
        # 5 m at a mean area of 160,000 m2 is 800,000 m3; the pool starts 3.5 m up the table
        had = 3.5 / 5.0 * 800000.0 + 5.0 * 2700.0
        assert st["reservoir_outflow_m3"] <= 1.001 * had, (st["reservoir_outflow_m3"], had)
        assert abs(st["injected_m3"] - had) < 0.01 * had, (st["injected_m3"], had)
        with open(st["run_json"]) as f:
            said = [w for w in json.load(f)["warnings"] if "storage table" in w]
        assert len(said) == 1 and "307 m" in said[0] and "304 m" in said[0], said
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_review_the_storage_table_warning_says_what_the_table_holds():
    def said(storage, **kw):
        r = _res(storage=storage, **kw)
        r.route(2 * 3600.0)
        assert len(r.warnings) == 1, r.warnings
        return r.warnings[0]
    # tables that reach the breach bottom (100 m) and hold no water below 102 m: nothing to ask for
    for low in ([[100, 0]], [[90, 0], [99, 0]], [[101, 0]]):
        w = said(low + [[102, 0], [110, 1e6]])
        assert "holds no water from level 102 m down to {} m".format(low[0][0]) in w, w
        assert "stops at" not in w and "Give the table" not in w, w
    w = said([[90, 5e4], [102, 5e4], [110, 1e6]])
    assert "the same 50000 m3 at every level from 90 m up to 102 m" in w and "stops at" not in w, w
    # tables that do stop above it
    w = said([[102, 0], [110, 1e6]])
    assert "stops at level 102 m (0 m3)" in w and "down to the breach bottom, with 0 m3 there if" in w, w
    w = said([[102, 5e4], [110, 1e6]])
    assert "stops at level 102 m (50000 m3)" in w and w.endswith("Give the table down to the breach bottom"), w
    # the table reaches the breach bottom, and it is the spillway that flows on
    w = said([[100, 0], [110, 1e6]], spillway=[[90, 0], [98, 20], [110, 50]])
    assert "the spillway still flows there" in w and "breach" not in w, w


def test_boann_review_the_warning_of_a_pool_given_by_area_asks_for_no_volume():
    # a pool given by areas is empty at its first level; a row of 0 further down would add water to it
    for given, says in (({"area": [[102, 5000], [108, 15000]]}, "areas (m2) start at level 102 m"),
                        ({"area_m2": 8000.0, "floor": 102.0}, "floor is at level 102 m")):
        r = _res(start_level=107.0, **given)
        r.route(4 * 3600.0)
        w, = r.warnings
        assert says in w and "the breach (bottom 100 m) still flows there" in w, w
        assert "m3" not in w and "Give the table" not in w and "Only if the pool does hold water below" in w, w


TOML = """[domain]
dem = "run.dem.asc"
roughness_file = "run.n.asc"
z_units = "metres"
xy_units = "metres"
[time]
sim_time = 900
initial_tstep = 10
massint = 300
[sources]
bci = "run.bci"
bdy = "run.bdy"
[output]
dirroot = "{0}"
resroot = "run"
outputs = "none"
arrival_depths = [1, 2.5]
[solver]
name = "nit"
{1}
"""


def test_boann_review_toml_integers_and_false_reach_the_nit_deck():
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        valley_deck(tmp, sim_s=900.0)
        toml = os.path.join(tmp, "case.toml")

        def deck(words):
            with open(toml, "w") as f:
                f.write(TOML.format("r", words))
            par = tomldeck.par_for_run(toml)[0]
            return read_par(par), engine_nit.Deck(par)

        flags = ("nitfloor", "nitsinuosity", "nitcoarse", "nitsubn", "nitcrests")
        attrs = ("depth_floor", "sinuosity", "coarse_out", "sub_n", "crests")
        for off in ("0", "false"):
            par, d = deck("subgrid = 4\nnitslopegate = {0}\nnitconvtable = {0}\n".format(off) +
                          "\n".join("{} = {}".format(k, off) for k in flags))
            for k, a in zip(flags, attrs):
                assert getattr(d, a) is False, "{} = {} left it on ({})".format(k, off, par.get(k))
            assert d.slope_gate is None and d.conv_levels == 0 and d.r == 4
            assert par["subgrid"] == "4", par
        for on in ("1", "true"):
            par, d = deck("\n".join("{} = {}".format(k, on) for k in flags))
            assert all(getattr(d, a) is True for a in attrs), par
        par, d = deck("nitslopegate = [0, 0.02]\nnittheta = 1\ndepthoff = 1\nnolimitslopes = 0\n"
                      "padaptive = 0\n")
        assert par["nitslopegate"] == "0 0.02" and d.slope_gate == (0.0, 0.02), par
        assert d.theta_min == 1.0 and par["sim_time"] == "900" and par["arrival_depths"] == "1 2.5"
        # these words are on wherever they stand in a deck, whatever follows them
        assert "padaptive" not in par and "nolimitslopes" not in par and par["depthoff"] is True, par
        # a deck an earlier version wrote from a TOML case
        with open(os.path.join(tmp, "run.par"), "a") as f:
            f.write("nitfloor 0.0\nnitcrests 0.0\n")
        d = engine_nit.Deck(os.path.join(tmp, "run.par"))
        assert d.depth_floor is False and d.crests is False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_review_toml_nit_flags_at_zero_run_as_no_flags():
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        valley_deck(tmp, sim_s=900.0)
        for name, words in (("plain", "subgrid = 4"),
                            ("zero", "subgrid = 4\nnitfloor = 0\nnitsinuosity = 0\nnitsubn = 0")):
            toml = os.path.join(tmp, name + ".toml")
            with open(toml, "w") as f:
                f.write(TOML.format(name, words))
            cli.run(toml, backend="cpu", quiet=True)
        for ext in ("max", "mass"):
            assert filecmp.cmp(os.path.join(tmp, "plain", "run." + ext),
                               os.path.join(tmp, "zero", "run." + ext), shallow=False), ext
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_review_toml_false_turns_off_what_is_on_by_default():
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        valley_deck(tmp, sim_s=900.0)

        def deck(name, words):
            toml = os.path.join(tmp, name + ".toml")
            with open(toml, "w") as f:
                f.write(TOML.format(name, words).replace('"nit"', '"dg2"'))
            return tomldeck.par_for_run(toml)[0]

        def run(name, words):
            par = deck(name, words)
            cli.run(par, solver="dg2", backend="cpu", quiet=True)
            with open(os.path.join(tmp, name, "run.max"), "rb") as f:
                return f.read()
        raw, held = run("raw", "nolimitslopes = true"), run("held", "")
        assert raw != held
        assert run("off", "limitslopes = false") == raw, "limitslopes = false left the limiter on"
        assert run("on", "limitslopes = true") == held
        for off in ("false", "0", "0.0", '"0"', '"off"'):
            assert fvdeck.Deck(deck("w", "limitslopes = " + off)).dg2_limiter is False, off
            if '"' not in off:                  # a stand-alone word takes no text (16.1.6)
                assert fvdeck.Deck(deck("w", "nolimitslopes = " + off)).dg2_limiter is True, off
        for on in ("true", "1", '"on"'):
            assert fvdeck.Deck(deck("w", "limitslopes = " + on)).dg2_limiter is True, on
        with open(deck("w", "culvert_relax = false\nculvert_sense = false\nqt_dryskip = false\n"
                            "nitcrests = false")) as f:
            lines = f.read().split("\n")
        for line in ("culvert_relax 0", "culvert_sense 0", "qt_dryskip 0", "nitcrests 0"):
            assert line in lines, (line, lines)
        # a .par's limitslopes is another program's word, whose value Boann does not read
        for v, n in (("0", 1), ("off", 1), (True, 0), ("1", 0)):
            for solver in ("dg2", "fv"):
                w = [x for x in deckwords.unread({"limitslopes": v}, solver) if "nolimitslopes" in x]
                assert len(w) == (n if solver == "dg2" else 0), (v, solver, w)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


RAIN = ((60.0, 0.0), (60.0, 1.0))
GA = {"ga_ks": 5.0, "ga_psi": 100.0, "ga_dtheta": 0.3}


def _soil(tmp, name, method, single=None, grids=None, hole=False):
    """The .infil and .max of a closed box under rain with these soil values, or the refusal."""
    d = os.path.join(tmp, name)
    z = np.full((6, 6), 50.0)
    if hole:
        z[0, 0] = -9999.0
    extra = ["losses " + method] + ["{} {}".format(k, v) for k, v in (single or {}).items()]
    os.makedirs(d)
    for k, (a, nodata) in (grids or {}).items():
        write_asc(os.path.join(d, k + ".asc"), a, 0.0, 0.0, 10.0, fmt="%.8g", nodata=nodata)
        extra.append("{0}file {0}.asc".format(k))
    try:
        mfe.run_par(_deck(d, z, rain=RAIN, sim=600, extra=extra), backend="cpu")
    except mfe.EngineError as e:
        return str(e)
    out = []
    for ext in ("infil", "max"):
        with open(os.path.join(d, "results", "run." + ext), "rb") as f:
            out.append(f.read())
    return out


def test_boann_review_soil_values_out_of_range_are_refused():
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        def refused(name, *says, **kw):
            got = _soil(tmp, name, **kw)
            assert isinstance(got, str), "{} ran".format(name)
            assert all(s in got for s in says), (name, got)

        share = np.full((6, 6), 75.0)
        share[2:4, 2:4] = 0.75
        share[2, 2] = 0.6
        refused("cn", "cn 0.75", "1 to 100", "75, not 0.75", method="scs", single={"cn": 0.75})
        refused("cn high", "cn 130", "1 to 100", method="scs", single={"cn": 130})
        refused("cn grid", "cnfile cn.asc", "1 to 100", "4 of the DEM's 36", "0.6 to 0.75",
                method="scs", grids={"cn": (share, -9999.0)})
        refused("cn no-data", "cnfile cn.asc", "NODATA_value", "-32768",
                method="scs", grids={"cn": (np.where(share < 1, -32768, share), -9999.0)})
        refused("dtheta", "ga_dtheta 30", "0 to 1", "0.3, not 30", method="greenampt",
                single=dict(GA, ga_dtheta=30))
        for k, v in (("ga_dtheta", 30.0), ("ga_ks", -5.0), ("ga_psi", -100.0)):
            rest = {q: x for q, x in GA.items() if q != k}
            refused(k + " grid", "{0}file {0}.asc".format(k), "36 of the DEM's 36", "{:g}".format(v),
                    method="greenampt", single=rest, grids={k: (np.full((6, 6), v), -9999.0)})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_review_soil_values_in_range_run_as_before():
    """The rounding of a float32 raster, no-data cells and cells off the DEM stop nothing."""
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        cn = np.full((6, 6), 75.0)
        cn[1] = 100.0
        plain = _soil(tmp, "plain", "scs", grids={"cn": (cn, -9999.0)}, hole=True)
        assert not isinstance(plain, str), plain
        near = cn.copy()
        near[1] = 100.00001
        near[0, 0] = 0.0                                                # the DEM's no-data cell
        assert _soil(tmp, "near", "scs", grids={"cn": (near, -9999.0)}, hole=True) == plain
        for nodata in (0.0, -9999.0, float("nan")):                     # row 1 takes the 100
            gap = cn.copy()
            gap[1] = nodata
            single = {"cn": 100} if nodata else {}
            got = _soil(tmp, "gap {}".format(nodata), "scs", single, {"cn": (gap, nodata)}, hole=True)
            assert got == plain, (nodata, got if isinstance(got, str) else "")
        one = _soil(tmp, "one", "greenampt", GA)
        assert not isinstance(one, str), one
        gap = np.full((6, 6), 0.3)
        gap[3] = -9999.0
        assert _soil(tmp, "ga gap", "greenampt", GA, {"ga_dtheta": (gap, -9999.0)}) == one
        full = _soil(tmp, "full", "greenampt", dict(GA, ga_dtheta=1))
        assert _soil(tmp, "full32", "greenampt", dict(GA, ga_dtheta=1.0000001)) == full
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_review_runon_at_zero_is_off():
    valid = np.ones((3, 3), bool)
    for v in ("0", "0.0", "off", "no", "false", True, "1"):
        par = dict({k: str(x) for k, x in GA.items()}, losses="greenampt", runon=v)
        on = losses.from_par(par, ".", valid.shape, valid).runon
        assert on is (v in (True, "1")), "runon {} gave {}".format(v, on)


def _ensemble(case, **kw):
    """What boann ensemble of this case says when it stops, and the names of the members it ran."""
    real, ran = cli.run, []

    def run(p, **k):
        ran.append(os.path.basename(os.path.dirname(p)))
        return real(p, **k)
    cli.run = run
    try:
        js = ensemble.run(case, backend="cpu", quiet=True, **kw)
        return js, ran
    except (RuntimeError, ValueError) as e:
        return "{}: {}".format(type(e).__name__, e), ran
    finally:
        cli.run = real


def test_boann_review_an_ensemble_stops_before_its_first_run_on_a_value_no_run_takes():
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        out = os.path.join(tmp, "ens")
        si = ["z_units metres", "xy_units metres"]
        scs = _deck(os.path.join(tmp, "scs"), _slope(16, 24), rain=RAIN, sim=600, free="E",
                    extra=["losses scs", "cn 90"] + si)

        def stops(case, *says, **kw):
            got, ran = _ensemble(case, out_dir=out, **kw)
            assert not ran, "{} member(s) ran before it stopped: {}".format(len(ran), got)
            assert isinstance(got, str) and got.startswith("EnsembleError"), got
            assert all(s in got for s in says), (says, got)

        def runs(case, **kw):
            got, ran = _ensemble(case, out_dir=out, **kw)
            assert not isinstance(got, str), got
            assert len(ran) == len(got["members"]) == got["members_used"], got
            return got
        # the draws of seed 1: 97.4 and 103.2 are the largest
        stops(scs, "s020", "cn 103.223", "1 to 100", "tri:min,mode,max",
              dists=["cn=lognormal:90,0.06"], sample=20)
        stops(scs, "m002_cn103", "2 of 3 members", "m003_cn0.75 (cn 0.75)", vary=["cn=80,103,0.75"])
        for solver in ("fv", "fv2", "dg2", "fvq", "accq", "nit"):
            stops(scs, "m002_cn103", "1 to 100", vary=["cn=80,103"], solver=solver)
        for key, bad, solver in (("nscale", "-1", "acc"), ("qscale", "-2", "acc"), ("fpfric", "-0.05", "fv"),
                                 ("nscale", "nan", "acc"), ("cn", "nan", "acc"), ("fpfric", "low", "acc"),
                                 ("theta", "1.2", "acc"), ("cfl", "1.2", "fv"), ("subgrid", "99", "nit"),
                                 ("lossint", "-5", "acc")):
            stops(scs, "m002", "{} {}".format(key, bad), vary=["{}=1,{}".format(key, bad)], solver=solver)
        # a value the run has no use for stops nothing, and one held to a bound is named
        js = runs(scs, vary=["ga_dtheta=0.3,30"])
        js = runs(scs, vary=["cfl=0.5,0.9"])
        assert any("cfl above 0.7 as 0.7" in w and "m002_cfl0.9 0.9" in w for w in js["warnings"]), js["warnings"]
        js = runs(scs, vary=["subgrid=2,2.6"], solver="nit")
        assert any("subgrid as the whole number below it: m002_subgrid2.6 2.6" in w for w in js["warnings"]), js
        # a value laid on a grid's no-data cells counts where there are any on the DEM
        ga = _deck(os.path.join(tmp, "ga"), _slope(16, 24), rain=RAIN, sim=600, free="E",
                   extra=["losses greenampt", "ga_ks 5", "ga_psi 100", "ga_dthetafile d.asc"] + si)
        share = np.full((16, 24), 0.3)
        write_asc(os.path.join(tmp, "ga", "d.asc"), share, 0.0, 0.0, 10.0, fmt="%.3f")
        runs(ga, vary=["ga_dtheta=0.2,1.5"])
        share[3, 4] = -9999.0
        write_asc(os.path.join(tmp, "ga", "d.asc"), share, 0.0, 0.0, 10.0, fmt="%.3f")
        stops(ga, "m002_ga_dtheta1.5", "no-data cells take ga_dtheta 1.5", "0 to 1", vary=["ga_dtheta=0.2,1.5"])
        # the reservoir file's entries
        dam = _case(tmp, {"width": 30.0, "hours": 0.5})
        stops(dam, "m002_res_weir_c1.7", "res_weir_c 1.7", "0.3-1.5", vary=["res_weir_c=1,1.7"])
        stops(dam, "res_bottom 311.5", "not below the crest", vary=["res_bottom=304,311.5"])
        with open(os.path.join(tmp, "case", "area.csv"), "w") as f:
            f.write("level,volume\n305,50000\n312,2000000\n")
        with open(os.path.join(tmp, "case", "dam.reservoir.json")) as f:
            spec = json.load(f)
        spec["storage"] = spec.pop("area")
        with open(os.path.join(tmp, "case", "dam.reservoir.json"), "w") as f:
            json.dump(spec, f)
        stops(dam, "res_start_level 304", "305 or more", "50000 m3", vary=["res_start_level=310,304"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _stopped(case, out, *says, **kw):
    """The words an ensemble of this case stops with, before any run."""
    got, ran = _ensemble(case, out_dir=out, **kw)
    assert isinstance(got, str) and got.startswith("EnsembleError") and not ran, (ran, got)
    assert all(s in got for s in says), (says, got)
    return got


def test_boann_review_qscale_scales_a_bci_with_a_byte_order_mark():
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        case = _deck(os.path.join(tmp, "case"), _slope(16, 24), rain=RAIN, sim=600,
                     extra=["bcifile run.bci", "bdyfile run.bdy"])
        with open(os.path.join(tmp, "case", "run.bdy"), "w") as f:
            f.write("inflow\nin\n2 seconds\n0.5 0\n0.5 600\n")
        with open(case) as f:
            deck = f.read()
        with open(case, "w") as f:
            f.write(deck.replace("rainfall run.rain\n", ""))
        flow = {}
        for mark in ("", "\ufeff"):
            with open(os.path.join(tmp, "case", "run.bci"), "w", encoding="utf-8") as f:
                f.write(mark + "P 25 85 QVAR in\n")
            out = os.path.join(tmp, "ens" + str(len(mark)))
            js, _ran = _ensemble(case, out_dir=out, vary=["qscale=0.5,2"], solver="nit")
            assert not isinstance(js, str), js
            for m in js["members"]:
                res = os.path.join(out, m["name"], "results", "run.")
                with open(res + "max", "rb") as f:
                    flow[mark, m["name"]] = f.read()
        same = [flow["", n] == flow["\ufeff", n] for n in ("m001_qscale0.5", "m002_qscale2")]
        assert same == [True, True], "with the mark qscale gave another flood: {}".format(same)
        # a .bci with no inflow to scale
        with open(os.path.join(tmp, "case", "run.bci"), "w") as f:
            f.write("E -1e9 1e9 HFIX 101\n")
        _stopped(case, os.path.join(tmp, "none"), "qscale 0.5 scales nothing", "run.bci",
                 vary=["qscale=0.5,2"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_review_an_ensemble_of_a_case_that_cannot_run_says_so():
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        out = os.path.join(tmp, "width", "cn")              # keys in a folder's name are no blame
        n = [0]

        def deck(*extra):
            n[0] += 1
            return _deck(os.path.join(tmp, "c{}".format(n[0])), _slope(16, 24), rain=RAIN, sim=600, free="E",
                         extra=list(extra) + ["z_units metres", "xy_units metres"])

        def case_fault(case, *says, **kw):
            got = _stopped(case, out, "the case itself cannot run: ", *says, **kw)
            assert "values a run takes" not in got and "members cannot run" not in got, got

        def value_fault(case, *says, **kw):
            assert "the case itself" not in _stopped(case, out, "values a run takes", *says, **kw)
        dam = _case(tmp, {"width": 30.0, "hours": 0.5})
        spec = os.path.join(tmp, "case", "dam.reservoir.json")
        with open(spec) as f:
            js = json.load(f)
        with open(spec, "w") as f:
            json.dump({k: v for k, v in js.items() if k != "crest"}, f)
        case_fault(dam, "crest (top of dam) is needed", vary=["res_width=10,20", "res_hours=0.5,1",
                                                              "res_start_level=309,310"])
        case_fault(deck("manningfile gone.asc"), "gone.asc", vary=["cfl=0.5,0.6"])
        case_fault(deck("losses scs"), "needs cn or cnfile", vary=["fpfric=0.03,0.04"])
        case_fault(deck("breaklinefile gone.txt"), "gone.txt", vary=["fpfric=0.03"], solver="fv")
        case_fault(deck("losses scs", "cn 80"), "rainfall", vary=["cn=70,80,103"], solver="subfv")
        # what the members change is still named, one member or all, a file's name too
        value_fault(deck("losses scs"), "Give cn only", vary=["cn=103"])
        value_fault(deck("losses scs", "cn 80"), "Give cn only", "2 of 2", vary=["cn=103,104"])
        value_fault(deck("losses scs", "cn 103"), "Give cn only", vary=["cn=104,105"])
        value_fault(deck(), "Give manningfile only", vary=["manningfile=gone.asc,lost.asc", "cfl=0.5,0.6"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_review_an_ensemble_stops_on_a_wrong_precision_before_its_first_run():
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        case = _deck(os.path.join(tmp, "case"), _slope(16, 24), rain=RAIN, sim=600)
        out = os.path.join(tmp, "ens")
        for solver in ("acc", "fv", "nit"):
            _stopped(case, out, "m003_precisionquad", "Give precision only", "single or double",
                     vary=["precision=single,double,quad"], solver=solver)
        got, ran = _ensemble(case, out_dir=out, vary=["precision=single,double"], solver="fv")
        assert len(ran) == 2 and not isinstance(got, str), got
        # --precision would go before the members' own, which no run would then read
        got, ran = _ensemble(case, out_dir=out, vary=["precision=single,double"], solver="fv", precision="double")
        assert not ran and "give one or the other" in str(got), got
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_review_an_ensemble_member_starts_from_an_earlier_ones_result():
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        case = _deck(os.path.join(tmp, "case"), _slope(16, 24), rain=RAIN, sim=600,
                     extra=["losses scs", "cn 90"])
        out, mem = os.path.join(tmp, "ens"), os.path.join(tmp, "m.csv")
        first = os.path.join(out, "spin", "results", "run.max")
        write_asc(os.path.join(tmp, "case", "zero.asc"), np.zeros((16, 24)), 0.0, 0.0, 10.0, fmt="%.3f")

        def members(cn, start=first):
            with open(mem, "w") as f:
                f.write("name,sim_time,startfile,cn\nspin,600,zero.asc,90\nwet,600,{},{}\n".format(start, cn))
        rel = os.path.relpath(first, os.path.join(tmp, "case"))
        for solver in ("acc", "nit"):
            was = None
            for start in (first, rel):                      # the second time over the first one's results
                members(90, start)
                js, ran = _ensemble(case, out_dir=out, members_csv=mem, solver=solver)
                assert ran == ["spin", "wet"] and not isinstance(js, str), (ran, js)
                assert js["members_used"] == 2
                with open(os.path.join(out, "wet", "results", "run.max"), "rb") as f:
                    got = f.read()
                assert got == (was or got), "the same command gave another result"
                was = got
            alone = os.path.join(tmp, "alone" + solver)     # the same start, given as any other file
            shutil.copyfile(first, os.path.join(tmp, "case", "spun.asc"))
            _ensemble(case, out_dir=alone, vary=["startfile=spun.asc"], solver=solver)
            with open(os.path.join(alone, "m001_startfilespun.asc", "results", "run.max"), "rb") as f:
                assert f.read() == was
            shutil.rmtree(out)
        # what else such a member's deck holds is judged before the first run; a file no member writes too
        members(103)
        _stopped(case, out, "member wet (cn 103)", "Give cn only", members_csv=mem)
        members(90, os.path.join(out, "other", "results", "run.max"))
        _stopped(case, out, "member wet (startfile ", "Give startfile only", members_csv=mem)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_review_an_ensemble_member_that_resumes_an_earlier_one_is_checked():
    """A bad cn beside a restart file that an earlier member writes was found only after that member's run."""
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        case = _deck(os.path.join(tmp, "case"), _slope(16, 24), rain=RAIN, sim=1000,
                     extra=["losses scs", "cn 90", "restartint 300"])
        out, mem = os.path.join(tmp, "ens"), os.path.join(tmp, "m.csv")
        rst = os.path.join(out, "spin", "results", "run.restart.npz")
        with open(mem, "w") as f:
            f.write("name,cn\nspin,90\n")
        for solver in ("acc", "fv"):
            kw = dict(members_csv=mem, solver=solver)
            _stopped(case, out, "(cn 103)", "Give cn only", vary=["restartfile=" + rst, "cn=103"], **kw)
            js, ran = _ensemble(case, out_dir=out, vary=["restartfile=" + rst, "cn=90"], **kw)
            assert ran[0] == "spin" and len(ran) == 2 and not isinstance(js, str), (ran, js)
            shutil.rmtree(out)
            # a restart file goes on only with the case that wrote it: found after the first run before
            _stopped(case, out, "is that of member spin", "startfile", vary=["restartfile=" + rst, "cn=80"], **kw)
            _stopped(case, out, "no restart file", vary=["restartfile=gone.npz"], **kw)
        _stopped(case, out, "restartfile works with", vary=["restartfile=" + rst, "cn=90"], members_csv=mem,
                 solver="accq")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_review_an_ensemble_names_the_members_own_files_and_the_bci_line():
    """A fault in the members' files is not the case's, when the case leaves that file to them; and a
    malformed inflow line is shown, not only that qscale has nothing to scale."""
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        case = _deck(os.path.join(tmp, "case"), _slope(16, 24), sim=600, extra=["bcifile run.bci"])
        out, cd = os.path.join(tmp, "ens"), os.path.join(tmp, "case")

        def bci(line):
            with open(os.path.join(cd, "run.bci"), "w") as f:
                f.write(line + "\n")
        for n in ("q100", "q500"):
            with open(os.path.join(cd, n + ".bdy"), "w") as f:
                f.write("series\nflow\n2 seconds\n1 0\n1 600\n")
        bci("P 25 85 QVAR in")
        for solver in ("acc", "fv", "nit"):
            got = _stopped(case, out, "bdyfile", "Give bdyfile only", vary=["bdyfile=q100.bdy,q500.bdy"],
                           solver=solver)
            assert "the case itself" not in got, got
        # a member's culvert no run would take, on NIT too, which reads the file later than the others
        pipe = _deck(os.path.join(tmp, "pipe"), _slope(16, 24), rain=RAIN, sim=60)
        for n, span in (("good", 1.2), ("bad", 3.0)):
            with open(os.path.join(tmp, "pipe", n + ".culvert"), "w") as f:
                f.write("c 85 85 145 85 shape=pipe span={} rise=1.2 inv_up=100.5 inv_dn=100.4\n".format(span))
        for solver in ("acc", "nit"):
            _stopped(pipe, out, "member m002", "a pipe is round", vary=["culvertfile=good.culvert,bad.culvert"],
                     solver=solver)
        # a file the case lacks is no excuse for a fault it has nothing to do with
        bad = _deck(os.path.join(tmp, "bad"), _slope(16, 24), rain=RAIN, sim=600, extra=["losses scs"])
        write_asc(os.path.join(tmp, "bad", "n1.asc"), np.full((16, 24), 0.05), 0.0, 0.0, 10.0, fmt="%.3f")
        _stopped(bad, out, "the case itself cannot run: ", "needs cn or cnfile", vary=["manningfile=n1.asc"])
        # and the members' missing files are theirs, though the case's is missing too
        gone = _deck(os.path.join(tmp, "gone"), _slope(16, 24), rain=RAIN, sim=600, extra=["manningfile n0.asc"])
        _stopped(gone, out, "member m001", "Give manningfile only", vary=["manningfile=n1.asc,n2.asc"])
        for line in ("W 0 160 QVAR in", "P,25,85,QVAR,in", "P 25 85 QFIX 0.5"):
            bci(line)
            _stopped(case, out, "scales nothing", "'{}'".format(line), vary=["qscale=0.5,2", "bdyfile=q100.bdy"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_review_an_ensemble_says_that_it_checks_the_decks():
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        case = _deck(os.path.join(tmp, "case"), _slope(16, 24), rain=RAIN, sim=60,
                     extra=["manningfile n.asc"])
        write_asc(os.path.join(tmp, "case", "n.asc"), np.full((16, 24), 0.05), 0.0, 0.0, 10.0, fmt="%.3f")
        said, read = [], []
        real, parse = cli.run, deckio._parse_asc

        def reads(path, shape):
            read.append(os.path.basename(path))
            return parse(path, shape)

        def stop(*_a, **_k):
            raise RuntimeError("the first member runs")
        cli.run, deckio._parse_asc = stop, reads
        try:
            ensemble.run(case, vary=["cfl=0.4,0.5,0.6"], backend="cpu", out_dir=os.path.join(tmp, "ens"), log=said.append)
        except RuntimeError as e:
            assert "the first member runs" in str(e), e
        finally:
            cli.run, deckio._parse_asc = real, parse
        assert said == ["checking the decks of 3 member(s) before the first run", "member 1/3: m001_cfl0.4"], said
        assert sorted(read) == ["n.asc", "run.dem.asc"], "each grid is read once: {}".format(read)
        assert deckio._KEPT is None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_review_nscale_keeps_the_no_data_cells_of_a_manning_grid():
    need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_rev_")
    try:
        want = None
        for nodata in (-9999.0, 0.0, 9999.0, 0.02, 1e30, float("nan"), -3.4028234663852886e+38):
            name = "{:g}".format(nodata)
            case = valley_deck(os.path.join(tmp, name), gauge=False, sim_s=600.0)
            with open(os.path.join(tmp, name, "run.n.asc")) as f:
                n = np.loadtxt(f, skiprows=6)
            n[20:40, 5:40] = nodata                                     # the channel's upper half
            write_asc(os.path.join(tmp, name, "run.n.asc"), n, 500000.0, 5200000.0, 20.0,
                      fmt="%.17g", nodata=nodata)
            par = ensemble.write_member(case, {"name": "m", "nscale": "1.5"},
                                        os.path.join(tmp, name, "m"))
            if nodata in (-9999.0, 0.0, 9999.0):
                cli.run(par, solver="acc", backend="cpu", quiet=True, products="none")
                with open(os.path.join(tmp, name, "m", "results", "run.max"), "rb") as f:
                    got = f.read()
                want = want or got
                assert got == want, "no-data {} gave another flood than -9999".format(name)
            m = np.loadtxt(read_par(par)["manningfile"], skiprows=6)
            assert np.all(m[20:40, 5:40] == -9999.0), (name, m[20, 5])
            assert np.allclose(m[:20], 1.5 * n[:20]), name
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
