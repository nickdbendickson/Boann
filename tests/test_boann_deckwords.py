"""A .par word Boann does not read used to pass in silence: `rainfal storm.rain` ran with no rain on
the grid, exit code 0 and a clean mass balance. A slip of a word Boann reads now stops the run in
every engine and on the command line, any other unused word is named in run.json, and the ordinary
words of other programs' decks still run (deckwords.py, Boann 14.16.0)."""
import ast
import json
import os
import shutil
import sys
import tempfile

import numpy as np

from boann.hydro import cli, deckio, deckwords, ensemble, tomldeck
from boann.hydro.deckio import EngineError

PKG = os.path.dirname(os.path.dirname(os.path.abspath(deckwords.__file__)))
RAIN_M = 0.05 / 6.0                    # 50 mm/h for 10 minutes


def _deck(d, lines, name="case.par", bom=False):
    n = 12
    with open(os.path.join(d, "d.asc"), "w") as f:
        f.write("ncols {0}\nnrows {0}\nxllcorner 0\nyllcorner 0\ncellsize 10\n"
                "NODATA_value -9999\n".format(n))
        f.write("\n".join(" ".join(["1.0"] * n) for _ in range(n)) + "\n")
    with open(os.path.join(d, "r.rain"), "w") as f:
        f.write("c\n2 hours\n50 0\n50 1\n")
    p = os.path.join(d, name)
    body = ["DEMfile d.asc", "resroot run", "dirroot out", "sim_time 600", "initial_tstep 1",
            "saveint 600", "massint 600", "fpfric 0.03", "z_units metres", "xy_units metres"]
    with open(p, "wb") as f:
        f.write((b"\xef\xbb\xbf" if bom else b"") + "\n".join(body + list(lines)).encode() + b"\n")
    return p


def _run(p, solver="acc", products="none"):
    st = cli.run(p, solver=solver, backend="cpu", quiet=True, products=products)
    with open(os.path.join(os.path.dirname(p), "out", "run_run.json")) as f:
        return st, json.load(f)


def _in_dir(fn):
    d = tempfile.mkdtemp(prefix="boann_deckwords_")
    try:
        return fn(d)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _stops(fn, kind, *says):
    try:
        fn()
    except kind as e:
        for s in says:
            assert s in str(e), (s, str(e))
        return
    raise AssertionError("no {} was raised".format(kind.__name__))


def test_boann_deckwords_a_misspelt_rainfall_stops_on_the_command_line():
    def go(d):
        for line, word in (("rainfal r.rain", "rainfal"), ("rain_fall r.rain", "rain_fall"),
                           ("rainfall=r.rain", "rainfall=r.rain"),
                           ("rainfall,r.rain", "rainfall,r.rain"), ("rain r.rain", "'rain'")):
            p = _deck(d, [line])
            _stops(lambda: cli.run(p, solver="acc", backend="cpu", quiet=True), cli.CliError,
                   word, "did you mean 'rainfall'")
            assert not os.path.exists(os.path.join(d, "out")), "a refused deck wrote results"
        for w in sorted(deckwords.NEEDS_VALUE):        # the word is right and its value is missing
            p = _deck(d, [w + "   # r.rain"])
            _stops(lambda: cli.run(p, solver="acc", backend="cpu", quiet=True), cli.CliError,
                   "no value for '{}'".format(w))
        # spelt right, the same deck rains
        _run(_deck(d, ["rainfall r.rain"]))
        a = deckio._read_asc(os.path.join(d, "out", "run.max"))[0]
        assert np.allclose(a, RAIN_M, atol=1e-3), a
    _in_dir(go)


def test_boann_deckwords_every_engine_refuses_a_slip_without_the_command_line():
    from boann.hydro import (engine_acc9, engine_accq, engine_dg2, engine_fv, engine_fv2,
                             engine_fvq, engine_nit, engine_subfv)

    def go(d):
        # a bare file word, before the engine looks for a file called True
        p = _deck(d, ["rainfall", "gaugefile"])
        for eng in (engine_acc9, engine_accq, engine_fv, engine_fv2, engine_dg2, engine_fvq,
                    engine_nit, engine_subfv):
            _stops(lambda: eng.run_par(p, backend="cpu"), EngineError, "no value for 'rainfall'")
        from boann.hydro import qtbuild
        _stops(lambda: qtbuild.mesh_command(p), EngineError, "no value for 'rainfall'")
        p = _deck(d, ["breachfle b.json"])
        _stops(lambda: qtbuild.mesh_command(p), EngineError, "did you mean 'breachfile'")
        for eng in (engine_acc9, engine_accq, engine_fv, engine_fv2, engine_dg2, engine_fvq,
                    engine_nit, engine_subfv):
            _stops(lambda: eng.run_par(p, backend="cpu"), EngineError, "breachfle",
                   "did you mean 'breachfile'")
    _in_dir(go)


def test_boann_deckwords_slips_are_named_and_other_programs_words_are_not():
    for w, m in (("rainfal", "rainfall"), ("bdyfil", "bdyfile"), ("startfiel", "startfile"),
                 ("breach", "breachfile"), ("culvert", "culvertfile"), ("bci", "bcifile"),
                 ("nfile", "manningfile"), ("simtime", "sim_time"), ("nfp", "fpfric"),
                 ("friction", "fpfric"), ("rain", "rainfall"), ("roughness", "fpfric"),
                 ("culverts", "culvertfile"), ("arrival_depth", "inittm_depth"), ("breachfle", "breachfile"),
                 ("bdfile", "bdyfile"), ("gaugfile", "gaugefile"), ("ga_dthetfiel", "ga_dthetafile"),
                 ("dtheta", "ga_dtheta"), ("units", "z_units"), ("manningfiel", "manningfile"),
                 ("raifnall", "rainfall"), ("rainfall,x", "rainfall"), ("fpfirc", "fpfric"), ("fpfrc", "fpfric"), ("adaptive", "padaptive"),
                 ("cfl=0.5", "cfl"), ("CFL:", "cfl"), ("rainfal=x", "rainfall")):
        assert deckwords.meant(w) == m, (w, deckwords.meant(w))
    # words in decks people run today, several within two letters of one Boann reads
    for w in ("voutput", "limitslopes", "stagefile", "sgcn", "maxint", "damfile", "qoutput",
              "weirfile", "rainfallmask", "restart", "acceleration", "elevoff", "hazard", "fv1",
              "limit_slopes", "stage_file", "dam_file", "voutputs", "qoutputs", "stagefil",
              "run_no", "start_time", "sim_title", "depth", "//rainfall", "%fpfric", "!startfile",
              ";cfl", "--cfl", "mnnigfle", "physicalinflow", "maskfile", "massfile",
              "tidefile", "infile", "outfile", "min_depth", "breach_time", "rainfall_mm",
              "storm_id", "depth_ft", "restart_no", "saveint_s",
              "note", "title", "scenario", "crs", "cn", "swe", "epsg", "//"):
        assert deckwords.meant(w) is None, (w, deckwords.meant(w))
    for w in deckwords.KNOWN:
        assert deckwords.meant(w) is None, w
    assert not (deckwords.READ & (deckwords.QUIET | deckwords.FOREIGN))
    assert not (deckwords.QUIET & deckwords.FOREIGN)
    assert not (set(deckwords.ALIASES) & deckwords.KNOWN)
    assert set(deckwords.ALIASES.values()) <= deckwords.READ
    assert (deckwords.FLAGS | deckwords.DEFAULTED) <= deckwords.READ
    # every input file, in a deck or in a TOML case, must have its name
    files = {w for w in deckwords.READ if w.endswith("file")} | \
        {w.lower() for w in tomldeck.PATHS.values()} | {"rainfall", "flowlines", "cn", "swe"}
    assert files - {"crs"} <= deckwords.NEEDS_VALUE, files - deckwords.NEEDS_VALUE
    # what the stop tells the user to do
    m = deckwords.slip_message
    assert "with a space, not '=', before its value" in m([("cfl=0.5", "cfl")])
    assert "with a space" not in m([("rainfal", "rainfall")])
    assert "'inittm_depth'" in m([("arrival_depth", "inittm_depth")]) and \
        "'arrival_depths'" in m([("arrival_depth", "inittm_depth")])
    assert "'fpfric' for one value or 'manningfile' for a grid" in m([("roughness", "fpfric")])
    # a TOML case's own names are never taken for a different word
    for t in ("PATHS", "NUMBERS", "WORDS", "FLAGS"):
        for (_tab, k), w in getattr(tomldeck, t).items():
            assert deckwords.meant(k) in (None, w.lower()), (k, w, deckwords.meant(k))


def test_boann_deckwords_lists_of_depths_and_hours_are_read_first():
    """Boann 17.0.5: extent_depths and arrival_bands were read once the run was over, and a slip in one cost
    it its run.json; no message named the word."""
    for w in deckwords.LISTS:
        for bad in ("0.3 0.6 1.0m", "0.3;x", ",", "nan", "0.3 inf"):
            why = deckwords.refusal({w: bad})
            assert why and w in why and bad in why, (w, bad, why)
        for good in ("0.3 0.6 1", "0.3,0.6;1", " 0.5 ", "0", True, None):
            assert deckwords.refusal({w: good}) is None, (w, good, deckwords.refusal({w: good}))


def test_boann_deckwords_unused_words_warn_and_ordinary_decks_stay_silent():
    def go(d):
        def about(p, solver):
            return [w for w in _run(p, solver)[1]["warnings"] if w.startswith("the deck ")]
        ordinary = ["rainfall r.rain", "acceleration", "elevoff", "hazard", "voutput",
                    "limitslopes", "stagefile s.stage", "stage_file s.stage", "limit_slopes",
                    "physicalinflow", "checkpoint 1"]
        assert about(_deck(d, ordinary), "acc") == []
        for solver in ("fv", "fvq", "subfv"):           # subfv takes no rain
            assert about(_deck(d, ordinary[solver == "subfv":] + ["fv1"]), solver) == []
        for w in sorted(deckwords.FLAGS):               # a flag stands alone
            assert deckwords.refusal({w: True}) is None and deckwords.unread({w: True}) == []
        got = about(_deck(d, ["crs", "bridge_rules", "outputs"]), "acc")
        assert got == ["the deck gives no value for bridge_rules, crs, outputs: Boann's default "
                       "was used"], got
        got = about(_deck(d, ["SGCwidth w.asc", "fv1", "scenario dam A", "//rainfall r.rain"]),
                    "acc")
        assert len(got) == 4, got
        assert "commented out" in got[3] and "//rainfall" in got[3], got
        assert "asks for fv1" in got[0] and "solver acc" in got[0], got
        assert "sgcwidth" in got[1] and "scenario" not in got[1], got
        assert "scenario" in got[2], got
        assert deckwords.unread({"anything": True, "sgcwidth": "x"}, "external") == []
    _in_dir(go)


def test_boann_deckwords_a_byte_order_mark_does_not_hide_the_first_word():
    def go(d):
        p = _deck(d, ["rainfall r.rain"], bom=True)
        assert "demfile" in deckio.read_par(p)
        assert [w for w in _run(p)[1]["warnings"] if w.startswith("the deck ")] == []
        assert "demfile" in deckio.read_par(ensemble.write_member(
            p, {"name": "m"}, os.path.join(d, "m")))
        assert os.path.isabs(deckio.read_par(os.path.join(d, "m", "member.par"))["demfile"])
        with open(os.path.join(d, "b.par"), "wb") as f:
            f.write(b"\xef\xbb\xbfrainfall r.rain\n")
        real = deckio.__dict__.get("open")             # a Windows code page as the default
        try:
            deckio.open = lambda p, mode="r", encoding=None: open(
                p, mode, encoding=encoding or (None if "b" in mode else "cp1250"))
            assert list(deckio.read_par(os.path.join(d, "b.par"))) == ["rainfall"]
        finally:
            if real is None:
                del deckio.open
            else:
                deckio.open = real
        # the deck a reservoir case runs: test_boann_toml_copied_decks_need_not_be_utf8
    _in_dir(go)


def test_boann_deckwords_the_ensemble_refuses_a_key_that_varies_nothing():
    def go(d):
        p = _deck(d, ["rainfall r.rain"])
        out = os.path.join(d, "ens")

        with open(os.path.join(d, "r0.rain"), "w") as f:
            f.write("c\n2 hours\n5 0\n5 1\n")

        def ens(case=p, **kw):
            return ensemble.run(case, solver="acc", backend="cpu", out_dir=out,
                                **dict({"log": lambda m: None}, **kw))
        _stops(lambda: ens(vary=["fpfrc=0.03,0.05"]), ensemble.EnsembleError, "fpfrc",
               "did you mean 'fpfric'")
        _stops(lambda: ens(vary=["roughness=0.03,0.05"]), ensemble.EnsembleError, "roughness")
        _stops(lambda: ens(dists=["roughness=uniform:0.03,0.05"], sample=2),
               ensemble.EnsembleError, "roughness")
        _stops(lambda: ens(vary=["nscal=0.5,2"]), ensemble.EnsembleError, "did you mean 'nscale'")
        _stops(lambda: ens(vary=["name=x,y"]), ensemble.EnsembleError, "'name'")
        _stops(lambda: ens(dists=[("fpfrc", "uniform", [0.03, 0.05])], sample=2),
               ensemble.EnsembleError, "did you mean 'fpfric'")
        ens(dists=[("Fpfric", "uniform", [0.03, 0.09])], sample=2)
        csv = os.path.join(d, "m.csv")

        def members(text):
            with open(csv, "w", encoding="utf-8-sig") as f:     # as Excel saves one
                f.write(text)
            return dict(members_csv=csv)
        # columns that describe a member are named and left out of its deck
        says = []
        s = ens(log=says.append, **members("name,rainfall,friction,breach width,depth,note\n"
                                           "a,{0}/r.rain,low,30,1,x\nb,{0}/r0.rain,high,40,2,y\n"
                                           .format(d)))
        assert any("friction" in t and "note" in t and "change nothing" in t for t in says), says
        assert [m["name"] for m in s["members"]] == ["a", "b"]
        assert len(s["warnings"]) == 1 and "breach width" in s["warnings"][0], s["warnings"]
        assert "breach" not in deckio.read_par(os.path.join(out, "a", "member.par"))
        for col, m in (("fpfrc", "fpfric"), ("nscal", "nscale"), ("res_widht", "res_width"),
                       ("bdy", "bdyfile")):
            _stops(lambda: ens(**members("name,{}\na,0.03\nb,0.05\n".format(col))),
                   ensemble.EnsembleError, "did you mean '{}'".format(m))
        # a blank cell ran its member without the input: refused before any member runs
        shutil.rmtree(out)
        _stops(lambda: ens(**members("name,rainfall\na,{}/r.rain\nb,\n".format(d))),
               ensemble.EnsembleError, "member b gives no value for rainfall")
        for col in ("fpfric", "nscale", "qscale", "res_width"):
            _stops(lambda: ens(**members("name,{}\na,2\nb,\n".format(col))),
                   ensemble.EnsembleError, "member b gives no value for " + col)
        _stops(lambda: ens(**members("name,fpfric\na,0,02\nb,0,05\n")),
               ensemble.EnsembleError, "row 1 has more cells than the header")
        assert not os.path.exists(out)
        # a spreadsheet's trailing rows of commas are no members, and a nameless one gets a name
        s = ens(**members("name,nscale\na,1\n,2\n,\n , \n"))
        assert [m["name"] for m in s["members"]] == ["a", "m002"], s["members"]
        # members that differ in arrival time alone do have a spread
        s = ens(vary=["inittm_depth=0.001,0.005"])
        assert s["warnings"] == [], s["warnings"]
        # a deck word nobody reads, and members that differ in nothing, reach ensemble.json
        s = ens(vary=["qt_tol=0.1,1"], case=_deck(d, ["rainfall r.rain", "scenario A"], "e.par"))
        with open(s["_path"]) as f:
            w = json.load(f)["warnings"]
        assert len(w) == 2 and "scenario" in w[0] and "no spread" in w[1], w
    _in_dir(go)


def test_boann_deckwords_leaves_an_external_solvers_deck_alone():
    def go(d):
        with open(os.path.join(d, "plug_deckwords.py"), "w") as f:
            f.write("def run_par(par_path, **kw):\n    raise RuntimeError('the plugin ran')\n")
        p = _deck(d, ["rainfal r.rain"])
        old = os.environ.get("DAMSAFETY_EXTERNAL_SOLVER")
        os.environ["DAMSAFETY_EXTERNAL_SOLVER"] = "plug_deckwords"
        sys.path.insert(0, d)
        try:
            # but the depths and hours Boann makes its own maps by are read before the plugin runs
            try:
                cli.run(_deck(d, ["extent_depths 0.3 1.0m"], "m.par"), solver="external", backend="cpu", quiet=True)
            except cli.CliError as e:
                assert "extent_depths" in str(e), e
            else:
                raise AssertionError("a slip in extent_depths was passed over")
            for fn in (lambda: cli.run(p, solver="external", backend="cpu", quiet=True),
                       lambda: ensemble.run(p, solver="external", backend="cpu", quiet=True,
                                            vary=["plugword=1,2"], out_dir=os.path.join(d, "e"))):
                try:
                    fn()
                except Exception as e:
                    assert "the plugin ran" in str(e), repr(e)
                else:
                    raise AssertionError("the plugin was not called")
        finally:
            sys.path.remove(d)
            sys.modules.pop("plug_deckwords", None)
            if old is None:
                del os.environ["DAMSAFETY_EXTERNAL_SOLVER"]
            else:
                os.environ["DAMSAFETY_EXTERNAL_SOLVER"] = old
    _in_dir(go)


def _words_read_from_a_deck():
    """{word: file} for the string constants the package looks up in a deck: par.get("w"),
    "w" in par, par["w"], and helper(par, "w", ...) or the deck classes' num / has / path("w");
    and, for tuples of words looped over, the tuple's strings."""
    seen = {}

    def is_par(n):
        return (isinstance(n, ast.Name) and n.id in ("par", "raw")) or \
               (isinstance(n, ast.Attribute) and n.attr == "par")

    def texts(nodes):
        for n in nodes:
            if isinstance(n, ast.Constant) and isinstance(n.value, str):
                yield n.value
            elif isinstance(n, (ast.Tuple, ast.List)):
                for t in texts(n.elts):
                    yield t
    for base, dirs, files in os.walk(os.path.join(PKG, "hydro")):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for fn in files:
            if not fn.endswith(".py") or fn in ("deckwords.py", "tomldeck.py", "version.py"):
                continue
            with open(os.path.join(base, fn), encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for n in ast.walk(tree):
                hard, soft = (), ()
                if isinstance(n, ast.Call):
                    if isinstance(n.func, ast.Attribute) and is_par(n.func.value):
                        hard = n.args[:1]
                    elif len(n.args) > 1 and any(is_par(a) for a in n.args):
                        soft = n.args
                    elif isinstance(n.func, ast.Name) and n.func.id in ("num", "has", "path"):
                        soft = n.args[:1]
                elif isinstance(n, ast.Compare) and len(n.ops) == 1 \
                        and isinstance(n.ops[0], (ast.In, ast.NotIn)) and is_par(n.comparators[0]):
                    hard = [n.left]
                elif isinstance(n, ast.Subscript) and is_par(n.value):
                    hard = [n.slice]
                elif isinstance(n, (ast.For, ast.comprehension)):
                    soft = [n.iter]
                elif isinstance(n, ast.Assign):
                    soft = [n.value]
                for w in texts(hard):
                    seen.setdefault(w, (fn, True))
                for w in texts(soft):
                    seen.setdefault(w, (fn, False))
    return seen


def test_boann_deckwords_lists_every_word_the_package_reads():
    """A word read from a deck but missing from READ would be reported as unknown, or stopped as a
    slip, on a correct deck."""
    seen = _words_read_from_a_deck()
    missing = {w: fn for w, (fn, sure) in seen.items() if sure and w not in deckwords.KNOWN
               and w != "#"}
    assert not missing, missing
    # and the scan sees every way a word is read: a listed word it cannot find is either gone from
    # the package or read in a form the scan would also miss in a new word
    # (losses._grid reads key + "file"; qtbuild reads its two files through a local helper)
    unseen = sorted(w for w in deckwords.READ - set(seen)
                    if not (w.startswith("ga_") and w.endswith("file") and w[:-4] in seen)
                    and w not in ("qt_areas", "qt_blockmap"))
    assert unseen == [], unseen
    # and every word a TOML case can write
    toml = set()
    for t in ("PATHS", "NUMBERS", "WORDS", "FLAGS", "UNITS", "OFF_FLAGS"):
        toml |= {v.lower() for v in getattr(tomldeck, t).values()}
    toml |= {k for _t, k in tomldeck.KEPT}
    assert toml <= deckwords.KNOWN, sorted(toml - deckwords.KNOWN)


def test_boann_deckwords_a_stand_alone_word_given_0_is_off():
    """16.2.1: a word that is on by standing in the deck was on whatever followed it, so
    `nolimitslopes 0` ran DG2 without its limiter (up to 0.48 m apart from the deck without the
    word) and `padaptive 0` ran the p-adaptive scheme. 0, no, false and off turn it off, as they do
    for the nit* words beside them."""
    from boann.hydro import engine_acc9, fvdeck, restart
    from boann.hydro.cases import valley_deck
    d = tempfile.mkdtemp(prefix="boann_word0_")
    try:
        def decks(extra):
            par = valley_deck(os.path.join(d, str(len(os.listdir(d)))), sim_s=600.0, extra=extra)
            return fvdeck.Deck(par), engine_acc9.Deck(par)
        fv, acc = decks(["nolimitslopes 0", "padaptive off", "padaptive_all false",
                         "1dfriction no", "depthoff 0"])
        assert fv.dg2_limiter and not fv.dg2_padapt and not fv.dg2_padapt_all and fv.fric2d
        assert acc.fric2d and not acc.depthoff
        assert not fvdeck._asks_padaptive(fv) and not fvdeck._asks_padaptive(acc)
        fv, acc = decks(["nolimitslopes", "padaptive", "1dfriction", "depthoff"])
        assert not fv.dg2_limiter and fv.dg2_padapt and not fv.fric2d
        assert not acc.fric2d and acc.depthoff and fvdeck._asks_padaptive(fv)
        fv, acc = decks(["nolimitslopes 1", "padaptive_all 1", "depthoff yes"])
        assert not fv.dg2_limiter and fv.dg2_padapt_all and fv.dg2_padapt and acc.depthoff
        fv, acc = decks([])
        assert fv.dg2_limiter and not fv.dg2_padapt and fv.fric2d and not acc.depthoff
        assert deckio.word_on({"depthoff": True}, "depthoff")
        assert not deckio.word_on({"depthoff": "0"}, "depthoff") and not deckio.word_on({}, "depthoff")
    finally:
        shutil.rmtree(d, ignore_errors=True)
