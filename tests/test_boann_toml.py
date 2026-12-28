"""Boann 10.1.0: the TOML case file (boann/hydro/tomldeck.py).

- a TOML case runs bit for bit as the .par deck it describes (ACC and FV1, CPU build);
- `boann convert` writes that .par, and `boann run CASE.toml` takes the solver from [solver];
- the small TOML reader for Pythons without tomllib reads what tomllib reads;
- an unknown table or key, a [terrain] table and a bad value stop with a message."""
import codecs
import filecmp
import json
import locale
import os
import shutil
import subprocess
import sys
import tempfile

from boann.hydro import cli
from boann.hydro import deckio
from boann.hydro import engine_fv
from boann.hydro import engine_acc9
from boann.hydro import tomldeck
from boann.hydro.cases import valley_deck
from test_boann_cli import _need_cpu_build

CASE = """# the valley deck as a TOML case
[domain]
dem = "run.dem.asc"
roughness = 0.05
roughness_file = "run.n.asc"
start = "run.start"
crs = "EPSG:26914"

[time]
sim_time = 900.0
initial_tstep = 10.0
massint = 300.0

[sources]
bci = "run.bci"
bdy = "run.bdy"
gauges = "run.gauge"

[output]
dirroot = "toml_results"
resroot = "run"
saveint = 910.0

[solver]
name = "{solver}"
acceleration = true
"""


def _same(a, b):
    names = sorted(n for n in os.listdir(a) if not n.endswith(".par"))
    # b (the command line's run) also holds the standalone products (run_*, Boann 10.2.0)
    assert names == sorted(n for n in os.listdir(b) if not n.endswith(".par")
                           and not n.startswith("run_")), (names, os.listdir(b))
    assert "run.max" in names and "run.mass" in names, names
    diff = [n for n in names if not filecmp.cmp(os.path.join(a, n), os.path.join(b, n),
                                                shallow=False)]
    assert not diff, diff


def test_boann_toml_case_runs_as_its_par_deck():
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_toml_")
    try:
        for solver, run in (("acc", lambda p: engine_acc9.run_par(p, backend="cpu")),
                            ("fv", lambda p: engine_fv.run_par(p, backend="cpu", order=1))):
            d = os.path.join(tmp, solver)
            par = valley_deck(d, sim_s=900.0)
            run(par)
            toml = os.path.join(d, "case.toml")
            with open(toml, "w") as f:
                f.write(CASE.format(solver=solver))
            out = []
            st = cli.run(toml, backend="cpu", out=out.append)
            assert st["solver"] == solver, st
            assert any("TOML case" in s for s in out), out
            _same(os.path.join(d, "results"), os.path.join(d, "toml_results"))
            # the deck that ran sits with its results; paths relative to it
            ran = open(os.path.join(d, "toml_results", "run.par")).read()
            assert "DEMfile ../run.dem.asc" not in ran       # outside its folder: absolute
            assert "crs EPSG:26914" in ran and "acceleration" in ran, ran
            rj = json.load(open(os.path.join(d, "toml_results", "run_run.json")))
            assert rj["crs"]["epsg"] == 26914, rj["crs"]
            assert os.path.isfile(os.path.join(d, "toml_results", "run_peak_depth.tif"))
            # --solver on the command line wins over [solver] name
            if solver == "acc":
                st = cli.run(toml, solver="fv", backend="cpu", quiet=True)
                assert st["solver"] == "fv", st
    finally:
        shutil.rmtree(tmp, True)


def test_boann_toml_convert_writes_the_par():
    tmp = tempfile.mkdtemp(prefix="boann_toml_")
    try:
        valley_deck(tmp, sim_s=900.0)
        toml = os.path.join(tmp, "case.toml")
        with open(toml, "w") as f:
            f.write(CASE.format(solver="fv2"))
        assert cli.main(["boann", "convert", toml]) == 0
        par = open(os.path.join(tmp, "case.par")).read().splitlines()
        assert "DEMfile run.dem.asc" in par and "dirroot toml_results" in par, par
        assert "sim_time 900.0" in par and "fpfric 0.05" in par and "gaugefile run.gauge" in par
        assert not any(p.startswith("name") for p in par), par
    finally:
        shutil.rmtree(tmp, True)


def test_boann_toml_small_reader_matches_tomllib():
    text = CASE.format(solver="nit") + """
[output2]
a = [1, 2.5, "x # not a comment", [3, 4]]   # a comment
b = 'lit\\eral'
c = "q\\"uote"
d = -1_000
e = false
"""
    mine = tomldeck._mini_toml(text, "case.toml")
    try:
        import tomllib
    except ImportError:
        return
    assert mine == tomllib.loads(text), (mine, tomllib.loads(text))


def test_boann_toml_refuses_what_it_cannot_run():
    tmp = tempfile.mkdtemp(prefix="boann_toml_")
    try:
        valley_deck(tmp, sim_s=900.0)
        cases = {
            "unknown table": (CASE + "\n[domian]\ndem = 'x'\n", "unknown table"),
            "unknown key": (CASE.replace("roughness = 0.05", "roughnes = 0.05"), "unknown key"),
            "terrain": (CASE + "\n[terrain]\nburn = 'roads.gpkg'\n", "[terrain]"),
            "bad number": (CASE.replace("sim_time = 900.0", 'sim_time = "15 min"'),
                           "must be a number"),
            "no dem": (CASE.replace('dem = "run.dem.asc"', ""), "needs dem"),
            "fine without r": (CASE.replace('crs = "EPSG:26914"', 'dem_fine = "run.dem.asc"'),
                               "needs r"),
            # resroot names files inside dirroot: no folder part, so nothing lands outside it
            "resroot up": (CASE.replace('resroot = "run"', 'resroot = "../../x"'),
                           "plain file name"),
            "resroot folder": (CASE.replace('resroot = "run"', 'resroot = "sub/run"'),
                               "plain file name"),
            # a carriage return or line feed in a value would add a deck line
            "CR in a word": (CASE.replace('resroot = "run"', 'resroot = "run\\rsim_time 5"'),
                             "plain name"),
            "CR in a path": (CASE.replace('start = "run.start"',
                                          'start = "run.start\\rsim_time 5"'), "one-line"),
            "LF in a solver word": (CASE + 'theta = "0.7\\nsim_time 5"\n', "cannot write"),
        }
        for what, (text, want) in cases.items():
            toml = os.path.join(tmp, "bad.toml")
            with open(toml, "w") as f:
                f.write(text.replace("{solver}", "acc"))
            try:
                cli.run(toml, backend="cpu", quiet=True)
                raise AssertionError("{}: ran".format(what))
            except cli.CliError as e:
                assert want in str(e), (what, str(e))
        # the small reader decodes escapes as tomllib does, so the same values are refused
        assert tomldeck._mini_toml('[a]\nb = "x\\ry\\t\\u00e9\\\\"\n', "t") == \
            {"a": {"b": "x\ry\t\u00e9\\"}}
        # dem_fine with r: the fine DEM is the deck's DEM, run with subgrid r
        toml = os.path.join(tmp, "fine.toml")
        with open(toml, "w") as f:
            f.write(CASE.format(solver="nit").replace('crs = "EPSG:26914"',
                                                      'dem_fine = "run.dem.asc"\nr = 3'))
        lines, name, _b, notes = tomldeck.read_case(toml)
        d = dict(lines)
        assert name == "nit" and d["subgrid"] == "3", lines
        assert d["DEMfile"].endswith("run.dem.asc") and any("dem_fine" in n for n in notes)
    finally:
        shutil.rmtree(tmp, True)




def test_boann_toml_output_keys_reach_the_deck():
    """Boann 10.2.0: the [output] product keys and [domain] crs are written into the deck (file
    keys as paths), with no 'not used yet' note."""
    tmp = tempfile.mkdtemp(prefix="boann_toml_out_")
    try:
        valley_deck(tmp, sim_s=900.0)
        with open(os.path.join(tmp, "zone.prj"), "w") as f:
            f.write('PROJCS["x"]')
        case = CASE.format(solver="fv").replace('crs = "EPSG:26914"', 'crs = "zone.prj"')
        case = case.replace('saveint = 910.0\n', 'saveint = 910.0\noutputs = "all"\n'
                            'extent_depths = [0.1, 1]\narrival_bands = [0.5, 1]\n'
                            'arrival_depths = [0.01, 0.5]\nsampleint = 30\nncint = 300\n'
                            'pointfile = "pts.csv"\nflowlines = "lines.txt"\n'
                            'restartint = 600\nrestartfile = "old/run.restart.npz"\n')
        toml = os.path.join(tmp, "case.toml")
        with open(toml, "w") as f:
            f.write(case)
        lines, _n, _b, notes = tomldeck.read_case(toml)
        d = dict(lines)
        assert not any("not used" in n for n in notes), notes
        assert d["outputs"] == "all" and d["extent_depths"] == "0.1 1", d
        assert d["arrival_depths"] == "0.01 0.5" and float(d["sampleint"]) == 30.0, d
        assert float(d["ncint"]) == 300.0 and float(d["restartint"]) == 600.0, d
        for k, name in (("crs", "zone.prj"), ("pointfile", "pts.csv"),
                        ("flowlines", "lines.txt"), ("restartfile", "old/run.restart.npz")):
            assert os.path.normpath(d[k]) == os.path.normpath(os.path.join(tmp, name)), (k, d[k])
    finally:
        shutil.rmtree(tmp, True)


def test_boann_toml_carries_culverts_and_bridges():
    """Boann 10.9.0: [sources] culverts / bridges are the deck's culvertfile / bridgefile, and a
    TOML case with them runs bit for bit as its .par (ACC, CPU build)."""
    _need_cpu_build()
    from boann.hydro import culvert_cases as cc
    tmp = tempfile.mkdtemp(prefix="boann_toml_cb_")
    try:
        for name, make, src in (
                ("culvert", lambda d: cc.u2_box(d, dx=1.0, sim=300.0), 'culverts = "run.culvert"'),
                ("bridge", lambda d: cc.b1_channel(d, dx=2.0, sim=300.0),
                 'bci = "run.bci"\nbdy = "run.bdy"\nbridges = "run.bridge"')):
            d = os.path.join(tmp, name)
            par = make(d)
            cli.run(par, solver="acc", backend="cpu", quiet=True)
            words = dict(l.split(None, 1) for l in open(par) if " " in l.strip())
            fric, mint = words["fpfric"].strip(), words["massint"].strip()
            toml = os.path.join(d, "case.toml")
            with open(toml, "w") as f:
                f.write('[domain]\ndem = "dem.asc"\nstart = "start.asc"\nroughness = {}\n'
                        '[time]\nsim_time = 300.0\ninitial_tstep = 1.0\nmassint = {}\n'
                        '[sources]\n{}\n[output]\ndirroot = "toml_res"\nresroot = "run"\n'
                        'saveint = 300.0\n[solver]\nname = "acc"\n'.format(fric, mint, src))
            d_lines = dict(tomldeck.read_case(toml)[0])
            key = "culvertfile" if name == "culvert" else "bridgefile"
            assert os.path.basename(d_lines[key]) == "run." + name, d_lines
            cli.run(toml, backend="cpu", quiet=True)
            for ext in ("max", "mass"):
                assert filecmp.cmp(os.path.join(d, "res", "run." + ext),
                                   os.path.join(d, "toml_res", "run." + ext), shallow=False), \
                    (name, ext)
    finally:
        shutil.rmtree(tmp, True)


def test_boann_toml_solver_switches_can_be_turned_off():
    """16.1.6: in [solver], `nitfloor = 0` was written 'nitfloor 0.0', which the engine took for
    on, and `nitcrests = false` wrote nothing, which left the crests on (their default); a word
    that is on by standing in the deck (`nolimitslopes = 0`) was written and so switched on.
    false or 0 turns a switch off, and a whole number is written as it was typed."""
    from boann.hydro import deckio, engine_nit, losses
    tmp = tempfile.mkdtemp(prefix="boann_toml_sw_")
    try:
        valley_deck(tmp, sim_s=900.0)
        toml = os.path.join(tmp, "case.toml")

        def deck(more, solver="nit"):
            with open(toml, "w") as f:
                f.write(CASE.format(solver=solver) + more)
            par = os.path.join(tmp, "case.par")
            tomldeck.write_par(toml, par)
            return deckio.read_par(par)

        par = deck("subgrid = 4\nnitfloor = 0\nnitsubn = 0\nnitsinuosity = 0\n"
                   "nitcoarse = false\nnitcrests = false\nrunon = false\nqt_dryskip = false\n"
                   "nolimitslopes = 0\nupwind = false\ndepthoff = 0\n")
        assert par["subgrid"] == "4", par["subgrid"]                    # was 4.0: refused by subfv
        for word in ("nitfloor", "nitsubn", "nitsinuosity", "nitcoarse", "nitcrests", "runon",
                     "qt_dryskip"):
            assert par[word] == "0", (word, par.get(word))
        for word in ("nolimitslopes", "upwind", "depthoff"):
            assert word not in par, (word, par[word])
        d = engine_nit.Deck(os.path.join(tmp, "case.par"))
        assert not d.depth_floor and not d.sub_n and not d.sinuosity and not d.coarse_out
        assert not d.crests
        par = deck("subgrid = 4\nnitfloor = 1\nnitcrests = true\nnitsubn = true\n"
                   "nolimitslopes = 1\nupwind = true\n")
        assert par["nitfloor"] == "1" and par["nitcrests"] is True and par["nitsubn"] is True
        assert par["nolimitslopes"] is True and par["upwind"] is True, par
        d = engine_nit.Deck(os.path.join(tmp, "case.par"))
        assert d.depth_floor and d.sub_n and d.crests
        # a number keeps its value; a stand-alone word takes true or false only
        assert deck("theta = 0.9\nsubgrid = 2\n")["theta"] == "0.9"
        for bad in ("nolimitslopes = 2\n", "upwind = 0.5\n", 'depthoff = "no"\n'):
            try:
                deck(bad)
            except tomldeck.TomlError as e:
                assert "true or false" in str(e), (bad, e)
            else:
                raise AssertionError("took {!r}".format(bad))
        # the engines read 0 as off however it is written (a deck written by an older Boann)
        for off in ("0", "0.0", 0, 0.0, "no", "false", "off", " OFF "):
            assert deckio.word_off(off), off
            assert not engine_nit._flag({"nitfloor": off}, "nitfloor", True), off
        for on in (True, "1", "1.0", "yes", "on", "bilinear"):
            assert not deckio.word_off(on), on
            assert engine_nit._flag({"nitfloor": on}, "nitfloor", False), on
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_toml_takes_1dfriction_and_refuses_a_hash_in_the_path():
    """16.2.1: `1dfriction = true` was refused as 'not a deck word' (it begins with a digit); and
    a case in a folder with a '#' in its name wrote that path into the .par, where '#' ends the
    line, so the DEM was 'not found'. The first is taken, the second says what is wrong."""
    from boann.hydro import deckio
    tmp = tempfile.mkdtemp(prefix="boann_toml_1d_")
    try:
        valley_deck(tmp, sim_s=900.0)
        toml = os.path.join(tmp, "case.toml")
        with open(toml, "w") as f:
            f.write(CASE.format(solver="acc") + "1dfriction = true\n")
        tomldeck.write_par(toml, os.path.join(tmp, "case.par"))
        assert deckio.read_par(os.path.join(tmp, "case.par"))["1dfriction"] is True
        for bad in ("1 = true\n", "9-x = true\n"):
            with open(toml, "w") as f:
                f.write(CASE.format(solver="acc") + bad)
            try:
                tomldeck.write_par(toml, os.path.join(tmp, "case.par"))
            except tomldeck.TomlError:
                pass
            else:
                raise AssertionError("took {!r}".format(bad))
        sharp = os.path.join(tmp, "site #2")
        valley_deck(sharp, sim_s=900.0)
        with open(os.path.join(sharp, "case.toml"), "w") as f:
            f.write(CASE.format(solver="acc"))
        try:
            cli.run(os.path.join(sharp, "case.toml"), backend="cpu", out=lambda *_a: None)
        except (tomldeck.TomlError, cli.CliError) as e:
            assert "'#'" in str(e) and "site #2" in str(e), e
        else:
            raise AssertionError("ran a case in a folder with a '#'")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_toml_case_runs_in_a_folder_with_an_accent():
    """16.2.1: Boann writes a TOML case's .par in UTF-8 and read it back in the computer's code
    page, so on Windows a case under a folder like 'Jos\u00e9' stopped with 'No such file' and a
    garbled path. A .par is read as UTF-8, and in the code page only where it is not UTF-8."""
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_toml_utf_")
    try:
        d = os.path.join(tmp, "Jos\u00e9 \u00dcbung")
        try:
            valley_deck(d, sim_s=300.0)
        except (OSError, UnicodeError):
            from common import Skip
            raise Skip("this file system does not take the folder name")
        with open(os.path.join(d, "case.toml"), "w") as f:
            f.write(CASE.format(solver="acc").replace("sim_time = 900.0", "sim_time = 300.0"))
        st = cli.run(os.path.join(d, "case.toml"), backend="cpu", out=lambda *_a: None)
        assert st["solver"] == "acc" and os.path.isfile(os.path.join(d, "toml_results", "run.max"))
        # a deck in the code page (as an editor may save it) still reads
        p = os.path.join(tmp, "old.par")
        with open(p, "wb") as f:
            f.write("DEMfile caf\u00e9.asc\n".encode("latin-1"))
        if _code_page() == "cp1252":
            assert deckio.read_par(p) == {"demfile": "caf\u00e9.asc"}
        with open(p, "wb") as f:
            f.write(b"\xef\xbb\xbf" + "DEMfile caf\u00e9.asc\n".encode("utf-8"))
        assert deckio.read_par(p) == {"demfile": "caf\u00e9.asc"}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _code_page():
    """The code page deck_text falls back on here: Windows' own, or cp1252 where the system's
    encoding is UTF-8 (Linux, macOS)."""
    if os.name == "nt":
        import ctypes
        n = ctypes.windll.kernel32.GetACP()
        return "cp1252" if n == 65001 else "cp{}".format(n)
    return "cp1252" if codecs.lookup(locale.getpreferredencoding(False)).name == "utf-8" else None


def test_boann_toml_deck_text_reads_the_computers_code_page():
    """17.0.2: a deck that is not UTF-8 reads in the computer's code page also where Python's own
    default encoding is UTF-8 (PYTHONUTF8, Python 3.15): the same words in both modes. A byte the
    code page does not have is no traceback."""
    enc = _code_page()
    if enc is None:
        from common import Skip
        raise Skip("this system's encoding is neither UTF-8 nor a Windows code page")
    tmp = tempfile.mkdtemp(prefix="boann_codepage_")
    try:
        p = os.path.join(tmp, "old.par")
        high = bytes(range(0xC0, 0x100))
        try:
            want = high.decode(enc)
        except UnicodeDecodeError:              # a page of two-byte letters (Japanese, Chinese)
            from common import Skip
            raise Skip("{} has no single-byte letters to test".format(enc))
        with open(p, "wb") as f:
            f.write(b"DEMfile " + high + b".asc\nsim_time 5\n")
        root = os.path.dirname(os.path.dirname(os.path.abspath(cli.__file__)))
        code = ("import sys; sys.path.insert(0, sys.argv[1]); from boann.hydro import deckio; "
                "print(ascii(deckio.read_par(sys.argv[2])))")
        for mode in ("0", "1"):
            r = subprocess.run([sys.executable, "-X", "utf8=" + mode, "-c", code,
                                os.path.dirname(root), p], capture_output=True, text=True)
            assert r.returncode == 0, r.stderr
            assert r.stdout.strip() == ascii({"demfile": want + ".asc", "sim_time": "5"}), (mode, r.stdout)
        with open(p, "wb") as f:
            f.write(b"DEMfile a\x81\xff.asc\nsim_time 5\n")
        assert deckio.read_par(p)["sim_time"] == "5"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_toml_copied_decks_need_not_be_utf8():
    """17.0.2: `boann ensemble` and a case with a reservoirfile copy the deck's lines into a new
    one. They read the deck as UTF-8 alone, so one with a code-page letter, even in a comment,
    stopped with a decoding error after read_par had taken it."""
    from boann.hydro import ensemble, reservoir
    from test_boann_reservoir import _case
    tmp = tempfile.mkdtemp(prefix="boann_copied_")
    try:
        case = _case(tmp)
        with open(case, "rb") as f:
            deck = f.read()
        want = deckio.read_par(case)
        # a code-page letter in a comment, a byte-order mark before the first word
        for k, head in enumerate((b"# r\xe9servoir\n", b"\xef\xbb\xbf")):
            with open(case, "wb") as f:
                f.write(head + deck)
            got = deckio.read_par(ensemble.write_member(case, {"name": "m"},
                                                        os.path.join(tmp, "m{}".format(k))))
            assert got["sim_time"] == want["sim_time"] and os.path.isfile(got["demfile"]), got
            got = deckio.read_par(reservoir.prepare(case)[0])
            assert got["demfile"] == want["demfile"] and "reservoirfile" not in got, got
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
