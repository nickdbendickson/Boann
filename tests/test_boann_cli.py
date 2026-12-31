"""Runner 3.62.0: Boann as a standalone program (core/metalflood/cli.py, boann.py, version.py).

- boann_folder_imports_nothing_from_outside: every .py in Boann's engine folder (boann/hydro) imports only the standard
  library, numpy and its own folder, with no exception (what the host lends comes in through
  hydro/host.py since 3.97.1, not by reaching up into the Runner).
- boann_standalone_copy_runs_bit_for_bit: the folder COPIED ALONE to a temp directory runs a deck
  with `python -I boann.py run ...` for every solver it can run standalone, and its result files
  are byte-identical to the in-plugin run_par's (the standalone path changes no number).
- boann_cli_solver_words_and_sgc_retired: the Runner's engine words pick the same solvers, the
  retired sgc solver's words stop with a pointer to the sub-grid local-inertial solver (Boann
  8.6.0), the old `-m metalflood run.par` form still runs the ACC solver.
- boann_version_is_in_the_run_manifest: provenance.software_versions records software.boann for a
  Boann engine and nothing for LISFLOOD-FP."""

# Not ported (needs the Runner's provenance.software_versions and core/lisflood.py):
#   boann_version_is_in_the_run_manifest
import ast
import filecmp
import glob
import os
import shutil
import subprocess
import sys
import tempfile

from boann import hydro as mf
from boann.hydro import backends as mfb
from boann.hydro import cli
from boann.hydro.cases import valley_deck
from common import Skip

MF = os.path.dirname(os.path.abspath(mf.__file__))
STDLIB_OK = {"argparse", "ast", "codecs", "ctypes", "ctypes.util", "dataclasses", "functools", "gc", "glob",
             "hashlib", "importlib", "importlib.util", "json", "locale", "math", "os", "platform", "re",
             "shutil", "struct", "subprocess", "sys", "sysconfig", "tempfile", "textwrap",
             "threading", "time", "typing", "warnings", "collections", "itertools", "heapq",
             "contextlib", "pathlib", "io", "uuid", "csv", "tomllib", "tomli", "datetime", "logging", "site", "zlib",
             "numpy", "random", "fcntl", "errno", "stat", "traceback", "copy", "string", "atexit"}


def _need_cpu_build():
    if mfb.prebuilt_available():
        return
    if not mfb.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")


def test_boann_folder_imports_nothing_from_outside():
    bad = []
    for path in sorted(glob.glob(os.path.join(MF, "*.py"))):
        tree = ast.parse(open(path, encoding="utf-8").read(), path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level == 1:
                    continue                                    # this folder
                if node.level >= 2:
                    names = {a.name for a in node.names}
                    bad.append("{}: from {}{} import {}".format(os.path.basename(path),
                               "." * node.level, node.module or "", sorted(names)))
                    continue
                mods = [node.module or ""]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            else:
                continue
            for m in mods:
                if m not in STDLIB_OK and m.split(".")[0] not in STDLIB_OK:
                    bad.append("{}: import {}".format(os.path.basename(path), m))
    assert not bad, "Boann's engine folder imports from outside itself:\n" + "\n".join(bad)


def _standalone_copy(tmp):
    dst = os.path.join(tmp, "boann_alone")
    shutil.copytree(MF, dst, ignore=shutil.ignore_patterns("__pycache__", "prebuilt"))
    pre = os.path.join(MF, "prebuilt")
    if os.path.isdir(pre):                       # a release zip's shipped CPU build travels too
        shutil.copytree(pre, os.path.join(dst, "prebuilt"))
    return os.path.join(dst, "boann.py")


def _run_alone(launcher, args, cwd):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    return subprocess.run([sys.executable, "-I", launcher] + args, cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=600)


def test_boann_standalone_copy_runs_bit_for_bit():
    _need_cpu_build()
    from boann.hydro import engine_nit, engine_subfv
    runners = {"acc": mf.run_par, "fv": mf.run_par_fv, "fv2": mf.run_par_fv2,
               "fv2h": mf.run_par_fv2h,
               "dg2": mf.run_par_dg2, "subfv": engine_subfv.run_par,
               "nit": engine_nit.run_par}
    tmp = tempfile.mkdtemp(prefix="boann_cli_")
    try:
        launcher = _standalone_copy(tmp)
        r = _run_alone(launcher, ["version"], tmp)
        assert r.returncode == 0 and ("boann " + mf.BOANN_VERSION) in r.stdout, (r.stdout, r.stderr)
        for key, fn in runners.items():
            a = valley_deck(os.path.join(tmp, key, "plugin"), sim_s=900.0)
            b = valley_deck(os.path.join(tmp, key, "alone"), sim_s=900.0)
            fn(a, backend="cpu")
            js = os.path.join(tmp, key, "stats.json")
            r = _run_alone(launcher, ["run", b, "--solver", key, "--backend", "cpu", "-q",
                                      "--stats-json", js], tmp)
            assert r.returncode == 0, (key, r.stdout, r.stderr)
            ra, rb = os.path.join(tmp, key, "plugin", "results"), os.path.join(tmp, key, "alone",
                                                                                "results")
            names = sorted(os.listdir(ra))
            # Boann 10.2.0: the command line also writes its standalone products (run_*.tif,
            # run_mass.csv, run_*.geojson, run_run.json) beside the engine's own files
            extra = set(os.listdir(rb)) - set(names)
            assert set(names) <= set(os.listdir(rb)), (key, names, os.listdir(rb))
            assert "run_run.json" in extra and all(n.startswith("run_") for n in extra), extra
            assert "run.max" in names and "run.mass" in names, names
            diff = [n for n in names if not filecmp.cmp(os.path.join(ra, n), os.path.join(rb, n),
                                                        shallow=False)]
            assert not diff, "{}: standalone results differ: {}".format(key, diff)
            import json
            st = json.load(open(js))
            assert st["boann_version"] == mf.BOANN_VERSION and st["solver"] == key, st
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_cli_stats_json_costs_no_results():
    """Boann 17.0.5: --stats-json into a folder that is not there stopped the run once it was solved, with no
    run.json and no maps. The folder is made; a path that cannot be written stops the case before the solve
    and leaves nothing; a disk that fails at the end costs the statistics only."""
    _need_cpu_build()
    import json
    from boann.hydro import cli, outputs
    tmp = tempfile.mkdtemp(prefix="boann_sj_")
    try:
        def case(name):
            p = valley_deck(os.path.join(tmp, name), sim_s=300.0)
            return p, os.path.join(os.path.dirname(p), "results")
        p, res = case("a")
        js = os.path.join(tmp, "new", "folder", "s.json")
        assert cli.main(["boann", "run", p, "--solver", "acc", "--backend", "cpu", "-q", "--stats-json", js]) == 0
        st = json.load(open(js))
        assert st["solver"] == "acc" and os.path.isfile(st["run_json"]) and \
            os.path.isfile(os.path.join(res, "run_peak_depth.tif")), st
        p, res = case("b")
        for bad in (tmp, os.path.join(js, "s.json")):    # a folder, and a file taken for a folder
            assert cli.main(["boann", "run", p, "--solver", "acc", "--backend", "cpu", "-q", "--stats-json", bad]) == 1
            assert not os.path.exists(res), os.listdir(res)
        # a case that stops leaves an earlier file as it was, and no empty one
        with open(p, "a") as f:
            f.write("extent_depths 0.3 1.0m\n")
        old = open(js).read()
        for path in (js, os.path.join(tmp, "none.json")):
            assert cli.main(["boann", "run", p, "--solver", "acc", "--backend", "cpu", "-q", "--stats-json", path]) == 1
        assert open(js).read() == old and not os.path.exists(os.path.join(tmp, "none.json"))
        p, res = case("c")
        gone = os.path.join(tmp, "gone")

        def lose(*a, **k):
            shutil.rmtree(gone)
            return was(*a, **k)
        was, outputs.post_run = outputs.post_run, lose
        try:
            assert cli.main(["boann", "run", p, "--solver", "acc", "--backend", "cpu", "-q",
                             "--stats-json", os.path.join(gone, "s.json")]) == 1
        finally:
            outputs.post_run = was
        assert os.path.isfile(os.path.join(res, "run_run.json"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_cli_names_the_products_error_first():
    """Boann 17.0.6: where the products failed and --stats-json could not be written either, the run ended with
    the statistics file's error and the products' was never shown."""
    _need_cpu_build()
    import contextlib
    import io
    import json
    from boann.hydro import cli, outputs
    tmp = tempfile.mkdtemp(prefix="boann_pe_")
    was = outputs.post_run
    try:
        p = valley_deck(os.path.join(tmp, "a"), sim_s=300.0)
        gone = os.path.join(tmp, "gone")
        js = os.path.join(gone, "s.json")

        def ends(lose):
            def fail(*a, **k):
                if lose:
                    shutil.rmtree(gone)
                raise OSError("no room for the maps")
            outputs.post_run = fail
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                assert cli.main(["boann", "run", p, "--solver", "acc", "--backend", "cpu", "-q",
                                 "--stats-json", js]) == 1
            return [ln for ln in err.getvalue().splitlines() if ln.startswith("ERROR")]
        # the products alone: their error, and the statistics are kept
        said = ends(False)
        assert said == ["ERROR: no room for the maps"], said
        assert json.load(open(js))["solver"] == "acc"
        # both: the statistics file is named too, and the run still ends with the products' error
        said = ends(True)
        assert len(said) == 2 and "--stats-json" in said[0] and "s.json" in said[0], said
        assert said[1] == "ERROR: no room for the maps", said
    finally:
        outputs.post_run = was
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_cli_solver_words_and_sgc_retired():
    for word, key in (("gpu", "acc"), ("GPU-FV", "fv"), ("gpu-fv2", "fv2"), ("gpu-fv2h", "fv2h"), ("gpu-dg2", "dg2"),
                      ("gpu-subfv", "subfv"), ("gpu-subli", "nit"), ("nit", "nit"),
                      ("shock", "fv")):
        assert cli.solver_key(word) == key, (word, cli.solver_key(word))
    # Boann 8.8.0: the sub-grid-channel solver is retired; its words point to sub-grid LI
    assert "sgc" not in [k for k, _m, _d, _w in cli.SOLVERS]
    for word in ("sgc", "gpu-sgc", "boann-sgc", "SGC"):
        try:
            cli.solver_key(word)
            assert False, "expected CliError for {!r}".format(word)
        except cli.CliError as e:
            assert "retired" in str(e) and "subli" in str(e), str(e)
    # HYB (Froude-switched) moved to the independent Segais repository (78220141): its words are unknown here
    for word in ("hyb", "froude", "gpu-hyb"):
        try:
            cli.solver_key(word)
            assert False, "expected CliError for {!r}".format(word)
        except cli.CliError as e:
            assert "unknown solver" in str(e) and "hyb" not in str(e).split("one of:")[1].lower(), str(e)
    try:
        cli.solver_key("lisflood")
        assert False, "expected CliError"
    except cli.CliError:
        pass
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_cli_")
    try:
        launcher = _standalone_copy(tmp)
        par = valley_deck(os.path.join(tmp, "sgc"), sim_s=300.0)
        r = _run_alone(launcher, ["run", par, "--solver", "sgc", "--backend", "cpu"], tmp)
        assert r.returncode != 0 and "retired" in r.stderr, (r.stdout, r.stderr)
        assert not os.path.exists(os.path.join(tmp, "sgc", "results", "run.max"))
        # the older form: a .par first runs the ACC solver, as before
        par = valley_deck(os.path.join(tmp, "legacy"), sim_s=300.0)
        r = _run_alone(launcher, [par, "-backend", "cpu"], tmp)
        assert r.returncode == 0, (r.stdout, r.stderr)
        assert os.path.isfile(os.path.join(tmp, "legacy", "results", "run.max"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_run_summary_names_a_result_on_another_drive():
    """The run summary prints each result relative to the current folder; on Windows a result on
    another drive (os.path.relpath raises ValueError) is printed whole instead of stopping the run
    after it has finished (found by the Windows CI job: D: checkout, C: temp folder)."""
    real = os.path.relpath

    def other_drive(path, start=os.curdir):
        raise ValueError("path is on mount 'C:', start on mount 'D:'")
    cli.os.path.relpath = other_drive
    try:
        p = os.path.join(os.path.abspath(os.sep), "elsewhere", "run.max")
        assert cli._shown(p) == os.path.abspath(p), cli._shown(p)
    finally:
        cli.os.path.relpath = real
    assert cli._shown(os.path.join("res", "run.max")) == os.path.join("res", "run.max")


def test_boann_quiet_prints_no_progress_and_nit_run_json_has_its_start_volume():
    """16.2.1: a NIT run's run.json had mass_balance.initial_volume_m3 null (NIT calls it
    start_volume_m3). And --quiet with --progress prints nothing (the progress printer itself is
    checked in test_boann_external_solver.py)."""
    import json
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_quiet_")
    try:
        par = valley_deck(os.path.join(tmp, "c"), sim_s=600.0, extra=["subgrid 2"])
        said = []
        st = cli.run(par, solver="nit", backend="cpu", quiet=True, progress=True,
                     out=said.append, products="none")
        assert not said, said
        with open(st["run_json"], encoding="utf-8") as f:
            mb = json.load(f)["mass_balance"]
        assert mb["initial_volume_m3"] == st["start_volume_m3"] and mb["initial_volume_m3"] > 0, mb
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
