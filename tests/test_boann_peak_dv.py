"""Boann 6.5.0 / Runner 3.99.0: peak depth x velocity (.maxDV).

Each solver records, per cell, the largest depth times speed at one moment. No existing
result moves: the same decks on origin/main, one core, match every pre-existing result
file byte for byte. The Runner raster is off unless write_peak_dv is on, and it is not
part of the checkpoint key.

    python3 tests/run_tests.py
"""

# Not ported (each needs Runner-only modules: core/lisflood.py, workflow, core/verification.py, the HEC-RAS stage or the QGIS algorithms):
#   boann_peak_dv_matches_ritter_at_the_dam
#   runner_reads_peak_dv_only_when_the_file_is_there
#   runner_writes_the_peak_dv_raster_only_when_asked_and_not_in_the_key
#   loading_results_names_the_peak_dv_layer
#   hecras_stage_drops_the_boann_peak_dv_raster
#   rerun_clears_a_kept_lisflood_dv_copy
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from boann.hydro import backends as mfb
from boann.hydro import cli
from boann.hydro.cases import level_pool_lake, read_asc, valley_deck
from common import Skip


OLD_EXTS = ("max", "maxVc", "inittm", "maxtm", "mxe", "mass")
SOLVERS = ("acc", "fv", "fv2", "fv2h", "dg2", "subfv", "subli")
# Result files a Boann change MEANT to move, by the version that moved them: {solver: (version, files)}.
# They are not held byte-identical to an origin/main older than that version; from the day main has it
# they are again, with nothing to edit here. A later change that moves results on purpose puts its own
# version here. 15.0.0: ACC and NIT ("subli" is NIT's old name) hold their step through events, so every
# step time, and with it every file, moves a little. 16.0.2: sub-grid FV shortens a step whose inflow
# would more than double the water in the source cell; in this deck one step does (6.2 to 5.8 s, 12 s
# into the run). No other finite-volume solver may move. While a solver's files may differ its peak
# depths stay within MOVED_M of main's: they move by 0.026 m (ACC) and 0.022 m (NIT) at most against
# 14.19.1, and by 0.002 m (sub-grid FV) against 16.0.0. 16.2.1: NIT's arrival (.inittm) needs 1 mm
# by default, as ACC's; it counted any depth over 0 (its other files do not move). 17.0.7: the peak
# speed (.maxVc) of ACC and NIT no longer shows a late discharge over thin water; no other file moves.
# 17.0.10: NIT's limit goes by the depth over the lowest sill, so .maxVc moves once more.
# 18.0.0: sub-grid FV's step counts what two cells swap through a face. In this deck that is the first
# step, which lets the start pond go: its peaks move by up to 0.93 m, from 1.31 m to 0.42 m off a run at
# cfl 0.03.
MOVED = {"acc": ("17.0.7", ("maxVc",)), "subli": ("17.0.10", ("maxVc",)),
         "subfv": ("18.0.0", OLD_EXTS)}
MOVED_M = {"acc": 0.03, "subli": 0.03, "subfv": 1.0}
# Solvers a version added: an older origin/main has no results of theirs to compare with.
ADDED = {"fv2h": "16.2.0"}
# 3-decimal ASCII (deckio._write_asc): dv <= h*v plus half a count in each factor, plus one count
ROUND = 0.0005


def _need_cpu():
    if not mfb.prebuilt_available() and not mfb.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")


def _env(**kv):
    class _E:
        def __enter__(self_):
            self_.was = {k: os.environ.get(k) for k in kv}
            for k, v in kv.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        def __exit__(self_, *exc):
            for k, v in self_.was.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    return _E()


def _small_deck(folder):
    # hole=False: kept from when the (now retired) SGC solver rebuilt channels around a NoData
    # hole, a fill that needs scipy; the Apple GPU job installs numpy only.
    return valley_deck(folder, ny=18, nx=28, dx=20.0, sim_s=400.0, peak_cms=120.0,
                       hole=False, pond=True, nfile=False, gauge=False)


def _bytes(folder, ext):
    with open(os.path.join(folder, "results", "run." + ext), "rb") as f:
        return f.read()


def test_boann_peak_dv_is_the_concurrent_value_on_every_solver():
    """Where the water is over 1 mm, .maxDV is finite and no larger than peak depth times peak
    speed (allowing the 3-decimal write), and strictly smaller somewhere: the two peaks are
    not from the same moment. A lake at rest stays at 0."""
    _need_cpu()
    d = tempfile.mkdtemp(prefix="boann_dv_")
    try:
        with _env(DAMSAFETY_MF_THREADS="1"):
            for solver in SOLVERS:
                folder = os.path.join(d, solver)
                par = _small_deck(folder)
                cli.run(par, solver=solver, backend="cpu", quiet=True)
                h = read_asc(os.path.join(folder, "results", "run.max"))
                vc = read_asc(os.path.join(folder, "results", "run.maxVc"))
                dv = read_asc(os.path.join(folder, "results", "run.maxDV"))
                nod = -9999.0
                wet = (h != nod) & (h > 0.001)
                assert wet.any(), solver
                assert np.isfinite(dv[wet]).all() and (dv[wet] != nod).all(), solver
                cap = h[wet] * vc[wet] + ROUND * (h[wet] + vc[wet]) + 0.0006
                assert np.all(dv[wet] <= cap + 1e-9), (solver, float((dv[wet] - cap).max()))
                assert np.any(dv[wet] < h[wet] * vc[wet] - 0.002), solver
            still = level_pool_lake(os.path.join(d, "still"), n=14, sim_s=80.0, free="",
                                    inflow_cms=0.0, h0=1.0)
            cli.run(still, solver="acc", backend="cpu", quiet=True)
            dv = read_asc(os.path.join(d, "still", "results", "run.maxDV"))
            assert float(np.max(dv[dv != -9999.0])) == 0.0, float(np.max(dv))
    finally:
        shutil.rmtree(d, True)


def _version(text):
    """"14.19.1" -> (14, 19, 1), so that 9.0.0 is older than 14.0.0."""
    return tuple(int(x) for x in re.findall(r"\d+", text))


def _moved(main):
    """{solver: files} that may differ from an origin/main of version main."""
    return {s: files for s, (since, files) in MOVED.items() if _version(main) < _version(since)}


def test_boann_peak_dv_results_may_differ_from_an_older_main_only():
    """The exception for results a version moved ends by itself once origin/main is that version."""
    assert set(_moved("14.19.1")) == set(_moved("9.0.0")) == {"acc", "subli", "subfv"}
    assert set(_moved("15.10.0")) == set(_moved("16.0.1")) == {"acc", "subfv", "subli"}
    assert _moved("16.0.2") == _moved("16.10.0") == _moved("17.0.6") \
        == {"acc": ("maxVc",), "subli": ("maxVc",), "subfv": OLD_EXTS}
    assert _moved("17.0.7") == _moved("17.0.9") == {"subli": ("maxVc",), "subfv": OLD_EXTS}
    assert _moved("17.0.10") == _moved("17.1.7") == {"subfv": OLD_EXTS}
    assert _moved("18.0.0") == _moved("100.0.0") == {}
    assert "fv2h" not in _in_main("16.1.1") and set(SOLVERS) - set(_in_main("16.1.1")) == {"fv2h"}
    assert _in_main("16.2.0") == _in_main("16.10.0") == SOLVERS


def _in_main(main):
    """The solvers an origin/main of version main has."""
    return tuple(s for s in SOLVERS if s not in ADDED or _version(main) >= _version(ADDED[s]))


def _but_outflow(mass):
    """A .mass log without its outflow column: subfv's held 0 or one step's rate at random rows
    until 14.19.1, and the mean since the last row from then on."""
    return [ln.split()[:8] + ln.split()[9:] for ln in mass.splitlines()]


def test_boann_peak_dv_leaves_existing_results_identical_to_main():
    """The same decks, one core, on this tree and on origin/main: every result file that
    existed before .maxDV matches byte for byte. Skips when git or origin/main is missing
    (the CPU library's libm differs between Linux and macOS, so the bytes are not pinned)."""
    _need_cpu()
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    probe = subprocess.run(["git", "-C", root, "rev-parse", "--verify", "origin/main"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        raise Skip("no git origin/main to compare against ({})".format(
            probe.stderr.strip() or probe.returncode))
    main = subprocess.run(["git", "-C", root, "show", "origin/main:boann/hydro/version.py"],
                          capture_output=True, text=True).stdout
    line = [ln for ln in main.splitlines() if ln.startswith("BOANN_VERSION")]
    assert line, "origin/main's version.py names no BOANN_VERSION"
    moved = _moved(line[0].split('"')[1])
    solvers = _in_main(line[0].split('"')[1])
    wt = tempfile.mkdtemp(prefix="boann_dv_main_")
    out = tempfile.mkdtemp(prefix="boann_dv_cmp_")
    try:
        add = subprocess.run(["git", "-C", root, "worktree", "add", "--detach", wt, "origin/main"],
                             capture_output=True, text=True)
        if add.returncode != 0:
            raise Skip("git worktree add failed: {}".format(add.stderr.strip()))
        script = r"""
import os, sys
os.environ["DAMSAFETY_MF_THREADS"] = "1"
root, dest = sys.argv[1], sys.argv[2]
sys.path.insert(0, root)
from boann.hydro import cli
from boann.hydro.cases import valley_deck
for solver in sys.argv[3].split(","):
    folder = os.path.join(dest, solver)
    par = valley_deck(folder, ny=18, nx=28, dx=20.0, sim_s=400.0, peak_cms=120.0,
                      hole=False, pond=True, nfile=False, gauge=False)
    cli.run(par, solver=solver, backend="cpu", quiet=True)
print("old-ok")
"""
        old_dest = os.path.join(out, "old")
        os.makedirs(old_dest)
        run = subprocess.run([sys.executable, "-c", script, wt, old_dest, ",".join(solvers)],
                             capture_output=True, text=True,
                             env=dict(os.environ, PYTHONPATH=wt, DAMSAFETY_MF_THREADS="1"))
        if run.returncode != 0 or "old-ok" not in run.stdout:
            raise AssertionError("origin/main run failed:\n{}\n{}".format(run.stdout, run.stderr))
        with _env(DAMSAFETY_MF_THREADS="1"):
            for solver in solvers:
                folder = os.path.join(out, "new", solver)
                cli.run(_small_deck(folder), solver=solver, backend="cpu", quiet=True)
                if solver in moved:
                    a, b = (read_asc(os.path.join(p, "results", "run.max"))
                            for p in (os.path.join(old_dest, solver), folder))
                    assert ((a == -9999.0) == (b == -9999.0)).all(), solver
                    most = float(np.abs(a - b).max())
                    print("  {}: peak depths within {:.3f} m of origin/main's".format(solver, most))
                    assert most < MOVED_M[solver], (solver, most)
                for ext in OLD_EXTS:
                    if ext in moved.get(solver, ()):
                        continue
                    a = _bytes(os.path.join(old_dest, solver), ext)
                    b = _bytes(folder, ext)
                    if ext == "mass" and solver == "subfv":
                        a, b = _but_outflow(a), _but_outflow(b)
                    assert a == b, "{} run.{} differs from origin/main".format(solver, ext)
                assert os.path.isfile(os.path.join(folder, "results", "run.maxDV")), solver
    finally:
        subprocess.run(["git", "-C", root, "worktree", "remove", "--force", wt],
                       capture_output=True)
        shutil.rmtree(wt, True)
        shutil.rmtree(out, True)




def test_boann_peak_dv_gpu_matches_itself_and_the_cpu_build():
    """Apple GPU job: two GPU runs, and GPU tiles on against off, give the same .maxDV bytes.
    GPU against the CPU build agrees within 0.1 m2/s, the .maxVc tolerance."""
    ok, why = mfb.metal_available()
    if not ok:
        raise Skip("no Metal GPU here ({})".format(why))
    _need_cpu()
    d = tempfile.mkdtemp(prefix="boann_dv_gpu_")
    try:
        def run(name, backend, tiles):
            with _env(DAMSAFETY_MF_TILES=tiles, DAMSAFETY_MF_THREADS="1"):
                cli.run(_small_deck(os.path.join(d, name)), solver="acc", backend=backend,
                        quiet=True)
        run("g1", "metal", None)
        run("g2", "metal", None)
        assert _bytes(os.path.join(d, "g1"), "maxDV") == _bytes(os.path.join(d, "g2"), "maxDV")
        run("off", "metal", "0")
        assert _bytes(os.path.join(d, "g1"), "maxDV") == _bytes(os.path.join(d, "off"), "maxDV")
        run("cpu", "cpu", "0")
        a = read_asc(os.path.join(d, "g1", "results", "run.maxDV"))
        b = read_asc(os.path.join(d, "cpu", "results", "run.maxDV"))
        m = (a != -9999.0) & (b != -9999.0)
        assert float(np.abs(a - b)[m].max()) <= 0.1
    finally:
        shutil.rmtree(d, True)
