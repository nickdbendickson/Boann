"""Every solver on the CPU build: a valley flood closes its water balance, a lake at rest stays at
rest, threads change no bit, and the command line runs .par and .toml decks the same."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from boann.hydro import cases, cli
from common import grid, need_cpu_build, same_files

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOLVERS = ("acc", "fv", "fv2", "dg2", "subfv", "nit")


def _tmp():
    return tempfile.mkdtemp(prefix="boann_test_")


def test_every_solver_floods_the_valley_and_balances():
    need_cpu_build()
    d = _tmp()
    try:
        for s in SOLVERS:
            par = cases.valley_deck(os.path.join(d, s), sim_s=900.0)
            st = cli.run(par, solver=s, backend="cpu", quiet=True)
            vin = st["injected_m3"]
            assert vin > 1e4, (s, st)
            assert abs(st["mass_error_m3"]) < 1e-3 * vin, (s, st["mass_error_m3"], vin)
            h = grid(os.path.join(d, s), "max")
            assert (h > 0.1).sum() > 20, (s, (h > 0.1).sum())
            assert np.all(h[h != -9999.0] < 50.0), s
    finally:
        shutil.rmtree(d, True)


def test_lake_at_rest_stays_at_rest():
    need_cpu_build()
    d = _tmp()
    try:
        n, dx = 24, 10.0
        yy, xx = np.mgrid[0:n, 0:n].astype(float)
        z = 10.0 + 0.6 * np.sin(xx / 3.0) * np.cos(yy / 4.0)
        level = 11.0
        for s in ("acc", "fv", "fv2", "dg2"):
            f = os.path.join(d, s)
            os.makedirs(f)
            cases.write_asc(os.path.join(f, "run.dem.asc"), z, 0.0, 0.0, dx)
            cases.write_asc(os.path.join(f, "run.start"), np.maximum(level - z, 0.0), 0.0, 0.0, dx)
            with open(os.path.join(f, "run.par"), "w") as fp:
                fp.write("DEMfile run.dem.asc\nstartfile run.start\nresroot run\ndirroot results\n"
                         "sim_time 600\ninitial_tstep 5\nmassint 60\nsaveint 600\nfpfric 0.03\n")
            st = cli.run(os.path.join(f, "run.par"), solver=s, backend="cpu", quiet=True)
            hmax = grid(f, "max")
            wet = level - z > 0.01
            assert np.abs(hmax[wet] - (level - z)[wet]).max() < 0.002, s
            assert grid(f, "maxVc").max() < 0.01, s
            vol = float(np.maximum(level - z, 0.0).sum()) * dx * dx
            assert abs(st["mass_error_m3"]) < 1e-6 * vol, (s, st["mass_error_m3"], vol)
    finally:
        shutil.rmtree(d, True)


def test_acc_threads_change_no_bit():
    need_cpu_build()
    d = _tmp()
    try:
        out = {}
        for t in ("1", "4"):
            env_was = os.environ.get("DAMSAFETY_MF_THREADS")
            os.environ["DAMSAFETY_MF_THREADS"] = t
            try:
                par = cases.valley_deck(os.path.join(d, t), sim_s=900.0)
                cli.run(par, solver="acc", backend="cpu", quiet=True)
            finally:
                if env_was is None:
                    os.environ.pop("DAMSAFETY_MF_THREADS", None)
                else:
                    os.environ["DAMSAFETY_MF_THREADS"] = env_was
            out[t] = os.path.join(d, t, "results")
        same_files(out["1"], out["4"])
    finally:
        shutil.rmtree(d, True)


CASE = """[domain]
dem = "run.dem.asc"
roughness = 0.05
roughness_file = "run.n.asc"
start = "run.start"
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
saveint = 910.0
[solver]
name = "fv"
"""


def test_command_line_runs_par_and_toml_the_same():
    need_cpu_build()
    d = _tmp()
    try:
        par = cases.valley_deck(d, sim_s=900.0)
        with open(os.path.join(d, "case.toml"), "w") as f:
            f.write(CASE)
        launcher = os.path.join(ROOT, "boann.py")
        js = os.path.join(d, "stats.json")
        for args in (["run", par, "--solver", "fv", "--backend", "cpu", "-q", "--stats-json", js],
                     ["run", os.path.join(d, "case.toml"), "--backend", "cpu", "-q"]):
            r = subprocess.run([sys.executable, launcher] + args, capture_output=True, text=True,
                               timeout=600)
            assert r.returncode == 0, (args, r.stdout, r.stderr)
        assert json.load(open(js))["solver"] == "fv"
        same_files(os.path.join(d, "results"), os.path.join(d, "toml_results"))
        r = subprocess.run([sys.executable, launcher, "version"], capture_output=True, text=True)
        from boann.hydro.version import BOANN_VERSION
        assert r.returncode == 0 and BOANN_VERSION in r.stdout, r.stdout
    finally:
        shutil.rmtree(d, True)
