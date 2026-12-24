"""The command line's short form, `boann.py DECK.par [-backend cpu] [-v]` with no command word
(cli._legacy). It read only the .par, -backend and -v: `boann.py DECK.par --solver fv` ran ACC,
exited 0 and said nothing."""
import contextlib
import io
import json
import os
import shutil
import tempfile

from boann.hydro import cases, cli
from common import need_cpu_build


def _main(*words):
    """(exit code, stdout, stderr) of cli.main; argparse leaves by SystemExit."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            rc = cli.main(["boann"] + list(words))
        except SystemExit as e:
            rc = e.code
    return rc, out.getvalue(), err.getvalue()


@contextlib.contextmanager
def _deck():
    d = tempfile.mkdtemp(prefix="boann_short_")
    try:
        yield cases.valley_deck(d, ny=20, nx=30, sim_s=60.0), os.path.join(d, "results")
    finally:
        shutil.rmtree(d, True)


def _solver(results):
    """The solver run.json names; the results are then removed, for the next run."""
    with open(os.path.join(results, "run_run.json"), encoding="utf-8") as f:
        key = json.load(f)["solver"]
    shutil.rmtree(results)
    return key


def test_short_form_honours_the_solver():
    need_cpu_build()
    with _deck() as (par, res):
        for words, key in ((("--solver", "fv"), "fv"), (("--solver=fv",), "fv"),
                           (("-s", "GPU-FV2"), "fv2"), (("-solver", "acc"), "acc")):
            rc, out, err = _main(par, "--backend", "cpu", *words)
            assert (rc, out) == (0, ""), (words, rc, out, err)
            assert _solver(res) == key, words
        rc, _out, err = _main("--solver", "fv", "-b", "cpu", par)
        assert rc == 0 and _solver(res) == "fv", err


def test_short_form_refuses_an_unknown_solver_as_run_does():
    with _deck() as (par, res):
        for word in ("nonsense", "sgc"):
            rc, _out, err = _main(par, "--solver", word, "-backend", "cpu")
            rc_run, _out, err_run = _main("run", par, "--solver", word, "--backend", "cpu")
            assert rc == rc_run == 1, (rc, rc_run)
            assert err.startswith("error: ") and err[7:] == err_run[7:], (err, err_run)
            assert ("unknown solver 'nonsense'" if word == "nonsense" else "retired") in err, err
        assert not os.path.exists(res)


def test_short_form_refuses_what_it_does_not_take():
    with _deck() as (par, res):
        for words, named in ((("--outputs", "none"), "--outputs none"),
                             (("--outputs=none",), "--outputs=none"),
                             (("--restart", "old.par"), "--restart"),
                             (("--no-limiter",), "--no-limiter"), (("--quiet",), "--quiet"),
                             (("-h",), "-h"), (("--solv", "fv"), "--solv fv"),
                             (("rnu",), "rnu"), (("--backend", "gpu"), "'gpu'"),
                             (("--solver", ""), "--solver"), (("--solver=",), "--solver"),
                             (("--solver",), "--solver")):
            for line in ((par,) + words, ("-v",) + words + (par,)):
                if words == ("--solver",) and line[-1] == par:
                    continue                    # there the .par is the solver's word
                rc, out, err = _main(*line)
                assert (rc, out) == (2, ""), (line, rc, out)
                assert named in err and "boann run DECK.par" in err, (line, err)
        assert not os.path.exists(res)


def test_short_form_keeps_what_it_took():
    need_cpu_build()
    with _deck() as (par, res):
        for line in ((par, "-backend", "cpu"), ("-backend", "cpu", par), (par, "--backend", "CPU"),
                     (par, "-b", "cpu"), ("--backend=cpu", par)):
            rc, out, err = _main(*line)
            assert (rc, out) == (0, ""), (line, rc, out, err)
            assert _solver(res) == "acc", line
        rc, out, err = _main("-v", par, "-backend", "cpu")
        assert rc == 0 and out.startswith("Boann "), (rc, out, err)
        assert _solver(res) == "acc"
        # with neither named: ACC on "auto"
        seen, real = [], cli.run
        cli.run = lambda *a, **kw: seen.append((a, kw))
        try:
            assert _main(par)[0] == 0
        finally:
            cli.run = real
        assert seen == [((par, "acc", "auto"), {"quiet": True})], seen
        usage = "usage: boann run DECK.par [--solver ...] [--backend ...]\n"
        for line in (("-v",), (par, par), ("-backend", "cpu")):
            assert _main(*line) == (2, "", usage), line
        rc, out, err = _main(os.path.join(os.path.dirname(par), "missing.par"))
        assert (rc, out) == (1, "") and err.startswith("error: no such .par file"), (rc, out, err)
        assert not os.path.exists(res)
