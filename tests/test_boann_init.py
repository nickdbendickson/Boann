"""Boann 10.13.0: `boann init` writes a commented starting TOML case with the recommended
settings (boann/hydro/case_template.py):

- each preset (everyday: ACC 4 m, final: FV1 4 m, screen: ACC 10 m) reads back through tomldeck
  with tomllib and with the small reader for older Pythons, and names its solver;
- an existing file is never overwritten unless --force; an unknown preset is refused."""
import os
import shutil
import tempfile

from boann.hydro import case_template
from boann.hydro import cli
from boann.hydro import tomldeck


def test_boann_init_presets_read_back_as_cases():
    d = tempfile.mkdtemp(prefix="boann_init_")
    try:
        want = {"everyday": ("acc", "4 m"), "final": ("fv", "4 m"), "screen": ("acc", "10 m")}
        for preset, (solver, cell) in want.items():
            path = os.path.join(d, preset + ".toml")
            assert cli.main(["boann", "init", path, "--preset", preset]) == 0
            body = open(path, encoding="utf-8").read()
            assert "resampled to {} cells".format(cell) in body
            lines, name, _backend, _notes = tomldeck.read_case(path)
            assert name == solver
            words = dict(lines)
            assert float(words["fpfric"]) == 0.05 and float(words["sim_time"]) == 86400.0
            assert "culvertfile" not in words and "bridgefile" not in words
            # the small reader (Pythons without tomllib) reads it as tomllib does
            mini = tomldeck._mini_toml(body, path)
            assert mini["solver"]["name"] == solver and mini["domain"]["dem"] == "dem.asc"
        # never overwritten unless asked
        p = os.path.join(d, "everyday.toml")
        assert cli.main(["boann", "init", p]) == 1
        assert cli.main(["boann", "init", p, "--preset", "final", "--force"]) == 0
        assert tomldeck.read_case(p)[1] == "fv"
        try:
            case_template.text("nope")
            raise AssertionError("an unknown preset was accepted")
        except ValueError:
            pass
    finally:
        shutil.rmtree(d, True)
