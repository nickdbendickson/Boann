"""Optional external solver: clear refusal without a binding, callable with one.

The site-specific binary binding (documented in docs/EMBEDDING.md and README) uses this hook."""
import os
import sys
import types

from boann.hydro import cli


def test_boann_external_solver_is_optional_without_binding():
    env = os.environ.pop("DAMSAFETY_EXTERNAL_SOLVER", None)
    try:
        assert cli.solver_key("external") == "external"
        try:
            cli.solver_module("external")
            raise AssertionError("expected CliError without DAMSAFETY_EXTERNAL_SOLVER")
        except cli.CliError as e:
            assert "DAMSAFETY_EXTERNAL_SOLVER" in str(e) or "optional" in str(e).lower()
    finally:
        if env is not None:
            os.environ["DAMSAFETY_EXTERNAL_SOLVER"] = env


def test_boann_external_solver_binding_via_env_module():
    mod = types.ModuleType("boann_external_test_binding")
    mod.NAME = "test external binding"
    mod.VERSION = "0"
    mod.run_par = lambda *a, **k: {"solver": "external", "steps": 0}
    sys.modules[mod.__name__] = mod
    os.environ["DAMSAFETY_EXTERNAL_SOLVER"] = mod.__name__
    try:
        assert cli.solver_key("plugin") == "external"
        assert cli.solver_module("external") is mod
    finally:
        os.environ.pop("DAMSAFETY_EXTERNAL_SOLVER", None)
        sys.modules.pop(mod.__name__, None)
