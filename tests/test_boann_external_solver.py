"""Optional external solver: clear refusal without a binding, callable with one.

The site-specific binary binding (documented in docs/EMBEDDING.md and README) uses this hook.

Boann 14.13.1 (audit follow-up B1/B2/E2/E3): the external solver is not one of Boann's engines, so
the CLI cannot vouch for its result. These tests pin the guardrails that keep an external run from
quietly understating (or fabricating) the hazard:
  - a module that exports no run_par is refused loudly (not an AttributeError deep in the run);
  - a plugin missing NAME/VERSION does not crash the run banner;
  - a run whose plugin reports no mass balance is flagged loudly in run.json;
  - a run whose plugin produced a non-finite peak-depth grid is flagged loudly in run.json.
"""
import json
import os
import sys
import tempfile
import types

import numpy as np

from boann.hydro import cli
from boann.hydro.cases import valley_deck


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


def test_boann_external_no_run_par_is_refused():
    # B2/E3: a module with no callable run_par would otherwise fail deep in cli.run with an
    # uncaught AttributeError (not in main()'s handled tuple). It must be refused at bind time.
    mod = types.ModuleType("boann_external_no_runpar")
    mod.NAME = "bad plugin"            # looks plausible, but exports no run_par
    sys.modules[mod.__name__] = mod
    os.environ["DAMSAFETY_EXTERNAL_SOLVER"] = mod.__name__
    try:
        try:
            cli.solver_module("external")
            raise AssertionError("expected CliError for a plugin exporting no run_par")
        except cli.CliError as e:
            assert "run_par" in str(e)
    finally:
        os.environ.pop("DAMSAFETY_EXTERNAL_SOLVER", None)
        sys.modules.pop(mod.__name__, None)


def _write_asc(path, a, dx=20.0, nodata=-9999.0):
    """A minimal ESRI-ASCII grid outputs.read_grid can parse (inf written verbatim)."""
    ny, nx = a.shape
    with open(path, "w") as f:
        f.write("ncols {}\nnrows {}\nxllcorner 0\nyllcorner 0\ncellsize {}\nnodata_value {}\n"
                .format(nx, ny, dx, nodata))
        for row in a:
            f.write(" ".join(("nan" if np.isnan(v) else "inf" if v > 0 else "-inf")
                             if not np.isfinite(v)
                             else "{:.3f}".format(float(v)) for v in row) + "\n")


def _run_external(tmp, grid, stats, quiet=True, out=None):
    """Drive cli.run with a pure-Python external plugin that writes `grid` as the .max product and
    returns `stats`. Returns (run_json_dict, returned_stats). No compiler/GPU needed: the plugin is
    the 'engine', and cli.run's pre/post passes are pure Python + numpy."""
    par = valley_deck(os.path.join(tmp, "case"), extra=["crs EPSG:26914"])
    base = os.path.dirname(os.path.abspath(par))
    root = os.path.join(base, "results", "run")

    def run_par(par_path, **kw):
        os.makedirs(os.path.dirname(root), exist_ok=True)
        _write_asc(root + ".max", grid)
        return dict(stats)

    mod = types.ModuleType("boann_external_e2e_binding")
    mod.run_par = run_par               # deliberately NO NAME / VERSION (exercises the banner)
    sys.modules[mod.__name__] = mod
    os.environ["DAMSAFETY_EXTERNAL_SOLVER"] = mod.__name__
    try:
        returned = cli.run(par, solver="external", backend="cpu", quiet=quiet,
                           out=out or (lambda *_a, **_k: None), products="asc")
    finally:
        os.environ.pop("DAMSAFETY_EXTERNAL_SOLVER", None)
        sys.modules.pop(mod.__name__, None)
    with open(returned["run_json"], encoding="utf-8") as f:
        return json.load(f), returned


def test_boann_external_minimal_plugin_without_name_version_does_not_crash():
    # E3: a plugin missing NAME/VERSION must not crash the run banner (getattr defaults). Run with
    # quiet=False so the banner line is actually exercised.
    lines = []
    tmp = tempfile.mkdtemp(prefix="boann_ext_banner_")
    run_json, returned = _run_external(
        tmp, np.full((5, 5), 0.5, np.float64), {"engine": "ext", "mass_error_m3": 0.0,
                                                "initial_volume_m3": 1.0},
        quiet=False, out=lambda *a, **k: lines.append(" ".join(str(x) for x in a)))
    assert any("Boann" in ln for ln in lines), "the run banner was never printed"
    assert isinstance(returned, dict) and returned.get("run_json")


def test_boann_external_no_mass_balance_is_flagged_loudly():
    # B1: a plugin that reports no mass balance (and here no stats at all) must be recorded loudly
    # in run.json, never passed off as a clean result.
    tmp = tempfile.mkdtemp(prefix="boann_ext_nomass_")
    run_json, _ = _run_external(tmp, np.full((5, 5), 0.5, np.float64), {})
    ws = " || ".join(run_json.get("warnings") or ())
    assert "no mass balance" in ws, "missing the no-mass-balance warning; got: " + ws
    assert "no run statistics" in ws, "missing the empty-stats warning; got: " + ws


def test_boann_external_nonfinite_grid_is_flagged_loudly():
    # B1: a plugin whose peak-depth grid holds a non-finite value (a diverged/broken run) must be
    # flagged loudly. The grid below is finite except one inf cell -> the assertion is not vacuous.
    tmp = tempfile.mkdtemp(prefix="boann_ext_inf_")
    g = np.full((5, 5), 0.5, np.float64)
    g[2, 2] = np.inf
    # give it a mass balance so ONLY the grid check can produce the warning under test
    run_json, _ = _run_external(tmp, g, {"engine": "ext", "mass_error_m3": 0.0,
                                         "initial_volume_m3": 1.0})
    ws = " || ".join(run_json.get("warnings") or ())
    assert "non-finite" in ws and "diverged" in ws, \
        "missing the non-finite peak-depth warning; got: " + ws


def test_boann_external_negative_depth_grid_is_flagged_loudly():
    # B1: a finite but negative peak depth is unphysical and must be flagged.
    tmp = tempfile.mkdtemp(prefix="boann_ext_neg_")
    g = np.full((5, 5), 0.5, np.float64)
    g[1, 1] = -2.0
    run_json, _ = _run_external(tmp, g, {"engine": "ext", "mass_error_m3": 0.0,
                                         "initial_volume_m3": 1.0})
    ws = " || ".join(run_json.get("warnings") or ())
    assert "negative" in ws, "missing the negative-depth warning; got: " + ws


def test_boann_external_nan_grid_is_flagged_even_beside_nodata():
    # read_grid maps NODATA to NaN, so a NaN the plugin wrote must be counted from the file itself,
    # and the NODATA cells beside it must not be counted.
    tmp = tempfile.mkdtemp(prefix="boann_ext_nan_")
    g = np.full((5, 5), 0.5, np.float64)
    g[0, 0] = -9999.0                   # NODATA: not a divergence
    g[3, 3] = np.nan                    # a diverged cell
    run_json, _ = _run_external(tmp, g, {"engine": "ext", "mass_error_m3": 0.0,
                                         "initial_volume_m3": 1.0})
    ws = " || ".join(run_json.get("warnings") or ())
    assert "holds 1 non-finite" in ws, "the NaN cell was not counted once; got: " + ws


def test_boann_external_nodata_only_is_not_flagged():
    tmp = tempfile.mkdtemp(prefix="boann_ext_nodata_")
    g = np.full((5, 5), 0.5, np.float64)
    g[0, 0] = -9999.0
    run_json, _ = _run_external(tmp, g, {"engine": "ext", "mass_error_m3": 0.0,
                                         "initial_volume_m3": 1.0})
    ws = " || ".join(run_json.get("warnings") or ())
    assert "non-finite" not in ws and "negative" not in ws, ws
