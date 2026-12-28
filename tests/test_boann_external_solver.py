"""Optional external solver: clear refusal without a binding, callable with one.

The site-specific binary binding (documented in docs/EMBEDDING.md and README) uses this hook.

Boann 14.12.1 (audit follow-up B1/B2/E2/E3): the external solver is not one of Boann's engines, so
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
    """A minimal ESRI-ASCII grid outputs.read_grid can parse (nan/inf written verbatim)."""
    ny, nx = a.shape

    def tok(v):
        if np.isnan(v):
            return "nan"
        if not np.isfinite(v):
            return "inf" if v > 0 else "-inf"
        return "{:.3f}".format(float(v))

    with open(path, "w") as f:
        f.write("ncols {}\nnrows {}\nxllcorner 0\nyllcorner 0\ncellsize {}\nnodata_value {}\n"
                .format(nx, ny, dx, nodata))
        for row in a:
            f.write(" ".join(tok(v) for v in row) + "\n")


# .mass columns read_mass expects: 0 t, 1 last step, 2 min step, 3 steps, 4 wet area, 5 volume,
# 6 inflow, 7 unused, 8 outflow, 9 unused, 10 interval volume error, 11 rain running total.
def _write_mass(path, rows):
    """Write a .mass log (header line + the given 12-column rows). rows=[] -> header only."""
    with open(path, "w") as f:
        f.write("# t last_step min_step steps wet_area vol qin _ qout _ verr vrain\n")
        for r in rows:
            f.write(" ".join("{:g}".format(x) for x in r) + "\n")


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


# --- Boann 14.13.2: follow-up guards (PR #30 review) -----------------------------------------

def _run_plugin(par, writer, stats, products="asc", quiet=True, out=None):
    """Bind a pure-Python plugin that runs `writer(root)` and returns `stats`, drive cli.run on an
    existing case `par` (so a test can run twice in the same results folder), return (run_json)."""
    base = os.path.dirname(os.path.abspath(par))
    root = os.path.join(base, "results", "run")

    def run_par(par_path, **kw):
        os.makedirs(os.path.dirname(root), exist_ok=True)
        if writer is not None:
            writer(root)
        return dict(stats) if stats is not None else None

    mod = types.ModuleType("boann_external_followup_binding")
    mod.run_par = run_par
    sys.modules[mod.__name__] = mod
    os.environ["DAMSAFETY_EXTERNAL_SOLVER"] = mod.__name__
    try:
        returned = cli.run(par, solver="external", backend="cpu", quiet=quiet,
                           out=out or (lambda *_a, **_k: None), products=products)
    finally:
        os.environ.pop("DAMSAFETY_EXTERNAL_SOLVER", None)
        sys.modules.pop(mod.__name__, None)
    with open(returned["run_json"], encoding="utf-8") as f:
        return json.load(f)


def _case(prefix):
    tmp = tempfile.mkdtemp(prefix=prefix)
    return valley_deck(os.path.join(tmp, "case"), extra=["crs EPSG:26914"])


def test_boann_external_mass_log_balance_checked_without_csv():
    # #2: a plugin writes a .mass log with a large balance error but returns no mass_error_m3, and
    # only --outputs asc is requested (no CSV). The balance must still be evaluated and flagged;
    # it used to be read only while writing the CSV, so asc/none hid a diverged external run.
    par = _case("boann_ext_masslog_")
    good = np.full((5, 5), 0.5, np.float64)

    def writer(root):
        _write_asc(root + ".max", good)
        # held = v0 (1000) ; cumulative error 500 m3 -> 50% >> 1%
        _write_mass(root + ".mass", [[0, 1, 1, 1, 100, 1000, 0, 0, 0, 0, 0, 0],
                                     [100, 1, 1, 100, 100, 500, 0, 0, 0, 0, 500, 0]])

    run_json = _run_plugin(par, writer, {"engine": "ext", "initial_volume_m3": 1000.0},
                           products="asc")
    ws = " || ".join(run_json.get("warnings") or ())
    assert "over 1%" in ws, "the .mass balance was not checked under --outputs asc; got: " + ws


def test_boann_external_nonfinite_mass_error_is_flagged_loudly():
    # #3: a NaN/inf mass_error_m3 is divergence, not accounting -- it must be flagged, not accepted
    # merely because the value "is not None".
    par = _case("boann_ext_nanmass_")
    good = np.full((5, 5), 0.5, np.float64)
    run_json = _run_plugin(par, lambda root: _write_asc(root + ".max", good),
                           {"engine": "ext", "mass_error_m3": float("nan"),
                            "initial_volume_m3": 1.0})
    ws = " || ".join(run_json.get("warnings") or ())
    assert "non-finite mass balance" in ws, "non-finite mass_error_m3 not flagged; got: " + ws


def test_boann_external_empty_mass_log_is_no_accounting():
    # #3: a header-only .mass log carries no samples and must count as no mass balance, not be
    # waved through just because the file exists.
    par = _case("boann_ext_emptymass_")
    good = np.full((5, 5), 0.5, np.float64)

    def writer(root):
        _write_asc(root + ".max", good)
        _write_mass(root + ".mass", [])          # header only, zero samples

    run_json = _run_plugin(par, writer, {"engine": "ext"})   # no mass_error_m3 either
    ws = " || ".join(run_json.get("warnings") or ())
    assert "no mass balance" in ws, "empty .mass log not treated as no accounting; got: " + ws


def test_boann_external_stale_leftover_file_is_flagged():
    # #4: in a reused results folder, a file an earlier run left must not be read as this run's
    # output. A second run whose plugin writes nothing must flag the leftover .max as stale.
    par = _case("boann_ext_stale_")
    good = np.full((5, 5), 0.5, np.float64)
    _run_plugin(par, lambda root: _write_asc(root + ".max", good),
                {"engine": "ext", "mass_error_m3": 0.0, "initial_volume_m3": 1.0})
    # second run: plugin writes nothing and returns nothing, same folder
    run_json = _run_plugin(par, None, {})
    ws = " || ".join(run_json.get("warnings") or ())
    assert "did not write" in ws and ".max" in ws, \
        "a leftover file from an earlier run was not flagged as stale; got: " + ws


def test_boann_external_requested_products_without_grid_are_flagged():
    # #5: tif/geojson need a peak-depth grid; a plugin that writes none while those products are
    # requested must be flagged (there is nothing to map), while --outputs none stays silent.
    par = _case("boann_ext_nogrid_")
    run_json = _run_plugin(par, None, {"engine": "ext", "mass_error_m3": 0.0,
                                       "initial_volume_m3": 1.0}, products="tif")
    ws = " || ".join(run_json.get("warnings") or ())
    assert "no peak-depth grid" in ws and "tif" in ws, \
        "requesting tif with no grid was not flagged; got: " + ws


def test_boann_external_nodata_border_does_not_cry_wolf():
    # #6 (no false alarm): an ordinary nodata border must NOT read as a divergence. The grid has a
    # numeric nodata ring and finite positive depths inside -> no non-finite / negative warning.
    par = _case("boann_ext_nodata_ok_")
    g = np.full((6, 6), 0.5, np.float64)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = -9999.0     # declared nodata border
    run_json = _run_plugin(par, lambda root: _write_asc(root + ".max", g, nodata=-9999.0),
                           {"engine": "ext", "mass_error_m3": 0.0, "initial_volume_m3": 1.0})
    ws = " || ".join(run_json.get("warnings") or ())
    assert "non-finite" not in ws and "negative" not in ws, \
        "a normal nodata border was wrongly flagged; got: " + ws


def test_boann_external_nan_in_real_cell_is_flagged():
    # #6 (detection): a NaN in a REAL (non-nodata) cell is a genuine divergence the old inf-only
    # count missed (read_grid folds nodata and computed-NaN together); with a numeric nodata ring
    # declared, it must now be caught.
    par = _case("boann_ext_realnan_")
    g = np.full((6, 6), 0.5, np.float64)
    g[0, :] = g[-1, :] = g[:, 0] = g[:, -1] = -9999.0     # nodata border
    g[2, 2] = np.nan                                      # diverged interior cell
    run_json = _run_plugin(par, lambda root: _write_asc(root + ".max", g, nodata=-9999.0),
                           {"engine": "ext", "mass_error_m3": 0.0, "initial_volume_m3": 1.0})
    ws = " || ".join(run_json.get("warnings") or ())
    assert "non-finite" in ws and "diverged" in ws, \
        "a NaN in a real cell was not flagged as divergence; got: " + ws


def test_boann_external_trust_warning_printed_once_in_normal_mode():
    # PR #30 follow-up #B: the external trust warnings are printed by post_run exactly once; the
    # external block must not also print them (they used to appear twice in normal mode).
    lines = []
    par = _case("boann_ext_once_")
    _run_plugin(par, None, {},            # {} -> no stats and no mass -> warnings are produced
                quiet=False, out=lambda *a, **k: lines.append(" ".join(str(x) for x in a)))
    joined = "\n".join(lines)
    n = joined.count("the external solver reported no mass balance")
    assert n == 1, "expected the no-mass warning exactly once, got {}:\n{}".format(n, joined)


def test_boann_external_trust_warnings_silent_under_quiet():
    # PR #30 follow-up #B: --quiet's contract is errors only, so the trust warnings must not print
    # -- but they are still recorded in run.json for the audit trail.
    lines = []
    par = _case("boann_ext_quiet_")
    run_json = _run_plugin(par, None, {}, quiet=True,
                           out=lambda *a, **k: lines.append(" ".join(str(x) for x in a)))
    joined = "\n".join(lines)
    assert "warning:" not in joined and "no mass balance" not in joined, \
        "trust warnings leaked under --quiet:\n" + joined
    ws = " || ".join(run_json.get("warnings") or ())
    assert "no mass balance" in ws, "the warning must still be in run.json; got: " + ws


def test_boann_external_corrupt_grid_does_not_crash_post_run():
    # #7: a truncated/corrupt .max must not crash post-processing (which would lose run.json and
    # every warning). run.json must still be written, with a loud read-failure warning.
    par = _case("boann_ext_corrupt_")

    def writer(root):
        with open(root + ".max", "w") as f:            # header promises 25 values, body has 3
            f.write("ncols 5\nnrows 5\nxllcorner 0\nyllcorner 0\ncellsize 20\nnodata_value -9999\n")
            f.write("0.1 0.2 0.3\n")

    run_json = _run_plugin(par, writer, {"engine": "ext", "mass_error_m3": 0.0,
                                         "initial_volume_m3": 1.0})
    assert run_json, "run.json was not written for a corrupt grid"
    ws = " || ".join(run_json.get("warnings") or ())
    assert "could not read" in ws or "not confirmed" in ws, \
        "a corrupt .max produced no read-failure warning; got: " + ws


# From the parallel 14.13.1 review fixes (session ...GHgqBoiFTQwGRxZTp3): a NaN the plugin wrote is
# counted even beside a NODATA cell, and a NODATA cell alone raises no warning. These pass against
# the read_grid_raw + declared-nodata-mask implementation that supersedes that commit's _asc_nonfinite.
def test_boann_external_nan_grid_is_flagged_even_beside_nodata():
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


def test_boann_external_plugin_that_writes_nothing_still_gets_its_run_json():
    """16.1.9: a plugin that wrote nothing, not even the results folder, ended the run with
    'No such file or directory: ...run_run.json', and the warnings that say what is missing were
    lost. run.json is written, with them."""
    import shutil
    tmp = tempfile.mkdtemp(prefix="boann_ext_nothing_")
    try:
        par = valley_deck(os.path.join(tmp, "case"), extra=["crs EPSG:26914"])
        mod = types.ModuleType("boann_external_nothing_binding")
        seen = []
        mod.run_par = lambda par_path, **kw: seen.append(sorted(kw)) or {}
        sys.modules[mod.__name__] = mod
        os.environ["DAMSAFETY_EXTERNAL_SOLVER"] = mod.__name__
        try:
            st = cli.run(par, solver="external", backend="cpu", quiet=True,
                         out=lambda *_a, **_k: None, products="asc")
        finally:
            os.environ.pop("DAMSAFETY_EXTERNAL_SOLVER", None)
            sys.modules.pop(mod.__name__, None)
        assert os.path.isfile(st["run_json"]), st
        with open(st["run_json"], encoding="utf-8") as f:
            assert json.load(f)["warnings"], st
        # 16.1.9: --quiet with --progress still printed the 't = ... h' lines; under --quiet the
        # solver is given no progress printer
        sys.modules[mod.__name__] = mod
        os.environ["DAMSAFETY_EXTERNAL_SOLVER"] = mod.__name__
        try:
            for quiet in (True, False):
                cli.run(par, solver="external", backend="cpu", quiet=quiet, progress=True,
                        out=lambda *_a, **_k: None, products="asc")
                assert ("progress" in seen[-1]) is (not quiet), (quiet, seen[-1])
        finally:
            os.environ.pop("DAMSAFETY_EXTERNAL_SOLVER", None)
            sys.modules.pop(mod.__name__, None)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
