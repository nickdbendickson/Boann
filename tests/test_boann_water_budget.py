"""The water budget behind run.json's mass_balance.error_pct, the clipped-water warning and the
ensemble's member-drop gate counts the rain once (Boann audit #44, 2026-12-19): every engine
folds rain into injected_m3 (engine_acc9 / accq 'vin + rain', engine_fv / fvq 'vin += vin +
vrain', NIT's C_VIN), and outputs.post_run's fallback mass_pct already said so, yet the three
other sites added rain_m3 again. On a rain-fed run the denominator was up to 2x too large:
error_pct read half its true value, the clipped-water warning fired at twice the intended
fraction, and a member with up to 2 x MASS_TOL of true mass error reached the probability maps.
No compiler needed: the engines are stubbed with their statistics."""
import json
import os
import shutil
import tempfile
import types

import numpy as np

from boann.hydro import cli
from boann.hydro import ensemble
from boann.hydro import outputs as o
from boann.hydro.cases import valley_deck

# a rain-fed run: 1000 m3 came in, 600 of it as rain (already inside injected_m3)
RAINY = {"initial_volume_m3": 0.0, "injected_m3": 1000.0, "rain_m3": 600.0}


def test_boann_water_budget_counts_rain_once_in_run_json():
    tmp = tempfile.mkdtemp(prefix="boann_budget_")
    try:
        os.makedirs(os.path.join(tmp, "results"))
        par = os.path.join(tmp, "run.par")
        with open(par, "w") as f:
            f.write("DEMfile run.dem\nsim_time 600\ndirroot results\nresroot run\n")
        st = dict(RAINY, mass_error_m3=10.0)             # 1.0% of the water that was in play
        run = o.post_run(par, st, solver="fv", products="none")
        pct = run["mass_balance"]["error_pct"]
        assert abs(pct - 1.0) < 1e-9, pct                 # 0.625% when the rain was added twice
        with open(os.path.join(tmp, "results", "run_run.json")) as f:
            assert abs(json.load(f)["mass_balance"]["error_pct"] - 1.0) < 1e-9
        # the same stats through post_run's fallback and the direct computation agree
        assert run["mass_balance"]["rain_m3"] == 600.0 and run["mass_balance"]["inflow_m3"] == 1000.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_water_budget_clip_warning_counts_rain_once():
    crs = types.SimpleNamespace(in_geokey=True, epsg=26914)
    # 1.2 m3 clipped of 1000 m3 is 0.12%, over the 0.1% line; of the doubled 1600 m3 it was not
    w = o.manifest_warnings(dict(RAINY, clipped_m3=1.2), None, crs)
    clipw = [x for x in w if "was clipped" in x]
    assert len(clipw) == 1 and "0.12% of the water" in clipw[0], w
    # under the line it stays quiet (the gate itself is unchanged)
    assert not [x for x in o.manifest_warnings(dict(RAINY, clipped_m3=0.9), None, crs)
                if "was clipped" in x]
    # a run with no rain is unchanged
    dry = {"initial_volume_m3": 500.0, "injected_m3": 500.0, "clipped_m3": 1.2}
    assert [x for x in o.manifest_warnings(dry, None, crs) if "0.12% of the water" in x]


def _write_asc_min(path, a, dx=20.0, nodata=-9999.0):
    ny, nx = a.shape
    with open(path, "w") as f:
        f.write("ncols {}\nnrows {}\nxllcorner 0\nyllcorner 0\ncellsize {}\nnodata_value {}\n"
                .format(nx, ny, dx, nodata))
        for row in a:
            f.write(" ".join("{:.3f}".format(float(v)) for v in row) + "\n")


def test_boann_water_budget_ensemble_gate_counts_rain_once():
    tmp = tempfile.mkdtemp(prefix="boann_budget_ens_")
    try:
        case = valley_deck(os.path.join(tmp, "case"), gauge=False, sim_s=600.0,
                           extra=["crs EPSG:26914"])
        csvp = os.path.join(tmp, "m.csv")
        with open(csvp, "w") as f:
            f.write("name\nok1\nok2\nleaky\n")

        def fake_run(p, solver=None, backend=None, quiet=True, products=None, **kw):
            folder = os.path.dirname(os.path.abspath(p))
            rdir = os.path.join(folder, "results")
            os.makedirs(rdir, exist_ok=True)
            _write_asc_min(os.path.join(rdir, "run.max"), np.full((5, 5), 0.5, np.float64))
            _write_asc_min(os.path.join(rdir, "run.inittm"), np.full((5, 5), 1.0, np.float64))
            st = dict(RAINY, engine="fv")
            # 8% of the 1000 m3 water budget: over MASS_TOL (5%); under it only when the 600 m3
            # of rain is counted a second time (8 of 1600 is 5%, not over)
            st["mass_error_m3"] = 80.0 if os.path.basename(folder) == "leaky" else 0.0
            return st

        real = cli.run
        cli.run = fake_run              # ensemble does `from . import cli; cli.run(...)`
        try:
            js = ensemble.run(case, members_csv=csvp, backend="cpu",
                              out_dir=os.path.join(tmp, "ens"), quiet=True, depths=[0.001, 0.3])
        finally:
            cli.run = real
        assert js["members_dropped"] == ["leaky"], js["members_dropped"]
        assert js["members_used"] == 2, js["members_used"]
        leaky = [m for m in js["members"] if m["name"] == "leaky"][0]
        assert "1e+03 m3 water budget" in leaky["dropped"], leaky["dropped"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
