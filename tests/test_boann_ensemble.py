"""Boann 10.4.0: `boann ensemble` (boann/hydro/ensemble.py).

- boann_ensemble_maps_the_spread: three FV1 members of the valley case (inflow x0.75, x1, x1.25)
  write probability maps between 0 and 1 that fall as the depth rises, peak-depth percentiles in
  order (P10 <= P50 <= P90 <= max), arrival P10 <= P90, and the x1 member's peak depth equals a
  plain run of the case byte for byte; ensemble.json lists the members.
  A TOML case runs as well (its [solver] name used).
- boann_ensemble_member_files: nscale scales fpfric and the Manning grid, qscale scales only the
  QVAR inflow series, a members CSV gives the members directly, and a bad --vary is refused."""
import glob
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import cli, ensemble, outputs
from boann.hydro.cases import valley_deck
from boann.hydro.deckio import read_par, read_bdy
from common import Skip


def _need_cpu_build():
    from boann.hydro import backends as mfb
    if mfb.prebuilt_available():
        return
    if not mfb.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")


def _tif(path):
    from test_boann_outputs import _read_tiff
    a = _read_tiff(path)[0].astype(np.float64)
    return np.where(a == outputs.NODATA, np.nan, a)


def test_boann_ensemble_maps_the_spread():
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_ens_")
    try:
        case = valley_deck(os.path.join(tmp, "case"), gauge=False, sim_s=3600.0,
                           extra=["crs EPSG:26914"])
        out = os.path.join(tmp, "ens")
        rc = cli.main(["boann", "ensemble", case, "--vary", "qscale=0.75,1,1.25", "--solver",
                       "fv", "--backend", "cpu", "--out", out, "--depths", "0.001,0.3,1",
                       "--quiet"])
        assert rc == 0, rc
        js = json.load(open(os.path.join(out, "ensemble.json")))
        assert [m["settings"]["qscale"] for m in js["members"]] == ["0.75", "1", "1.25"]
        probs = [_tif(os.path.join(out, "ensemble_prob_{}m.tif".format(d)))
                 for d in ("0.001", "0.3", "1")]
        for p in probs:
            v = p[np.isfinite(p)]
            assert v.min() >= 0.0 and v.max() <= 1.0
            assert set(np.unique(np.round(v * 3)).tolist()) <= {0.0, 1.0, 2.0, 3.0}
        assert np.all(np.nan_to_num(probs[0]) >= np.nan_to_num(probs[1]))
        assert np.all(np.nan_to_num(probs[1]) >= np.nan_to_num(probs[2]))
        assert np.any((probs[0] > 0) & (probs[0] < 1)), "inflow scaling moved no edge"
        q = {n: np.nan_to_num(_tif(os.path.join(out, "ensemble_peak_depth_{}.tif".format(n))))
             for n in ("p10", "p50", "p90", "max")}
        assert np.all(q["p10"] <= q["p50"] + 1e-6) and np.all(q["p50"] <= q["p90"] + 1e-6)
        assert np.all(q["p90"] <= q["max"] + 1e-6)
        a10 = _tif(os.path.join(out, "ensemble_arrival_p10.tif"))
        a90 = _tif(os.path.join(out, "ensemble_arrival_p90.tif"))
        both = np.isfinite(a10) & np.isfinite(a90)
        assert both.any() and np.all(a10[both] <= a90[both] + 1e-6)
        assert np.count_nonzero(np.isfinite(a10)) >= np.count_nonzero(np.isfinite(a90))
        cli.run(case, solver="fv", backend="cpu", quiet=True, products="none")
        mid = [m["name"] for m in js["members"]][1]
        with open(os.path.join(os.path.dirname(case), "results", "run.max"), "rb") as f:
            plain = f.read()
        with open(os.path.join(out, mid, "results", "run.max"), "rb") as f:
            member = f.read()
        assert plain == member, "the x1 member differs from a plain run"
        # a TOML case runs too, with the solver from its [solver] table
        with open(os.path.join(os.path.dirname(case), "case.toml"), "w") as f:
            f.write('[domain]\ndem = "run.dem.asc"\nroughness_file = "run.n.asc"\n'
                    'crs = "EPSG:26914"\n[time]\nsim_time = 600.0\n[sources]\n'
                    'bci = "run.bci"\nbdy = "run.bdy"\n[solver]\nname = "fv"\n')
        out2 = os.path.join(tmp, "ens_toml")
        js2 = ensemble.run(os.path.join(os.path.dirname(case), "case.toml"),
                           vary=["nscale=0.8,1.2"], backend="cpu", out_dir=out2, quiet=True)
        assert js2["solver"] == "fv" and len(js2["members"]) == 2, js2
        assert os.path.isfile(os.path.join(out2, "ensemble_peak_depth_max.tif"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_ensemble_drops_unverified_external_member():
    # Boann 14.13.2 (PR #30 #8): an external-solver member cli.run flagged external_unverified (no
    # stats/mass, or a non-finite/negative peak grid) must be dropped from the ensemble, not fed
    # into the probability maps as if it were sound -- even when its mass_error_m3 looks fine. No
    # compiler needed: cli.run is stubbed to write each member's grids and return controlled stats.
    tmp = tempfile.mkdtemp(prefix="boann_ens_extunv_")
    try:
        case = valley_deck(os.path.join(tmp, "case"), gauge=False, sim_s=600.0,
                           extra=["crs EPSG:26914"])
        csvp = os.path.join(tmp, "m.csv")
        with open(csvp, "w") as f:
            f.write("name\nok1\nok2\nbad\n")

        def fake_run(p, solver=None, backend=None, quiet=True, products=None, **kw):
            folder = os.path.dirname(os.path.abspath(p))
            rdir = os.path.join(folder, "results")
            os.makedirs(rdir, exist_ok=True)
            _write_asc_min(os.path.join(rdir, "run.max"), np.full((5, 5), 0.5, np.float64))
            _write_asc_min(os.path.join(rdir, "run.inittm"), np.full((5, 5), 1.0, np.float64))
            st = {"engine": "ext", "mass_error_m3": 0.0, "initial_volume_m3": 1.0}
            if os.path.basename(folder) == "bad":
                st["external_unverified"] = ["the external solver's peak-depth grid holds negative "
                                             "depths (min -2 m): the result is not physical"]
            return st

        real = cli.run
        cli.run = fake_run              # ensemble does `from . import cli; cli.run(...)`
        try:
            out = os.path.join(tmp, "ens")
            js = ensemble.run(case, members_csv=csvp, backend="cpu", out_dir=out, quiet=True,
                              depths=[0.001, 0.3])
        finally:
            cli.run = real
        assert js["members_dropped"] == ["bad"], js["members_dropped"]
        assert js["members_used"] == 2, js["members_used"]
        bad = [m for m in js["members"] if m["name"] == "bad"][0]
        assert bad["dropped"] and "unverified" in bad["dropped"], bad
        # the clean members are not dropped
        for m in js["members"]:
            if m["name"] != "bad":
                assert not m["dropped"], m
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_ensemble_drops_member_that_wrote_no_grid():
    # Boann 14.13.2 (PR #30 review verify): an external member that writes NO peak-depth grid makes
    # cli.run return normally, but ensemble's unconditional read_grid would then crash the whole
    # run. It must be dropped with a clear reason instead, like any other unusable member.
    tmp = tempfile.mkdtemp(prefix="boann_ens_nogrid_")
    try:
        case = valley_deck(os.path.join(tmp, "case"), gauge=False, sim_s=600.0,
                           extra=["crs EPSG:26914"])
        csvp = os.path.join(tmp, "m.csv")
        with open(csvp, "w") as f:
            f.write("name\nok1\nok2\nbad\n")

        def fake_run(p, solver=None, backend=None, quiet=True, products=None, **kw):
            folder = os.path.dirname(os.path.abspath(p))
            rdir = os.path.join(folder, "results")
            os.makedirs(rdir, exist_ok=True)
            if os.path.basename(folder) == "bad":
                return {}                       # external plugin wrote no grid at all
            _write_asc_min(os.path.join(rdir, "run.max"), np.full((5, 5), 0.5, np.float64))
            _write_asc_min(os.path.join(rdir, "run.inittm"), np.full((5, 5), 1.0, np.float64))
            return {"engine": "ext", "mass_error_m3": 0.0, "initial_volume_m3": 1.0}

        real = cli.run
        cli.run = fake_run
        try:
            out = os.path.join(tmp, "ens")
            js = ensemble.run(case, members_csv=csvp, backend="cpu", out_dir=out, quiet=True,
                              depths=[0.001, 0.3])       # must not raise
        finally:
            cli.run = real
        assert js["members_dropped"] == ["bad"] and js["members_used"] == 2, js
        bad = [m for m in js["members"] if m["name"] == "bad"][0]
        assert "no readable peak-depth grid" in (bad.get("dropped") or ""), bad
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _write_asc_min(path, a, dx=20.0, nodata=-9999.0):
    ny, nx = a.shape
    with open(path, "w") as f:
        f.write("ncols {}\nnrows {}\nxllcorner 0\nyllcorner 0\ncellsize {}\nnodata_value {}\n"
                .format(nx, ny, dx, nodata))
        for row in a:
            f.write(" ".join("{:.3f}".format(float(v)) for v in row) + "\n")


def test_boann_ensemble_member_files():
    tmp = tempfile.mkdtemp(prefix="boann_ensm_")
    try:
        case = valley_deck(os.path.join(tmp, "case"), gauge=False, sim_s=600.0)
        base = os.path.dirname(case)
        with open(os.path.join(base, "run.bci"), "ab") as f:
            f.write("# Zuflu\u00df\n".encode("cp1252"))        # as an older Windows editor saves it (18.0.0)
        p = ensemble.write_member(case, {"name": "a", "nscale": "1.2", "qscale": "2"},
                                  os.path.join(tmp, "a"))
        par = read_par(p)
        assert abs(float(par["fpfric"]) - 0.06) < 1e-9
        n0 = outputs.read_grid(os.path.join(base, "run.n.asc"))[0]
        n1 = outputs.read_grid(par["manningfile"])[0]
        ok = np.isfinite(n0)
        assert np.allclose(n1[ok], n0[ok] * 1.2, rtol=1e-5)
        s0 = read_bdy(os.path.join(base, "run.bdy"))
        s1 = read_bdy(par["bdyfile"])
        assert np.allclose(s1["breach"][1], np.asarray(s0["breach"][1]) * 2.0)
        assert np.allclose(s1["breach"][0], s0["breach"][0])
        assert os.path.isabs(par["demfile"]) and par["dirroot"] == "results"
        csvp = os.path.join(tmp, "m.csv")
        with open(csvp, "w") as f:
            f.write("name,fpfric\nlow,0.03\nhigh,0.08\n")
        ms = ensemble.members_from([], csvp)
        assert [m["name"] for m in ms] == ["low", "high"] and ms[1]["fpfric"] == "0.08"
        p2 = ensemble.write_member(case, ms[1], os.path.join(tmp, "high"))
        assert abs(float(read_par(p2)["fpfric"]) - 0.08) < 1e-9
        for bad in (["nscale"], ["nscale="]):
            try:
                ensemble.parse_vary(bad)
            except ensemble.EnsembleError:
                pass
            else:
                raise AssertionError("accepted --vary {}".format(bad))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_ensemble_quotes_the_deepest_member():
    """18.0.0: the depth warning has no per cent in it, and a 12 m pool was quoted for a 40 m pile."""
    said = [(n, [w for w in outputs.manifest_warnings({"acc_peak_depth_m": d}, 0.0, None) if "deep" in w])
            for n, d in (("a", 12.0), ("b", 40.0))]
    got = ensemble._in_common(said)
    assert len(got) == 1 and "2 of 2 members warn (a, b). Member b: the water is 40.0 m" in got[0], got


def _fake_ensemble(tmp, names, write):
    """ensemble.run over members `names` with cli.run replaced by write(name, results_folder),
    which writes that member's grids."""
    case = valley_deck(os.path.join(tmp, "case"), gauge=False, sim_s=600.0,
                       extra=["crs EPSG:26914"])
    csvp = os.path.join(tmp, "m.csv")
    with open(csvp, "w") as f:
        f.write("name\n" + "\n".join(names) + "\n")

    def fake_run(p, solver=None, backend=None, quiet=True, products=None, **kw):
        folder = os.path.dirname(os.path.abspath(p))
        rdir = os.path.join(folder, "results")
        os.makedirs(rdir, exist_ok=True)
        write(os.path.basename(folder), rdir)
        return {"engine": "ext", "mass_error_m3": 0.0, "initial_volume_m3": 1.0}

    real = cli.run
    cli.run = fake_run
    try:
        return ensemble.run(case, members_csv=csvp, backend="cpu", out_dir=os.path.join(tmp, "ens"),
                            quiet=True, depths=[0.001, 0.3])
    finally:
        cli.run = real


def _asc_at(path, a, xll=0.0, yll=0.0, dx=20.0):
    with open(path, "w") as f:
        f.write("ncols {}\nnrows {}\nxllcorner {}\nyllcorner {}\ncellsize {}\n"
                "nodata_value -9999\n".format(a.shape[1], a.shape[0], xll, yll, dx))
        np.savetxt(f, np.where(np.isfinite(a), a, -9999.0), fmt="%.3f")


def test_boann_ensemble_drops_a_member_whose_grid_has_no_header():
    """16.2.1: an empty run.max, or one without its header, stopped the whole ensemble with a
    KeyError traceback after every member had run. The member is dropped, as one with no grid."""
    for bad_text in ("", "0.5 0.5 0.5\n0.5 0.5 0.5\n"):
        tmp = tempfile.mkdtemp(prefix="boann_ens_nohdr_")
        try:
            def write(name, rdir):
                _asc_at(os.path.join(rdir, "run.max"), np.full((5, 5), 0.5))
                _asc_at(os.path.join(rdir, "run.inittm"), np.full((5, 5), 1.0))
                if name == "bad":
                    with open(os.path.join(rdir, "run.max"), "w") as f:
                        f.write(bad_text)
            js = _fake_ensemble(tmp, ["ok1", "ok2", "ok3", "bad"], write)
            assert js["members_dropped"] == ["bad"] and js["members_used"] == 3, js
            bad = [m for m in js["members"] if m["name"] == "bad"][0]
            assert "no readable peak-depth grid" in bad["dropped"], bad
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def test_boann_ensemble_refuses_maps_from_one_member_of_three():
    """17.1.7: the limit on dropped members held from four members on, so with two of three
    dropped the maps were written from the one that was left."""
    tmp = tempfile.mkdtemp(prefix="boann_ens_one_")
    try:
        def write(name, rdir):
            if name == "ok":
                _asc_at(os.path.join(rdir, "run.max"), np.full((5, 5), 0.5))
                _asc_at(os.path.join(rdir, "run.inittm"), np.full((5, 5), 1.0))
        try:
            _fake_ensemble(tmp, ["ok", "bad1", "bad2"], write)
        except ensemble.EnsembleError as e:
            assert "2/3 members" in str(e), e
        else:
            raise AssertionError("wrote maps from one member of three")
        assert not glob.glob(os.path.join(tmp, "ens", "*.tif"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_ensemble_refuses_grids_that_do_not_line_up():
    """16.2.1: members' grids were compared by shape only, so grids of one shape at another place,
    or with other cells, were combined cell by cell as if they lined up."""
    for where in ({"xll": 40.0}, {"yll": -20.0}, {"dx": 10.0}):
        tmp = tempfile.mkdtemp(prefix="boann_ens_place_")
        try:
            def write(name, rdir):
                kw = where if name == "moved" else {}
                _asc_at(os.path.join(rdir, "run.max"), np.full((5, 5), 0.5), **kw)
                _asc_at(os.path.join(rdir, "run.inittm"), np.full((5, 5), 1.0), **kw)
            try:
                _fake_ensemble(tmp, ["a", "moved"], write)
            except ensemble.EnsembleError as e:
                assert "do not line up" in str(e) and "moved" in str(e), e
            else:
                raise AssertionError("combined grids that differ in {}".format(where))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def test_boann_ensemble_maps_cover_the_cells_every_member_has():
    """16.2.1: the maps took their no-data cells from the first member alone. With unlike DEMs a
    later member's no-data cells then counted as dry (probability 0.5 where one of two members
    has no ground), or its flood there was cut, by the order of the members. The maps cover the
    cells every member has data for, whatever the order, and the run says how many it left out."""
    full = np.full((5, 6), 0.5)
    short = full.copy()
    short[:, 4:] = np.nan
    maps = {}
    for order in (("full", "short"), ("short", "full")):
        tmp = tempfile.mkdtemp(prefix="boann_ens_mask_")
        try:
            def write(name, rdir):
                a = full if name == "full" else short
                _asc_at(os.path.join(rdir, "run.max"), a)
                _asc_at(os.path.join(rdir, "run.inittm"), np.where(np.isfinite(a), 1.0, np.nan))
            js = _fake_ensemble(tmp, list(order), write)
            warned = [w for w in js["warnings"] if "same cells" in w]
            assert len(warned) == 1 and "10 cells" in warned[0], js["warnings"]
            p = [o["path"] for o in js["outputs"] if "exceed" in os.path.basename(o["path"])
                 or "prob" in os.path.basename(o["path"])]
            assert p, [o["path"] for o in js["outputs"]]
            maps[order] = _tif(p[0])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    a, b = maps["full", "short"], maps["short", "full"]
    assert np.array_equal(np.isfinite(a), np.isfinite(b)), (a, b)
    assert not np.isfinite(a[:, 4:]).any() and np.isfinite(a[:, :4]).all(), a
    assert np.array_equal(a[:, :4], b[:, :4]) and (a[:, :4] == 1.0).all(), a
