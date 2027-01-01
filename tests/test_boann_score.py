"""Boann 14.13.0 hydro/score.py (`boann score`): map skill scores.

- score_metrics_match_hand_counts: every ratio from a known table; zero denominators are None.
- score_cells_reads_model_at_reference_centres: a coarse model scored on a finer, offset
  reference grid; reference no-data and masked cells are not scored.
- score_points_and_labels: wet / dry words, unlabelled and off-grid points left out and counted.
- score_buildings_by_footprint: a footprint is wet when any cell centre inside is wet, a small one
  takes the cell under its first vertex, a hole is honoured; against a grid and a label field.
- score_cli_writes_json: `boann score` end to end on .asc grids and GeoJSON files.
- score_refuses_lonlat_points_on_projected_grid.
- score_kappa_matches_hand_value, score_marks_rmse_bias_and_dry (14.13.0 additions)."""
import json
import math
import os
import tempfile

import numpy as np

from boann.hydro import cli
from boann.hydro import score as sc
from boann.hydro.deckio import _write_asc, NODATA


def _close(a, b):
    return a is not None and abs(a - b) < 1e-12


def test_score_metrics_match_hand_counts():
    m = sc.metrics(tp=40, fp=10, fn=20, tn=930)
    assert m["n"] == 1000
    assert _close(m["tpr"], 40 / 60) and _close(m["fnr"], 20 / 60)
    assert _close(m["ppv"], 40 / 50) and _close(m["far"], 10 / 50)
    assert _close(m["pofd"], 10 / 940)
    assert _close(m["csi"], 40 / 70) and _close(m["f1"], 80 / 110)
    assert _close(m["bias"], 50 / 60)
    po, pe = 970 / 1000, (50 * 60 + 950 * 940) / 1000 ** 2
    assert _close(m["kappa"], (po - pe) / (1 - pe))
    want = (40 * 930 - 10 * 20) / math.sqrt(50 * 60 * 940 * 950)
    assert _close(m["mcc"], want)
    z = sc.metrics(0, 0, 0, 25)                     # nothing wet in either map
    assert z["csi"] is None and z["f1"] is None and z["mcc"] is None and z["tpr"] is None
    assert z["pofd"] == 0.0
    perfect = sc.score(np.array([1, 1, 0, 0], bool), np.array([1, 1, 0, 0], bool))
    assert perfect["csi"] == 1.0 and perfect["f1"] == 1.0 and _close(perfect["mcc"], 1.0)


def test_score_cells_reads_model_at_reference_centres():
    # model: 4 x 4 cells of 10 m from (0, 0); wet in its left half
    md = np.zeros((4, 4))
    md[:, :2] = 0.5
    model = sc.Grid(md, 0.0, 40.0, 10.0)
    # reference: 8 x 8 cells of 5 m over the same box; wet in the left 5 columns (one too many)
    rf = np.zeros((8, 8))
    rf[:, :5] = 1.0
    rf[0, :] = np.nan                               # top row has no data: not scored
    ref = sc.Grid(rf, 0.0, 40.0, 5.0)
    r = sc.score_cells(model, ref)
    assert r["n"] == 56, r
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (28, 0, 7, 21), r
    assert r["cell_area"] == 25.0
    # a mask over the extra wet column takes those misses out
    mk = np.zeros((4, 4))
    mk[:, 2] = 1.0
    r2 = sc.score_cells(model, ref, mask=sc.Grid(mk, 0.0, 40.0, 10.0))
    assert (r2["tp"], r2["fp"], r2["fn"], r2["tn"]) == (28, 0, 0, 14), r2
    # a threshold above the model's depth: nothing wet in the model
    r3 = sc.score_cells(model, ref, threshold=1.0, ref_threshold=0.5)
    assert r3["tp"] == 0 and r3["fn"] == 35


def _pt(x, y, **p):
    return {"type": "Feature", "geometry": {"type": "Point", "coordinates": [x, y]},
            "properties": p}


def _poly(ring, holes=(), **p):
    return {"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring] + list(holes)},
            "properties": p}


def _feats(items):
    return sc.read_features_obj({"type": "FeatureCollection", "features": items})


def test_score_points_and_labels():
    md = np.zeros((4, 4))
    md[:, :2] = 0.5                                 # x < 20 wet
    model = sc.Grid(md, 1000.0, 2040.0, 10.0)
    feats = _feats([_pt(1005, 2035, flooded="wet"), _pt(1015, 2005, flooded=1),
                    _pt(1025, 2005, flooded="yes"), _pt(1035, 2035, flooded="dry"),
                    _pt(1005, 2015, flooded=False), _pt(1035, 2015, flooded="maybe"),
                    _pt(1500, 2005, flooded=True)])
    r = sc.score_points(model, feats, "flooded")
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (2, 1, 1, 1), r
    assert r["left_out_unlabelled"] == 1 and r["left_out_off_grid"] == 1
    for v, want in (("Flooded", True), ("non-flooded", False), (0.0, False), (2, True),
                    (None, None), ("", None), (float("nan"), None)):
        assert sc.label(v) is want, (v, sc.label(v))


def test_score_buildings_by_footprint():
    md = np.zeros((10, 10))                         # 1 m cells from (0, 0)
    md[2, 7] = 0.3                                  # one wet cell, centre (7.5, 7.5)
    model = sc.Grid(md, 0.0, 10.0, 1.0)
    big = [[6, 6], [9, 6], [9, 9], [6, 9], [6, 6]]                 # holds the wet centre
    holed = _poly(big, holes=[[[7, 7], [8, 7], [8, 8], [7, 8], [7, 7]]])  # hole over it
    small = [[7.2, 7.2], [7.4, 7.2], [7.4, 7.4], [7.2, 7.4], [7.2, 7.2]]  # no centre inside
    dry = [[1, 1], [3, 1], [3, 3], [1, 3], [1, 1]]
    off = [[50, 50], [51, 50], [51, 51], [50, 51], [50, 50]]
    g = lambda f: f["geometry"]                     # noqa: E731
    assert sc.footprint_wet(model, g(_poly(big)), 0.1) is True
    assert sc.footprint_wet(model, g(holed), 0.1) is False
    assert sc.footprint_wet(model, g(_poly(small)), 0.1) is True
    assert sc.footprint_wet(model, g(_poly(dry)), 0.1) is False
    assert sc.footprint_wet(model, g(_poly(off)), 0.1) is None
    feats = _feats([_poly(big, wet="yes"), _poly(small, wet="no"), _poly(dry, wet="yes"),
                    _poly(dry, wet="dry"), _poly(off, wet="yes"), _poly(dry)])
    r = sc.score_buildings(model, feats, field="wet")
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (1, 1, 1, 1), r
    assert r["left_out_off_grid"] == 1 and r["left_out_unlabelled"] == 1
    # against a reference grid: the reference also wets the dry footprint's area
    rf = md.copy()
    rf[8, 2] = 1.0
    r2 = sc.score_buildings(model, _feats([_poly(big), _poly(dry)]), ref=sc.Grid(rf, 0, 10, 1),
                            ref_threshold=0.5)
    # the big footprint: model 0.3 wet, reference 0.3 not above 0.5 -> a false alarm
    assert (r2["tp"], r2["fp"], r2["fn"], r2["tn"]) == (0, 1, 1, 0), r2
    try:
        sc.score_buildings(model, feats)
    except ValueError:
        pass
    else:
        raise AssertionError("buildings with neither a grid nor a field must be refused")


def test_score_refuses_lonlat_points_on_projected_grid():
    model = sc.Grid(np.zeros((4, 4)), 600000.0, 5200040.0, 10.0)
    try:
        sc.score_points(model, _feats([_pt(-97.1, 46.9, flooded=1)]), "flooded")
    except ValueError as e:
        assert "longitude" in str(e)
    else:
        raise AssertionError("lon/lat points on a UTM grid must be refused")


def test_score_cli_writes_json():
    tmp = tempfile.mkdtemp(prefix="boann_score_")
    md = np.full((4, 4), NODATA)
    md[:, :2] = 0.5
    rf = np.zeros((4, 4))
    rf[:, :3] = 1.0
    _write_asc(os.path.join(tmp, "run.max"), md, 0.0, 0.0, 10.0)
    _write_asc(os.path.join(tmp, "ref.asc"), rf, 0.0, 0.0, 10.0)
    with open(os.path.join(tmp, "pts.geojson"), "w") as f:
        json.dump({"type": "FeatureCollection",
                   "features": [_pt(5, 35, flooded="wet"), _pt(35, 5, flooded="dry")]}, f)
    with open(os.path.join(tmp, "bldg.geojson"), "w") as f:
        json.dump({"type": "FeatureCollection", "features": [
            _poly([[1, 1], [9, 1], [9, 9], [1, 9], [1, 1]]),
            _poly([[21, 1], [29, 1], [29, 9], [21, 9], [21, 1]])]}, f)
    out = os.path.join(tmp, "score.json")
    rc = cli.main(["boann", "score", os.path.join(tmp, "run.max"), "--ref", os.path.join(tmp, "ref.asc"),
                   "--points", os.path.join(tmp, "pts.geojson"),
                   "--buildings", os.path.join(tmp, "bldg.geojson"), "--json", out])
    assert rc == 0
    with open(out) as f:
        res = json.load(f)["results"]
    c = res["cells"]
    assert (c["tp"], c["fp"], c["fn"], c["tn"]) == (8, 0, 4, 4), c
    assert abs(c["csi"] - 8 / 12) < 1e-12 and abs(c["f1"] - 16 / 20) < 1e-12
    p = res["points"]
    assert (p["tp"], p["tn"]) == (1, 1), p
    b = res["buildings"]
    assert (b["tp"], b["fn"]) == (1, 1), b


def test_score_cli_stops_on_a_mask_that_misses_the_reference():
    """17.1.7: a --mask grid that lay somewhere else left no cell out, and the score was printed as
    if it had. One on the reference's cells still counts."""
    tmp = tempfile.mkdtemp(prefix="boann_score_mask_")
    p = lambda name: os.path.join(tmp, name)                     # noqa: E731
    wet = np.zeros((4, 4))
    wet[:, :2] = 0.5
    _write_asc(p("run.max"), wet, 0.0, 0.0, 10.0)
    _write_asc(p("ref.asc"), np.ones((4, 4)), 0.0, 0.0, 10.0)
    _write_asc(p("mask.asc"), 1.0 - 2.0 * wet, 0.0, 0.0, 10.0)     # the dry half left out
    _write_asc(p("away.asc"), 1.0 - 2.0 * wet, 500000.0, 0.0, 10.0)
    words = ["boann", "score", p("run.max"), "--ref", p("ref.asc"), "--json", p("s.json"), "--mask"]
    assert cli.main(words + [p("away.asc")]) == 1 and not os.path.exists(p("s.json"))
    _write_asc(p("edge.asc"), 1.0 - 2.0 * wet, 36.0, 0.0, 10.0)   # on the box, on no cell centre
    assert cli.main(words + [p("edge.asc")]) == 1 and not os.path.exists(p("s.json"))
    try:
        cli.main(["boann", "score", p("run.max"), "--points", p("none.geojson"), "--mask",
                  p("mask.asc")])
    except SystemExit as e:
        assert e.code == 2, e
    else:
        raise AssertionError("took --mask without --ref")
    assert cli.main(words + [p("mask.asc")]) == 0
    with open(p("s.json")) as f:
        assert json.load(f)["results"]["cells"]["csi"] == 1.0


def test_score_kappa_matches_hand_value():
    # 2 x 2 table from a textbook case: po 0.7, pe 0.5 -> kappa 0.4
    assert _close(sc.metrics(20, 5, 10, 15)["kappa"], 0.4)
    assert sc.metrics(0, 0, 0, 0)["kappa"] is None
    assert sc.metrics(0, 0, 0, 9)["kappa"] is None     # both all dry: chance agreement is 1


def test_score_marks_rmse_bias_and_dry():
    md = np.zeros((4, 4))
    md[:, :2] = 1.0
    md[0, 0] = 2.0
    model = sc.Grid(md, 0.0, 40.0, 10.0)
    feats = [({"type": "Point", "coordinates": [5, 35]}, {"depth_m": 1.5}),    # 2.0 vs 1.5
             ({"type": "Point", "coordinates": [15, 5]}, {"depth_m": 1.5}),    # 1.0 vs 1.5
             ({"type": "Point", "coordinates": [5, 5]}, {"depth_m": 1.0}),     # 1.0 vs 1.0
             ({"type": "Point", "coordinates": [35, 5]}, {"depth_m": 0.8}),    # model dry
             ({"type": "Point", "coordinates": [5, 25]}, {"depth_m": "?"}),    # no value
             ({"type": "Point", "coordinates": [95, 5]}, {"depth_m": 1.0})]    # off the grid
    m = sc.score_marks(model, feats, "depth_m")
    assert m["n"] == 3 and m["model_dry"] == 1, m
    assert m["left_out_unlabelled"] == 1 and m["left_out_off_grid"] == 1, m
    assert _close(m["mean_error"], 0.0) and _close(m["mae"], 1.0 / 3)
    assert _close(m["rmse"], math.sqrt(0.5 / 3))
    assert m["cc"] is not None and m["cc"] > 0.4
    lv = sc.score_marks(sc.Grid(md + 100.0, 0.0, 40.0, 10.0), feats[:4], "depth_m", levels=True)
    assert lv["model_dry"] == 0 and lv["n"] == 4, lv         # a level grid is never "dry" by depth
    assert "high-water marks (depth): 3 scored, 1 left dry" in sc.report_marks(m)
