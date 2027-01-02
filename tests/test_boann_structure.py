"""Boann face structures (DamSafety_Core/boann/hydro/structure.py + the structure faces in
kernels_acc9.metal, kernels_fv.metal and kernels_nit.metal, and the pump branch of the culvert
link; solver-additions research item 2, 2026-12-08):

the float64 reference laws (weir, Villemonte drowning, free / submerged gate, pump curve) give the
textbook values; a weir across a 2 m channel holds the upstream energy level the weir law gives
for the inflow, free and drowned, on ACC, NIT and FV1; a submerged gate does the same; a closed
gate passes nothing; a pump drains its pond to the off level and stops, mass exact; a road that
names a culvert reports one crossing whose total is the inflow; a lake below a crest stays at
rest; the engines that do not run structures refuse the file.

DG2 (Boann 14.9.0, kernels_dg2.metal): its weir passes the law at its own levels within 3 % and
holds FV1's upstream level within 1 cm free (5 cm drowned); a submerged gate passes the law and a
closed one nothing; a gate whose opening is a time series passes nothing while shut and the law
once open; a pump moves its water mass-exact to float32; still pools stay still; an empty
structure file writes the same files as none; its structure rules are FV1's byte for byte."""

import glob
import json
import os
import shutil
import tempfile
from types import SimpleNamespace as NS

import numpy as np

from boann.hydro import bc9
from boann.hydro import engine_acc9 as e9
from boann.hydro import engine_accq as eaq
from boann.hydro import engine_fv as ef
from boann.hydro import engine_fvq as efq
from boann.hydro import engine_nit as en
from boann.hydro import structure as stc
from boann.hydro.cases import read_asc
from boann.hydro.culvert_cases import _asc
from common import kernel_source, need_cpu_build

G = 9.80665


def _quiet(*_a, **_k):
    pass


RUN = {"acc": lambda p: e9.run_par(p, backend="cpu", log=_quiet),
       "fv1": lambda p: ef.run_par(p, backend="cpu", log=_quiet),
       "fv2": lambda p: ef.run_par(p, backend="cpu", log=_quiet, order=2),
       "fv2h": lambda p: ef.run_par(p, backend="cpu", log=_quiet, order=2, one_stage=True),
       "nit": lambda p: en.run_par(p, backend="cpu", log=_quiet),
       "dg2": lambda p: ef.run_par(p, backend="cpu", log=_quiet, order=3)}


def _channel(d, structs, q, z, dx=2.0, W=6.0, east="FREE", sim=1500.0, h0=None, extra=(),
             files=None):
    """A channel W wide, inflow q m2/s on the west edge, `east` on the east edge."""
    ny, nx = z.shape
    _asc(os.path.join(d, "dem.asc"), z, dx)
    _asc(os.path.join(d, "start.asc"), np.zeros_like(z) if h0 is None else h0, dx)
    bci = ["P {:g} {:g} QVAR inflow".format(0.5 * dx, W - (j + 0.5) * dx)
           for j in range(ny)] if q else []
    bci.append("E 0 {:g} {}".format(W, east))
    with open(os.path.join(d, "run.bci"), "w") as f:
        f.write("\n".join(bci) + "\n")
    with open(os.path.join(d, "run.bdy"), "w") as f:
        f.write("w\ninflow\n2 seconds\n{0:g} 0\n{0:g} 99999\n".format(q))
    for name, text in (files or {}).items():
        with open(os.path.join(d, name), "w") as f:
            f.write(text)
    with open(os.path.join(d, "st.geojson"), "w") as f:
        json.dump({"type": "FeatureCollection", "features": [
            {"type": "Feature", "properties": p,
             "geometry": {"type": "LineString", "coordinates": c}} for p, c in structs]}, f)
    lines = ["DEMfile dem.asc", "startfile start.asc", "bcifile run.bci", "bdyfile run.bdy",
             "sim_time {:g}".format(sim), "saveint {:g}".format(sim), "massint 60",
             "fpfric 0.03", "dirroot res", "resroot run"]
    if structs:
        lines.append("structurefile st.geojson")
    lines += list(extra)
    path = os.path.join(d, "run.par")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return path


def _eta(d, z):
    return read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1]) + z


def _xc(nx, dx=2.0):
    return (np.arange(nx) + 0.5) * dx


def test_boann_structure_reference_laws():
    """The float64 laws: free weir C H^1.5; Villemonte 1 at no tailwater, 0 at Hd = H and on its
    line past 0.95; a free gate below the sill weir follows the vena-contracta form; a submerged
    gate Cs a sqrt(2 g dH); the pump curve interpolates and holds its ends."""
    assert abs(stc.weir_q(1.0, 0.0) - stc.C_WEIR) < 1e-12
    assert abs(stc.villemonte(0.0, 1.5) - 1.0) < 1e-12
    assert stc.villemonte(1.0, 1.5) == 0.0
    f95 = stc.villemonte(0.95, 1.5)
    assert abs(stc.villemonte(0.975, 1.5) - 0.5 * f95) < 1e-9
    assert abs(stc.weir_q(1.0, 0.5) - stc.C_WEIR * (1 - 0.5 ** 1.5) ** 0.385) < 1e-12
    a, H = 0.3, 1.0
    free = 0.61 * a * np.sqrt(2 * G * H) / np.sqrt(1 + 0.61 * a / H)
    assert abs(stc.gate_q(H, -1.0, a) - free) < 1e-9
    sub = 0.61 * a * np.sqrt(2 * G * (H - 0.8))
    assert abs(stc.gate_q(H, 0.8, a) - sub) < 1e-9
    assert stc.gate_q(H, -1.0, 0.0) == 0.0
    assert abs(stc.gate_q(0.2, -1.0, a) - stc.weir_q(0.2, 0.0)) < 1e-12   # lip clear
    curve = np.array([[0.0, 0.6], [2.0, 0.4], [4.0, 0.0]])
    assert abs(stc.pump_q(curve, 1.0) - 0.5) < 1e-12
    assert stc.pump_q(curve, -1.0) == 0.6 and stc.pump_q(curve, 9.0) == 0.0


def _weir_case(engine, q, zdn, weir=True, up_level=False):
    """Upstream energy level over a 1 m weir crest and the weir law's flow at it (and the
    modelled upstream level, with up_level)."""
    d = tempfile.mkdtemp(prefix="stw_")
    try:
        dx, W, L = 2.0, 6.0 if engine != "nit" else 8.0, 160.0
        ny, nx = int(W / dx), int(L / dx)
        xc = _xc(nx)
        z = np.zeros((ny, nx))
        z[:, xc > 82] = zdn
        extra = ("subgrid 2",) if engine == "nit" else ()
        structs = [({"type": "weir", "name": "w1", "crest_z": 1.0},
                    [[81.0, -5.0], [81.0, W + 5.0]])] if weir else []
        par = _channel(d, structs, q, z, W=W, extra=extra)
        s = RUN[engine](par)
        e = _eta(d, z)
        up = e[:, (xc > 40) & (xc < 70)].mean()
        dn = e[:, (xc > 90) & (xc < 110)].mean()
        E = up + (q / up) ** 2 / (2 * G)
        law = stc.weir_q(E - 1.0, dn - 1.0)
        return (law, s, up) if up_level else (law, s)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_structure_weir_matches_law():
    """Steady flow over a weir across the channel: the law at the modelled upstream energy level
    gives back the inflow, free (2 m drop behind it) and drowned (tailwater 0.9 H), on ACC and NIT
    within 2 % and FV1 and FV2 within 3 %; mass exact on ACC and NIT."""
    need_cpu_build()
    for engine, tol in (("acc", 0.02), ("nit", 0.02), ("fv1", 0.03), ("fv2", 0.03), ("fv2h", 0.03)):
        for q, zdn in ((1.0, -2.0), (1.0, 0.0)):
            law, s = _weir_case(engine, q, zdn)
            assert abs(law - q) < tol * q, (engine, q, zdn, law)
            if engine not in ("fv1", "fv2", "fv2h"):
                assert abs(s["mass_error_m3"]) < 1e-6, (engine, s["mass_error_m3"])
            st = s["structures"][0]
            assert st["name"] == "w1" and st["faces"] >= 1 and abs(st["share"] - 1.0) < 1e-9


def test_boann_structure_gate_submerged_and_closed():
    """A submerged gate (sill 0, opening 0.3 m, tailwater held at 1.2 m) passes the submerged
    gate law at the modelled levels; a closed gate passes nothing (ACC, NIT, FV1, FV2 and DG2)."""
    need_cpu_build()
    for engine in ("acc", "nit", "fv1", "fv2", "fv2h", "dg2"):
        d = tempfile.mkdtemp(prefix="stg_")
        try:
            # W 10 m: NIT at subgrid 2 sloshes in a still 1.6 m pool 8 m wide even with no
            # structure (main 13.3.0 does the same), so the pool is held on 3 coarse rows
            dx, W, L, q, a = 2.0, 10.0, 160.0, 0.5, 0.3
            ny, nx = int(W / dx), int(L / dx)
            xc = _xc(nx)
            z = np.zeros((ny, nx))
            extra = ("subgrid 2",) if engine == "nit" else ()
            par = _channel(d, [({"type": "gate", "name": "g1", "sill": 0.0, "opening": a},
                                [[81.0, -5.0], [81.0, W + 5.0]])], q, z, W=W,
                           east="HFIX 1.2", extra=extra, sim=2400.0)
            RUN[engine](par)
            e = _eta(d, z)
            up = e[:, (xc > 40) & (xc < 70)].mean()
            dn = e[:, (xc > 84) & (xc < 96)].mean()
            E = up + (q / up) ** 2 / (2 * G)
            law = stc.gate_q(E, dn, a)
            assert abs(law - q) < 0.03 * q, (engine, up, dn, law)
        finally:
            shutil.rmtree(d, ignore_errors=True)
        d = tempfile.mkdtemp(prefix="stc_")
        try:
            dx, W, L = 2.0, 8.0, 120.0
            ny, nx = int(W / dx), int(L / dx)
            xc = _xc(nx)
            z = np.zeros((ny, nx))
            extra = ("subgrid 2",) if engine == "nit" else ()
            par = _channel(d, [({"type": "gate", "name": "g1", "sill": 0.0, "opening": 0.0},
                                [[61.0, -5.0], [61.0, W + 5.0]])], 0.2, z, W=W, extra=extra,
                           sim=900.0)
            RUN[engine](par)
            h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
            assert h[:, xc > 64].sum() < 1e-6, (engine, h[:, xc > 64].sum())
            assert h[:, xc < 58].mean() > 0.5
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_structure_pump_stops_at_off_level():
    """A pond walled off by a closed gate, a pump from it into the empty channel: it runs from the
    on level, stops near the off level (within a cell's draw), and the run's mass is exact
    (ACC, NIT; FV1 and FV2 within 0.5 m3)."""
    need_cpu_build()
    for engine in ("acc", "nit", "fv1", "fv2", "fv2h"):
        d = tempfile.mkdtemp(prefix="stp_")
        try:
            dx, W, L = 2.0, 8.0, 200.0
            ny, nx = int(W / dx), int(L / dx)
            xc = _xc(nx)
            z = np.zeros((ny, nx))
            h0 = np.zeros((ny, nx))
            h0[:, xc < 60] = 1.0
            extra = ("subgrid 2",) if engine == "nit" else ()
            par = _channel(d, [({"type": "gate", "name": "wall", "sill": 0.0, "opening": 0.0},
                                [[61.0, -5.0], [61.0, W + 5.0]]),
                               ({"type": "pump", "name": "p1", "on": 0.8, "off": 0.3,
                                 "curve": [[0, 0.6], [2, 0.4], [4, 0.0]]},
                                [[31.0, 3.0], [151.0, 3.0]])],
                           0.0, z, W=W, h0=h0, extra=extra, sim=3600.0)
            s = RUN[engine](par)
            pond = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])[:, xc < 60]
            assert 0.2 < pond.mean() < 0.4, (engine, pond.mean())
            tol = 0.5 if engine in ("fv1", "fv2", "fv2h") else 1e-6
            assert abs(s["mass_error_m3"]) < tol, (engine, s["mass_error_m3"])
            pk = [c for c in s["culverts"] if c["name"] == "p1"][0]
            assert pk["pump"] is True and abs(pk["peak_q_m3s"] - 0.6) < 0.05, (engine, pk)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_structure_road_culvert_crossing():
    """A road fill with a culvert under it: the road names the culvert, the run writes a crossing
    column, and culvert + overtopping carry the inflow once the pond is full (ACC, NIT, DG2)."""
    need_cpu_build()
    for engine in ("acc", "nit", "dg2"):
        d = tempfile.mkdtemp(prefix="str_")
        try:
            dx, W, L, q = 2.0, 8.0, 200.0, 1.0
            ny, nx = int(W / dx), int(L / dx)
            xc = _xc(nx)
            z = np.zeros((ny, nx))
            z[:, (xc > 96) & (xc < 106)] = 2.0
            cv = "c1 90 4 112 4 shape=box span=1.5 rise=1.0 inv_up=0 inv_dn=0 barrels=1\n"
            extra = ("culvertfile c.culvert",) + (("subgrid 2",) if engine == "nit" else ())
            par = _channel(d, [({"type": "road", "name": "rd", "crest_z": 2.0, "culvert": "c1"},
                                [[101.0, -5.0], [101.0, W + 5.0]])], q, z, W=W, extra=extra,
                           files={"c.culvert": cv}, sim=3600.0)
            s = RUN[engine](par)
            rows = open(os.path.join(d, "res", "run.structure")).read().split("\n")
            head = rows[0].split()
            assert head[-1] == "rd_crossing_Q", head
            last = [float(v) for v in rows[-2].split()]
            assert abs(last[-1] - q * W) < 0.05 * q * W, (engine, last)
            assert last[head.index("rd_Q")] > 0.1, (engine, last)       # the road overtops
            assert s["structures"][0]["culvert"] == "c1"
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_structure_two_on_one_face_lose_none_silently():
    """18.0.0: of two structures on one cell face the later in the file had it, and the other could be
    gone with no word. A gate inside a crest line keeps its face in either order, a low weir after the
    line keeps its own with a warning, and a structure left with no face stops, as two gates on one do."""
    crest = ("crest", "weir", [(50, 0), (50, 100)], {"crest_z": 5.0})
    gate = ("gate", "gate", [(50, 40), (50, 60)], {"sill": 2.0, "opening": 1.0, "width": 15.0})
    low = ("low", "weir", [(50, 40), (50, 60)], {"crest_z": 3.0})

    def place(*feats):
        return stc.place([stc.Structure(n, k, xy, None, p) for n, k, xy, p in feats],
                         bc9.Grid(10, 10, 10.0), np.zeros((10, 10)))

    def stops(*feats):
        try:
            place(*feats)
        except stc.StructureError as e:
            assert all(f[0] in str(e) for f in feats), str(e)
            return
        raise AssertionError("ran: {}".format([f[0] for f in feats]))

    for order in ((crest, gate), (gate, crest)):
        p = place(*order)
        held = {s.name: (n, w) for s, n, w in zip(p.rows, p.nfaces, p.share)}
        assert held == {"crest": (8, 1.0), "gate": (2, 0.75)} and not p.warnings, (held, p.warnings)
        assert sorted(v for v, r in p.faces.values() if p.rows[r].name == "gate") == [2.0, 2.0]
    # the faces a gate takes from a slanted line leave the line's share of each face as it was
    slant = ("slant", "weir", [(0, 0), (100, 100)], {"crest_z": 5.0})
    assert place(slant, ("g", "gate", [(40, 40), (60, 60)], gate[3])).share[0] == place(slant).share[0]
    p = place(crest, low)
    assert p.nfaces == [8, 2] and len(p.warnings) == 1 and "low" in p.warnings[0], p.warnings
    stops(low, crest)
    stops(gate, ("gate2",) + gate[1:])
    stops(("short", "weir") + low[2:], gate)
    # each pair counts the faces the later line really holds, not those a gate has since
    p = place(crest, low, ("gate", "gate", [(50, 40), (50, 50)], gate[3]))
    assert p.nfaces == [8, 1, 1] and "on 1 cell face" in p.warnings[0] and "y 55" in p.warnings[0], p.warnings
    # two roads of one height on the same coarse faces: one flood, whichever has them
    p = place(crest, ("other", "weir", [(52, 0), (52, 100)], {"crest_z": 5.1}))
    assert p.nfaces == [0, 10] and "crest has no face left" in p.warnings[0], p.warnings


def test_boann_structure_opening_beside_a_slanted_crest_is_told():
    """18.0.0: each line is snapped from its own ends, so a gate drawn on a crest line 1.7 degrees off the grid
    stood one cell beside it and passed nothing, with no word."""
    def place(*feats):
        return stc.place([stc.Structure(n, k, xy, None, p) for n, k, xy, p in feats],
                         bc9.Grid(20, 20, 5.0), np.zeros((20, 20)))

    def at(y):
        return 50.0 + 0.03 * (100.0 - y), float(y)

    def gate(ya, yb):
        return "gate", "gate", [at(ya), at(yb)], {"sill": 0.0, "opening": 1.0}

    def crest(*ys):
        return "crest", "weir", [at(y) for y in ys], {"crest_z": 3.0}

    for order in ((crest(100, 0), gate(50, 30)), (gate(50, 30), crest(100, 0))):
        try:
            place(*order)
        except stc.StructureError as e:
            assert "4 of its 4" in str(e) and "crest" in str(e), e
        else:
            raise AssertionError("a gate wholly beside its crest ran")
    w = place(crest(100, 0), gate(55, 35)).warnings
    assert len(w) == 1 and "gate" in w[0] and "3 of its 4" in w[0], w
    w = place(crest(100, 0), ("low", "weir") + gate(50, 30)[2:3] + ({"crest_z": 0.5},)).warnings
    assert len(w) == 1 and "low" in w[0] and "4 of its 4" in w[0], w
    # the cure the message gives: the crest has a vertex at each end of the gate
    p = place(crest(100, 50, 30, 0), gate(50, 30))
    line = place(crest(100, 50, 30, 0)).faces
    assert p.nfaces[1] == 4 and set(p.faces) == set(line) and not p.warnings, (p.nfaces, p.warnings)
    # sub-grid FV places them again on its coarse grid, and only those faces count
    stc.place([stc.Structure(n, k, xy, None, p) for n, k, xy, p in (crest(100, 0), gate(50, 30))],
              bc9.Grid(20, 20, 5.0), np.zeros((20, 20)), check=False)
    # a higher part of a line, and a gate between the ends of two crests, hold no water by mistake
    assert not place(crest(100, 0), ("high", "weir") + gate(50, 30)[2:3] + ({"crest_z": 4.0},)).warnings
    assert not place(crest(100, 50), gate(50, 30), ("south",) + crest(30, 0)[1:]).warnings


def test_boann_structure_reported_flow_is_what_crossed_a_slanted_line():
    """18.0.0: a line north-west to south-east reported no flow, one that turns back a part of it: the
    faces' east and south flows were added as they are. The flow reported over the run is now the water
    found on the other side of the line (ACC, FV1), and along the grid it is positive east and south."""
    need_cpu_build()
    n, dx = 20, 5.0
    j, i = np.indices((n, n))
    bay = (i >= 6) & (i < 14) & (j < 14)
    for engine in ("acc", "fv1"):
        for line, pool in (([[50, 0], [50, 100]], i < 10), ([[0, 50], [100, 50]], j < 10),
                           ([[0, 100], [100, 0]], i <= j),
                           ([[30, 100], [30, 30], [70, 30], [70, 100]], bay)):
            d = tempfile.mkdtemp(prefix="stf_")
            try:
                par = _channel(d, [({"type": "weir", "name": "w", "crest_z": 1.0}, line)], 0.0,
                               np.zeros((n, n)), dx=dx, W=n * dx, east="CLOSED", sim=20.0,
                               h0=np.where(pool, 1.5, 0.0), extra=("massint 0.05",))
                peak = RUN[engine](par)["structures"][0]["peak_q_m3s"]
                t, q = np.loadtxt(os.path.join(d, "res", "run.structure"), skiprows=1).T
                said = float(np.sum(q * np.diff(t, prepend=0.0)))      # a row has its last step's flow
                went = float(_eta(d, np.zeros((n, n)))[~pool].sum()) * dx * dx
                assert went > 300.0 and abs(said - went) < 0.02 * went, (engine, line, said, went)
                assert abs(peak - np.abs(q).max()) < 1e-3, (engine, line, peak)
            finally:
                shutil.rmtree(d, ignore_errors=True)


def test_boann_structure_crossing_adds_up_whichever_way_the_stream_runs():
    """18.0.0: with a stream to the west or north the road's flow is negative and the culvert's positive, and
    the crossing's total was the one less the other. Near a bend the stretch the culvert crosses counts."""
    grid, d = bc9.Grid(10, 10, 10.0), tempfile.mkdtemp(prefix="stw_")
    try:
        for line in ([(50, 0), (50, 100)], [(0, 50), (100, 50)], [(0, 100), (100, 0)], [(0, 0), (100, 100)]):
            p = stc.place([stc.Structure("rd", "road", line, None, {"crest_z": 1.0, "culvert": "c"})], grid,
                          np.zeros((10, 10)))
            u, v = np.diff(np.asarray(line, float), axis=0)[0] / 10.0
            for way in (1.0, -1.0):
                # 1 m2/s over the road the way the culvert runs: to the left of the line as drawn, or back
                a, b = (50.0 + way * v, 50.0 - way * u), (50.0 - way * v, 50.0 + way * u)
                over = stc.face_flows(p, np.full((10, 11), way * np.sign(-v)),
                                      np.full((11, 10), way * np.sign(-u)), 10.0)
                assert abs(over[0]) == 10.0 * len(p.faces), (line, way, over)
                stc.write_series(os.path.join(d, "r"), p, [[0.0, over, [2.0]]], ["c"],
                                 [NS(c=NS(name="c", up=a, dn=b))])
                with open(os.path.join(d, "r.structure")) as f:
                    said = float(f.read().split()[-1])
                assert said == abs(over[0]) + 2.0, (line, way, over, said)
        # under the first stretch 2 m from its end; the culvert's middle is nearer the second
        p = stc.place([stc.Structure("rd", "road", [(50, 0), (50, 50), (100, 50)], None,
                                     {"crest_z": 1.0, "culvert": "c"})], grid, np.zeros((10, 10)))
        stc.write_series(os.path.join(d, "r"), p, [[0.0, [50.0], [2.0]]], ["c"],
                         [NS(c=NS(name="c", up=(40.0, 48.0), dn=(80.0, 48.0)))])
        with open(os.path.join(d, "r.structure")) as f:
            assert float(f.read().split()[-1]) == 52.0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_structure_lake_at_rest():
    """Still water over a weir crest stays still (no flux between equal levels), and water below
    the crest stays behind it (ACC, NIT, FV1, FV2 and DG2)."""
    need_cpu_build()
    for engine in ("acc", "nit", "fv1", "fv2", "fv2h", "dg2"):
        d = tempfile.mkdtemp(prefix="str_")
        try:
            dx, W, L = 2.0, 8.0, 80.0
            ny, nx = int(W / dx), int(L / dx)
            xc = _xc(nx)
            z = np.zeros((ny, nx))
            h0 = np.full((ny, nx), 1.5)
            extra = ("subgrid 2",) if engine == "nit" else ()
            par = _channel(d, [({"type": "weir", "name": "w", "crest_z": 1.0},
                                [[41.0, -5.0], [41.0, W + 5.0]])], 0.0, z, W=W, h0=h0,
                           east="", extra=extra, sim=300.0)
            with open(os.path.join(d, "run.bci"), "w") as f:
                f.write("\n")
            RUN[engine](par)
            e = _eta(d, z)
            assert np.abs(e - 1.5).max() < 1e-5, (engine, np.abs(e - 1.5).max())
            h0 = np.zeros((ny, nx))
            h0[:, xc < 40] = 0.8
            _asc(os.path.join(d, "start.asc"), h0, dx)
            shutil.rmtree(os.path.join(d, "res"), ignore_errors=True)
            RUN[engine](par)
            h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
            assert h[:, xc > 42].sum() < 1e-9, (engine, h[:, xc > 42].sum())
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_structure_reader_errors_and_refusals():
    """Bad files say what is wrong; a road naming a missing culvert stops; the engines that do not
    run structures (quadtree FV1 and ACC) refuse the file."""
    d = tempfile.mkdtemp(prefix="stx_")
    try:
        bad = [({"type": "sluice", "name": "x"}, [[0, 0], [1, 0]]),
               ({"type": "gate", "name": "x"}, [[0, 0], [1, 0]]),
               ({"type": "pump", "name": "x", "on": 1.0, "off": 2.0, "q": 1}, [[0, 0], [1, 0]]),
               ({"type": "pump", "name": "x", "on": 1.0, "curve": [[1, 1], [0, 1]]},
                [[0, 0], [1, 0]])]
        for props, coords in bad:
            path = os.path.join(d, "bad.geojson")
            with open(path, "w") as f:
                json.dump({"type": "FeatureCollection", "features": [
                    {"type": "Feature", "properties": props,
                     "geometry": {"type": "LineString", "coordinates": coords}}]}, f)
            try:
                stc.read_structures(path)
                raise AssertionError("read {}".format(props))
            except stc.StructureError:
                pass
        need_cpu_build()
        ny, nx = 4, 40
        z = np.zeros((ny, nx))
        par = _channel(d, [({"type": "road", "name": "rd", "crest_z": 1.0, "culvert": "nope"},
                            [[41.0, -5.0], [41.0, 13.0]])], 0.5, z, W=8.0, sim=60.0)
        try:
            e9.run_par(par, backend="cpu", log=_quiet)
        except Exception as e:  # noqa: BLE001
            assert "culvert" in str(e), str(e)
        else:
            raise AssertionError("ran a road naming a missing culvert")
        par = _channel(d, [({"type": "weir", "name": "w", "crest_z": 1.0},
                            [[41.0, -5.0], [41.0, 13.0]])], 0.5, z, W=8.0, sim=60.0)
        for name, run in (("fvq", lambda p: efq.run_par(p, backend="cpu", log=_quiet)),
                          ("accq", lambda p: eaq.run_par(p, backend="cpu", log=_quiet))):
            try:
                run(par)
            except Exception as e:  # noqa: BLE001 - EngineError from each engine's own module
                assert "structurefile" in str(e), (name, str(e))
            else:
                raise AssertionError("{} ran a structure deck".format(name))
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_structure_dg2_weir_matches_law_and_fv1():
    """DG2's weir, free (2 m drop behind it) and drowned: the law at its modelled upstream energy
    level gives back the inflow within 3 % and within 2 % of FV1's, its upstream level is FV1's
    within 1 cm free and 5 cm on the higher tailwater (the rule is the same; DG2's jet runs further
    down the channel, so its tailwater next to the weir stands 15 cm lower than FV1's and drowns
    the weir less), and its mass error on this deck is the one it has with no weir (DG2's own
    float32 booking at the FREE edge, not the structure's)."""
    need_cpu_build()
    for q, zdn, tol in ((1.0, -2.0, 0.01), (1.0, 0.0, 0.05)):
        law, s, up = _weir_case("dg2", q, zdn, up_level=True)
        law1, _s1, up1 = _weir_case("fv1", q, zdn, up_level=True)
        assert abs(law - q) < 0.03 * q, (q, zdn, law)
        assert abs(up - up1) < tol, (q, zdn, up, up1)
        assert abs(law - law1) < 0.02 * q, (q, zdn, law, law1)
        st = s["structures"][0]
        assert st["name"] == "w1" and st["faces"] >= 1 and abs(st["share"] - 1.0) < 1e-9
        _l0, s0 = _weir_case("dg2", q, zdn, weir=False)
        assert abs(s["mass_error_m3"] - s0["mass_error_m3"]) < 0.5, (
            s["mass_error_m3"], s0["mass_error_m3"])


def test_boann_structure_dg2_gate_opening_series():
    """A gate whose opening is a time series (shut to 900 s, then 0.3 m) on DG2 and FV1: no water
    passes while it is shut, then the free gate law at the modelled levels carries the inflow."""
    need_cpu_build()
    for engine in ("fv1", "dg2"):
        d = tempfile.mkdtemp(prefix="sts_")
        try:
            dx, W, L, q, a = 2.0, 8.0, 120.0, 0.2, 0.3
            ny, nx = int(W / dx), int(L / dx)
            xc = _xc(nx)
            z = np.zeros((ny, nx))
            op = [[0.0, 0.0], [0.25, 0.0], [0.2503, a]]
            par = _channel(d, [({"type": "gate", "name": "g1", "sill": 0.0, "opening": op},
                                [[61.0, -5.0], [61.0, W + 5.0]])], q, z, W=W, sim=3000.0)
            RUN[engine](par)
            rows = open(os.path.join(d, "res", "run.structure")).read().split("\n")
            k = rows[0].split().index("g1_Q")
            vals = [[float(v) for v in r.split()] for r in rows[1:] if r.strip()]
            shut = [v[k] for v in vals if v[0] <= 900.0]
            assert len(shut) >= 10 and max(abs(x) for x in shut) == 0.0, (engine, shut)
            h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
            e = h + z
            up = e[:, (xc > 20) & (xc < 50)].mean()
            dn = e[:, (xc > 66) & (xc < 90)].mean()
            E = up + (q / up) ** 2 / (2 * G)
            law = stc.gate_q(E, dn, a)
            assert abs(law - q) < 0.05 * q, (engine, up, dn, law)
            assert abs(vals[-1][k] - q * W) < 0.05 * q * W, (engine, vals[-1])
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_structure_sudden_gate_acts_at_its_knot():
    """15.0.0: ACC and NIT end their full step where a gate opens or shuts at once. A gate open for 3 s
    passes about what the free gate law says, and nothing once it is shut again. The faces, held for
    a full step, let 7 s of flow through a shut gate, and missed a 3 s opening or doubled it. Nor does
    a snapshot a rounding before the gate's time (3 x 33.3 s is 99.89999999999999 s) hide it from them:
    NIT let 1.8 s of flow through a gate shut at 99.9 s. Nor does another gate's time a rounding before
    it: NIT took the second of two such gates as done, and let 6.8 s of flow through it."""
    need_cpu_build()
    dx, L, a, h0 = 30.0, 1200.0, 0.5, 3.0
    xc = _xc(int(L / dx), dx)
    for engine in ("acc", "nit"):
        for wide, shut, save, other in (
                (3.0, 103.0, 300.0, None), (30.0, 130.0, 300.0, None), (30.0, 99.9, 33.3, None),
                (3.0, 99.9, 33.3, None), (30.0, 99.9, 99.9, None), (30.0, 100.1, 7.7, None),
                (30.0, 99.9, 300.0, 3 * 33.3), (30.0, 3 * 33.3, 300.0, 99.9)):
            start = shut - wide
            W = 120.0 if other is None else 240.0          # two of NIT's coarse cells, one a gate
            z = np.zeros((int(W / dx), xc.size))
            assert save == 300.0 or abs(round(shut / save) * save - shut) < 1e-9
            d = tempfile.mkdtemp(prefix="sts_")
            try:
                gates = []
                for name, off, y0, y1 in (("g1", shut, -5.0, W + 5.0),) if other is None else (
                        ("g1", shut, -5.0, 0.5 * W), ("g2", other, 0.5 * W, W + 5.0)):
                    op = [[0.0, 0.0], [start, 0.0], [start, a], [off, a], [off, 0.0]]
                    gates.append(({"type": "gate", "name": name, "sill": 0.0,
                                   "opening": [[t / 3600.0, v] for t, v in op]}, [[600.0, y0], [600.0, y1]]))
                par = _channel(d, gates, 0.0, z, dx=dx, W=W, sim=300.0,
                               h0=np.where(xc < 600.0, h0, 0.0) * np.ones_like(z),
                               extra=("massint 1", "initial_tstep 10",
                                      "saveint {:g}".format(save)))
                RUN[engine](par)
                with open(os.path.join(d, "res", "run.structure"), encoding="utf-8") as f:
                    head = f.readline().split()
                    k = [head.index(g[0]["name"] + "_Q") for g in gates]
                    r = np.loadtxt(f)
                after = r[r[:, 0] > shut + 0.01][:, k]
                assert len(after) > 10 and not after.any(), (engine, wide, shut, save, other, after)
                h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
                got = h[:, xc > 600.0].sum() * dx * dx
                law = stc.gate_q(h0, 0.0, a) * W * wide
                assert 0.8 * law < got < 1.1 * law, (engine, wide, shut, save, other, got, law)
            finally:
                shutil.rmtree(d, ignore_errors=True)


def test_boann_structure_sudden_times_are_the_fast_knots():
    """A gate is sudden where it moves over a tenth of its largest opening within 10 s of a knot; a slow
    ramp and a constant opening have no such knot."""

    def times(*knots):
        op = NS(ts=np.array([t for t, _v in knots], float), vs=np.array([v for _t, v in knots], float))
        return sorted(float(t) for t in stc.sudden_times(NS(rows=[NS(opening=op)])))
    assert times((0, 0), (100, 0), (100, 1), (500, 1)) == [100.0]
    assert times((0, 0), (100, 0), (103, 1), (500, 1)) == [100.0, 103.0]
    assert times((0, 0), (100, 0), (1100, 1), (2000, 1)) == []
    assert times((0, 1), (2000, 1)) == []
    assert len(stc.sudden_times(NS(rows=[NS(opening=0.5), NS()]))) == 0
    assert len(stc.sudden_times(None)) == 0


def test_boann_structure_dg2_pump_moves_exact_volume():
    """On DG2, a pond walled off by a closed gate and a pump from it into the closed channel: the
    pump runs from its on level, stops near its off level, and the water it takes from the pond is
    the water in the channel, mass exact to float32 (the rate is planned once a step and held
    through both SSP-RK2 stages)."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="stq_")
    try:
        dx, W, L = 2.0, 8.0, 200.0
        ny, nx = int(W / dx), int(L / dx)
        xc = _xc(nx)
        z = np.zeros((ny, nx))
        h0 = np.zeros((ny, nx))
        h0[:, xc < 60] = 1.0
        par = _channel(d, [({"type": "gate", "name": "wall", "sill": 0.0, "opening": 0.0},
                            [[61.0, -5.0], [61.0, W + 5.0]]),
                           ({"type": "pump", "name": "p1", "on": 0.8, "off": 0.3,
                             "curve": [[0, 0.6], [2, 0.4], [4, 0.0]]},
                            [[31.0, 3.0], [151.0, 3.0]])], 0.0, z, W=W, h0=h0, sim=3600.0)
        with open(os.path.join(d, "run.bci"), "w") as f:
            f.write("\n")
        s = RUN["dg2"](par)
        h = read_asc(sorted(glob.glob(os.path.join(d, "res", "run-*.wd")))[-1])
        pond = h[:, xc < 60]
        assert 0.2 < pond.mean() < 0.4, pond.mean()
        taken = (h0.sum() - pond.sum()) * dx * dx
        moved = h[:, xc > 60].sum() * dx * dx
        assert taken > 250.0, taken
        assert abs(taken - moved) < 1e-3, (taken, moved)
        assert abs(s["mass_error_m3"]) < 1e-3, s["mass_error_m3"]
        pk = [c for c in s["culverts"] if c["name"] == "p1"][0]
        assert pk["pump"] is True and abs(pk["peak_q_m3s"] - 0.6) < 0.05, pk
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_structure_dg2_empty_file_is_byte_identical():
    """An empty structure file on DG2 (and FV1) writes the same result files as no file."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="ste_")
    try:
        for engine in ("fv1", "dg2"):
            out = []
            for with_file in (False, True):
                f = os.path.join(d, engine + str(int(with_file)))
                os.makedirs(f)
                z = np.zeros((3, 40))
                z[:, _xc(40) > 42] = -1.0
                par = _channel(f, [], 1.0, z, W=6.0, sim=300.0)
                if with_file:
                    with open(os.path.join(f, "st.geojson"), "w") as fh:
                        json.dump({"type": "FeatureCollection", "features": []}, fh)
                    with open(par, "a") as fh:
                        fh.write("structurefile st.geojson\n")
                RUN[engine](par)
                out.append({os.path.basename(p): open(p, "rb").read() for p in
                            glob.glob(os.path.join(f, "res", "*")) if not p.endswith(".json")})
            assert out[0].keys() == out[1].keys(), (engine, out[0].keys(), out[1].keys())
            for k in out[0]:
                assert out[0][k] == out[1][k], (engine, k)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_structure_dg2_rules_are_fv1s_byte_for_byte():
    """kernels_dg2.metal carries copies of kernels_fv.metal's structure rules (MF_SBLK to the end
    of mf_structure) and pump (mf_pump): each kernel file is compiled alone, so they cannot share
    one. The copies must stay byte-identical, so a change to one is a change to both."""
    def block(t, start, fn):
        a = t.index(start)
        return t[a:t.index("\n}\n", t.index(fn)) + 3]

    fv, dg = kernel_source("kernels_fv.metal"), kernel_source("kernels_dg2.metal")
    rules = [("#define MF_SBLK 8u", "inline BF mf_structure("),
             ("inline float mf_pump(", "inline float mf_pump(")]
    for start, fn in rules:
        a, b = block(fv, start, fn), block(dg, start, fn)
        assert len(a) > 500 and a == b, start


def test_boann_structure_fv2_laws_are_fv1s_byte_for_byte():
    """kernels_fv2.metal (Boann 14.10.0) carries a copy of kernels_fv.metal's structure laws
    (MF_SBLK to the end of mf_structure): each kernel file compiles alone, so the copies must stay
    byte-identical."""
    def block(name):
        t = kernel_source(name)
        a = t.index("#define MF_SBLK 8u")
        return t[a:t.index("\n}\n", t.index("inline BF mf_structure(")) + 3]
    fv, f2 = block("kernels_fv.metal"), block("kernels_fv2.metal")
    assert len(fv) > 3000 and fv == f2
