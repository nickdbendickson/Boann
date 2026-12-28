"""What a restart file must notice and keep (boann/hydro/restart.py, tracker.py, outputs.py), on the
CPU build:

- the .structure and .culvert rows from before the restart, with gauges, points, flow lines, losses
  and the NetCDF, bit for bit on ACC, FV1, FV2, DG2 and NIT;
- a changed input file stops the resume by name, a case folder that moved (.par or TOML) does not;
- DG2's --no-limiter, a missing member, another run's NetCDF frames stop it too;
- products first asked for on a resume come with a warning in run.json, and a resumed run samples
  no t = 0 state;
- a failed first sample leaves no NetCDF, a failed checkpoint no half file;
- the deck's restartfile, and the files a reservoir case names."""
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import cli, deckwords, outputs, restart, tomldeck, tracker
from boann.hydro.cases import valley_deck
from common import need_cpu_build
from test_boann_restart import _compare, _frames

SOLVERS = ("acc", "fv", "fv2", "fv2h", "dg2", "nit")
NY, NX = 24, 36


def _deck(folder, solver="acc", extra=(), **kw):
    """The small valley with rain and run-on losses, a culvert under a road, a gauge, a point and a
    flow line."""
    ex = ["sampleint 60", "ncint 100", "pointfile pts.csv", "flowlines fl.txt", "crs EPSG:26914",
          "culvertfile c.culvert", "structurefile st.geojson", "rainfall run.rain",
          "losses greenampt", "ga_ks 3.4", "ga_psi 88.9", "ga_dtheta 0.3", "lossint 90", "runon"]
    if solver == "nit":
        ex.append("subgrid 2")
    par = valley_deck(folder, ny=NY, nx=NX, sim_s=2400.0, saveint=900, extra=ex + list(extra), **kw)
    road = {"type": "Feature",
            "properties": {"type": "road", "name": "rd", "crest_z": 303.0, "culvert": "c1"},
            "geometry": {"type": "LineString",
                         "coordinates": [[500360, 5200100], [500360, 5200380]]}}
    for name, text in (("pts.csv", "mid 500310 5200210\n"),
                       ("fl.txt", "L1 500400 5200000 500400 5200480\n"),
                       ("run.rain", "rain\n3 hours\n30 0\n30 0.4\n0 2\n"),
                       ("c.culvert", "c1 500330 5200210 500390 5200210 shape=box span=3 rise=2 "
                                     "inv_up=301.9 inv_dn=301.7 barrels=2\n"),
                       ("st.geojson", json.dumps({"type": "FeatureCollection",
                                                  "features": [road]}))):
        with open(os.path.join(folder, name), "w") as f:
            f.write(text)
    return par


def _run(par, solver="acc", products="all", **kw):
    return cli.run(par, solver=solver, backend="cpu", quiet=True, products=products, **kw)


def _stopped(par, solver="acc", after=1, **kw):
    """Cancel a run right after its restart file number `after`; returns that file."""
    save, path = restart.Checkpoints.save, []

    def stop(self, *a, **k):
        save(self, *a, **k)
        path[:] = [self.path]
        if self.written == after:
            raise KeyboardInterrupt
    restart.Checkpoints.save = stop
    try:
        _run(par, solver, **kw)
    except KeyboardInterrupt:
        return path[0]
    finally:
        restart.Checkpoints.save = save
    raise AssertionError("{}: the run was not cancelled".format(solver))


def _refused(par, solver, *words, **kw):
    try:
        _run(par, solver, **kw)
    except cli.CliError as e:
        assert all(w in str(e) for w in words), (words, str(e))
        return
    raise AssertionError("{}: ran, not refused for {}".format(solver, words))


def _res(par, name=""):
    return os.path.join(os.path.dirname(par), "results", name)


def _json(par):
    with open(_res(par, "run_run.json"), encoding="utf-8") as f:
        return json.load(f)


def _logs(par):
    out = {}
    for n in os.listdir(_res(par)):
        with open(_res(par, n), "rb") as f:
            out[n] = f.read()
    return out


def _tmp(test):
    def wrapped():
        need_cpu_build()
        tmp = tempfile.mkdtemp(prefix="boann_restart_more_")
        try:
            test(tmp)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    wrapped.__doc__ = test.__doc__
    return wrapped


@_tmp
def test_boann_restart_keeps_the_structure_and_culvert_rows(tmp):
    """Every result file, and the structures' peaks, of a run resumed late in the flood are the
    uninterrupted run's (the .structure and .culvert rows began at the restart before)."""
    for s in SOLVERS:
        a, b = (_deck(os.path.join(tmp, s, k), s, ex, peak_cms=60.0)
                for k, ex in (("A", ()), ("B", ["restartint 1000"])))
        sa = _run(a, s)
        ck = _stopped(b, s, 2)
        sb = _run(b, s, restart_from=ck)
        assert not _compare(_res(a), _res(b)), (s, _compare(_res(a), _res(b)))
        assert sa["structures"] == sb["structures"] and sa["culverts"] == sb["culverts"], s
        assert max(r["peak_q_m3s"] for r in sa["culverts"]) > 0.0, s
        assert len(np.loadtxt(_res(b, "run.structure"), skiprows=1)) == 8, s
        assert not [w for w in _json(b)["warnings"] if "resumed" in w], s


@_tmp
def test_boann_restart_refuses_changed_input_files(tmp):
    """A resume names the input file that is not the one the first run read, and touches no
    result; with the file back it runs."""
    for s in ("acc", "fv", "nit"):
        b = _deck(os.path.join(tmp, s), s, ["restartint 1000"])
        base = os.path.dirname(b)
        ck = _stopped(b, s)
        for key, name in (("demfile", "run.dem.asc"), ("manningfile", "run.n.asc"),
                          ("startfile", "run.start"), ("bdyfile", "run.bdy"),
                          ("bcifile", "run.bci"), ("gaugefile", "run.gauge"),
                          ("rainfall", "run.rain"), ("pointfile", "pts.csv"),
                          ("flowlines", "fl.txt"), ("culvertfile", "c.culvert"),
                          ("structurefile", "st.geojson")):
            p = os.path.join(base, name)
            with open(p, "rb") as f:
                was = f.read()
            with open(p, "ab") as f:
                f.write(b" \n")
            logs = _logs(b)
            _refused(b, s, "input files", key, name, "has changed", restart_from=ck)
            assert _logs(b) == logs, (s, name)
            with open(p, "wb") as f:
                f.write(was)
        _run(b, s, restart_from=ck)


def test_boann_input_file_keys_are_complete():
    """Every deck word that names an input file is in outputs.INPUT_KEYS, which run.json lists and
    a resume compares."""
    want = {w for w in deckwords.READ if w.endswith("file")}
    want |= {w.lower() for w in tomldeck.PATHS.values()} - {"qt_blockmap"}      # an output
    want |= {"crs"}
    assert set(outputs.INPUT_KEYS) == want, set(outputs.INPUT_KEYS) ^ want


def test_boann_input_files_include_those_named_inside_others():
    """The breach file's pool mask, the reservoir file's tables and the DEM's .prj."""
    tmp = tempfile.mkdtemp(prefix="boann_inputs_")
    try:
        os.mkdir(os.path.join(tmp, "in"))
        files = {"d.asc": "x", "d.prj": "p", "in/b.json": json.dumps({"pool_mask": "m.asc"}),
                 "in/m.asc": "m", "in/a.csv": "a", "in/q.csv": "q",
                 "in/r.json": json.dumps({"area": "a.csv", "inflow": "q.csv", "storage": [[0, 1]],
                                          "tailwater": "grid"}),
                 "run.par": "DEMfile d.asc\n"}
        for name, text in files.items():
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        par = {"demfile": "d.asc", "breachfile": "in/b.json", "reservoirfile": "in/r.json"}
        got = {e["key"]: os.path.relpath(e["path"], tmp).replace(os.sep, "/")
               for e in outputs.input_files(os.path.join(tmp, "run.par"), par)}
        assert got == {"case": "run.par", "demfile": "d.asc", "prj": "d.prj",
                       "breachfile": "in/b.json", "breachfile pool_mask": "in/m.asc",
                       "reservoirfile": "in/r.json", "reservoirfile area": "in/a.csv",
                       "reservoirfile inflow": "in/q.csv"}, got
        got = outputs.input_files(os.path.join(tmp, "run.par"), dict(par, crs="EPSG:26914"))
        assert "prj" not in [e["key"] for e in got]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


@_tmp
def test_boann_restart_resumes_a_moved_case(tmp):
    """The case folder renamed between the sessions: a .par and a TOML case (whose .par names its
    files by their full paths) resume to the uninterrupted run's files."""
    toml = ('[domain]\ndem = "run.dem.asc"\nroughness_file = "run.n.asc"\nstart = "run.start"\n'
            'crs = "EPSG:26914"\n[time]\nsim_time = 2400.0\nmassint = 300.0\n'
            '[sources]\nbci = "run.bci"\nbdy = "run.bdy"\ngauges = "run.gauge"\n'
            '[output]\noutputs = "all"\npointfile = "pts.csv"\nrestartint = 1000.0\n')
    for kind in ("par", "toml"):
        a, b = (_deck(os.path.join(tmp, kind, k), extra=["restartint 1000"]) for k in "AB")
        if kind == "toml":
            a, b = (os.path.join(os.path.dirname(p), "case.toml") for p in (a, b))
            for p in (a, b):
                with open(p, "w") as f:
                    f.write(toml)
        _run(a, products="all")
        _stopped(b)
        moved = os.path.join(tmp, kind, "C")
        os.rename(os.path.dirname(b), moved)
        c = os.path.join(moved, os.path.basename(b))
        _run(c, restart_from=_res(c, "run.restart.npz"))
        diff = [n for n in _compare(_res(a), _res(c)) if n != "run.par"]
        assert not diff, (kind, diff)


@_tmp
def test_boann_restart_refuses_another_dg2_limiter(tmp):
    b = _deck(os.path.join(tmp, "B"), "dg2", ["restartint 1000"])
    ck = _stopped(b, "dg2", limiter=False)
    _refused(b, "dg2", "slope limiter off (--no-limiter)", restart_from=ck)
    _run(b, "dg2", restart_from=ck, limiter=False)


@_tmp
def test_boann_restart_refuses_a_file_with_a_missing_member(tmp):
    """One flipped bit in the zip directory hides a member under another name: refused, naming it."""
    for s, names in (("acc", ("a__h", "trk__arr")), ("fv", ("a__hu", "log__mass")),
                     ("nit", ("a__V",))):
        b = _deck(os.path.join(tmp, s), s, ["restartint 1000"])
        ck = _stopped(b, s)
        with open(ck, "rb") as f:
            blob = f.read()
        for name in names:
            k = blob.rindex((name + ".npy").encode())
            bad = os.path.join(tmp, "bad.npz")
            with open(bad, "wb") as f:
                f.write(blob[:k + 1] + bytes([blob[k + 1] ^ 0x20]) + blob[k + 2:])
            _refused(b, s, "damaged", name, restart_from=bad)
    try:
        restart.restore_arrays({"h": np.zeros(2), "z": np.zeros(2)}, {"h": np.ones(2)})
    except restart.RestartError as e:
        assert "lacks" in str(e) and "z" in str(e), e
    else:
        raise AssertionError("an engine buffer kept its start value")


@_tmp
def test_boann_restart_warns_of_products_it_cannot_know_whole(tmp):
    """The first session sampled nothing (no products), or wrote no NetCDF: run.json of the resume
    and of a later resume says from when on the maps and frames count; the engine's own grids are
    whole, the frames are the uninterrupted run's, and none shows t = 0."""
    for s in SOLVERS:
        a = _deck(os.path.join(tmp, s, "A"), s)
        _run(a, s)
        b = _deck(os.path.join(tmp, s, "B"), s, ["restartint 700"])
        ck = shutil.copy(_stopped(b, s, products="tif"), os.path.join(tmp, "ck.npz"))
        t0 = float(json.loads(bytes(np.load(ck)["state"]).decode())["t"])
        ta, da = _frames(_res(a, "run_results.nc"), NY * NX)
        for again in (False, True):
            if again:
                ck = shutil.copy(_stopped(b, s, restart_from=ck), ck)
            _run(b, s, restart_from=ck)
            tb, db = _frames(_res(b, "run_results.nc"), NY * NX)
            assert t0 <= tb[0] < t0 + 100.0 and np.all(np.diff(tb) > 0), (s, again, t0, tb)
            k = [list(ta).index(t) for t in tb[1:]]
            assert np.array_equal(da[k], db[1:]), (s, again)
            w = [x for x in _json(b)["warnings"] if "resumed" in x]
            assert len(w) == 1 and "lacks the frames before {:g} s".format(t0) in w[0], (s, w)
            diff = [n for n in _compare(_res(a), _res(b)) if not n.endswith(".nc")]
            assert not diff, (s, again, diff)
    # no sampler state at all: the deck asks for no points or lines and the run for no products
    a, b = (_deck(os.path.join(tmp, "none", k), "acc", ["restartint 700"]) for k in "AB")
    for p in (a, b):
        with open(p) as f:
            text = f.read()
        with open(p, "w") as f:
            f.write(text.replace("pointfile", "#pointfile").replace("flowlines", "#flowlines"))
    _run(a)
    ck = _stopped(b, products="none")
    _run(b, restart_from=ck)
    w = [x for x in _json(b)["warnings"] if "resumed" in x]
    assert len(w) == 2 and "arrival, duration and recession maps" in w[0], w
    diff = _compare(_res(a), _res(b))
    assert diff and all("m.tif" in n or n.endswith(".nc") for n in diff), diff
    for clear in (False, True):
        if clear:
            shutil.rmtree(os.path.dirname(_res(b, "run.max")))
        _run(b, products="nc", restart_from=shutil.copy(_stopped(b, products="none"),
                                                        os.path.join(tmp, "none.npz")))
        w = [x for x in _json(b)["warnings"] if "resumed" in x]
        assert "lacks the frames" in w[0], w
        if clear:
            assert len(w) == 1, w                       # no maps asked for, none warned of
        else:                                           # those of the session before are listed
            assert len(w) == 2 and "earlier session" in w[1] and "run_duration_" in w[1], w


@_tmp
def test_boann_restart_refuses_the_frames_of_another_run(tmp):
    """The NetCDF in the folder is of the same grid but another flood."""
    b = _deck(os.path.join(tmp, "B"), extra=["restartint 1000"])
    c = _deck(os.path.join(tmp, "C"), peak_cms=50.0)
    ck = _stopped(b)
    _run(c)
    own = os.path.join(tmp, "own.nc")
    shutil.copy(_res(b, "run_results.nc"), own)
    shutil.copy(_res(c, "run_results.nc"), _res(b, "run_results.nc"))
    _refused(b, "acc", "frames of another run", restart_from=ck)
    shutil.copy(own, _res(b, "run_results.nc"))
    _run(b, restart_from=ck)


@_tmp
def test_boann_failed_first_sample_leaves_no_netcdf(tmp):
    """The disk full in the first frame: no cut-off NetCDF stays (ACC sampled t = 0 outside the
    part that removes it); a resume that fails there keeps the file its restart file counts on."""
    add, restore = outputs.NetcdfFrames.add, tracker.Tracker.restore

    def full(self, t, grids):
        add(self, t, grids)
        raise OSError(28, "No space left on device")

    def fail(self, st, t):
        restore(self, st, t)
        raise OSError(5, "Input/output error")
    for s in ("acc", "fv", "nit"):
        b = _deck(os.path.join(tmp, s), s, ["restartint 1000"])
        nc = _res(b, "run_results.nc")
        for resume in (False, True):
            ck = _stopped(b, s) if resume else None
            (outputs.NetcdfFrames.add, tracker.Tracker.restore) = (
                (add, fail) if resume else (full, restore))
            closed = []
            abort = tracker.Tracker.abort
            tracker.Tracker.abort = lambda self: (abort(self), closed.append(self.nc.f is None))
            try:
                _run(b, s, restart_from=ck)
            except OSError:
                pass
            else:
                raise AssertionError((s, "ran"))
            finally:
                outputs.NetcdfFrames.add, tracker.Tracker.restore = add, restore
                tracker.Tracker.abort = abort
            assert closed == [True] and os.path.isfile(nc) == resume, (s, resume, closed)


@_tmp
def test_boann_failed_checkpoint_leaves_no_half_file(tmp):
    """The disk full in the second restart file: the first stays whole and nothing else."""
    b = _deck(os.path.join(tmp, "B"), extra=["restartint 700"])
    savez, calls = np.savez, []

    def full(path, **blob):
        calls.append(path)
        if len(calls) < 2:
            return savez(path, **blob)
        with open(path, "wb") as f:
            f.write(b"half")
        raise OSError(28, "No space left on device")
    np.savez = full
    try:
        _run(b)
    except OSError:
        pass
    else:
        raise AssertionError("the run went on")
    finally:
        np.savez = savez
    assert [n for n in os.listdir(_res(b)) if "restart" in n] == ["run.restart.npz"]
    _run(b, restart_from=_res(b, "run.restart.npz"))


@_tmp
def test_boann_restartfile_in_the_deck(tmp):
    """The deck's own restartfile picks the run up (the added line used to make it another case),
    stops when the file is not there, and is refused by a solver without restart files."""
    a, b = (_deck(os.path.join(tmp, k), extra=["restartint 1000"]) for k in "AB")
    _run(a)
    _stopped(b)
    with open(b, "a") as f:
        f.write("restartfile results/run.restart.npz\n")
    said = []
    cli.run(b, solver="acc", backend="cpu", products="all", out=said.append)
    assert any("resumed from" in x for x in said), said
    assert not _compare(_res(a), _res(b)), _compare(_res(a), _res(b))
    os.remove(_res(b, "run.restart.npz"))
    _refused(b, "acc", "no restart file")
    _refused(b, "accq", "restartfile", "not accq")


@_tmp
def test_boann_restart_of_a_reservoir_case_names_its_own_files(tmp):
    """The .bdy the engine reads is Boann's own, made from the reservoir's files: a changed one of
    those is named. A .prj put beside the DEM afterwards moves no water and stops nothing."""
    from test_boann_reservoir import _case
    out = []
    for k in "AB":
        p = _case(os.path.join(tmp, k), {"bottom": 307.3, "width": 60.0, "hours": 0.5})
        with open(p, "a") as f:
            f.write("restartint 3000\n")
        out.append(p)
    a, b = out
    _run(a, products="csv")
    ck = _stopped(b, products="csv")
    keys = [e["key"] for e in _json(a)["inputs"]]
    assert "reservoirfile" in keys and "reservoirfile area" in keys, keys
    assert keys.count("demfile") == 1, keys
    area = [e["path"] for e in _json(a)["inputs"] if e["key"] == "reservoirfile area"][0]
    area = os.path.join(os.path.dirname(b), os.path.relpath(area, os.path.dirname(a)))
    with open(area) as f:
        was = f.read()
    rows = [ln.split(",") for ln in was.split()]
    before = _logs(b)
    with open(area, "w") as f:
        for r in rows:
            try:
                r = [r[0], repr(1.3 * float(r[1]))]
            except ValueError:
                pass
            f.write(",".join(r) + "\n")
    _refused(b, "acc", "the case's reservoirfile area", os.path.basename(area), products="csv",
             restart_from=ck)
    try:
        _run(b, products="csv", restart_from=ck)
    except cli.CliError as e:
        assert ".reservoir.bdy" not in str(e), str(e)
    assert _logs(b) == before
    with open(area, "w") as f:
        f.write(was)
    # only the routed outflow differs: no file to put back
    now, restart.Checkpoints._same_inputs = restart.Checkpoints._same_inputs, None
    restart.Checkpoints._same_inputs = lambda self, p, w: now(self, p, dict(w, bdyfile="0"))
    try:
        _refused(b, "acc", "another reservoir outflow", products="csv", restart_from=ck)
    finally:
        restart.Checkpoints._same_inputs = now
    dem = [e["path"] for e in _json(a)["inputs"] if e["key"] == "demfile"][0]
    prj = os.path.splitext(os.path.join(os.path.dirname(b), os.path.basename(dem)))[0] + ".prj"
    if not os.path.exists(prj):
        with open(prj, "w") as f:
            f.write('PROJCS["x",GEOGCS["y",DATUM["z",SPHEROID["GRS 1980",6378137,298.257]],'
                    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]],'
                    'PROJECTION["Transverse_Mercator"],UNIT["metre",1]]')
    _run(b, products="csv", restart_from=ck)
    assert not _compare(_res(a), _res(b)), _compare(_res(a), _res(b))
