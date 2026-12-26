"""Boann ACC rain on the grid (Runner 3.60.0): LISFLOOD-FP's "rainfall" keyword (a .rain file, one
rate in mm/hr over every valid cell, linear between its times) read by deckio.read_rain and added
by kernels.metal's k_begin / k_cont. Checked on the CPU build of the kernels: the file reader
(units, mm/hr -> m/s, a negative rate refused), a closed flat box fills to exactly rate x time with
a NoData cell left dry, a sloping plane with an open edge balances its water to round-off, FV1
and (Boann 14.8.0) DG2 add it too (DG2 into each cell's element average: a closed box, the
kinematic plane against FV1, a zero rain that changes no file, a restart with losses), the
other Boann engines refuse a deck with rain instead of dropping it. On a Mac with a Metal GPU
the GPU is checked against the CPU build."""

# Not ported: boann_rain_matches_lisflood_fp (DWR @model_test). It needs the
# LISFLOOD-FP binary at NDBREACH_LISFLOOD, which the Runner wires up; standalone
# Boann does not. The kinematic-plane helpers this file used to import from
# test_boann_thin_sheet, and the result-directory compare from test_boann_restart,
# are inlined below.

import os
import shutil
import tempfile

import numpy as np

from boann.hydro import deckio
from boann.hydro import engine as mfe
from common import need_cpu_build, need_metal


# Inlined from DamSafety_Runner tests/test_boann_thin_sheet.py (the DG2 kinematic-plane case)
# and tests/test_boann_restart.py (_compare). Those modules are not part of this port.
_N, _L, _DX, _NY, _MMH, _RAIN_S, _SIM_S = 0.05, 200.0, 10.0, 3, 36.0, 3600.0, 5400.0


def _plane(folder, S, extra=(), dx=_DX, ny=_NY):
    os.makedirs(folder, exist_ok=True)
    nx = int(round(_L / dx))
    z = np.tile(100.0 + S * (_L - (np.arange(nx) + 0.5) * dx), (ny, 1))
    with open(os.path.join(folder, "dem.asc"), "w") as f:
        f.write("ncols {}\nnrows {}\nxllcorner 0\nyllcorner 0\ncellsize {}\nNODATA_value -9999\n"
                .format(nx, ny, dx))
        np.savetxt(f, z, fmt="%.6f")
    with open(os.path.join(folder, "run.rain"), "w") as f:
        f.write("plane\n4 seconds\n{0:g} 0\n{0:g} {1:g}\n0 {2:g}\n0 {3:g}\n".format(
            _MMH, _RAIN_S, _RAIN_S + 1.0, _SIM_S + 3600.0))
    with open(os.path.join(folder, "run.bci"), "w") as f:
        f.write("E 0 {:g} FREE\n".format(ny * dx))
    lines = ["DEMfile dem.asc", "resroot run", "dirroot results", "sim_time {:g}".format(_SIM_S),
             "initial_tstep 10", "massint 30", "saveint {:g}".format(_SIM_S + 10),
             "fpfric {:g}".format(_N), "bcifile run.bci", "rainfall run.rain"] + list(extra)
    par = os.path.join(folder, "run.par")
    with open(par, "w") as f:
        f.write("\n".join(lines) + "\n")
    return par


def _kinematic(S, cells=2000):
    """(fraction of the rain that leaves by SIM_S, steady outflow m3/s over the plane's width)."""
    dx = _L / cells
    a = np.sqrt(S) / _N
    i = _MMH / 3.6e6
    h = np.zeros(cells)
    t = out = 0.0
    while t < _SIM_S - 1e-9:
        q = a * h ** (5.0 / 3.0)
        c = max(5.0 / 3.0 * a * h.max() ** (2.0 / 3.0), 1e-9)
        dt = min(0.5 * dx / c, 5.0, _SIM_S - t)
        r = i if t < _RAIN_S else 0.0
        h = np.maximum(h + dt * (r - (q - np.concatenate(([0.0], q[:-1]))) / dx), 0.0)
        out += dt * a * h[-1] ** (5.0 / 3.0)
        t += dt
    return out / (i * _RAIN_S * _L), i * _L * _NY * _DX


def _same_nc(pa, pb):
    try:
        from scipy.io import netcdf_file
    except Exception:
        return True
    with netcdf_file(pa, "r", mmap=False) as x, netcdf_file(pb, "r", mmap=False) as y:
        for k in x.variables:
            if not np.array_equal(np.asarray(x.variables[k].data), np.asarray(y.variables[k].data)):
                return False
    return True


def _compare(ra, rb):
    """Result files that differ, ignoring the run record and the restart checkpoint."""
    import filecmp
    diff = []
    for n in sorted(os.listdir(ra)):
        if n.endswith(("_run.json", ".restart.npz")):
            continue
        pa, pb = os.path.join(ra, n), os.path.join(rb, n)
        if n.endswith(".nc"):
            if not _same_nc(pa, pb):
                diff.append(n)
        elif not filecmp.cmp(pa, pb, shallow=False):
            diff.append(n)
    return diff


def _write_rain(path, pairs, unit="hours"):
    with open(path, "w") as f:
        f.write("rain for a test\n{} {}\n".format(len(pairs), unit))
        for v, t in pairs:
            f.write("{} {}\n".format(v, t))


def _deck(folder, z, dx=10.0, free="", rain=((36.0, 0.0), (36.0, 1.0), (0.0, 1.01), (0.0, 3.0)),
          sim=3 * 3600, extra=()):
    """A rain-only deck: DEM z (NaN = NoData), the given FREE edges, no point sources."""
    os.makedirs(folder, exist_ok=True)
    ny, nx = z.shape
    with open(os.path.join(folder, "run.dem.asc"), "w") as f:
        f.write("ncols {}\nnrows {}\nxllcorner 0\nyllcorner 0\ncellsize {}\nNODATA_value -9999\n"
                .format(nx, ny, dx))
        np.savetxt(f, np.where(np.isfinite(z), z, -9999.0), fmt="%.4f")
    _write_rain(os.path.join(folder, "run.rain"), rain)
    par = ["DEMfile run.dem.asc", "resroot run", "dirroot results", "sim_time {}".format(sim),
           "initial_tstep 10.0", "massint 60", "saveint {}".format(sim + 10),
           "rainfall run.rain", "acceleration", "fpfric 0.05", "elevoff", "depthoff"]
    if free:
        with open(os.path.join(folder, "run.bci"), "w") as f:
            for e in free:
                f.write("{} -1e9 1e9 FREE\n".format(e))
        par.append("bcifile run.bci")
    with open(os.path.join(folder, "run.par"), "w") as f:
        f.write("\n".join(par + list(extra)) + "\n")
    return os.path.join(folder, "run.par")


def _slope(ny=40, nx=60, dx=10.0, slope=0.002):
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    z = 100.0 + slope * dx * (nx - 1 - xx) + 0.3 * np.sin(yy / 5.0)
    z[ny // 2 - 3:ny // 2 + 3, 20:24] -= 1.0                     # a pond that fills and spills
    return z


def _res(folder, ext):
    return np.loadtxt(os.path.join(folder, "results", "run." + ext), skiprows=6)


def test_boann_rain_reads_lisflood_rain_files():
    d = tempfile.mkdtemp()
    try:
        p = os.path.join(d, "a.rain")
        _write_rain(p, [(36.0, 0), (72.0, 30), (0.0, 60)], unit="minutes")
        t, r = deckio.read_rain(p)
        assert np.allclose(t, [0.0, 1800.0, 3600.0])
        assert np.allclose(r, [1e-5, 2e-5, 0.0])                  # mm/hr -> m/s
        _write_rain(p, [(10.0, 0), (10.0, 7200)], unit="seconds")
        t, r = deckio.read_rain(p)
        assert np.allclose(t, [0.0, 7200.0]) and np.allclose(r, 10.0 / 3.6e6)
        _write_rain(p, [(5.0, 0), (-1.0, 1)])
        try:
            deckio.read_rain(p)
            raise AssertionError("a negative rate was accepted")
        except ValueError as e:
            assert "negative" in str(e)
        with open(p, "w") as f:
            f.write("short\n3 hours\n1 0\n")
        try:
            deckio.read_rain(p)
            raise AssertionError("a short file was accepted")
        except ValueError:
            pass
    finally:
        shutil.rmtree(d, True)


def test_boann_rain_fills_a_closed_box_to_rate_times_time():
    """36 mm/hr for 1 h on a flat closed box: 36 mm on every valid cell, none on a NoData cell,
    and the water balance closes."""
    need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        z = np.full((12, 15), 50.0)
        z[3, 4] = np.nan
        # the rate is read at each step's start (as LISFLOOD-FP): 360 steps of 10 s at 36 mm/hr,
        # and the ramp to zero ends at 3,600 s, where the 361st step starts
        par = _deck(d, z, rain=((36.0, 0.0), (36.0, 0.9999), (0.0, 1.0), (0.0, 1.5)),
                    sim=int(1.5 * 3600))
        st = mfe.run_par(par, backend="cpu")
        h = _res(d, "max")
        valid = np.isfinite(z)
        want = 0.036
        assert np.allclose(h[valid], want, atol=2e-5), (h[valid].min(), h[valid].max())
        assert h[~valid].max() == -9999.0
        area = valid.sum() * 100.0
        assert abs(st["rain_m3"] - want * area) < 1e-3 * want * area, (st["rain_m3"], want * area)
        assert abs(st["injected_m3"] - st["rain_m3"]) < 1e-9
        assert st["outflow_m3"] == 0.0 and st["clipped_m3"] == 0.0
        assert abs(st["mass_error_m3"]) < 1e-4 * st["rain_m3"], st
        last = open(os.path.join(d, "results", "run.mass")).read().split("\n")[-2].split()
        assert abs(float(last[-1]) - st["rain_m3"]) < 0.01      # cumulative rain, as LISFLOOD-FP
    finally:
        shutil.rmtree(d, True)


def test_boann_rain_runs_off_a_slope_and_balances():
    need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        st = mfe.run_par(_deck(d, _slope(), free="E"), backend="cpu")
        # 36 mm/hr for 1 h plus the 36 s ramp, on 40 x 60 cells of 10 m
        rain = (0.036 + 0.5 * 0.01 * 0.036) * 40 * 60 * 100.0
        assert abs(st["rain_m3"] - rain) < 1e-3 * rain, (st["rain_m3"], rain)
        assert st["outflow_m3"] > 0.5 * rain, st                 # most of it has run off
        assert st["final_volume_m3"] > 0.0
        assert abs(st["mass_error_m3"]) < 1e-4 * rain, st
        h = _res(d, "max")
        assert h[17:23, 20:24].min() > 0.6       # the pond filled from runoff, not 36 mm of rain
    finally:
        shutil.rmtree(d, True)


def test_boann_rain_fv1_fills_a_closed_box_and_matches_acc():
    """FV1 (HLLC finite volume) adds rain like ACC: 36 mm/hr for 1 h on a flat closed box gives
    36 mm on every valid cell, none on a NoData cell, the balance closes, and on this flat rain-only
    deck FV1 and ACC agree to the bit - no fluxes, so the only term is the shared rain source."""
    need_cpu_build()
    from boann.hydro import engine_fv
    d = tempfile.mkdtemp()
    da = tempfile.mkdtemp()
    try:
        z = np.full((12, 15), 50.0)
        z[3, 4] = np.nan
        rain = ((36.0, 0.0), (36.0, 0.9999), (0.0, 1.0), (0.0, 1.5))
        st = engine_fv.run_par(_deck(d, z, rain=rain, sim=int(1.5 * 3600)), backend="cpu")
        h = _res(d, "max")
        valid = np.isfinite(z)
        want = 0.036
        assert np.allclose(h[valid], want, atol=2e-5), (h[valid].min(), h[valid].max())
        assert h[~valid].max() == -9999.0
        assert abs(st["rain_m3"] - want * valid.sum() * 100.0) < 1e-3 * want * valid.sum() * 100.0
        assert st["outflow_m3"] == 0.0 and st["clipped_m3"] == 0.0
        assert abs(st["mass_error_m3"]) < 1e-4 * st["rain_m3"], st
        mfe.run_par(_deck(da, z, rain=rain, sim=int(1.5 * 3600)), backend="cpu")   # ACC reference
        ha = _res(da, "max")
        assert np.abs(h[valid] - ha[valid]).max() < 1e-6, np.abs(h[valid] - ha[valid]).max()
    finally:
        shutil.rmtree(d, True)
        shutil.rmtree(da, True)


def test_boann_rain_fv1_runs_off_a_slope_and_balances():
    """FV1 rain on a sloping plane with an open edge: the rain volume is right, most of it runs off
    through the FREE edge, and the water balance closes to round-off."""
    need_cpu_build()
    from boann.hydro import engine_fv
    d = tempfile.mkdtemp()
    try:
        st = engine_fv.run_par(_deck(d, _slope(), free="E"), backend="cpu")
        rain = (0.036 + 0.5 * 0.01 * 0.036) * 40 * 60 * 100.0
        assert abs(st["rain_m3"] - rain) < 1e-3 * rain, (st["rain_m3"], rain)
        assert st["outflow_m3"] > 0.5 * rain, st                 # most of it has run off
        assert st["final_volume_m3"] > 0.0
        # the rain source conserves to round-off (see the closed-box test, which matches ACC to the
        # bit); the small residual here is FV's transmissive FREE-edge outflow accounting, looser
        # than ACC's and present without rain too, so the bound is per the water throughput.
        assert abs(st["mass_error_m3"]) < 1e-3 * (rain + st["outflow_m3"]), st
    finally:
        shutil.rmtree(d, True)


def test_boann_rain_fv2_fills_a_closed_box_and_matches_acc():
    """FV2 (Boann 14.10.0) adds rain like FV1: 36 mm/hr for 1 h on a flat closed box gives 36 mm
    on every valid cell, none on a NoData cell, the balance closes, and the depths are ACC's
    within 1e-6 m (no fluxes: the only term is the rain source, added at each SSP-RK2 stage)."""
    need_cpu_build()
    from boann.hydro import engine_fv
    d = tempfile.mkdtemp()
    da = tempfile.mkdtemp()
    try:
        z = np.full((12, 15), 50.0)
        z[3, 4] = np.nan
        rain = ((36.0, 0.0), (36.0, 0.9999), (0.0, 1.0), (0.0, 1.5))
        st = engine_fv.run_par(_deck(d, z, rain=rain, sim=int(1.5 * 3600)), backend="cpu",
                               order=2)
        h = _res(d, "max")
        valid = np.isfinite(z)
        want = 0.036
        assert np.allclose(h[valid], want, atol=2e-5), (h[valid].min(), h[valid].max())
        assert h[~valid].max() == -9999.0
        assert abs(st["rain_m3"] - want * valid.sum() * 100.0) < 1e-3 * want * valid.sum() * 100.0
        assert st["outflow_m3"] == 0.0 and st["clipped_m3"] == 0.0
        assert abs(st["mass_error_m3"]) < 1e-4 * st["rain_m3"], st
        mfe.run_par(_deck(da, z, rain=rain, sim=int(1.5 * 3600)), backend="cpu")   # ACC reference
        ha = _res(da, "max")
        assert np.abs(h[valid] - ha[valid]).max() < 1e-6, np.abs(h[valid] - ha[valid]).max()
    finally:
        shutil.rmtree(d, True)
        shutil.rmtree(da, True)


def test_boann_rain_fv2_runs_off_a_slope_and_balances():
    """FV2 rain on the sloping plane with an open edge: the rain volume is right, most of it runs
    off through the FREE edge, and the balance closes as FV1's does."""
    need_cpu_build()
    from boann.hydro import engine_fv
    d = tempfile.mkdtemp()
    try:
        st = engine_fv.run_par(_deck(d, _slope(), free="E"), backend="cpu", order=2)
        rain = (0.036 + 0.5 * 0.01 * 0.036) * 40 * 60 * 100.0
        assert abs(st["rain_m3"] - rain) < 1e-3 * rain, (st["rain_m3"], rain)
        assert st["outflow_m3"] > 0.5 * rain, st
        assert st["final_volume_m3"] > 0.0
        assert abs(st["mass_error_m3"]) < 1e-3 * (rain + st["outflow_m3"]), st
    finally:
        shutil.rmtree(d, True)


def test_boann_rain_mass_log_is_a_running_total_and_the_csv_reads_it_once():
    """Boann 11.2.0 (first numbered 11.0.1): the .mass rain column is the rain added so far (m3), a running total, in ACC,
    FV1 and NIT alike (NIT wrote the interval's rate before), and outputs.mass_csv takes it as
    such. Before, mass_csv summed the running total again as if it were a rate (50 mm on 9 km2
    reported as 2.4 billion m3), which inflated the water held and shrank the reported per cent
    volume error."""
    need_cpu_build()
    from boann.hydro import engine_fv, engine_nit
    from boann.hydro import outputs
    z = np.full((12, 15), 50.0)
    z[3, 4] = np.nan
    rain = ((36.0, 0.0), (36.0, 0.9999), (0.0, 1.0), (0.0, 1.5))
    runs = (("acc", mfe.run_par, ()), ("fv1", engine_fv.run_par, ()),
            ("fv2", lambda p, **k: engine_fv.run_par(p, order=2, **k), ()),
            ("fv2h", lambda p, **k: engine_fv.run_par(p, order=2, one_stage=True, **k), ()),
            ("nit", engine_nit.run_par, ("subgrid 2",)))
    for name, run, extra in runs:
        d = tempfile.mkdtemp(prefix="rain_mass_" + name + "_")
        try:
            st = run(_deck(d, z, rain=rain, sim=int(1.5 * 3600), extra=extra), backend="cpu")
            want = st["rain_m3"]
            assert want > 600.0, (name, st)     # each engine's rain amount has its own test
            mass = os.path.join(d, "results", "run.mass")
            col = outputs.read_mass(mass)[:, 11]
            assert np.all(np.diff(col) >= -1e-3), (name, col)           # a running total
            assert abs(col[-1] - want) < 0.01, (name, col[-1], want)
            csv = os.path.join(d, "results", "run_mass.csv")
            v0 = st.get("initial_volume_m3", st.get("start_volume_m3", 0.0))
            pct = outputs.mass_csv(mass, csv, v0)
            rows = np.loadtxt(csv, delimiter=",", skiprows=1, ndmin=2)
            assert abs(rows[-1, 12] - want) < 0.01, (name, rows[-1, 12], want)   # rain_total_m3
            span = np.diff(rows[:, 0], prepend=0.0)
            assert abs(float((rows[:, 9] * span).sum()) - want) < 0.01, name    # rain_m3s x span
            # the per cent error is over the water actually held: start volume + rain
            assert abs(rows[-1, 13] - st["mass_error_m3"]) < 0.05, (name, rows[-1, 13], st)
            assert abs(pct - 100.0 * rows[-1, 13] / (v0 + want)) < 1e-9, (name, pct)
        finally:
            shutil.rmtree(d, True)


def _dg2(par, **kw):
    from boann.hydro import engine_fv
    return engine_fv.run_par(par, backend="cpu", order=3, **kw)


def test_boann_rain_dg2_fills_a_closed_box_to_rain_depth_times_area():
    """Boann 14.8.0: DG2 adds rain to each valid cell's element average. 36 mm/h for 1 h on a flat
    closed box at a fixed 2 s step: the volume is 36 mm x the valid area to float32 rounding, a
    NoData cell stays dry, nothing leaves or is clipped, and the run is FV1's bit for bit (no
    fluxes on a flat box, and the same rain source)."""
    need_cpu_build()
    from boann.hydro import engine_fv
    d, d1 = tempfile.mkdtemp(), tempfile.mkdtemp()
    try:
        z = np.full((12, 15), 50.0)
        z[3, 4] = np.nan
        valid = np.isfinite(z)
        want = 0.036 * valid.sum() * 100.0
        deck = dict(rain=((36.0, 0.0), (36.0, 2.0)), sim=3600, extra=("initial_tstep 2.0",))
        st = _dg2(_deck(d, z, **deck))
        assert st["scheme"] == "dg2" and st["steps"] == 1800, st
        assert abs(st["rain_m3"] - want) < 1e-6 * want, (st["rain_m3"], want)
        assert abs(st["final_volume_m3"] - want) < 2e-5 * want, (st["final_volume_m3"], want)
        assert abs(st["injected_m3"] - st["rain_m3"]) < 1e-9
        assert st["outflow_m3"] == 0.0 and st["clipped_m3"] == 0.0
        assert abs(st["mass_error_m3"]) < 2e-5 * want, st
        h = _res(d, "max")
        assert np.allclose(h[valid], 0.036, atol=2e-5), (h[valid].min(), h[valid].max())
        assert h[~valid].max() == -9999.0
        last = open(os.path.join(d, "results", "run.mass")).read().split("\n")[-2].split()
        assert abs(float(last[-1]) - st["rain_m3"]) < 0.01      # cumulative rain, as FV1
        s1 = engine_fv.run_par(_deck(d1, z, **deck), backend="cpu")
        assert s1["final_volume_m3"] == st["final_volume_m3"], (s1, st)
        assert s1["rain_m3"] == st["rain_m3"]
    finally:
        shutil.rmtree(d, True)
        shutil.rmtree(d1, True)


def test_boann_rain_dg2_drains_a_tilted_plane_like_the_kinematic_plane_and_fv1():
    """DG2 rain on test_boann_thin_sheet's smooth 200 m plane (36 mm/h for 1 h, n 0.05, a FREE
    east edge) at 2 % and 1 %: the drained share is within 2 % of the exact 1-D kinematic plane
    and within 1 % of FV1's, the edge outflow over the last 20 minutes of rain stays within 5 % of
    the steady rain x area, no water is clipped, the balance closes, and the peak depths are FV1's
    within 3 mm (on 2026-12-11: 0.952 / 0.928 drained against FV1's 0.955 / 0.930, the
    kinematic 0.964 / 0.942; depths within 2 mm)."""
    need_cpu_build()
    from boann.hydro import engine_fv
    d = tempfile.mkdtemp(prefix="boann_dg2_plane_")
    try:
        for S in (0.02, 0.01):
            share, q_ss = _kinematic(S)
            got = {}
            for name, order in (("fv1", 1), ("dg2", 3)):
                par = _plane(os.path.join(d, "{}_{:g}".format(name, S)), S)
                st = engine_fv.run_par(par, backend="cpu", order=order)
                res = os.path.join(os.path.dirname(par), "results")
                m = np.loadtxt(os.path.join(res, "run.mass"), skiprows=1)
                got[name] = (st, np.loadtxt(os.path.join(res, "run.max"), skiprows=6))
                if name != "dg2":
                    continue
                rain = _MMH / 3.6e6 * _RAIN_S * _L * _NY * _DX
                assert abs(st["rain_m3"] - rain) < 2e-3 * rain, (S, st["rain_m3"], rain)
                out = st["outflow_m3"] / st["rain_m3"]
                assert abs(out - share) <= 0.02, (S, out, share)
                late = m[(m[:, 0] >= _RAIN_S - 1200.0) & (m[:, 0] <= _RAIN_S), 8]
                assert late.size >= 20 and np.all(np.abs(late / q_ss - 1.0) <= 0.05), \
                    (S, late.min() / q_ss, late.max() / q_ss)
                assert st["clipped_m3"] == 0.0, st
                assert abs(st["mass_error_m3"]) < 1e-3 * (st["rain_m3"] + st["outflow_m3"]), st
            (s1, h1), (s3, h3) = got["fv1"], got["dg2"]
            assert abs(s3["outflow_m3"] / s3["rain_m3"] - s1["outflow_m3"] / s1["rain_m3"]) < 0.01
            assert np.abs(h3 - h1).max() <= 0.003 + 1e-9, (S, np.abs(h3 - h1).max())
    finally:
        shutil.rmtree(d, True)



def test_boann_rain_dg2_runs_off_a_slope_and_balances():
    """DG2 rain on the sloping plane with a pond and an open edge (FV1's test): the rain volume is
    right, most of it runs off, the pond fills from runoff and the balance closes. (DG2's pond ends
    shallower than FV1's, 0.58 against 0.75 m on 2026-12-11: the valley flow beside it spreads
    less into it on the second-order scheme; the outflow is within 1.5 %.)"""
    need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        st = _dg2(_deck(d, _slope(), free="E"))
        rain = (0.036 + 0.5 * 0.01 * 0.036) * 40 * 60 * 100.0
        assert abs(st["rain_m3"] - rain) < 1e-3 * rain, (st["rain_m3"], rain)
        assert st["outflow_m3"] > 0.5 * rain, st
        assert st["final_volume_m3"] > 0.0 and st["clipped_m3"] == 0.0
        assert abs(st["mass_error_m3"]) < 1e-3 * (rain + st["outflow_m3"]), st
        h = _res(d, "max")
        assert h[17:23, 20:24].min() > 0.5
    finally:
        shutil.rmtree(d, True)


def test_boann_rain_dg2_zero_rain_writes_the_same_files_as_no_rain():
    """A DG2 deck with a rainfall file of 0 mm/h throughout writes every result file byte for byte
    as the same deck without the word (a point inflow on a slope with a FREE edge): the rain
    path adds exactly nothing, and a deck without rain computes what it did before (checked
    against Boann 14.7.0 when 14.8.0 was made: FV1, FV2 and DG2 decks without rain, with and
    without culverts and bridges, byte-identical)."""
    need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        pars = []
        for tag in ("none", "zero"):
            f = os.path.join(d, tag)
            os.makedirs(f)
            z = _slope(20, 30)
            with open(os.path.join(f, "run.dem.asc"), "w") as g:
                g.write("ncols 30\nnrows 20\nxllcorner 0\nyllcorner 0\ncellsize 10\n"
                        "NODATA_value -9999\n")
                np.savetxt(g, z, fmt="%.4f")
            with open(os.path.join(f, "run.bci"), "w") as g:
                g.write("E -1e9 1e9 FREE\nP 15 105 QVAR q\n")
            with open(os.path.join(f, "run.bdy"), "w") as g:
                g.write("x\nq\n3 seconds\n4 0\n4 900\n0 1000\n")
            words = ["DEMfile run.dem.asc", "resroot run", "dirroot results", "sim_time 1800",
                     "initial_tstep 10", "massint 60", "saveint 900", "bcifile run.bci",
                     "bdyfile run.bdy", "fpfric 0.05"]
            if tag == "zero":
                _write_rain(os.path.join(f, "run.rain"), [(0.0, 0.0), (0.0, 1.0)])
                words.append("rainfall run.rain")
            with open(os.path.join(f, "run.par"), "w") as g:
                g.write("\n".join(words) + "\n")
            pars.append(os.path.join(f, "run.par"))
            _dg2(pars[-1])
        ra, rb = (os.path.join(os.path.dirname(p), "results") for p in pars)
        names = sorted(os.listdir(ra))
        assert names == sorted(os.listdir(rb)) and "run.max" in names, names
        import filecmp
        diff = [n for n in names if not filecmp.cmp(os.path.join(ra, n), os.path.join(rb, n),
                                                    shallow=False)]
        assert not diff, diff
    finally:
        shutil.rmtree(d, True)


def test_boann_rain_dg2_with_losses_resumes_bit_for_bit():
    """DG2 rain with CN losses and return flow resumed from its restart file writes the same
    files as the uninterrupted run (the loss state and the modal state are in the restart
    file; DG2's steps end on the loss intervals' ends in both)."""
    need_cpu_build()
    from boann.hydro import cli
    tmp = tempfile.mkdtemp(prefix="boann_dg2_rain_restart_")
    try:
        ex = ("losses scs", "cn 70", "lossint 90", "return_frac 0.5", "return_k_h 0.5")
        rain = ((30.0, 0.0), (30.0, 0.5), (0.0, 0.51), (0.0, 2.0))
        a = _deck(os.path.join(tmp, "A"), _slope(16, 24), free="E", rain=rain, sim=3600,
                  extra=ex)
        b = _deck(os.path.join(tmp, "B"), _slope(16, 24), free="E", rain=rain, sim=3600,
                  extra=ex + ("restartint 1500",))
        cli.run(a, solver="dg2", backend="cpu", quiet=True, products="none")
        cli.run(b, solver="dg2", backend="cpu", quiet=True, products="none")
        ra, rb = os.path.join(tmp, "A", "results"), os.path.join(tmp, "B", "results")
        assert not _compare(ra, rb), _compare(ra, rb)
        keep = os.path.join(tmp, "ck.npz")
        shutil.copy(os.path.join(rb, "run.restart.npz"), keep)
        for n in os.listdir(rb):
            if n.startswith("run.max") or n == "run.infil":
                os.remove(os.path.join(rb, n))
        cli.run(b, solver="dg2", backend="cpu", quiet=True, products="none", restart_from=keep)
        diff = _compare(ra, rb)
        assert not diff, ("resumed run differs", diff)
        assert os.path.isfile(os.path.join(rb, "run.infil"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_rain_other_engines_refuse_it():
    """FV1, FV2 (Boann 14.10.0) and DG2 (Boann 14.8.0) add rain; the sub-grid FV engine does not yet
    (Boann 9.0.0: the old sub-grid local-inertial engine that also refused it is gone; NIT's rain is its
    own test): it stops with a message rather than run a deck without its rain."""
    need_cpu_build()
    from boann.hydro import engine_fv, engine_subfv
    d = tempfile.mkdtemp()
    try:
        par = _deck(d, _slope(12, 16), free="E")
        refusers = [("sub-grid FV", engine_subfv.run_par)]
        for name, run in refusers:
            try:
                run(par, backend="cpu")
                raise AssertionError("an engine ran a deck with rainfall")
            except mfe.EngineError as e:
                assert "rainfall" in str(e), str(e)
                assert "Boann's {} engine".format(name) in str(e), str(e)
                assert "DG2" in str(e), str(e)
    finally:
        shutil.rmtree(d, True)


def test_boann_rain_gpu_matches_cpu_build():
    """Runs only on a Mac with a Metal GPU."""
    need_metal()
    need_cpu_build()
    d = tempfile.mkdtemp()
    try:
        sa = mfe.run_par(_deck(os.path.join(d, "a"), _slope(), free="E"), backend="cpu")
        sb = mfe.run_par(_deck(os.path.join(d, "b"), _slope(), free="E"), backend="metal")
        assert sb["backend"] == "metal"
        assert abs(sa["rain_m3"] - sb["rain_m3"]) < 1e-4 * sa["rain_m3"]
        assert np.abs(_res(os.path.join(d, "a"), "max") - _res(os.path.join(d, "b"), "max")).max() < 0.002
    finally:
        shutil.rmtree(d, True)


def test_boann_rain_fv1_gpu_matches_cpu_build():
    """FV1 rain on the Metal GPU matches its CPU build. Runs only on a Mac with a Metal GPU."""
    need_metal()
    need_cpu_build()
    from boann.hydro import engine_fv
    d = tempfile.mkdtemp()
    try:
        sa = engine_fv.run_par(_deck(os.path.join(d, "a"), _slope(), free="E"), backend="cpu")
        sb = engine_fv.run_par(_deck(os.path.join(d, "b"), _slope(), free="E"), backend="metal")
        assert sb["backend"] == "metal"
        assert abs(sa["rain_m3"] - sb["rain_m3"]) < 1e-4 * sa["rain_m3"]
        assert np.abs(_res(os.path.join(d, "a"), "max") - _res(os.path.join(d, "b"), "max")).max() < 0.002
    finally:
        shutil.rmtree(d, True)


def test_boann_rain_dg2_gpu_matches_cpu_build():
    """DG2 rain on the Metal GPU matches its CPU build. Runs only on a Mac with a Metal GPU."""
    need_metal()
    need_cpu_build()
    from boann.hydro import engine_fv
    d = tempfile.mkdtemp()
    try:
        sa = engine_fv.run_par(_deck(os.path.join(d, "a"), _slope(), free="E"), backend="cpu",
                               order=3)
        sb = engine_fv.run_par(_deck(os.path.join(d, "b"), _slope(), free="E"), backend="metal",
                               order=3)
        assert sb["backend"] == "metal"
        assert abs(sa["rain_m3"] - sb["rain_m3"]) < 1e-4 * sa["rain_m3"]
        assert np.abs(_res(os.path.join(d, "a"), "max") - _res(os.path.join(d, "b"), "max")).max() < 0.002
    finally:
        shutil.rmtree(d, True)
