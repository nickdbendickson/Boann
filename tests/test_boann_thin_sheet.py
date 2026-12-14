"""Boann 13.0.0: thin rain sheets on a plane, ACC and NIT against an exact 1-D kinematic plane.

Rain (36 mm/h for 1 h, then 30 min dry) on a smooth 200 m plane, 10 m cells, Manning n 0.05,
draining over a FREE east edge, three cells wide with closed sides. The reference is the
1-D kinematic wave q = sqrt(S)/n h^(5/3), solved here on 2000 cells (independent of the engines).

  - ACC and NIT (r = 1, `facerule subedge`) drain the plane's rain within 2 % of the kinematic
    plane at 2 % and 1 % slope, and over the last 20 minutes of rain their edge outflow stays within
    10 % of the steady kinematic flow (before 13.0.0 the friction's old |q| made a two-step cycle:
    pulses up to 8-11 times the steady flow);
  - NIT clips no water (before 13.0.0 it clamped before the rain and added it after: 142 % of
    the rain left the 2 % plane);
  - NIT on its default slope face rule with the depth floor (`nitfloor 1`, 13.2.0) drains the
    plane like the kinematic plane at r = 1 and r = 4 (without it, 5 % and 48 % of the rain left
    the 1 % plane).

Run standalone:  python3 tests/run_tests.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from common import Skip


N, L, DX, NY, MMH, RAIN_S, SIM_S = 0.05, 200.0, 10.0, 3, 36.0, 3600.0, 5400.0


def _need_cpu_build():
    from boann.hydro import backends as mfb
    if not (mfb.prebuilt_available() or mfb.find_compiler()) or os.name == "nt":
        raise Skip("no CPU build of the engine here")


def _hydro():
    from boann import hydro as metalflood
    return os.path.dirname(os.path.abspath(metalflood.__file__))


def _plane(folder, S, extra=(), dx=DX, ny=NY):
    os.makedirs(folder, exist_ok=True)
    nx = int(round(L / dx))
    z = np.tile(100.0 + S * (L - (np.arange(nx) + 0.5) * dx), (ny, 1))
    with open(os.path.join(folder, "dem.asc"), "w") as f:
        f.write("ncols {}\nnrows {}\nxllcorner 0\nyllcorner 0\ncellsize {}\nNODATA_value -9999\n"
                .format(nx, ny, dx))
        np.savetxt(f, z, fmt="%.6f")
    with open(os.path.join(folder, "run.rain"), "w") as f:
        f.write("plane\n4 seconds\n{0:g} 0\n{0:g} {1:g}\n0 {2:g}\n0 {3:g}\n".format(
            MMH, RAIN_S, RAIN_S + 1.0, SIM_S + 3600.0))
    with open(os.path.join(folder, "run.bci"), "w") as f:
        f.write("E 0 {:g} FREE\n".format(ny * dx))
    lines = ["DEMfile dem.asc", "resroot run", "dirroot results", "sim_time {:g}".format(SIM_S),
             "initial_tstep 10", "massint 30", "saveint {:g}".format(SIM_S + 10),
             "fpfric {:g}".format(N), "bcifile run.bci", "rainfall run.rain"] + list(extra)
    par = os.path.join(folder, "run.par")
    with open(par, "w") as f:
        f.write("\n".join(lines) + "\n")
    return par


def _run(par, solver):
    import json
    st = os.path.join(os.path.dirname(par), "stats.json")
    subprocess.run([sys.executable, os.path.join(_hydro(), "boann.py"), "run", par, "--solver",
                    solver, "--backend", "cpu", "--stats-json", st, "-q"], check=True,
                   cwd=os.path.dirname(par))
    with open(st) as f:
        s = json.load(f)
    m = np.loadtxt(os.path.join(os.path.dirname(par), "results", "run.mass"), skiprows=1)
    return s, m[:, 0], m[:, 8]          # Time, Qout (m3/s)


def _kinematic(S, cells=2000):
    """(fraction of the rain that leaves by SIM_S, steady outflow m3/s over the plane's width)."""
    dx = L / cells
    a = np.sqrt(S) / N
    i = MMH / 3.6e6
    h = np.zeros(cells)
    t = out = 0.0
    while t < SIM_S - 1e-9:
        q = a * h ** (5.0 / 3.0)
        c = max(5.0 / 3.0 * a * h.max() ** (2.0 / 3.0), 1e-9)
        dt = min(0.5 * dx / c, 5.0, SIM_S - t)
        r = i if t < RAIN_S else 0.0
        h = np.maximum(h + dt * (r - (q - np.concatenate(([0.0], q[:-1]))) / dx), 0.0)
        out += dt * a * h[-1] ** (5.0 / 3.0)
        t += dt
    return out / (i * RAIN_S * L), i * L * NY * DX


def test_boann_thin_rain_sheet_drains_like_the_kinematic_plane_on_acc_and_nit():
    """ACC and NIT r1 subedge on a 2 % and a 1 % plane: drained share within 2 % of the kinematic
    plane, steady outflow without pulses, no clipped water."""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="boann_sheet_")
    try:
        for S in (0.02, 0.01):
            share, q_ss = _kinematic(S)
            for solver, extra in (("acc", ()), ("nit", ("subgrid 1", "facerule subedge"))):
                par = _plane(os.path.join(d, "{}_{:g}".format(solver, S)), S, extra)
                s, t, qo = _run(par, solver)
                got = s["outflow_m3"] / s["rain_m3"]
                assert abs(got - share) <= 0.02, (solver, S, got, share)
                late = qo[(t >= RAIN_S - 1200.0) & (t <= RAIN_S)]
                assert late.size >= 20, late.size
                assert np.all(np.abs(late / q_ss - 1.0) <= 0.10), (solver, S, late.min() / q_ss,
                                                                    late.max() / q_ss)
                assert s.get("clipped_m3", 0.0) <= 1e-6 * s["rain_m3"], (solver, S, s["clipped_m3"])
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_thin_rain_sheet_moves_on_nit_slope_rule_with_the_depth_floor():
    """NIT's default slope rule with `nitfloor 1` on the 1 % plane, at r = 1 (10 m cells) and r = 4
    (2.5 m DEM, 10 m cells): drained share within 2 % of the kinematic plane; without the floor
    at r = 1 almost nothing leaves."""
    _need_cpu_build()
    d = tempfile.mkdtemp(prefix="boann_floor_")
    try:
        S = 0.01
        share, _q = _kinematic(S)
        for tag, dx, ny, r in (("r1", DX, NY, 1), ("r4", DX / 4.0, NY * 4, 4)):
            par = _plane(os.path.join(d, tag), S, ("subgrid {}".format(r), "nitfloor 1"), dx, ny)
            s, _t, _q = _run(par, "nit")
            got = s["outflow_m3"] / s["rain_m3"]
            assert abs(got - share) <= 0.02, (tag, got, share)
        s, _t, _q = _run(_plane(os.path.join(d, "off"), S, ("subgrid 1",)), "nit")
        assert s["outflow_m3"] / s["rain_m3"] < 0.2, s["outflow_m3"] / s["rain_m3"]
    finally:
        shutil.rmtree(d, True)
