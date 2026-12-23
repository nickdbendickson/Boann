"""Boann ACC on the three-humps dam break (LISFLOOD-FP test T03; DWR_Plugins
tools/validation/benchmarks/cases/humps_dambreak): why the float64 CPU engine and the float32
GPU kernels (OpenCL, Metal) give different peak-depth grids on it, and what is held.

Up to Boann 14.19.1 the two were 0.11 m RMSE (0.59 m at most) apart at theta 1, the Runner's ACC
default, on every GPU and in the float32 C++ build of the same kernels alike: the scheme rang behind
the front, and the ringing amplified round-off. Moving ONE cell of the float64 run by 1e-12 m gave
0.07 to 0.12 m RMSE. Most of that ringing came from the changing time step. Since 15.0.0 the step is
held (kernels_acc9.metal a9_step), and on the 2250-cell copy here
- theta 1: 1e-12 m in one cell moves the peak depth by 0.4 to 9 mm RMSE by cell (13 cm at most)
  and 1e-6 m by 15 mm; float32 is within 24 mm (13 cm at most) of float64. Better, not cured: the scheme has no
  advection term and still overshoots behind such a front;
- theta 0.7 (de Almeida et al. 2012): 1e-12 m moves nothing and float32 is within 4 mm (2 cm at most).

OpenCL gives the float32 C++ build's grids bit for bit (PoCL here; an Intel Arc up to 14.19.1).
So the tests hold a tight float32-versus-float64 band at theta 0.7, a wider one at theta 1, and that
round-off stays small. Every test skips where its compiler or device is missing."""
import base64
import os
import shutil
import tempfile
import zlib

import numpy as np

from boann.hydro import engine_acc9 as e9
from common import Skip, need_cpu_build

NY, NX, DX = 30, 75, 1.0
SIM, N_FRIC = 60.0, 0.018
DEPTH = 1.875

# humps.dem of the benchmark (three humps on a flat floor, 0 to 2.76 m), in micrometres as int32,
# zlib and base64: 2250 cells, each within 5e-7 m of the file.
_HUMPS_Z = (
    "eNrtmm1ojWEYx//P85zt7OzsONtsc+wcY7J1IkpqXvKBlJdPSI4p4QMSLWEtIRS1qXlr5iVNKfO6Rkh5mSx5SVKS"
    "EgktbzXvIx+I53fviw++UOTsea66uq/7uv7/68Pd9Vz39TznSH9HNoal1gbpy0VLo2xHR2IBVb0PqGZthupbMszK"
    "Hj9xcODheU1epKT2Vd3nNLcqoBPu+XxsyVQiFdTJHUGzssdPHBx4eF4SaqPynnSsyjZ1w3nMSQT1fFqWzpWH1Fwd"
    "Mit7/MTBgYfnpdpaWiElZllamnTMc0b9cC5vroc0tCNbN6eHzcoeP3Fw4A2vwjtn9XKh1On2n977HdOXeN6oI87n"
    "86Ic7e0dMSt7/MTBgYcH/1diu/W2Zr7UeF/aU2gZxcZnp2ktWjVS7WNLqWuO6eP0J5476olz+voyYlb2+ImDAw8P"
    "/s+yPSlFH0iLH1m612Vr6gdHM1YGjGLjIwYGrFfr6s5KaXKbpSWnHDltGSqfFVTliiyVOiGj2PiIgQELx2v9KrFR"
    "Ck2x9f1TQKObgjr2JKRlLWF1dObo+o6IUWx8xMCAhQPXK/fg6pnS8GJbnSPdenFrZ/jcsHY+i8h5G1XlvDy1luQb"
    "xcZHDAxYOHDJ4YX5Km+ipfluP7o7OEsb3LqJPO+l2kt5aigs0Jirhbp1pMgoNj5iYMDCgUuOdKmtP53b9y2Qmm/Y"
    "2nUrUweuZKt5Wy89dWvoTKpQubkxJYqKFR0WN4qNjxgYsHDgkoNc6SAF8e7zol54vuhH9G/uO1b2+ImDA4+0lVma"
    "7dbF+vNZeuf2oyYrTw9fFSh/S0wj2uOqG1eilqP9jWLjIwYGLBy45CBXOs3wPFf0Ifo29xxzASt7/MR/ntUvtFv6"
    "djFDh4Zka5tbJ9Ud+RpS0kd1bh01vy/RvPhAPYkMMoqNjxgYsHDgkoNc6fjew/3GPMD8xMr+V+8zG0ptfa7N1Lrc"
    "sHY3RrXc7Uen62Pa1JVQ69hSHa4oU7wsaRQbHzEwYOHAJQe5erLcHm9rs9tv+rj32us3UR1cV6CanL46vaufLscG"
    "6uz6cp3IH2wUGx8xMGDhwCUHufy66nl15fcr/x705yt/bvffB3vG+6D/ncH/fuV/F/W/t/u/4/Q88X8f/LfzlZfE"
    "/z/D70nS7TupXEtnJtg6PslRdTSgAVsDOnCue2WPnzi45H/ep34ABlYczg=="
)


def _terrain():
    q = np.frombuffer(zlib.decompress(base64.b64decode(_HUMPS_Z)), dtype="<i4")
    return (q.astype(np.float64) / 1e6).reshape(NY, NX)


def _start():
    """The reservoir: 1.875 m in columns 0-14, half that in column 15, dry beyond."""
    w = np.zeros((NY, NX))
    w[:, :15] = DEPTH
    w[:, 15] = DEPTH / 2.0
    return w


def _asc(path, a, fmt):
    with open(path, "w", encoding="utf-8") as f:
        f.write("ncols {}\nnrows {}\nxllcorner 0\nyllcorner 0\ncellsize {}\nNODATA_value -9999\n"
                .format(NX, NY, DX))
        np.savetxt(f, a, fmt=fmt)


class Humps:
    """The deck in a temporary folder; run() writes one results folder per call."""

    def __init__(self):
        self.d = tempfile.mkdtemp(prefix="acc_humps_")
        _asc(os.path.join(self.d, "humps.dem"), _terrain(), "%.6f")

    def run(self, backend, res, theta=1.0, bump=0.0):
        """ACC on `backend` into folder `res`; bump m added to the depth of cell (15, 5) at t = 0."""
        start = _start()
        start[15, 5] += bump
        _asc(os.path.join(self.d, res + ".wd"), start, "%.17g")
        lines = ["DEMfile humps.dem", "startfile {}.wd".format(res), "dirroot " + res,
                 "resroot r", "sim_time {:g}".format(SIM), "initial_tstep 10", "massint 1",
                 "saveint 1e9", "fpfric {:g}".format(N_FRIC), "elevoff", "acceleration"]
        if theta != 1.0:
            lines.append("theta {:g}".format(theta))
        par = os.path.join(self.d, res + ".par")
        with open(par, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        stats = e9.run_par(par, backend=backend)
        a = np.loadtxt(os.path.join(self.d, res, "r.max"), skiprows=6)
        return a, stats

    def close(self):
        shutil.rmtree(self.d, True)


def _opencl_device():
    from boann.hydro import opencl_backend as ob
    ok, why = ob.opencl_available()
    if not ok:
        raise Skip("no OpenCL device here ({})".format(why))


def _rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def _wet_mismatch(a, b, thr=0.05):
    wa, wb = a > thr, b > thr
    return float((wa ^ wb).sum()) / max(int((wa | wb).sum()), 1)


def _volume_closed(stats):
    return abs(stats["final_volume_m3"] - stats["initial_volume_m3"]) / stats["initial_volume_m3"]


def test_acc_humps_well_conditioned_float32_matches_float64():
    """theta 0.7: float32 (the CPU build of the GPU kernels) is within 1 cm RMSE and 5 cm of
    float64 on the peak depth (measured: 3.4 mm and 19 mm)."""
    need_cpu_build()
    h = Humps()
    try:
        a, sa = h.run("cpu", "f64", theta=0.7)
        b, sb = h.run("cpu32", "f32", theta=0.7)
        assert _rmse(a, b) < 0.01, _rmse(a, b)
        assert np.abs(a - b).max() < 0.05, np.abs(a - b).max()
        assert abs(sa["steps"] - sb["steps"]) <= max(3, sa["steps"] // 100), (sa["steps"], sb["steps"])
        assert _volume_closed(sb) < 1e-6, sb
    finally:
        h.close()


def test_acc_humps_well_conditioned_opencl_matches_float64():
    """The same band for the OpenCL kernels, where a device is here."""
    need_cpu_build()
    _opencl_device()
    h = Humps()
    try:
        a, _ = h.run("cpu", "f64", theta=0.7)
        b, sb = h.run("opencl", "gpu", theta=0.7)
        assert _rmse(a, b) < 0.01, _rmse(a, b)
        assert np.abs(a - b).max() < 0.05, np.abs(a - b).max()
        assert _volume_closed(sb) < 1e-6, sb
    finally:
        h.close()


def test_acc_humps_theta1_keeps_round_off_small():
    """A 1e-12 m change in one cell of the float64 run moves the peak depth by under 2 cm RMSE at
    theta 1, the Runner's default (measured with 40 cells and sizes: 0.4 to 9 mm, 0.13 m at most in a
    cell; 0.07 to 0.10 m up to 14.19.1, whose changing step set the front ringing), and by nothing at
    theta 0.7."""
    need_cpu_build()
    h = Humps()
    try:
        a, _ = h.run("cpu", "f64")
        for k, bump in enumerate((1e-12, -1e-12)):
            p, _ = h.run("cpu", "bump{}".format(k), bump=bump)
            assert _rmse(a, p) < 0.02, ("theta 1 amplifies round-off again", bump, _rmse(a, p))
            assert np.abs(a - p).max() < 0.25, (bump, np.abs(a - p).max())
        a7, _ = h.run("cpu", "f64_7", theta=0.7)
        p7, _ = h.run("cpu", "bump_7", theta=0.7, bump=1e-12)
        assert _rmse(a7, p7) < 1e-3, _rmse(a7, p7)
    finally:
        h.close()


def _theta1_band(a, b):
    """What float32 and float64 share at theta 1 (measured: 0.024 m RMSE, 0.13 m at most, 0.05 % of
    the wet cells; 0.11 m, 0.59 m and 0.2 % up to 14.19.1)."""
    assert _rmse(a, b) < 0.08, _rmse(a, b)
    assert np.abs(a - b).max() < 0.5, np.abs(a - b).max()
    assert _wet_mismatch(a, b) < 0.01, _wet_mismatch(a, b)
    assert abs(a.mean() - b.mean()) < 0.01 * a.mean(), (a.mean(), b.mean())


def test_acc_humps_theta1_float32_matches_float64():
    """theta 1: float32 and float64 keep the water (volume to 1e-6) and agree within the band above."""
    need_cpu_build()
    h = Humps()
    try:
        a, sa = h.run("cpu", "f64")
        b, sb = h.run("cpu32", "f32")
        _theta1_band(a, b)
        assert _volume_closed(sa) < 1e-9 and _volume_closed(sb) < 1e-6, (sa, sb)
    finally:
        h.close()


def test_acc_humps_theta1_opencl_matches_float64():
    """The same band for OpenCL against float64, and against the float32 CPU build (another GPU may
    fuse multiply-adds differently, so no equality is held)."""
    need_cpu_build()
    _opencl_device()
    h = Humps()
    try:
        a, _ = h.run("cpu", "f64")
        c, _ = h.run("cpu32", "f32")
        g, sg = h.run("opencl", "gpu")
        for ref in (a, c):
            _theta1_band(ref, g)
        assert _volume_closed(sg) < 1e-6, sg
    finally:
        h.close()
