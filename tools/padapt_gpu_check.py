#!/usr/bin/env python3
"""GPU verification of DG2 p-adaptivity (Boann p-adaptive DG2).

Runs on the real GPU (Metal on a Mac, OpenCL on an Arc/AMD/NVIDIA PC -- set
DAMSAFETY_MF_BACKEND=opencl there) the three gates the cloud CPU build cannot
prove about wall time, plus a dam-break speed + accuracy comparison:

  A. all-p1 bit-identity  : 'padaptive_all' forces every wet cell p1, so the
     p-adaptive GPU run must equal ordinary DG2 bit for bit (same result files,
     same mass balance). Proves the p1 code path is the unchanged scheme.
  B. lake at rest all-p0  : a still bowl lake, p-adaptive. The whole lake is calm
     so every tile is p0 (p1_tiles == 0); it must not move (peak speed ~0, surface
     drift within rounding). Proves p0 is well balanced on the GPU.
  C. dam-break front      : a valley flood, uniform DG2 vs p-adaptive DG2 on the
     SAME GPU. Reports engine wall-time speed-up, the wet-footprint CSI of the
     p-adaptive answer against uniform, and that mass closes. Gate: CSI within
     0.005 of 1.0 (>= 0.995) and mass closes; speed is reported but does not gate (the win is
     small -- only the per-cell slope work is skipped -- and is ~1x or a touch slower on a GPU).

Self-contained: every deck is generated here from boann.hydro.cases + numpy, so
no external DEM or lidar is needed. Writes a results block to stdout and to the
path given as --out (default ./PADAPT_GPU_RESULTS.txt).

  TEST=1   small grids + short clock, to check the kit end to end (use in cloud CPU).
  python tools/padapt_gpu_check.py --out PADAPT_GPU_RESULTS.txt
"""
import argparse
import io
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))    # this checkout

from boann.hydro import engine_fv as fve  # noqa: E402
from boann.hydro.cases import valley_deck, write_asc  # noqa: E402

BACKEND = os.environ.get("DAMSAFETY_MF_BACKEND", "auto")
TEST = os.environ.get("TEST", "") not in ("", "0")


def _run(par):
    """DG2 (order 3) on the chosen backend. Clear the tile-skip env toggles so the
    run uses the deck's own p-adaptivity, nothing from the shell."""
    for k in ("DAMSAFETY_MF_SKIP", "DAMSAFETY_MF_CPU_TILES", "DAMSAFETY_MF_TILES"):
        os.environ.pop(k, None)
    return fve.run_par(par, backend=BACKEND, order=3)


def _files(folder):
    """The bytes of every run.* result grid, keyed by extension -- for byte compare."""
    out = {}
    rd = os.path.join(folder, "results")
    for name in sorted(os.listdir(rd)):
        if name.startswith("run."):
            with open(os.path.join(rd, name), "rb") as f:
                out[name] = f.read()
    return out


def _grid(folder, ext):
    return np.loadtxt(os.path.join(folder, "results", "run." + ext), skiprows=6)


def _lake_deck(folder, ny=96, nx=128, dx=10.0, level=12.0, sim_s=1800.0, extra=()):
    """A still lake: a smooth bowl bed, flat surface at `level`, closed walls, no inflow."""
    os.makedirs(folder, exist_ok=True)
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    cy, cx = (ny - 1) / 2.0, (nx - 1) / 2.0
    rr = np.sqrt(((yy - cy) / ny) ** 2 + ((xx - cx) / nx) ** 2)
    z = 2.0 + 18.0 * rr * rr
    z += 0.05 * np.sin(xx * 0.5) * np.cos(yy * 0.6)
    write_asc(os.path.join(folder, "run.dem.asc"), z, 0.0, 0.0, dx)
    write_asc(os.path.join(folder, "run.start"), np.maximum(level - z, 0.0), 0.0, 0.0, dx)
    lines = ["DEMfile run.dem.asc", "resroot run", "dirroot results",
             "sim_time {:.1f}".format(sim_s), "initial_tstep 5.0", "massint 300.0",
             "saveint {:.1f}".format(sim_s + 10.0), "fpfric 0.03", "startfile run.start"]
    with open(os.path.join(folder, "run.par"), "w") as f:
        f.write("\n".join(lines + list(extra)) + "\n")
    return os.path.join(folder, "run.par")


def _basin_deck(folder, ny=256, nx=320, dx=10.0, level=6.0, peak_cms=400.0,
                sim_s=3 * 3600.0, extra=()):
    """A wide, nearly flat basin pre-filled to a still level `level`, ringed by a higher rim,
    with one point inflow at the west edge. This is the geometry p-adaptivity is built for: a
    large calm water body (p0) with a thin advancing wave (p1) from the inflow. Most on-tiles
    stay first order; only the wave front and the inflow run full DG2."""
    os.makedirs(folder, exist_ok=True)
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    z = np.full((ny, nx), 1.0)
    z += 0.001 * (nx - xx) * dx                       # a gentle 0.1% tilt, west high
    z += 0.03 * np.sin(xx * 0.3) * np.cos(yy * 0.25)  # a little bed roughness
    rim = (yy < 2) | (yy > ny - 3) | (xx < 2) | (xx > nx - 3)
    z[rim] = level + 8.0                              # a wall around the basin (closed)
    xll, yll = 500000.0, 5200000.0
    write_asc(os.path.join(folder, "run.dem.asc"), z, xll, yll, dx)
    h0 = np.maximum(level - z, 0.0)                   # flat still surface over the basin floor
    write_asc(os.path.join(folder, "run.start"), h0, xll, yll, dx)
    lines = ["DEMfile run.dem.asc", "resroot run", "dirroot results",
             "sim_time {:.1f}".format(sim_s), "initial_tstep 5.0", "massint 300.0",
             "saveint {:.1f}".format(sim_s + 10.0), "fpfric 0.04",
             "startfile run.start", "bcifile run.bci", "bdyfile run.bdy"]
    with open(os.path.join(folder, "run.par"), "w") as f:
        f.write("\n".join(lines + list(extra)) + "\n")
    r_src = ny // 2
    x_src = xll + 2.5 * dx
    y_src = yll + ny * dx - (r_src + 0.5) * dx
    with open(os.path.join(folder, "run.bci"), "w") as f:
        f.write("P {:.3f} {:.3f} QVAR wave\n".format(x_src, y_src))
    t = np.array([0.0, 0.25, 0.6, 1.0, 1.6, 2.4, 10.0]) * 3600.0
    q = np.array([0.0, 0.6, 1.0, 0.7, 0.3, 0.0, 0.0]) * peak_cms
    with open(os.path.join(folder, "run.bdy"), "w") as f:
        f.write("wave inflow\nwave\n{} seconds\n".format(len(t)))
        for tv, qv in zip(t, q):
            f.write("{:.6f} {:.1f}\n".format(qv / dx, tv))
    return os.path.join(folder, "run.par")


def _opencl_is_gpu():
    """True/False if the OpenCL device the engine would pick is a GPU, else None if it can't be
    told. Reuses the backend's own device list + picker, so it sees exactly the device that ran
    (same DAMSAFETY_MF_CL_DEVICE, same 'first GPU else first of any kind' rule). The is_gpu flag
    is CL_DEVICE_TYPE_GPU, so a CPU OpenCL runtime (e.g. PoCL) reports False."""
    try:
        from boann.hydro import opencl_backend as ocl
        return bool(ocl._pick(ocl.devices())[4])
    except Exception:
        return None


def _csi(du, dp, thr):
    valid = (du != -9999.0) & (dp != -9999.0)
    wu, wp = du[valid] > thr, dp[valid] > thr
    inter = np.logical_and(wu, wp).sum()
    union = np.logical_or(wu, wp).sum()
    return (inter / float(union)) if union else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="PADAPT_GPU_RESULTS.txt")
    args = ap.parse_args()

    log = io.StringIO()

    def say(*a):
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        log.write(line + "\n")

    d = tempfile.mkdtemp(prefix="padapt_gpu_")
    ok = True

    # grid / clock: a real GPU test at 10 m, a quick kit check at TEST=1
    if TEST:
        fny, fnx, fsim = 90, 210, 1800.0
        lny, lnx, lsim = 48, 64, 600.0
        bny, bnx, bsim = 96, 128, 1800.0
    else:
        fny, fnx, fsim = 320, 760, 3.0 * 3600.0
        lny, lnx, lsim = 96, 128, 1800.0
        bny, bnx, bsim = 256, 320, 3.0 * 3600.0

    say("# DG2 p-adaptivity -- GPU verification")
    say("# backend asked: {}   TEST={}".format(BACKEND, int(TEST)))
    say("")

    # ---- Gate A: all-p1 bit-identity -------------------------------------------------
    say("## A. all-p1 == uniform DG2, bit for bit")
    fu = os.path.join(d, "A_uniform")
    fa = os.path.join(d, "A_allp1")
    su = _run(valley_deck(fu, ny=fny, nx=fnx, dx=10.0, sim_s=fsim))
    sa = _run(valley_deck(fa, ny=fny, nx=fnx, dx=10.0, sim_s=fsim, extra=("padaptive_all",)))
    ran = su["backend"]
    say("   backend ran: {} / {}".format(ran, su["device"]))
    fiu, fia = _files(fu), _files(fa)
    bit = fiu.keys() == fia.keys() and all(fiu[k] == fia[k] for k in fiu)
    mass = all(su.get(k) == sa.get(k)
               for k in ("injected_m3", "outflow_m3", "final_volume_m3", "steps"))
    say("   result files identical: {}    mass/steps identical: {}".format(bit, mass))
    say("   -> {}".format("PASS" if (bit and mass) else "FAIL"))
    ok = ok and bit and mass
    say("")

    # ---- Gate B: lake at rest, all p0 ------------------------------------------------
    say("## B. lake at rest stays all-p0 and still")
    fl = os.path.join(d, "B_lake")
    sl = _run(_lake_deck(fl, ny=lny, nx=lnx, level=12.0, sim_s=lsim, extra=("padaptive",)))
    depth = _grid(fl, "max")
    spd = _grid(fl, "maxVc")
    z = np.loadtxt(os.path.join(fl, "run.dem.asc"), skiprows=6)
    wet = depth > 0.0
    drift = float(np.max(np.abs((z + depth)[wet] - 12.0))) if wet.any() else 0.0
    vmax = float(np.max(spd[wet])) if wet.any() else 0.0
    all_p0 = sl.get("on_tiles", 0) > 0 and sl.get("p1_tiles", 1) == 0
    gate_b = all_p0 and vmax < 5.0e-4 and drift < 1.5e-3
    say("   on_tiles {}  p1_tiles {}  (all p0: {})".format(
        sl.get("on_tiles"), sl.get("p1_tiles"), all_p0))
    say("   peak speed {:.3e} m/s   surface drift {:.3e} m".format(vmax, drift))
    say("   -> {}".format("PASS" if gate_b else "FAIL"))
    ok = ok and gate_b
    say("")

    # ---- Gate C: dam-break front, speed + CSI ----------------------------------------
    say("## C. basin flood (calm pool + advancing wave): uniform DG2 vs p-adaptive DG2 (same GPU)")
    fcu = os.path.join(d, "C_uniform")
    fcp = os.path.join(d, "C_padapt")
    t0 = time.perf_counter()
    scu = _run(_basin_deck(fcu, ny=bny, nx=bnx, dx=10.0, sim_s=bsim))
    tu = time.perf_counter() - t0
    t0 = time.perf_counter()
    scp = _run(_basin_deck(fcp, ny=bny, nx=bnx, dx=10.0, sim_s=bsim, extra=("padaptive",)))
    tp = time.perf_counter() - t0
    du, dp = _grid(fcu, "max"), _grid(fcp, "max")
    csi = _csi(du, dp, 0.05)
    valid = (du != -9999.0) & (dp != -9999.0)
    both = valid & (du > 0.05) & (dp > 0.05)
    rms = float(np.sqrt(np.mean((du[both] - dp[both]) ** 2))) if both.any() else 0.0
    # engine wall time (the stepping loop), and the whole-call wall time as a cross-check
    ew_u, ew_p = scu["wall_s"], scp["wall_s"]
    sp_engine = ew_u / ew_p if ew_p else 0.0
    sp_call = tu / tp if tp else 0.0
    tol = 1.0e-3 * max(scp["injected_m3"], 1.0) + 1.0
    mass_ok = abs(scp.get("mass_error_m3", 0.0)) <= tol
    engaged = 0 < scp.get("p1_tiles", 0) < scp.get("on_tiles", 0)
    # Correctness gate: the answer matches uniform DG2 and mass closes, and the adaptivity
    # actually dropped order on part of the pool. Speed is reported (below) but does not gate
    # the kit: the win is small (~1.05-1.15x at best, scaling with the p0 share) and depends on how
    # calm the pool is and on the GPU -- a CPU run, a mostly-active deck, or a memory-bound GPU can
    # show ~1x (or a touch slower) without anything being wrong.
    gate_c = csi >= 0.995 and mass_ok and engaged
    say("   cells {}   steps uniform {} / p-adapt {}".format(
        scu["cells"], scu["steps"], scp["steps"]))
    p0 = scp.get("on_tiles", 0) - scp.get("p1_tiles", 0)
    say("   on_tiles {}  p1_tiles {}  p0_tiles {}  (p-adaptivity engaged: {})".format(
        scp.get("on_tiles"), scp.get("p1_tiles"), p0, engaged))
    say("   wet-footprint CSI vs uniform {:.4f}   depth RMS {:.4f} m   mass err {:.3g} m3".format(
        csi, rms, scp.get("mass_error_m3", 0.0)))
    say("   CORRECTNESS gate (CSI>=0.995, mass closes, order dropped) -> {}".format(
        "PASS" if gate_c else "FAIL"))
    say("   speed (reported, does not gate):")
    say("     engine wall  uniform {:.2f} s   p-adapt {:.2f} s   speed-up {:.2f}x".format(
        ew_u, ew_p, sp_engine))
    say("     call   wall  uniform {:.2f} s   p-adapt {:.2f} s   speed-up {:.2f}x".format(
        tu, tp, sp_call))
    say("     expected win is small and scales with the p0 share: only the per-cell slope work (one")
    say("     k_cont sub-block) is skipped -- the dominant interface Riemann sweep, global dt and both")
    say("     RK2 stages run for p0 and p1 alike. ~1.05-1.15x on a calm CPU pool; ~1.0x or a touch")
    say("     slower on a memory-bound GPU, so a mostly-active or GPU run showing ~1x is not a fault.")
    ok = ok and gate_c
    say("")

    # This kit exists to confirm the GPU path. A CPU run (non-Mac default, or a Metal
    # fall-back) can satisfy every numerical gate, so outside TEST mode the run must
    # actually be on a GPU or the whole thing is reported FAIL -- a CPU pass is not a
    # GPU confirmation. TEST mode is the explicit CPU self-check and is exempt.
    # Metal only ever exposes a GPU device. OpenCL's kind is 'opencl' even for a CPU OpenCL
    # runtime (PoCL) or a CPU device picked by DAMSAFETY_MF_CL_DEVICE, so confirm the chosen
    # device is actually a GPU (CL_DEVICE_TYPE_GPU) before counting it.
    if ran == "metal":
        on_gpu = True
    elif ran == "opencl":
        on_gpu = _opencl_is_gpu() is True
    else:
        on_gpu = False
    if TEST:
        say("# backend: {} (TEST self-check -- GPU not required)".format(ran))
    elif on_gpu:
        say("# backend: {} -- real GPU, good.".format(ran))
    else:
        ok = False
        if ran == "opencl":
            say("# backend: opencl but the chosen device is NOT a GPU (CPU OpenCL / PoCL, or a")
            say("#   CPU picked by DAMSAFETY_MF_CL_DEVICE). A CPU run cannot confirm the GPU path,")
            say("#   so this is a FAIL. Point DAMSAFETY_MF_CL_DEVICE at a GPU, or use TEST=1.")
        else:
            say("# backend: {} -- NOT a GPU. This kit must run on Metal (Mac) or an OpenCL".format(ran))
            say("#   GPU (BACKEND=opencl). A CPU run cannot confirm the GPU path, so this is a FAIL.")
            say("#   To only check the kit's logic on CPU, run with TEST=1.")

    say("# OVERALL: {}".format("PASS" if ok else "FAIL (see above)"))
    with open(args.out, "w") as f:
        f.write(log.getvalue())
    say("")
    say("# wrote {}".format(os.path.abspath(args.out)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
