#!/usr/bin/env python3
"""GPU timing of the 8-cell dry-skip tiles (Boann 17.0.9) against the 16-cell tiles (17.0.8).

The two commits it compares were made when those versions were still numbered 17.0.8 and 17.0.7,
and the run lines and the header of the result file say so.

The cloud CPU build shows that 8-cell tiles give the same result files and run fewer cells. It
cannot show what they cost or gain on a GPU, where the tile buffers are four times larger and the
marks are redrawn more often on FV2, fv2h and DG2. This script answers that on the machine it is
run on: Metal on a Mac, OpenCL on a PC (set DAMSAFETY_MF_BACKEND=opencl there).

For each of FV1, fv2h, FV2 and DG2 it runs two generated floods (a valley, where the water fills a
small part of the grid, and a point inflow on a plain, where it fills most of it) on both versions
of the engine, turn about, each in its own process, and reports

  - whether the result files of the two versions are the same byte for byte (the gate), and
  - the engine time of each and their ratio (reported, not a gate).

The two versions are unpacked from this clone's own history (`git archive`), so nothing here is
built or installed. Needs Python 3 with numpy, and git.

  python tools/tile_gpu_check.py --out TILE_GPU_RESULTS.txt

  SIZE=small|medium   grid of the floods: 150,000 or 1.1 million cells (default medium)
  REPS=n              runs of each version of each flood (default 2; the fastest counts)
  SOLVERS=fv,dg2      a subset of fv,fv2h,fv2,dg2
  TEST=1              small grid, short clock, CPU build: checks the kit end to end, no GPU needed
"""
import argparse
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

OLD = ("16-cell", "3b6e2c890c02375ac84ef584b5f13f269a0ea40f")      # the CPU loop alone; numbered 17.0.7 in that commit, 17.0.8 on main
NEW = ("8-cell", "3b6a860bd86c64582fabc145b302020e2ea78ae5")       # with the 8-cell tiles; numbered 17.0.8 in that commit, 17.0.9 on main
PR_REF = "refs/pull/86/head"                                       # holds both commits for good

GRIDS = ("run.max", "run.maxVc", "run.maxDV", "run.inittm", "run.maxtm", "run.mxe", "run.mass")
ALL_SOLVERS = ("fv", "fv2h", "fv2", "dg2")
CASES = ("valley", "compact")
MARK = "TILEKIT "


def _child(root, solver, size, case, out, scale, backend):
    """One run of one version, in this process: print one line of JSON."""
    import warnings
    warnings.simplefilter("ignore")
    for k in ("DAMSAFETY_MF_SKIP", "DAMSAFETY_MF_CPU_TILES", "DAMSAFETY_MF_TILES"):
        os.environ.pop(k, None)
    sys.path.insert(0, root)
    from boann.hydro import backends, bench, cli
    from boann.hydro.version import BOANN_VERSION
    bench.SIZES[size]["sim_s"] *= scale
    shutil.rmtree(out, True)
    par = bench._deck(out, size, case)
    t0 = time.time()
    st = cli.run(par, solver=cli.solver_key(solver), backend=backend, quiet=True, products="none")
    total = time.time() - t0
    files = {}
    for name in GRIDS:
        p = os.path.join(out, "results", name)
        if os.path.isfile(p):
            with open(p, "rb") as f:
                files[name] = hashlib.sha256(f.read()).hexdigest()[:16]
    is_gpu = None
    if st["backend"] == "metal":
        is_gpu = True
    elif st["backend"] == "opencl":
        try:
            from boann.hydro import opencl_backend as ocl
            is_gpu = bool(ocl._pick(ocl.devices())[4])
        except Exception:
            is_gpu = None
    print(MARK + json.dumps({
        "version": BOANN_VERSION, "tile": backends.TILE, "backend": st["backend"],
        "device": str(st["device"]), "is_gpu": is_gpu, "steps": st["steps"],
        "cells": st.get("cells", st.get("coarse_cells")), "engine_s": st["wall_s"], "total_s": round(total, 2),
        "cell_steps": st.get("cell_steps"), "mass_error_m3": st.get("mass_error_m3"),
        "files": files}))


def _git(*args, **kw):
    return subprocess.run(["git", "-C", REPO] + list(args), stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, **kw)


def _unpack(sha, folder):
    """The engine as of commit `sha`, unpacked into `folder`."""
    if _git("cat-file", "-e", sha + "^{commit}").returncode != 0:
        _git("fetch", "-q", "origin", PR_REF)
    if _git("cat-file", "-e", sha + "^{commit}").returncode != 0:
        _git("fetch", "-q", "origin", sha)
    r = _git("archive", "--format=tar", sha, "boann")
    if r.returncode != 0:
        raise SystemExit("cannot read commit {} from this clone: {}".format(
            sha[:7], r.stderr.decode(errors="replace").strip()))
    shutil.rmtree(folder, True)
    os.makedirs(folder)
    base = os.path.realpath(folder)
    with tarfile.open(fileobj=io.BytesIO(r.stdout)) as tf:
        for m in tf.getmembers():
            # plain files and folders only, and none that would land outside `folder`
            dest = os.path.realpath(os.path.join(base, m.name))
            if dest != base and not dest.startswith(base + os.sep):
                raise SystemExit("commit {} holds a path outside the package: {}".format(sha[:7], m.name))
            if m.isdir():
                os.makedirs(dest, exist_ok=True)
            elif m.isfile():
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with tf.extractfile(m) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def _run(root, solver, size, case, out, scale, backend):
    cmd = [sys.executable, os.path.abspath(__file__), "--child", root, solver, size, case, out,
           repr(scale), backend]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for line in r.stdout.decode(errors="replace").splitlines():
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])
    tail = (r.stderr.decode(errors="replace").strip().splitlines() or ["no output"])[-3:]
    return {"error": " | ".join(tail)}


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        a = sys.argv[2:]
        return _child(a[0], a[1], a[2], a[3], a[4], float(a[5]), a[6])
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="TILE_GPU_RESULTS.txt")
    ap.add_argument("--work", default=os.path.join(REPO, "_tile_gpu_work"))
    args = ap.parse_args()

    test = os.environ.get("TEST", "") not in ("", "0")
    backend = "cpu" if test else os.environ.get("DAMSAFETY_MF_BACKEND", "auto")
    size = "small" if test else os.environ.get("SIZE", "medium")
    scale = 0.1 if test else float(os.environ.get("SIM", "1.0"))
    reps = max(1, int(os.environ.get("REPS", "2")))
    solvers = [s for s in os.environ.get("SOLVERS", ",".join(ALL_SOLVERS)).split(",") if s]
    bad = [s for s in solvers if s not in ALL_SOLVERS]
    if bad or size not in ("small", "medium", "large"):
        raise SystemExit("unknown solver or size: {} {}".format(bad, size))

    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say("# Boann dry-skip tiles on a GPU: 16-cell (commit {}) against 8-cell (commit {})".format(
        OLD[1][:7], NEW[1][:7]))
    say("# {}   {} {}   python {}".format(time.strftime("%Y-%m-%d %H:%M"), platform.system(),
                                          platform.machine(), platform.python_version()))
    say("# backend asked: {}   size: {}   runs of each: {}   TEST={}".format(
        backend, size, reps, int(test)))
    work = os.path.abspath(args.work)
    roots = {}
    for label, sha in (OLD, NEW):
        roots[label] = os.path.join(work, "engine_" + label.split("-")[0])
        _unpack(sha, roots[label])
    say()

    rows, ok, gpu_ok, device = [], True, True, None
    t_all = time.time()
    for solver in solvers:
        for case in CASES:
            got = {OLD[0]: [], NEW[0]: []}
            for rep in range(reps):
                order = (OLD[0], NEW[0]) if rep % 2 == 0 else (NEW[0], OLD[0])
                for label in order:
                    r = _run(roots[label], solver, size, case, os.path.join(work, "run_" + label),
                             scale, backend)
                    got[label].append(r)
                    if "error" in r:
                        say("  {:5s} {:8s} {:8s} run {}  ERROR: {}".format(
                            solver, case, label, rep + 1, r["error"]))
                        continue
                    device = device or "{} / {}".format(r["backend"], r["device"])
                    if not test and r["is_gpu"] is not True:
                        gpu_ok = False
                    say("  {:5s} {:8s} {:8s} run {}  engine {:8.2f} s  steps {:6d}  cell-steps {}  "
                        "[{:.0f} min so far]".format(
                            solver, case, label, rep + 1, r["engine_s"], r["steps"],
                            r["cell_steps"], (time.time() - t_all) / 60.0))
            a = [r for r in got[OLD[0]] if "error" not in r]
            b = [r for r in got[NEW[0]] if "error" not in r]
            failed = sum(1 for rs in got.values() for r in rs if "error" in r)
            if failed:
                ok = False          # one run that stops fails the check, whatever its twin did
            if not a or not b:
                rows.append((solver, case, None, None, "RUN FAILED"))
                continue
            # a file that differs between two runs of ONE version varies on this GPU by itself;
            # it says nothing about the tiles, so it is named and left out of the comparison
            shaky = sorted(n for n in GRIDS for rs in (a, b)
                           if len({r["files"].get(n) for r in rs}) > 1)
            diff = sorted(n for n in GRIDS if n not in shaky
                          and a[0]["files"].get(n) != b[0]["files"].get(n))
            if a[0]["version"] == b[0]["version"] or a[0]["tile"] == b[0]["tile"]:
                verdict, ok = "SAME ENGINE TWICE (kit fault)", False
            elif diff or a[0]["steps"] != b[0]["steps"]:
                verdict, ok = "DIFFERENT: " + (", ".join(diff) or "step count"), False
            elif shaky:
                verdict = "same (not compared, vary run to run here: {})".format(
                    ", ".join(sorted(set(shaky))))
            else:
                verdict = "same"
            if failed:
                verdict += "; {} RUN(S) FAILED".format(failed)
            rows.append((solver, case, min(r["engine_s"] for r in a),
                         min(r["engine_s"] for r in b), verdict))

    say()
    say("# device: {}".format(device))
    say("# engine seconds, the fastest of {} run(s) each; above 1.00 the 8-cell tiles are faster".format(reps))
    say("# {:6s} {:8s} {:>10s} {:>10s} {:>8s}   result files".format(
        "solver", "flood", "16-cell", "8-cell", "ratio"))
    for solver, case, ta, tb, verdict in rows:
        if ta is None:
            say("  {:6s} {:8s} {:>10s} {:>10s} {:>8s}   {}".format(solver, case, "-", "-", "-", verdict))
        else:
            say("  {:6s} {:8s} {:10.2f} {:10.2f} {:8.2f}   {}".format(
                solver, case, ta, tb, ta / tb if tb > 0 else float("nan"), verdict))
    say()
    if test:
        say("# TEST self-check on the CPU build: this is not a GPU timing.")
    elif not gpu_ok:
        ok = False
        say("# NOT A GPU: at least one run was on a CPU device. On a PC set DAMSAFETY_MF_BACKEND=opencl")
        say("# and, if a CPU OpenCL device is first, DAMSAFETY_MF_CL_DEVICE=<n> (`python boann.py devices`).")
    say("# total {:.0f} min".format((time.time() - t_all) / 60.0))
    say("# OVERALL: {}".format("PASS (result files the same on both tile sizes)" if ok
                               else "FAIL (see above)"))
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    for label in (OLD[0], NEW[0]):
        shutil.rmtree(os.path.join(work, "run_" + label), True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
