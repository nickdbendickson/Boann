#!/usr/bin/env python3
"""GPU timing of one Boann commit against another: same result files? which is faster?

Written for Boann 17.1.2 against 17.1.1. On the cloud CPU build 17.1.2 gives the same result
files and FV2 and DG2 run a thin flood 1.4 to 1.7 times faster. What it gains on a GPU cannot be
measured there, and part of it is for a GPU alone (thread groups with nothing to do return at
once, fewer tile lookups, one dispatch less a step on DG2, fewer atomics on one address). This
script answers that on the machine it is run on: Metal on a Mac, OpenCL on a PC (set
DAMSAFETY_MF_BACKEND=opencl there).

For each of FV1, fv2h, FV2 and DG2 it runs two generated floods (a valley, where the water fills a
small part of the grid, and a point inflow on a plain, where it fills most of it) on both commits,
turn about, each in its own process, and reports

  - whether the result files of the two commits are the same byte for byte (the gate), and
  - the engine time of each and their ratio (reported, not a gate).

The two engines are unpacked from this clone's own history (`git archive`), so nothing here is
built or installed. Needs Python 3 with numpy, and git.

  python tools/gpu_ab_check.py --out GPU_AB_RESULTS.txt

  --old SHA           the commit to compare against (default: main at Boann 17.1.1)
  --new SHA           the commit under test (default: the commit this clone has checked out)
  SIZE=small|medium   grid of the floods: 150,000 or 1.1 million cells (default medium)
  REPS=n              runs of each commit of each flood (default 2; the fastest counts)
  SOLVERS=fv,dg2      a subset of fv,fv2h,fv2,dg2 (and acc; with CPU=1 also nit,subfv,fvq,accq)
  TEST=1              small grid, short clock, CPU build: checks the kit end to end, no GPU needed

CPU=1 times the CPU build in place of a GPU. Boann 17.1.3 changed how the CPU build shares the
rows of a flood between its cores (ACC, FV1, FV2, fv2h, DG2), and 17.1.5 keeps one team of
threads for a batch of steps. What those gain depends on the number of cores and on the OpenMP
runtime the compiler brings (17.1.5 is meant for Windows above all, and was not timed there), so
they are worth timing on the machine that runs the floods; 17.1.6 works the friction's depth to
the 4/3 out without MinGW-w64's slow powf, which only a Windows machine can time; 18.0.1 brings
NIT, the sub-grid FV and the two quadtree solvers into the team of threads (time those with
SOLVERS=nit,subfv,fvq,accq); 18.0.2 gives every row its own copy of the buffers' addresses, for
every solver (SOLVERS=acc,fv,fv2h,fv2,dg2,nit,subfv,fvq,accq times them all). With CPU=1 the
solvers are acc,fv,fv2h,fv2,dg2 unless SOLVERS says otherwise, the floods have 150,000 cells
unless SIZE says otherwise, --old defaults to main at Boann 18.0.0, and the run is not asked to
be on a GPU. DAMSAFETY_MF_THREADS=n sets the cores (default: the engine's own choice, which the
result file names).
"""
import argparse
import os
import platform
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import tile_gpu_check as kit  # noqa: E402  (the runs, each in its own process, and the unpacking)

OLD = "f9da0f0cfaad52cf46baab545ab3fb318e7f2b27"      # main at Boann 17.1.1
OLD_CPU = "5279dab8f3609e0e0173f4459021c48b36dc7682"  # main at Boann 18.0.0: what CPU=1 compares against
CPU_MORE = ("nit", "subfv", "fvq", "accq")            # CPU=1 runs these too when SOLVERS names them


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="GPU_AB_RESULTS.txt")
    ap.add_argument("--work", default=os.path.join(kit.REPO, "_gpu_ab_work"))
    ap.add_argument("--old", default=None)
    ap.add_argument("--new", default="HEAD")
    args = ap.parse_args()

    test = os.environ.get("TEST", "") not in ("", "0")
    cpu = os.environ.get("CPU", "") not in ("", "0")
    backend = "cpu" if (test or cpu) else os.environ.get("DAMSAFETY_MF_BACKEND", "auto")
    size = "small" if test else os.environ.get("SIZE", "small" if cpu else "medium")
    scale = 0.1 if test else float(os.environ.get("SIM", "1.0"))
    reps = max(1, int(os.environ.get("REPS", "2")))
    usual = ("acc",) + kit.ALL_SOLVERS
    known = usual + (CPU_MORE if (cpu or test) else ())
    solvers = [s for s in os.environ.get(
        "SOLVERS", ",".join(usual if cpu else kit.ALL_SOLVERS)).split(",") if s]
    bad = [s for s in solvers if s not in known]
    if bad or size not in ("small", "medium", "large"):
        raise SystemExit("unknown solver or size: {} {}".format(bad, size))

    shas = {}
    for label, ref in (("old", args.old or (OLD_CPU if cpu else OLD)), ("new", args.new)):
        r = kit._git("rev-parse", "--verify", "-q", ref + "^{commit}")
        shas[label] = r.stdout.decode().strip() if r.returncode == 0 else ref
    if shas["old"] == shas["new"]:
        raise SystemExit("--old and --new are the same commit ({})".format(shas["old"][:7]))

    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    work = os.path.abspath(args.work)
    roots = {}
    for label in ("old", "new"):
        roots[label] = os.path.join(work, "engine_" + label)
        kit._unpack(shas[label], roots[label])
    say("# Boann on {}: commit {} (old) against commit {} (new)".format(
        "the CPU build" if cpu else "a GPU", shas["old"][:7], shas["new"][:7]))
    say("# {}   {} {}   python {}".format(time.strftime("%Y-%m-%d %H:%M"), platform.system(),
                                          platform.machine(), platform.python_version()))
    say("# backend asked: {}   size: {}   runs of each: {}   TEST={}{}".format(
        backend, size, reps, int(test), "   CPU=1, DAMSAFETY_MF_THREADS={}".format(
            os.environ.get("DAMSAFETY_MF_THREADS", "(not set)")) if cpu else ""))
    say()

    rows, ok, gpu_ok, device, versions = [], True, True, None, {}
    others = []                 # device lines unlike the first one's (another solver's, the new commit's)
    t_all = time.time()
    for solver in solvers:
        for case in kit.CASES:
            got = {"old": [], "new": []}
            for rep in range(reps):
                for label in (("old", "new") if rep % 2 == 0 else ("new", "old")):
                    r = kit._run(roots[label], solver, size, case,
                                 os.path.join(work, "run_" + label), scale, backend)
                    got[label].append(r)
                    if "error" in r:
                        say("  {:5s} {:8s} {:4s} run {}  ERROR: {}".format(
                            solver, case, label, rep + 1, r["error"]))
                        continue
                    line = "{} / {}".format(r["backend"], r["device"])
                    device = device or line
                    if line != device and (label, line) not in others:
                        others.append((label, line))
                    versions[label] = r["version"]
                    if not test and not cpu and r["is_gpu"] is not True:
                        gpu_ok = False
                    say("  {:5s} {:8s} {:4s} run {}  engine {:8.2f} s  steps {:6d}  cell-steps {}  "
                        "[{:.0f} min so far]".format(
                            solver, case, label, rep + 1, r["engine_s"], r["steps"],
                            r["cell_steps"], (time.time() - t_all) / 60.0))
            a = [r for r in got["old"] if "error" not in r]
            b = [r for r in got["new"] if "error" not in r]
            failed = sum(1 for rs in got.values() for r in rs if "error" in r)
            if failed:
                ok = False          # one run that stops fails the check, whatever its twin did
            if not a or not b:
                rows.append((solver, case, None, None, 0, "RUN FAILED"))
                continue
            # a file that differs between two runs of ONE commit varies on this GPU by itself;
            # it says nothing about the change, so it is named and left out of the comparison
            shaky = sorted(n for n in kit.GRIDS for rs in (a, b)
                           if len({r["files"].get(n) for r in rs}) > 1)
            diff = sorted(n for n in kit.GRIDS if n not in shaky
                          and a[0]["files"].get(n) != b[0]["files"].get(n))
            if diff or a[0]["steps"] != b[0]["steps"]:
                verdict, ok = "DIFFERENT: " + (", ".join(diff) or "step count"), False
            elif shaky:
                verdict = "same (not compared, vary run to run here: {})".format(
                    ", ".join(sorted(set(shaky))))
            else:
                verdict = "same"
            if failed:
                verdict += "; {} RUN(S) FAILED".format(failed)
            rows.append((solver, case, min(r["engine_s"] for r in a),
                         min(r["engine_s"] for r in b), a[0]["steps"], verdict))

    say()
    say("# device: {}".format(device))
    for label, line in others:
        say("# device, {}: {}".format(label, line))
    say("# old: Boann {} ({})   new: Boann {} ({})".format(
        versions.get("old", "?"), shas["old"][:7], versions.get("new", "?"), shas["new"][:7]))
    say("# engine seconds, the fastest of {} run(s) each; above 1.00 the new commit is faster".format(
        reps))
    say("# {:6s} {:8s} {:>9s} {:>9s} {:>7s} {:>11s} {:>11s}   result files".format(
        "solver", "flood", "old s", "new s", "ratio", "old us/step", "new us/step"))
    for solver, case, ta, tb, steps, verdict in rows:
        if ta is None:
            say("  {:6s} {:8s} {:>9s} {:>9s} {:>7s} {:>11s} {:>11s}   {}".format(
                solver, case, "-", "-", "-", "-", "-", verdict))
        else:
            say("  {:6s} {:8s} {:9.2f} {:9.2f} {:7.2f} {:11.1f} {:11.1f}   {}".format(
                solver, case, ta, tb, ta / tb if tb > 0 else float("nan"),
                1e6 * ta / max(steps, 1), 1e6 * tb / max(steps, 1), verdict))
    say()
    if test:
        say("# TEST self-check on the CPU build: this is not a GPU timing.")
    elif not gpu_ok:
        ok = False
        say("# NOT A GPU: at least one run was on a CPU device. On a PC set DAMSAFETY_MF_BACKEND=opencl")
        say("# and, if a CPU OpenCL device is first, DAMSAFETY_MF_CL_DEVICE=<n> (`python boann.py devices`).")
    say("# total {:.0f} min".format((time.time() - t_all) / 60.0))
    say("# OVERALL: {}".format("PASS (result files the same on both commits)" if ok
                               else "FAIL (see above)"))
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    for label in ("old", "new"):
        shutil.rmtree(os.path.join(work, "run_" + label), True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
