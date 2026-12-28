#!/usr/bin/env python3
"""Build every Boann CPU library into boann/hydro/prebuilt/<platform>/ for this computer.

Used by tools/publish_release.sh. Needs a working C++ compiler (and OpenMP when available).
On Windows, links with -static so the DLLs open without the compiler's runtime on PATH.

    python3 tools/build_prebuilts.py
    python3 tools/build_prebuilts.py --no-openmp
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from boann.hydro import backends as be  # noqa: E402
from boann.hydro import acc9_backend as a9  # noqa: E402
from boann.hydro import nit_backend as nit  # noqa: E402
from boann.hydro import subfv_backend as sub  # noqa: E402


SPECS = (
    a9.ACC9_SPEC,
    a9.ACC9_GPU_SPEC,   # ACC in single precision (--precision single)
    a9.ACCQ_SPEC,
    a9.ACCQ_GPU_SPEC,
    be.FV_SPEC,
    be.FV2_SPEC,
    be.FV2H_SPEC,
    be.DG2_SPEC,
    be.FVQ_SPEC,
    nit.NIT_SPEC,
    nit.NIT_SPEC_F32,
    sub.SUBFV_SPEC,
) + tuple(be.double_spec(s) for s in (    # --precision double
    be.FV_SPEC, be.FV2_SPEC, be.FV2H_SPEC, be.DG2_SPEC, be.FVQ_SPEC, sub.SUBFV_SPEC))


def _log(msg):
    print(msg, flush=True)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-openmp", action="store_true",
                    help="only build the one-core libraries (skip OpenMP)")
    args = ap.parse_args(argv[1:])
    if args.no_openmp:
        os.environ["DAMSAFETY_MF_OPENMP"] = "0"
    tag = be.platform_tag()
    dest = os.path.join(be.PREBUILT_DIR, tag)
    os.makedirs(dest, exist_ok=True)
    if not be.find_compiler():
        print("no C++ compiler for the CPU build", file=sys.stderr)
        return 1
    built = []
    for spec in SPECS:
        _log("building {} ...".format(spec.name))
        path = be.build_cpu_library(spec, log=_log)
        name = os.path.basename(path)
        out = os.path.join(dest, name)
        if os.path.abspath(path) != os.path.abspath(out):
            shutil.copy2(path, out)
            # keep a content hash sidecar next to the shipped library when the cache had one
            side = path + ".sha256"
            if os.path.isfile(side):
                shutil.copy2(side, out + ".sha256")
        built.append(out)
        _log("  -> {}".format(out))
    _log("{} libraries in {}".format(len(built), dest))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
