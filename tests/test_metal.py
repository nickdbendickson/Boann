"""On a Mac with a Metal GPU: the GPU agrees with the CPU build within float32 round-off."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import cases, cli
from common import grid, need_cpu_build, need_metal


def test_metal_matches_cpu_build():
    need_metal()
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="boann_metal_")
    try:
        for s in ("acc", "fv", "fv2", "dg2", "nit"):
            out = {}
            for b in ("cpu", "metal"):
                par = cases.valley_deck(os.path.join(d, s, b), sim_s=900.0)
                cli.run(par, solver=s, backend=b, quiet=True)
                out[b] = grid(os.path.join(d, s, b), "max")
            wet = (out["cpu"] > 0.01) | (out["metal"] > 0.01)
            assert np.abs(out["cpu"] - out["metal"])[wet].max() < 0.02, s
    finally:
        shutil.rmtree(d, True)
