"""Metal grids in the GPU's own memory (DAMSAFETY_MF_METAL_MEM=private, Boann 14.18.0): where a
grid lives may change the time a run takes and nothing else. The macOS CI runner shares its memory
with the GPU, so this holds the copies on demand to the right answer there, not to a speed."""
import os
import shutil
import subprocess
import sys
import tempfile

from boann.hydro import backends as be
from boann.hydro import cli
from boann.hydro.cases import valley_deck
from common import KERNEL_DIR, need_metal, same_files

SOLVERS = ("fv", "fv2", "fv2h", "dg2", "acc", "subfv", "nit")


class _Mem:
    def __init__(self, mode):
        self.mode = mode

    def __enter__(self):
        self.was = os.environ.get(be.METAL_MEM_ENV)
        os.environ[be.METAL_MEM_ENV] = self.mode

    def __exit__(self, *exc):
        os.environ.pop(be.METAL_MEM_ENV, None)
        if self.was is not None:
            os.environ[be.METAL_MEM_ENV] = self.was


def test_metal_memory_word_is_checked():
    for mode in ("shared", "private", "auto"):
        with _Mem(mode):
            assert be.metal_mem_wanted() == mode
    with _Mem(""):
        assert be.metal_mem_wanted() == "shared"
    with _Mem("vram"):
        try:
            be.metal_mem_wanted()
        except be.BackendError:
            return
    raise AssertionError("an unknown memory mode was accepted")


def test_metal_private_grids_change_no_result():
    """Every solver, a gauge, snapshots and the profiler's looks at the grids: the same files."""
    need_metal()
    tmp = tempfile.mkdtemp(prefix="boann_metal_private_")
    try:
        for solver in SOLVERS:
            dirs = []
            for mode in ("shared", "private"):
                d = os.path.join(tmp, solver + "_" + mode)
                par = valley_deck(d, sim_s=2400.0, saveint=600.0)
                with _Mem(mode):
                    cli.run(par, solver=solver, backend="metal", quiet=True,
                            profile=solver == "dg2")
                dirs.append(os.path.join(d, "results"))
            same_files(*dirs)
    finally:
        shutil.rmtree(tmp, True)


def test_metal_private_reads_back_only_what_is_asked_for():
    need_metal()
    with _Mem("private"):
        b = be.MetalBackend(be.FV_SPEC)
    try:
        assert b.private and "h" not in b.read_only
        a = b.allocate(be.fv_buffer_layout(32, 32, 1, 1, 2))
        a["h"][:] = 1.0
        a["ok"][:] = 1
        p = be.Params(nx=32, ny=32, wr=32, wc=32, dx=10.0, dt0=1.0, alpha=0.4, g=9.81, dry=1e-3,
                      t_end=10.0)
        b.run_batch(p, 1)
        moved = b.copied_bytes
        assert "h" in b._stale and "z" not in b._stale
        assert abs(float(a["h"].mean()) - 1.0) < 1e-6
        assert b.copied_bytes == moved + a["h"].nbytes and "h" not in b._stale
    finally:
        b.close()


def test_mac_gpu_profile_tool_runs():
    """tools/mac_gpu_profile.py --quick from end to end: its own checks (the same files with
    private grids, no failed run) decide its exit code."""
    need_metal()
    tool = os.path.join(os.path.dirname(os.path.dirname(KERNEL_DIR)), "tools",
                        "mac_gpu_profile.py")
    out = tempfile.mkdtemp(prefix="boann_gpuprof_test_")
    try:
        r = subprocess.run([sys.executable, tool, "--quick", "--out", out],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, timeout=1200)
        print(r.stdout)
        assert r.returncode == 0, r.stdout[-3000:]
    finally:
        shutil.rmtree(out, True)
