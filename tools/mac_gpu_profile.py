#!/usr/bin/env python3
"""Why is a Boann solver slow on this Mac's GPU? Times DG2 on Metal several ways, kernel by kernel.

    python3 tools/mac_gpu_profile.py [--out DIR] [--quick] [--sim SECONDS] [--no-full]

1. The GPU: whether it has its own memory, and each DG2 pipeline's SIMD width and thread limit.
2. Two small measurements: how fast a kernel reads a buffer in the computer's memory (shared)
   against one in the GPU's own memory (private), and what one more tiny dispatch costs.
3. DG2 on a short flood, one change at a time: grids shared (as shipped) or private
   (DAMSAFETY_MF_METAL_MEM), every kernel or the "lean" build (the culvert, bridge, breakline,
   water-level and rain branches compiled out; the deck has none). Each is timed without the
   profiler, then profiled for the time of each kernel. Result files are compared byte for byte.
4. The whole 2 h flood, shared and private, for every solver.

Uses the deck of `boann bench --size small` (150,000 cells). Writes mac_gpu_profile.txt / .json into
--out, uses no network, and changes nothing else."""
import argparse
import ctypes
import filecmp
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MEM = "DAMSAFETY_MF_METAL_MEM"
LINES = []
READ_SRC = """
#include <metal_stdlib>
using namespace metal;
kernel void k_read(device const float* a [[buffer(0)]], device float* b [[buffer(1)]],
                   constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float s = 0.0f;
    for (uint k = 0u; k < 8u; ++k) s += a[(i + k * n) & (8u * n - 1u)];
    b[i] = s;
}
"""


def say(s=""):
    print(s, flush=True)
    LINES.append(s)


def lean_source(text):
    """The DG2 kernels with the branches of the features this deck does not use compiled out."""
    for word in ("n_bface", "n_culv", "n_wl", "n_zface", "rain"):
        text, n = re.subn(r"\bp\.{}\b".format(word), "0u", text)
        if not n:
            raise RuntimeError("no p.{} in the DG2 kernels".format(word))
    return text


def spread(values):
    return max(values) / max(min(values), 1e-9)


# ---- work done in its own process --------------------------------------------------------------
def worker(a):
    import warnings
    warnings.simplefilter("ignore")
    sys.path.insert(0, ROOT)
    from boann.hydro import backends as be
    from boann.hydro import bench, cli
    solver, sim, lean, profile, folder = a[0], float(a[1]), a[2] == "1", a[3] == "1", a[4]
    if lean:
        path = os.path.join(folder + "_lean.metal")
        with open(be.DG2_KERNEL_SOURCE, encoding="utf-8") as f:
            text = lean_source(f.read())
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        be.DG2_SPEC.kernel_source = path
    made = []
    init = be.MetalBackend.__init__

    def keep(self, *args, **kw):
        init(self, *args, **kw)
        made.append(self)
    be.MetalBackend.__init__ = keep
    if sim > 0:
        bench.SIZES["small"]["sim_s"] = sim
    st = cli.run(bench._deck(folder, "small", "valley"), solver=solver, backend="metal", quiet=True,
                 profile=profile)
    b = made[0] if made else None
    print("RESULT " + json.dumps({
        "wall_s": st["wall_s"], "steps": st["steps"], "device": st["device"],
        "mass_error_pct": 100.0 * st["mass_error_m3"] / max(st["injected_m3"], 1.0),
        "private": bool(b and b.private), "copied_mb": (b.copied_bytes / 1e6) if b else 0.0,
        "profile": st.get("profile") if profile else None}))


def micro():
    """The GPU's facts and the two small measurements, on DG2's own pipelines."""
    sys.path.insert(0, ROOT)
    from boann.hydro import backends as be
    c = ctypes
    mb = be.MetalBackend(be.DG2_SPEC)
    o = mb.o
    out = {"device": mb.device, "unified_memory": mb.unified}
    pool = o.lib.objc_autoreleasePoolPush()
    try:
        out["pipelines"] = {k: [int(o(p, "threadExecutionWidth", restype=c.c_ulong)),
                                int(o(p, "maxTotalThreadsPerThreadgroup", restype=c.c_ulong))]
                            for k, p in mb.pso.items()}
        # one-thread dispatches on empty state: the cost of a dispatch and its barrier
        mb.allocate(be.dg2_buffer_layout(64, 64, 1, 1, 2))
        params = be.Params()
        one = be._MTLSize(1, 1, 1)
        got = []
        for _ in range(5):
            cb = mb._commit_list(params, [("k_stage_p_dg2", one), ("k_stage_c_dg2", one)] * 1000)
            o(cb, "waitUntilCompleted", restype=None)
            mb._check(cb)
            g = mb._gpu_seconds(cb)
            if g:
                got.append(1e6 * g[0] / 2000)
        out["dispatch_us"] = statistics.median(got) if got else None
        # reads of a 64 MB buffer, each thread 8 floats, in each kind of memory
        err = c.c_void_p()
        lib = o(mb.dev, "newLibraryWithSource:options:error:", o.nsstring(READ_SRC), None,
                c.byref(err), argtypes=[c.c_void_p, c.c_void_p, c.POINTER(c.c_void_p)])
        if not lib:
            raise be.BackendError("the read test did not compile: " + o.error_text(err.value))
        fn = o(lib, "newFunctionWithName:", o.nsstring("k_read"), argtypes=[c.c_void_p])
        pso = o(mb.dev, "newComputePipelineStateWithFunction:error:", fn, c.byref(err),
                argtypes=[c.c_void_p, c.POINTER(c.c_void_p)])
        if not pso:
            raise be.BackendError("the read test has no pipeline: " + o.error_text(err.value))
        n = 1 << 21
        nn = c.c_uint32(n)
        bufs = {m: o(mb.dev, "newBufferWithLength:options:", 8 * n * 4, mode,
                     argtypes=[c.c_ulong, c.c_ulong])
                for m, mode in (("shared", be._MTL_STORAGE_SHARED),
                                ("private", be._MTL_STORAGE_PRIVATE))}
        dst = o(mb.dev, "newBufferWithLength:options:", n * 4, be._MTL_STORAGE_PRIVATE,
                argtypes=[c.c_ulong, c.c_ulong])
        out["read_gb_s"] = {}
        for m, src in bufs.items():
            rates = []
            for _ in range(6):
                cb = o(mb.queue, "commandBuffer")
                enc = o(cb, "computeCommandEncoder")
                o(enc, "setComputePipelineState:", pso, restype=None, argtypes=[c.c_void_p])
                for k, b in enumerate((src, dst)):
                    o(enc, "setBuffer:offset:atIndex:", b, 0, k, restype=None,
                      argtypes=[c.c_void_p, c.c_ulong, c.c_ulong])
                o(enc, "setBytes:length:atIndex:", c.addressof(nn), 4, 2, restype=None,
                  argtypes=[c.c_void_p, c.c_ulong, c.c_ulong])
                for _r in range(4):
                    o(enc, "dispatchThreads:threadsPerThreadgroup:", be._MTLSize(n, 1, 1),
                      be._MTLSize(64, 1, 1), restype=None, argtypes=[be._MTLSize, be._MTLSize])
                o(enc, "endEncoding", restype=None)
                o(cb, "commit", restype=None)
                o(cb, "waitUntilCompleted", restype=None)
                mb._check(cb)
                g = mb._gpu_seconds(cb)
                if g and g[0] > 0:
                    rates.append(4 * 8 * n * 4 / g[0] / 1e9)
            out["read_gb_s"][m] = statistics.median(rates[1:]) if len(rates) > 1 else None
        for b in list(bufs.values()) + [dst, pso, fn, lib]:
            o.release(b)
    finally:
        o.lib.objc_autoreleasePoolPop(pool)
    mb.close()
    print("RESULT " + json.dumps(out))


def child(args, mem="shared", timeout=1800):
    env = {k: v for k, v in os.environ.items() if not k.startswith("DAMSAFETY_MF_")
           or k == "DAMSAFETY_MF_CACHE"}
    env[MEM] = mem
    try:
        p = subprocess.run([sys.executable, os.path.abspath(__file__)] + args, env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           universal_newlines=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"error": "stopped after {} s".format(timeout)}
    for line in p.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    return {"error": p.stdout.strip()[-1500:] or "exit code {}".format(p.returncode)}


def run(work, solver, sim, mem, lean=False, profile=False):
    d = os.path.join(work, "{}_{}{}{}".format(solver, mem, "_lean" * lean, "_prof" * profile))
    shutil.rmtree(d, True)
    r = child(["--worker", solver, str(sim), str(int(lean)), str(int(profile)), d], mem)
    r["folder"] = d
    if "error" not in r and mem == "private" and not r["private"]:
        r["error"] = "asked for private memory and did not get it"
    return r


def same_files(a, b):
    """'yes' when every result grid of two runs is the same byte for byte, else what differs."""
    if "error" in a or "error" in b:
        return "-"
    da, db = (os.path.join(x["folder"], "results") for x in (a, b))
    names = sorted(n for n in os.listdir(da) if n.startswith("run.") and not n.endswith(".json"))
    bad = [n for n in names if not os.path.isfile(os.path.join(db, n))
           or not filecmp.cmp(os.path.join(da, n), os.path.join(db, n), False)]
    return "yes" if names and not bad else "NO ({})".format(", ".join(bad) or "no files")


def kernel_table(label, r):
    pr = r.get("profile") or {}
    say("  {}: GPU {:.0f} us a step; Python encoding {:.0f} us a step".format(
        label, (pr.get("gpu") or {}).get("gpu_us_per_step", 0.0),
        (pr.get("host") or {}).get("encode_us_per_step", 0.0)))
    for k in sorted(pr.get("kernels") or [], key=lambda k: -k["share"]):
        say("    {:<16} {:>10.1f} us a call {:>6.1f} % of the time {:>8} calls".format(
            k["name"], 1e6 * k["gpu_s"] / max(k["calls"], 1), 100 * k["share"], k["runs"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=".")
    ap.add_argument("--sim", type=float, default=1200.0, help="flood seconds of the short runs")
    ap.add_argument("--quick", action="store_true", help="60 s of flood and no whole-flood runs")
    ap.add_argument("--no-full", action="store_true", help="leave out the whole-flood runs")
    ap.add_argument("--worker", nargs=5, help=argparse.SUPPRESS)
    ap.add_argument("--micro", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        return worker(a.worker)
    if a.micro:
        return micro()
    sys.path.insert(0, ROOT)
    from boann.hydro import backends as be
    from boann.hydro.version import BOANN_VERSION
    ok, name = be.metal_available()
    if not ok:
        print("No Metal GPU here: " + name)
        return 2
    sim = 60.0 if a.quick else a.sim
    res = {"boann": BOANN_VERSION, "device": name, "os": platform.platform(),
           "started": time.strftime("%Y-%m-%d %H:%M"), "short_sim_s": sim}
    bad = []
    work = tempfile.mkdtemp(prefix="boann_gpuprof_")
    try:
        say("Boann {} GPU profile, {}, {}, {}".format(BOANN_VERSION, name, res["os"],
                                                       res["started"]))
        say("\n1-2. The GPU")
        m = res["micro"] = child(["--micro"])
        if "error" in m:
            say("  failed: " + m["error"])
            bad.append("micro")
        else:
            say("  memory shared with the computer: {}".format("yes" if m["unified_memory"] else "no"))
            for k in ("shared", "private"):
                v = m["read_gb_s"][k]
                say("  reads from {:<8} memory: {}".format(k, "{:.1f} GB/s".format(v) if v else "-"))
            v = m["dispatch_us"]
            say("  one tiny dispatch: {}".format("{:.2f} us".format(v) if v else "-"))
            for k in ("k_save_dg2", "k_limit_dg2", "k_faces_dg2", "k_cont_dg2"):
                say("  {:<12} SIMD width {}, up to {} threads a group".format(k, *m["pipelines"][k]))

        say("\n3. DG2, {:.0f} s of flood, 150,000 cells".format(sim))
        kinds = [("shared", False), ("private", False), ("shared", True), ("private", True)]
        short = {}
        for r in range(1 if a.quick else 2):
            for mem, lean in (kinds if r % 2 == 0 else kinds[::-1]):
                short.setdefault((mem, lean), []).append(run(work, "dg2", sim, mem, lean))
        base = short[("shared", False)][-1]
        say("  {:<22} {:>8} {:>8} {:>8} {:>8} {:>10}   {}".format(
            "grids, kernels", "s", "spread", "steps", "gain", "copied MB", "same files"))
        for key in kinds:
            rows = short[key]
            label = "{}, {}".format(key[0], "lean" if key[1] else "as shipped")
            err = [x["error"] for x in rows if "error" in x]
            if err:
                say("  {:<22} failed: {}".format(label, err[0]))
                bad.append(label)
                continue
            t = [x["wall_s"] for x in rows]
            same = same_files(base, rows[-1])
            if same.startswith("NO") and not key[1]:
                bad.append(label + " files")
            gain = ("{:.1f}x".format(statistics.median(
                [x["wall_s"] for x in short[("shared", False)]]) / statistics.median(t))
                if "error" not in base else "-")
            say("  {:<22} {:>8.2f} {:>8.2f} {:>8} {:>8} {:>10.0f}   {}".format(
                label, statistics.median(t), spread(t), rows[-1]["steps"], gain,
                rows[-1]["copied_mb"], same))
        res["short"] = {"{}{}".format(k[0], "_lean" * k[1]): v for k, v in short.items()}
        say("\n   Time by kernel (each timed in a command buffer of its own)")
        res["profiled"] = {}
        for mem in ("shared", "private"):
            r = run(work, "dg2", sim, mem, profile=True)
            res["profiled"][mem] = r
            if "error" in r:
                say("  {} failed: {}".format(mem, r["error"]))
                bad.append(mem + " profile")
            else:
                kernel_table(mem, r)

        if not (a.quick or a.no_full):
            say("\n4. The whole 2 h flood")
            say("  {:<7} {:>10} {:>10} {:>8} {:>8}   {}".format(
                "solver", "shared s", "private s", "gain", "steps", "same files"))
            res["full"] = {}
            for s in ("fv", "fv2", "acc", "subfv", "dg2"):
                x = {mem: run(work, s, 0, mem) for mem in ("shared", "private")}
                res["full"][s] = x
                err = [v["error"] for v in x.values() if "error" in v]
                if err:
                    say("  {:<7} failed: {}".format(s, err[0]))
                    bad.append(s)
                    continue
                same = same_files(x["shared"], x["private"])
                if same != "yes":
                    bad.append(s + " files")
                say("  {:<7} {:>10.2f} {:>10.2f} {:>7.1f}x {:>8}   {}".format(
                    s, x["shared"]["wall_s"], x["private"]["wall_s"],
                    x["shared"]["wall_s"] / max(x["private"]["wall_s"], 1e-9),
                    x["private"]["steps"], same))
    except KeyboardInterrupt:
        say("\nStopped early; the results so far are saved.")
        bad.append("stopped early")
    finally:
        shutil.rmtree(work, True)
        res["problems"] = bad
        say("\nRESULT: " + ("OK" if not bad else "CHECK: " + ", ".join(bad)))
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, "mac_gpu_profile.json"), "w") as f:
            json.dump(res, f, indent=1)
        with open(os.path.join(a.out, "mac_gpu_profile.txt"), "w") as f:
            f.write("\n".join(LINES) + "\n")
        print("Saved: " + os.path.abspath(os.path.join(a.out, "mac_gpu_profile.txt")))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
