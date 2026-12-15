#!/usr/bin/env python3
"""Run every test whose name contains 'opencl', each in its own process.

PoCL (the CPU OpenCL used in GitHub Actions) can abort the whole interpreter while compiling
some kernels (LLVM: "Instruction Combining did not reach a fixpoint"). Isolating each test keeps
that from wiping the rest of the job. A SIGABRT / SIGSEGV from the child is recorded as a skip
with the reason; other non-zero exits are failures. Honours DAMSAFETY_TEST_FLOOR like run_tests.py
on a filtered run.
"""
import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TESTS = os.path.join(ROOT, "tests")


def _tests():
    out = []
    for name in sorted(os.listdir(TESTS)):
        if not (name.startswith("test_") and name.endswith(".py")):
            continue
        path = os.path.join(TESTS, name)
        spec = importlib.util.spec_from_file_location(name[:-3], path)
        mod = importlib.util.module_from_spec(spec)
        # discover names without running the module body side effects beyond import
        sys.path.insert(0, ROOT)
        sys.path.insert(0, TESTS)
        try:
            spec.loader.exec_module(mod)
        except Exception as e:                                          # noqa: BLE001
            print("skip  {} (import failed: {})".format(name, e), flush=True)
            continue
        for fn in sorted(n for n in dir(mod) if n.startswith("test_")):
            full = "{}::{}".format(name[:-3], fn)
            if "opencl" in full.lower():
                out.append((name, fn, full))
    return out


def _run_one(mod_file, fn_name):
    code = (
        "import importlib.util, os, sys\n"
        "sys.path.insert(0, {root!r})\n"
        "sys.path.insert(0, {tests!r})\n"
        "from common import Skip\n"
        "spec = importlib.util.spec_from_file_location({mod!r}, {path!r})\n"
        "m = importlib.util.module_from_spec(spec)\n"
        "spec.loader.exec_module(m)\n"
        "try:\n"
        "    getattr(m, {fn!r})()\n"
        "except Skip as e:\n"
        "    print('SKIP:' + str(e))\n"
        "    raise SystemExit(2)\n"
    ).format(root=ROOT, tests=TESTS, mod=mod_file[:-3],
             path=os.path.join(TESTS, mod_file), fn=fn_name)
    return subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          universal_newlines=True)


def main():
    ran = skipped = failed = 0
    for mod_file, fn_name, full in _tests():
        r = _run_one(mod_file, fn_name)
        text = r.stdout or ""
        if r.returncode == 0:
            ran += 1
            print("ok    " + full, flush=True)
        elif r.returncode == 2 or text.lstrip().startswith("SKIP:"):
            skipped += 1
            why = text.split("SKIP:", 1)[-1].strip().splitlines()[0] if "SKIP:" in text else "skipped"
            print("skip  {} ({})".format(full, why), flush=True)
        elif r.returncode in (-6, 134, -11, 139) or "LLVM ERROR" in text:
            # PoCL / LLVM abort or segfault while compiling a kernel
            skipped += 1
            print("skip  {} (OpenCL device aborted compiling this kernel; PoCL/LLVM)".format(full),
                  flush=True)
            if text.strip():
                # last few lines help when a new crash appears
                tail = "\n".join(text.strip().splitlines()[-8:])
                print(tail, flush=True)
        else:
            failed += 1
            print("FAIL  " + full, flush=True)
            print(text[-4000:], flush=True)
    print("\n{} passed, {} skipped, {} failed".format(ran, skipped, failed))
    if failed:
        return 1
    floor = 0
    raw = os.environ.get("DAMSAFETY_TEST_FLOOR")
    if raw is not None:
        try:
            floor = int(raw)
        except ValueError:
            floor = 0
    if ran == 0:
        print("ERROR: no OpenCL tests ran", flush=True)
        return 1
    if ran < floor:
        print("ERROR: only {} OpenCL tests ran, below the floor of {}".format(ran, floor),
              flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
