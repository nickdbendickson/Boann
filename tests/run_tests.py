#!/usr/bin/env python3
"""Run Boann's own tests: python3 tests/run_tests.py [name-substring ...]

Every test_*.py here defines functions named test_*; a test that cannot run here (no C++
compiler, no Metal GPU) raises Skip. Exit code 1 when any test fails."""
import importlib.util
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from common import Skip  # noqa: E402


def main(argv):
    want = argv[1:]
    failed = ran = skipped = 0
    for name in sorted(os.listdir(HERE)):
        if not (name.startswith("test_") and name.endswith(".py")):
            continue
        spec = importlib.util.spec_from_file_location(name[:-3], os.path.join(HERE, name))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for fn_name in sorted(n for n in dir(mod) if n.startswith("test_")):
            full = "{}::{}".format(name[:-3], fn_name)
            if want and not any(w in full for w in want):
                continue
            try:
                getattr(mod, fn_name)()
                ran += 1
                print("ok    " + full, flush=True)
            except Skip as e:
                skipped += 1
                print("skip  {} ({})".format(full, e), flush=True)
            except Exception:                                    # noqa: BLE001
                failed += 1
                print("FAIL  " + full, flush=True)
                traceback.print_exc()
    print("\n{} passed, {} skipped, {} failed".format(ran, skipped, failed))
    if failed:
        return 1
    # M9 (audit 2026-12-15): an execution floor. A safety engine's CI must actually build and run
    # the solvers, not report green because every test silently skipped (no C++ compiler, no GPU,
    # a broken import). Set DAMSAFETY_TEST_FLOOR in CI to the number of tests the job is expected to
    # run. A full run (no name filter) is always held to the floor. A FILTERED run (a name filter,
    # e.g. a backend-specific job `run_tests.py opencl`) is held to it only when the env is set
    # explicitly -- so such a job fails if the driver is missing and every matching test skipped,
    # instead of passing on zero runs (Boann audit 2026-12-15) -- while a developer's ad-hoc
    # filtered run with no floor set still exits 0 on all-skips.
    floor_env = os.environ.get("DAMSAFETY_TEST_FLOOR")
    floor = 0
    if floor_env is not None:
        try:
            floor = int(floor_env)
        except ValueError:
            floor = 0
    if (not want) or (floor_env is not None):
        if ran == 0:
            print("ERROR: no tests ran (every matching test was skipped or not collected)",
                  flush=True)
            return 1
        if ran < floor:
            print("ERROR: only {} tests ran, below the floor of {} (DAMSAFETY_TEST_FLOOR); the "
                  "suite may be skipping work it should do (missing compiler/GPU/dependency)".format(
                      ran, floor), flush=True)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
