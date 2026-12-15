#!/usr/bin/env python3
"""Run Boann's own tests: python3 tests/run_tests.py [--shard K/N] [name-substring ...]

Every test_*.py here defines functions named test_*; a test that cannot run here (no C++
compiler, no Metal GPU) raises Skip. Exit code 1 when any test fails.

--shard K/N (or BOANN_TEST_SHARD=K/N) runs every N-th selected test starting at the K-th (1-based),
in the sorted order below, so N CI runners together run each test exactly once. Tests are dealt
one by one rather than by module, since a few modules take most of the time."""
import importlib.util
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from common import Skip  # noqa: E402


def _shard(argv):
    """(k, n, the other arguments) from --shard K/N or BOANN_TEST_SHARD; (1, 1, argv) without."""
    args, spec = [], os.environ.get("BOANN_TEST_SHARD", "")
    it = iter(argv)
    for a in it:
        if a == "--shard":
            spec = next(it, "")
        elif a.startswith("--shard="):
            spec = a.split("=", 1)[1]
        else:
            args.append(a)
    if not spec:
        return 1, 1, args
    try:
        k, n = (int(v) for v in spec.split("/"))
    except ValueError:
        raise SystemExit("--shard wants K/N, such as 2/3, not {!r}".format(spec))
    if not 1 <= k <= n:
        raise SystemExit("--shard {}: K must be 1 to N".format(spec))
    return k, n, args


def main(argv):
    k, n, want = _shard(argv[1:])
    failed = ran = skipped = 0
    seen = 0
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
            seen += 1
            if (seen - k) % n:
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
    print("\n{} passed, {} skipped, {} failed{}".format(
        ran, skipped, failed, "" if n == 1 else " (shard {}/{})".format(k, n)))
    if failed:
        return 1
    # M9 (audit 2026-12-15): an execution floor. A safety engine's CI must actually build and run
    # the solvers, not report green because every test silently skipped (no C++ compiler, no GPU,
    # a broken import). Set DAMSAFETY_TEST_FLOOR in CI to the number of tests a WHOLE run (all
    # shards together) is expected to execute. A full run (no name filter) is always held to the
    # floor. A FILTERED run (a name filter, e.g. a backend-specific job `run_tests.py opencl`) is
    # held to it only when the env is set explicitly -- so such a job fails if the driver is missing
    # and every matching test skipped, instead of passing on zero runs -- while a developer's ad-hoc
    # filtered run with no floor set still exits 0 on all-skips. Under sharding each runner executes
    # about 1/N of the selection, so the floor is scaled by the shard count N (ceil(floor / N)).
    floor_env = os.environ.get("DAMSAFETY_TEST_FLOOR")
    floor = 0
    if floor_env is not None:
        try:
            floor = int(floor_env)
        except ValueError:
            floor = 0
    if (not want) or (floor_env is not None):
        shard_floor = (floor + n - 1) // n       # ceil(floor / N): this shard's share of the floor
        if ran == 0:
            print("ERROR: no tests ran (every matching test was skipped or not collected)",
                  flush=True)
            return 1
        if ran < shard_floor:
            print("ERROR: only {} tests ran, below the floor of {} ({} of DAMSAFETY_TEST_FLOOR={} "
                  "over {} shard(s)); the suite may be skipping work it should do (missing "
                  "compiler/GPU/dependency)".format(ran, shard_floor,
                                                    "1/{}".format(n) if n > 1 else "all",
                                                    floor, n), flush=True)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
