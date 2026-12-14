#!/usr/bin/env python3
"""Run Boann's own tests: python3 tests/run_tests.py [name-substring ...]

BOANN_TEST_SHARD=K/N runs the K-th of N slices of the test files (CI splits the suite this way).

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
    shard = os.environ.get("BOANN_TEST_SHARD", "")
    k, n = (int(v) for v in shard.split("/")) if shard else (1, 1)
    assert 1 <= k <= n, "BOANN_TEST_SHARD must be K/N with 1 <= K <= N"
    failed = ran = skipped = 0
    files = sorted(n for n in os.listdir(HERE) if n.startswith("test_") and n.endswith(".py"))
    for i, name in enumerate(files):
        if i % n != k - 1:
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
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
