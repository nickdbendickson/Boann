#!/bin/bash
# Tests the Boann first-step fix (15.0.1) on a Mac, on the GPU (Metal) and the processor.
#
# Started by the paste line in PASTE_MACBOOK.txt. It downloads two versions of Boann from GitHub (before
# and after the fix) into a new folder inside ~/boann-first-step-1223. It uses the ndqgis Python when that
# is there; only if no Python with numpy is found does it fetch numpy, into a private environment in that
# same folder. It needs no password and sends nothing anywhere. Delete the folder when you are done.
set -u
REPO="https://github.com/nickdbendickson/Boann.git"
FIX="4274691613a0727c7c6b490bd5a18573620a86d3"      # branch claude/first-step-dry-ground
OLD_FULL="2d7a6476d4daf6611e1f1a63892624da506eb003"      # main before the fix, 15.0.0

stop() { echo; echo "STOPPED: $1"; exit 1; }

if [ "$(uname -s)" != "Darwin" ] && [ -z "${BOANN_ANY_OS:-}" ]; then stop "this script is for a Mac"; fi
if [ "$(uname -s)" = "Darwin" ] && ! xcode-select -p >/dev/null 2>&1; then
  stop "Apple's command line tools are missing. Run:  xcode-select --install   then run this script again."
fi
command -v git >/dev/null 2>&1 || stop "git was not found"

PY=""
OWN=0
for p in "${BOANN_PY:-}" \
         "$HOME/miniconda3/envs/ndqgis/bin/python" "$HOME/miniforge3/envs/ndqgis/bin/python" \
         "$HOME/anaconda3/envs/ndqgis/bin/python" "$HOME/opt/anaconda3/envs/ndqgis/bin/python" \
         /opt/homebrew/Caskroom/miniforge/base/envs/ndqgis/bin/python \
         "$HOME/miniconda3/bin/python" "$HOME/miniforge3/bin/python" "$HOME/anaconda3/bin/python" \
         python3.13 python3.12 python3.11 python3.10 python3 /usr/bin/python3; do
  [ -n "$p" ] || continue
  command -v "$p" >/dev/null 2>&1 || continue
  if "$p" -c 'import sys, numpy; v = tuple(int(x) for x in numpy.__version__.split(".")[:2]); sys.exit(sys.version_info < (3, 9) or not (1, 21) <= v < (3, 0))' >/dev/null 2>&1; then
    PY="$(command -v "$p")"; OWN=1; break
  fi
  if [ -z "$PY" ] && "$p" -c 'import sys, venv; sys.exit(sys.version_info < (3, 9))' >/dev/null 2>&1; then
    PY="$(command -v "$p")"
  fi
done
[ -n "$PY" ] || stop "Python 3.9 or newer was not found"

W="$HOME/boann-first-step-1223/run_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$W" || stop "cannot make $W"
cd "$W" || stop "cannot open $W"
export DAMSAFETY_MF_CACHE="$W/cache" PYTHONDONTWRITEBYTECODE=1
echo "Working in $W"

get() {  # folder, commit
  mkdir "$1" && git -C "$1" init -q && git -C "$1" fetch -q --depth 1 "$REPO" "$2" \
    && git -C "$1" -c advice.detachedHead=false -c core.autocrlf=false checkout -q FETCH_HEAD || stop "could not download Boann ($1)"
}
echo "1/4 Downloading Boann, before and after the fix ..."
get before "$OLD_FULL"
get after "$FIX"

echo "2/4 Setting up Python ..."
if [ "$OWN" = 1 ]; then
  VPY="$PY"
  echo "    using $PY"
else
  "$PY" -m venv venv || stop "could not make the Python environment"
  VPY="$W/venv/bin/python"
  "$VPY" -m pip install -q --disable-pip-version-check "numpy>=1.21,<3" || stop "could not install numpy"
fi

cat > compare.py <<'PYEOF'
"""compare.py TREE OUT.json : the sudden-inflow case, and a valley flood, on each backend."""
import json, os, sys, tempfile, time
tree, out = sys.argv[1:3]
sys.dont_write_bytecode = True
sys.path[:0] = [tree, os.path.join(os.path.dirname(os.path.abspath(__file__)), "after", "tests")]
import test_boann_first_step as t
from common import grid
from boann.hydro import backends as be, cases, engine_dg2, engine_fv
from boann.hydro.version import BOANN_VERSION
quiet = lambda *a, **k: None
ok, name = be.metal_available()
backs = (["metal"] if ok else []) + ["cpu"]
res = {"version": BOANN_VERSION, "gpu": name if ok else "none ({})".format(name), "runs": []}
for b in backs:
    for s in ("fv2", "dg2"):
        for case in ("sudden", "valley"):
            d = os.path.join(tempfile.mkdtemp(dir="."), case)
            p = t._deck(d, 10.0) if case == "sudden" else cases.diagonal_valley_deck(d)
            t0 = time.time()
            r = (engine_dg2.run_par(p, backend=b, log=quiet) if s == "dg2"
                 else engine_fv.run_par(p, backend=b, order=2, log=quiet))
            h = grid(d, "max")
            res["runs"].append({"backend": b, "solver": s, "case": case, "in": r["injected_m3"],
                                "made": r["clipped_m3"], "err": r["mass_error_m3"], "steps": r["steps"],
                                "peak": float(h.max()), "wall": time.time() - t0, "max": h.tolist()})
            print("   {} {} {} {}: done".format(BOANN_VERSION, b, s, case), flush=True)
json.dump(res, open(out, "w"))
PYEOF

cat > report.py <<'PYEOF'
import json, platform
import numpy as np
a, b = (json.load(open(f)) for f in ("before.json", "after.json"))
key = lambda r: (r["backend"], r["solver"], r["case"])
A, B = ({key(r): r for r in x["runs"]} for x in (a, b))
bad = []
print("Mac: macOS {} {}, Python {}, numpy {}".format(platform.mac_ver()[0], platform.machine(), platform.python_version(), np.__version__))
print("GPU: {}".format(b["gpu"]))
print("\nSudden 2,000 m3/s inflow on a dry slope: water made from nothing, and deepest water")
print("{:8}{:6}{:>16}{:>16}{:>14}{:>14}".format("run on", "", a["version"] + " made", b["version"] + " made", a["version"] + " peak", b["version"] + " peak"))
for k in B:
    if k[2] != "sudden":
        continue
    x, y = A[k], B[k]
    print("{:8}{:6}{:>13,.0f} m3{:>13,.1f} m3{:>12.1f} m{:>12.2f} m".format(k[0], k[1], x["made"], y["made"], x["peak"], y["peak"]))
    if y["made"] > 1e-5 * y["in"] or abs(y["err"]) > 1e-5 * y["in"]:
        bad.append("{} {} still makes water".format(*k))
    if x["made"] < 1000:
        bad.append("{} {}: the old version did not show the bug, so this proves nothing".format(*k))
print("\nValley flood with a gentle start: it should hardly change")
for k in B:
    if k[2] != "valley":
        continue
    d = float(np.abs(np.array(A[k]["max"]) - np.array(B[k]["max"])).max())
    print("{:8}{:6}largest change in peak depth {:.4f} m, time {:.1f} s before, {:.1f} s after".format(k[0], k[1], d, A[k]["wall"], B[k]["wall"]))
    if d > 0.02:
        bad.append("{} {}: the valley flood moved by {:.3f} m".format(k[0], k[1], d))
if ("metal", "fv2", "sudden") not in B:
    bad.append("the Mac's GPU was not tested")
print("\nCOMPARISON: " + ("PASS" if not bad else "PROBLEM\n  " + "\n  ".join(bad)))
PYEOF

echo "3/4 Comparing the two versions (the first run also compiles, so give it a minute) ..."
{ "$VPY" compare.py before before.json && "$VPY" compare.py after after.json; } 2>&1 | tee compare.log
[ -s before.json ] && [ -s after.json ] || stop "a run failed. Please send me $W/compare.log"

echo "4/4 Running Boann's own tests (the new ones and all GPU ones; several minutes) ..."
( cd after && "$VPY" tests/run_tests.py ${BOANN_TESTS:-first_step metal manifest} ) > tests.log 2>&1
T=$?

{
  echo "==== Boann first-step fix on this Mac ===="
  "$VPY" report.py
  echo
  echo "Boann's own tests:"
  grep -E "^FAIL|^skip|[0-9]+ passed" tests.log
  if [ $T -eq 0 ]; then echo "TESTS: PASS"; else echo "TESTS: PROBLEM (exit code $T)"; fi
} 2>&1 | tee results.txt
echo
echo "Copy everything from the ==== line down and paste it to Claude."
echo "It is also saved in $W/results.txt"
