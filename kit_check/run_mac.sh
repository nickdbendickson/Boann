#!/bin/bash
# Reruns the Boann benchmarks on a Mac (or Linux) and checks every result.
#   bash run_mac.sh              all cases
#   bash run_mac.sh --quick      short cases only
# Other options go straight to verify.py. PY=/path/to/python picks the Python.
# SANDBOX=1 runs it with no network and no writing outside this folder.
set -u
KIT="$(cd "$(dirname "$0")" && pwd -P)" || exit 1
if [ -z "${PY:-}" ]; then
  for P in "$HOME"/miniconda3/envs/ndqgis/bin/python "$HOME"/miniforge3/envs/ndqgis/bin/python \
           "$HOME"/anaconda3/envs/ndqgis/bin/python "$HOME"/opt/anaconda3/envs/ndqgis/bin/python \
           /opt/homebrew/Caskroom/miniforge/base/envs/ndqgis/bin/python \
           "$HOME"/miniconda3/bin/python "$HOME"/miniforge3/bin/python "$HOME"/anaconda3/bin/python \
           "$(command -v python3 || true)"; do
    if [ -x "$P" ] && "$P" -c "import sys, numpy; sys.exit(sys.version_info < (3, 9))" 2>/dev/null; then
      PY="$P"; break
    fi
  done
fi
if [ -z "${PY:-}" ]; then
  echo "No Python 3.9 or later with numpy was found. Run it as: PY=/path/to/python bash run_mac.sh"
  exit 1
fi
echo "Python: $PY"
mkdir -p "$KIT/cache/tmp" || exit 1
export TMPDIR="$KIT/cache/tmp"
AWAKE=""
if command -v caffeinate >/dev/null; then AWAKE="caffeinate -dims"; fi
if [ "${SANDBOX:-0}" = 1 ]; then
  command -v sandbox-exec >/dev/null || { echo "sandbox-exec is not available here"; exit 1; }
  echo "Sandbox on: no network, writes only inside $KIT"
  exec $AWAKE sandbox-exec -D ROOT="$KIT" -D HOMEDIR="$HOME" -f "$KIT/sandbox.sb" "$PY" -u "$KIT/verify.py" "$@"
fi
exec $AWAKE "$PY" -u "$KIT/verify.py" "$@"
