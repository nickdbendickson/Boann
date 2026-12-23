#!/usr/bin/env bash
# Publish a Boann GitHub release for the version in boann/hydro/version.py.
#
# Prerequisites (run on a machine that can push tags and create releases):
#   - clean checkout of nickdbendickson/Boann on main (after the release commit is merged)
#   - gh authenticated with repo scope (gh auth status)
#   - C++ compiler for prebuilts (optional with --skip-build if you already built them)
#   - numpy installed for the release smoke test
#
# Multi-platform prebuilts: on each other OS/arch you ship (linux-x64, windows-x64, …) run
# tools/build_prebuilts.py, then tools/write_prebuilt_hashes.py --platform <folder>, and get the
# prebuilt/ folder onto main (a pull request): this script refuses a tree with uncommitted files.
# Then run it here; it builds this computer's folder and ships them all. --skip-build ships only
# what is already on main.
#
# Usage:
#   ./tools/publish_release.sh              # build this platform, tag, create release
#   ./tools/publish_release.sh --dry-run    # print steps only
#   ./tools/publish_release.sh --skip-build # use existing boann/hydro/prebuilt/**
#   ./tools/publish_release.sh --no-push    # tag locally, do not push or create the GitHub release
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DRY=0
SKIP_BUILD=0
NO_PUSH=0
NO_OPENMP=0
ALLOW_BRANCH=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --skip-build) SKIP_BUILD=1 ;;
    --no-push) NO_PUSH=1 ;;
    --no-openmp) NO_OPENMP=1 ;;
    --allow-branch) ALLOW_BRANCH=1 ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "unknown option: $1" >&2
      exit 2
      ;;
  esac
  shift
done

run() {
  if [[ "$DRY" -eq 1 ]]; then
    printf '+'
    printf ' %q' "$@"
    printf '\n'
  else
    "$@"
  fi
}

VERSION="$(python3 -c 'from boann.hydro.version import BOANN_VERSION; print(BOANN_VERSION)')"
TAG="v${VERSION}"
echo "Boann ${VERSION} -> tag ${TAG}"

# --- hygiene -----------------------------------------------------------------
branch="$(git rev-parse --abbrev-ref HEAD)"
if [[ "$branch" != "main" ]]; then
  # A release is cut from main; cutting it from another branch tags a tree that is not what
  # origin/main holds (and `git push origin HEAD` below would push to that branch, not main).
  # Refuse loudly rather than warn, unless the operator takes responsibility with --allow-branch.
  if [[ "$ALLOW_BRANCH" -eq 1 || "$DRY" -eq 1 ]]; then
    echo "warning: on branch '${branch}', expected main" >&2
  else
    echo "refusing to release from branch '${branch}'; releases are cut from main. Check out main" >&2
    echo "(or pass --allow-branch if you are certain this branch is the release tree)." >&2
    exit 1
  fi
fi
if [[ "$DRY" -eq 0 ]]; then
  if [[ -n "$(git status --porcelain)" ]]; then
    echo "working tree is not clean; commit or stash first" >&2
    git status --short
    exit 1
  fi
  run git fetch origin main
  # On main, HEAD must equal origin/main -- always, even with --allow-branch: that flag only lets
  # a release be cut from a non-main branch (whose tree is then the release tree); it must never
  # also wave through a stale or locally diverged main. Off main, origin/main is not the release
  # tree, so the comparison does not apply.
  if [[ "$branch" == "main" && "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]]; then
    echo "HEAD is not origin/main; checkout and pull main first" >&2
    exit 1
  fi
  if git rev-parse -q --verify "refs/tags/${TAG}" >/dev/null; then
    echo "tag ${TAG} already exists locally" >&2
    exit 1
  fi
  if [[ "$NO_PUSH" -eq 0 ]]; then
    if git ls-remote --tags origin "refs/tags/${TAG}" | grep -q .; then
      echo "tag ${TAG} already exists on origin" >&2
      exit 1
    fi
    gh auth status >/dev/null
  fi
else
  echo "(dry-run: skipping clean-tree / origin/main / tag checks)"
fi

# --- prebuilts for this platform ---------------------------------------------
if [[ "$SKIP_BUILD" -eq 0 ]]; then
  build_args=()
  if [[ "$NO_OPENMP" -eq 1 ]]; then
    build_args+=(--no-openmp)
  fi
  # macOS ships bash 3.2, where an empty array under `set -u` is an unbound variable
  run python3 tools/build_prebuilts.py ${build_args[@]+"${build_args[@]}"}
else
  echo "skipping build (--skip-build)"
fi
HOST_TAG="$(python3 -c 'from boann.hydro.backends import platform_tag; print(platform_tag())')"

# --- verify EXISTING prebuilt manifests across every shipped platform ---------
# A release archives every platform's prebuilt/ folder, not just the host's. Verify each folder
# this run did NOT build against its existing HASHES.json FIRST (tools/verify_prebuilts.py), so a
# tampered or stale binary is caught; only then is the freshly built host folder (re)hashed. The
# order matters: write_prebuilt_hashes.py regenerates a manifest from whatever bytes are present,
# which would launder a bad binary into a matching hash if run before verification.
if [[ "$SKIP_BUILD" -eq 0 ]]; then BUILT_ARG="$HOST_TAG"; else BUILT_ARG=""; fi
run python3 tools/verify_prebuilts.py --built "$BUILT_ARG"

# --- (re)hash + verify ONLY the folder this run built ------------------------
if [[ "$SKIP_BUILD" -eq 0 ]]; then
  run python3 tools/write_prebuilt_hashes.py --platform "$HOST_TAG"
  run python3 - <<'PY'
import os
from boann.hydro import backends
d = os.path.join(backends.PREBUILT_DIR, backends.platform_tag())
libs = [os.path.join(d, n) for n in sorted(os.listdir(d))
        if n.endswith((".so", ".dylib", ".dll"))] if os.path.isdir(d) else []
if not libs:
    print("no prebuilt libraries for", backends.platform_tag(), "- nothing to verify")
else:
    hashes = backends._prebuilt_hashes()
    if not isinstance(hashes, dict):
        raise SystemExit("HASHES.json is {!r}, not a manifest, after write_prebuilt_hashes.py"
                         .format(hashes))
    for p in libs:
        if not backends._prebuilt_verified(p, log=lambda m: None):
            raise SystemExit("freshly built prebuilt does NOT verify against HASHES.json: " + p)
        print("verified freshly built", os.path.basename(p))
PY
else
  echo "skip-build: shipping pre-collected prebuilts as-is (verified above; manifests not rewritten)"
fi

# --- FILES.json (does not include prebuilt/; still refresh source hashes) ----
run python3 - <<'PY'
import hashlib, json, os
PKG = "boann"
from boann.hydro.version import BOANN_VERSION
have = {}
for d, dirs, names in os.walk(PKG):
    dirs[:] = [x for x in dirs if x not in ("__pycache__", "prebuilt") and not x.startswith(".")]
    for n in names:
        if n.startswith(".") or n.endswith((".pyc", ".pyo", ".so", ".dll", ".dylib",
                                            ".metallib", ".air")) or (n == "FILES.json" and d == PKG):
            continue
        p = os.path.join(d, n)
        have[os.path.relpath(p, PKG).replace(os.sep, "/")] = hashlib.sha256(
            open(p, "rb").read()).hexdigest()
path = os.path.join(PKG, "FILES.json")
with open(path, "w") as f:
    json.dump({"boann_version": BOANN_VERSION, "files": dict(sorted(have.items()))}, f, indent=1)
    f.write("\n")
print("wrote", path, BOANN_VERSION, len(have), "files")
PY

# --- smoke -------------------------------------------------------------------
export DAMSAFETY_MF_CACHE="${DAMSAFETY_MF_CACHE:-$(pwd)/.mfcache-release}"
run python3 tests/run_tests.py test_boann_release_smoke test_package

# --- stage prebuilts + FILES.json if they changed ----------------------------
# Prebuilts ship in the tagged tree so `pip install` / a source checkout on that tag
# loads verified libraries without a compiler.
if [[ "$DRY" -eq 0 ]]; then
  git add boann/FILES.json boann/hydro/prebuilt || true
  if [[ -n "$(git status --porcelain)" ]]; then
    git commit -m "Release ${TAG}: prebuilt CPU libraries and FILES.json"
  else
    echo "no prebuilt/FILES changes to commit (libraries may already be on main)"
  fi
fi

# --- zip prebuilt asset ------------------------------------------------------
ASSET_DIR="dist"
ASSET="${ASSET_DIR}/boann-${VERSION}-prebuilt-$(python3 -c 'from boann.hydro.backends import platform_tag; print(platform_tag())').zip"
run mkdir -p "$ASSET_DIR"
if [[ "$DRY" -eq 0 ]]; then
  rm -f "$ASSET"
  (cd boann/hydro && zip -r -q "../../${ASSET}" prebuilt -x '*/.*')
  echo "wrote ${ASSET}"
else
  echo "+ zip -> ${ASSET}"
fi

# --- tag + GitHub release ----------------------------------------------------
NOTES="$(mktemp)"
trap 'rm -f "$NOTES"' EXIT
cat > "$NOTES" <<EOF
## Boann ${VERSION}

Standalone 2-D flood engine release.

### Install
\`\`\`bash
pip install "git+https://github.com/nickdbendickson/Boann.git@${TAG}"
# or download the source archive from this release
\`\`\`

Prebuilt CPU libraries are in the tagged tree under \`boann/hydro/prebuilt/<platform>/\` with
\`HASHES.json\` (each library is checked against it on load; that guards against a corrupt or
stale binary, not a deliberate swap). They are package data, so the \`pip install\` above carries
them. The \`boann-*-prebuilt-*.zip\` asset is the same folder for machines that only need the
binaries.

### Optional external solver
Bind a site-specific binary (including a LISFLOOD install) with
\`DAMSAFETY_EXTERNAL_SOLVER=<module>\` and \`--solver external\`. See \`docs/EMBEDDING.md\`.

### Verify
\`\`\`bash
python3 tests/run_tests.py test_boann_release_smoke test_package
python3 -m boann.hydro version
\`\`\`
EOF

run git tag -a "$TAG" -m "Boann ${VERSION}"
if [[ "$NO_PUSH" -eq 1 ]]; then
  echo "tagged ${TAG} locally (--no-push); push with: git push origin ${TAG} && gh release create ${TAG}"
  exit 0
fi
run git push origin HEAD
run git push origin "$TAG"
run gh release create "$TAG" \
  --title "Boann ${VERSION}" \
  --notes-file "$NOTES" \
  "$ASSET"

echo "published https://github.com/nickdbendickson/Boann/releases/tag/${TAG}"
