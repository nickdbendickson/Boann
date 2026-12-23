#!/usr/bin/env python3
"""Verify pre-collected prebuilt libraries against their EXISTING HASHES.json before a release.

A release archives every platform's prebuilt/ folder, not just the host's. write_prebuilt_hashes.py
rewrites a folder's HASHES.json from whatever bytes are present, so it must never be run on a folder
before that folder has been verified -- doing so would launder a tampered or stale binary into a
self-consistent manifest, defeating the whole point of shipping hashes. This checks every platform
folder EXCEPT the ones actually built this run against its existing manifest, with the same equality
gate the loader uses, and fails loudly on a missing manifest, a corrupt manifest, or any mismatch.

    python3 tools/verify_prebuilts.py                 # verify every platform folder
    python3 tools/verify_prebuilts.py --built linux-x64   # skip a folder built fresh this run
"""
import argparse
import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))    # this checkout

EXTS = (".so", ".dylib", ".dll")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_collected(root, built=()):
    """Verify every platform folder under `root` whose name is NOT in `built` against its existing
    HASHES.json. Returns (folders_seen, libs_checked); raises ValueError on the first problem."""
    built = set(built)
    folders = sorted(n for n in os.listdir(root)
                     if os.path.isdir(os.path.join(root, n)) and not n.startswith(".")) \
        if os.path.isdir(root) else []
    checked = 0
    for name in folders:
        d = os.path.join(root, name)
        libs = sorted(n for n in os.listdir(d)
                      if n.endswith(EXTS) and os.path.isfile(os.path.join(d, n)))
        if not libs or name in built:
            continue
        hp = os.path.join(d, "HASHES.json")
        if not os.path.isfile(hp):
            raise ValueError("{} ships {} prebuilt binary(ies) but no HASHES.json; run "
                             "write_prebuilt_hashes.py on the machine that built them".format(
                                 name, len(libs)))
        try:
            with open(hp) as f:
                manifest = json.load(f)
            if not isinstance(manifest, dict):
                raise ValueError("not an object")
        except (OSError, ValueError) as e:
            raise ValueError("{}/HASHES.json is unreadable or corrupt ({})".format(name, e))
        for n in libs:
            want = manifest.get(n)
            got = _sha(os.path.join(d, n))
            if want != got:
                raise ValueError("{}/{} does not match its HASHES.json (manifest {}, file {})"
                                 .format(name, n, want, got))
            checked += 1
    return folders, checked


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=None,
                    help="prebuilt/ root (default: boann/hydro/prebuilt via backends)")
    ap.add_argument("--built", default="",
                    help="comma-separated platform folders built fresh this run (skipped here; "
                         "they are (re)hashed and verified separately)")
    args = ap.parse_args(argv[1:])
    root = args.root
    if root is None:
        from boann.hydro.backends import PREBUILT_DIR
        root = PREBUILT_DIR
    built = [b for b in args.built.split(",") if b]
    try:
        folders, checked = verify_collected(root, built)
    except ValueError as e:
        print("refusing to publish: " + str(e), file=sys.stderr)
        return 1
    print("verified {} pre-collected binary(ies) across {} platform folder(s)".format(
        checked, len(folders)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
