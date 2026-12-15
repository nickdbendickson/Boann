#!/usr/bin/env python3
"""Write boann/hydro/prebuilt/<platform>/HASHES.json for every shipped CPU library.

A release that builds prebuilt libraries should run this after the libraries land, so a later
Boann load can verify their bytes (_prebuilt_verified in backends.py). Without HASHES.json the
package still loads prebuilts (backward compatible); with it, a swapped binary is refused.

    python3 tools/write_prebuilt_hashes.py
    python3 tools/write_prebuilt_hashes.py --platform manylinux_2_28_x86_64
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PREBUILT = os.path.join(HERE, "..", "boann", "hydro", "prebuilt")
EXTS = (".so", ".dylib", ".dll")


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_platform(folder):
    files = sorted(n for n in os.listdir(folder)
                   if n.endswith(EXTS) and os.path.isfile(os.path.join(folder, n)))
    hashes = {n: _sha(os.path.join(folder, n)) for n in files}
    path = os.path.join(folder, "HASHES.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(hashes, f, indent=1, sort_keys=True)
        f.write("\n")
    return path, len(hashes)


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--platform", help="only this platform folder under prebuilt/")
    args = ap.parse_args(argv[1:])
    root = os.path.abspath(PREBUILT)
    if not os.path.isdir(root):
        print("no prebuilt folder at {} (nothing to hash; build libraries into "
              "boann/hydro/prebuilt/<platform>/ first)".format(root))
        return 0
    platforms = [args.platform] if args.platform else sorted(
        n for n in os.listdir(root) if os.path.isdir(os.path.join(root, n)) and not n.startswith("."))
    if not platforms:
        print("no platform folders under {} (nothing to hash)".format(root))
        return 0
    for name in platforms:
        folder = os.path.join(root, name)
        if not os.path.isdir(folder):
            print("missing platform folder {}".format(folder), file=sys.stderr)
            return 1
        path, n = write_platform(folder)
        print("{}: {} libraries -> {}".format(name, n, path))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
