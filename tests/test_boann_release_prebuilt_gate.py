"""Boann 14.13.2 (PR #30 #10): the release gate verifies pre-collected prebuilts BEFORE any rehash.

tools/publish_release.sh archives every platform's prebuilt/ folder, not just the host's, and must
verify each against its EXISTING HASHES.json before write_prebuilt_hashes.py is ever run on it --
otherwise a rewrite would launder a tampered or stale binary into a self-consistent manifest. These
drive tools/verify_prebuilts.verify_collected directly over a synthetic multi-platform tree:
  - a clean tree verifies every folder;
  - a folder named as freshly built this run is skipped (it is (re)hashed and verified elsewhere);
  - a tampered binary, a missing manifest, and a corrupt (non-object) manifest each fail loudly.
The last two run the tools as a release does: from a plain checkout, with nothing installed.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import verify_prebuilts as vp
from common import Skip


def _sha(p):
    with open(p, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _tree(spec):
    """spec: {platform: (libname, bytes)} -> a temp prebuilt root with a correct HASHES.json each."""
    root = tempfile.mkdtemp(prefix="boann_relgate_")
    for plat, (lib, data) in spec.items():
        d = os.path.join(root, plat)
        os.makedirs(d)
        with open(os.path.join(d, lib), "wb") as f:
            f.write(data)
        with open(os.path.join(d, "HASHES.json"), "w") as f:
            json.dump({lib: _sha(os.path.join(d, lib))}, f)
    return root


def test_clean_tree_verifies_every_folder():
    root = _tree({"linux-x64": ("mf_cpu.so", b"L"), "windows-x64": ("mf_cpu.dll", b"W")})
    folders, checked = vp.verify_collected(root)
    assert sorted(folders) == ["linux-x64", "windows-x64"] and checked == 2


def test_freshly_built_folder_is_skipped():
    root = _tree({"linux-x64": ("mf_cpu.so", b"L"), "windows-x64": ("mf_cpu.dll", b"W")})
    # the host folder built this run is (re)hashed + verified separately, so it is not pre-verified
    folders, checked = vp.verify_collected(root, ["linux-x64"])
    assert checked == 1, "the freshly built folder should be skipped here"


def test_tampered_binary_is_refused():
    root = _tree({"linux-x64": ("mf_cpu.so", b"L"), "windows-x64": ("mf_cpu.dll", b"W")})
    with open(os.path.join(root, "windows-x64", "mf_cpu.dll"), "wb") as f:
        f.write(b"TAMPERED")                          # manifest still records the old hash
    try:
        vp.verify_collected(root)
        raise AssertionError("a tampered binary was not refused")
    except ValueError as e:
        assert "does not match" in str(e)


def test_missing_manifest_is_refused():
    root = _tree({"linux-x64": ("mf_cpu.so", b"L")})
    os.remove(os.path.join(root, "linux-x64", "HASHES.json"))
    try:
        vp.verify_collected(root)
        raise AssertionError("a folder with binaries but no HASHES.json was not refused")
    except ValueError as e:
        assert "no HASHES.json" in str(e)


def test_non_object_manifest_is_refused():
    root = _tree({"linux-x64": ("mf_cpu.so", b"L")})
    with open(os.path.join(root, "linux-x64", "HASHES.json"), "w") as f:
        f.write("[1, 2, 3]")                          # valid JSON, not an object
    try:
        vp.verify_collected(root)
        raise AssertionError("a non-object manifest was not refused")
    except ValueError as e:
        assert "corrupt" in str(e)


def test_empty_tree_is_a_noop():
    root = tempfile.mkdtemp(prefix="boann_relgate_empty_")
    assert vp.verify_collected(root) == ([], 0)


def _plain_env():
    """This environment without PYTHONPATH: a checkout's tools must find boann themselves."""
    return {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}


def test_tools_find_boann_in_a_plain_checkout():
    away = tempfile.mkdtemp(prefix="boann_relgate_cwd_")
    try:
        for tool, args in (("verify_prebuilts.py", ()), ("build_prebuilts.py", ("--help",)),
                           ("padapt_gpu_check.py", ("--help",))):
            got = subprocess.run([sys.executable, os.path.join(ROOT, "tools", tool)] + list(args),
                                 capture_output=True, text=True, cwd=away, env=_plain_env())
            assert got.returncode == 0, (tool, got.stderr)
    finally:
        shutil.rmtree(away, True)


def test_publish_script_dry_run_reaches_its_end():
    """On a Mac /bin/bash is 3.2, where an empty array stops a script that has `set -u`."""
    if os.name == "nt" or not os.path.exists("/bin/bash"):
        raise Skip("no /bin/bash here")
    for flags in ((), ("--no-openmp",), ("--skip-build",)):
        got = subprocess.run(["/bin/bash", os.path.join(ROOT, "tools", "publish_release.sh"),
                              "--dry-run"] + list(flags), capture_output=True, text=True,
                             env=_plain_env())
        assert got.returncode == 0, (flags, got.stderr)
        assert "published https://" in got.stdout, (flags, got.stdout)
        built = [ln for ln in got.stdout.split("\n") if "build_prebuilts.py" in ln]
        assert [ln.endswith("--no-openmp") for ln in built] == (
            [] if "--skip-build" in flags else ["--no-openmp" in flags]), (flags, built)
