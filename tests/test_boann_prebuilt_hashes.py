"""E1 (audit follow-up 2026-12-15): the prebuilt-integrity gate round-trips.

A shipped prebuilt native library is loaded as native code, so when its folder carries a HASHES.json
the loader (backends._prebuilt_verified via backends._prebuilt_hashes) must:
  - trust the package when NO manifest is shipped (backward-compatible, M7);
  - accept a binary whose bytes match the manifest;
  - refuse a binary that is tampered (hash mismatch) or absent from the manifest;
  - treat an unreadable OR a valid-but-non-object manifest ([] / null / 123 / "x") as CORRUPT and
    refuse, never silently trust the file by name (the last case is the E4 regression: .items() on
    a non-dict used to raise an AttributeError the loader did not catch).
These drive the gate against a temporary prebuilt folder, swapping backends.PREBUILT_DIR.
"""
import hashlib
import json
import os
import tempfile

from boann.hydro import backends


def _run_with_prebuilt_dir(fn):
    """Call fn(platform_dir) with backends.PREBUILT_DIR pointed at a fresh temp tree, restored after.
    fn populates <platform_dir> with the fake binary and/or HASHES.json it wants to test."""
    tmp = tempfile.mkdtemp(prefix="boann_prebuilt_hashes_")
    d = os.path.join(tmp, backends.platform_tag())
    os.makedirs(d, exist_ok=True)
    saved = backends.PREBUILT_DIR
    backends.PREBUILT_DIR = tmp
    try:
        return fn(d)
    finally:
        backends.PREBUILT_DIR = saved


_LIB = "libboann_test.so"
_BYTES = b"\x00not-a-real-shared-object-just-bytes\x01"


def _write_lib(d, data=_BYTES):
    p = os.path.join(d, _LIB)
    with open(p, "wb") as f:
        f.write(data)
    return p


def test_no_manifest_trusts_the_package():
    def body(d):
        p = _write_lib(d)
        assert backends._prebuilt_hashes() is None       # no HASHES.json shipped
        assert backends._prebuilt_verified(p) is True     # trust (unchanged M7 behaviour)
    _run_with_prebuilt_dir(body)


def test_matching_manifest_verifies():
    def body(d):
        p = _write_lib(d)
        with open(os.path.join(d, "HASHES.json"), "w") as f:
            json.dump({_LIB: hashlib.sha256(_BYTES).hexdigest()}, f)
        hashes = backends._prebuilt_hashes()
        assert isinstance(hashes, dict) and hashes.get(_LIB)
        assert backends._prebuilt_verified(p) is True
    _run_with_prebuilt_dir(body)


def test_tampered_binary_is_refused():
    def body(d):
        # manifest records the hash of the ORIGINAL bytes; the file on disk differs
        with open(os.path.join(d, "HASHES.json"), "w") as f:
            json.dump({_LIB: hashlib.sha256(_BYTES).hexdigest()}, f)
        p = _write_lib(d, _BYTES + b"-tampered")
        assert backends._prebuilt_verified(p) is False
    _run_with_prebuilt_dir(body)


def test_binary_absent_from_manifest_is_refused():
    def body(d):
        p = _write_lib(d)
        with open(os.path.join(d, "HASHES.json"), "w") as f:
            json.dump({"some_other_lib.so": hashlib.sha256(b"x").hexdigest()}, f)
        assert backends._prebuilt_verified(p) is False
    _run_with_prebuilt_dir(body)


def test_corrupt_unparseable_manifest_is_refused():
    def body(d):
        p = _write_lib(d)
        with open(os.path.join(d, "HASHES.json"), "w") as f:
            f.write("{ this is not valid json")
        assert backends._prebuilt_hashes() == "corrupt"
        assert backends._prebuilt_verified(p) is False
    _run_with_prebuilt_dir(body)


def test_non_object_manifest_is_refused_not_crash():
    # E4 regression: valid JSON that is not an object. Before the fix, .items() on a list/None/int
    # raised an AttributeError that the loader's except (OSError, ValueError) did not catch, so the
    # load crashed instead of refusing the binary.
    for raw in ("[]", "null", "123", "\"x\"", "[1, 2, 3]"):
        def body(d, raw=raw):
            p = _write_lib(d)
            with open(os.path.join(d, "HASHES.json"), "w") as f:
                f.write(raw)
            assert backends._prebuilt_hashes() == "corrupt", \
                "non-object manifest {!r} must be 'corrupt'".format(raw)
            assert backends._prebuilt_verified(p) is False
        _run_with_prebuilt_dir(body)
