"""The package stands alone and keeps a clean provenance."""
import ast
import hashlib
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "boann")
STDLIB = {"argparse", "ast", "atexit", "codecs", "collections", "contextlib", "copy", "csv", "ctypes", "dataclasses",
          "datetime", "enum", "errno", "fcntl", "functools", "glob", "hashlib", "heapq",
          "importlib", "io", "itertools", "json", "logging", "math", "os", "platform", "random",
          "re", "shutil", "site", "sqlite3", "stat", "string", "struct", "subprocess", "sys",
          "sysconfig", "tempfile", "textwrap", "threading", "time", "tomli", "tomllib",
          "traceback", "typing", "uuid", "warnings", "zlib", "numpy",
          # optional, imported only inside the functions that need them
          "osgeo", "pandas", "scipy"}
# sha256[:16] of names that must not appear in Boann's files (kept hashed so the check itself
# names nothing): other flood models.
BANNED = {
    "34489f38f1847983",
    "9cbe7bbf7753f44e",
    "757c17807e5528a2",
    "b7933ed6180d9e28",
    "38bf143333b8702f",
    "88accdd45a604294",
    "2102ad213bc1da12",
    "3bf40869bc5de841",
    "de74da53ed2827fb",
    "80b3019325ce6f62",
    "80849f854e5f5dea",
    "88fabb06eb0aeba6",
    "b10b6a4240404a9f",
    "eebd983a449e3475",
}


def _py_files():
    for d, dirs, files in os.walk(PKG):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for f in files:
            yield os.path.join(d, f)


def test_imports_nothing_from_outside():
    bad = []
    for path in _py_files():
        if not path.endswith(".py"):
            continue
        tree = ast.parse(open(path, encoding="utf-8").read(), path)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level:
                    continue
                mods = [node.module or ""]
            elif isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            else:
                continue
            for m in mods:
                if m.split(".")[0] not in STDLIB and not m.startswith("boann"):
                    bad.append("{}: {}".format(os.path.relpath(path, PKG), m))
    assert not bad, bad


def test_names_no_other_flood_model():
    bad = []
    for path in _py_files():
        if not path.endswith((".py", ".metal", ".cpp", ".h", ".md", ".txt", ".toml")):
            continue
        for n, line in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
            toks = re.findall(r"[a-z0-9]+", line.lower())
            # single tokens, adjacent pairs and adjacent triples, so a name split across two or
            # three tokens (spaces, hyphens, underscores or digits between) is still caught (I2)
            words = (set(toks)
                     | {a + b for a, b in zip(toks, toks[1:])}
                     | {a + b + c for a, b, c in zip(toks, toks[1:], toks[2:])})
            for w in words:
                if hashlib.sha256(w.encode()).hexdigest()[:16] in BANNED:
                    bad.append("{}:{}".format(os.path.relpath(path, PKG), n))
    assert not bad, bad


def test_files_manifest_is_current():
    """boann/FILES.json lists every shipped file's sha256 and the version (a vendoring copy is
    checked against it)."""
    with open(os.path.join(PKG, "FILES.json")) as f:
        m = json.load(f)
    from boann.hydro.version import BOANN_VERSION
    assert m["boann_version"] == BOANN_VERSION, m["boann_version"]
    have = {}
    for d, dirs, names in os.walk(PKG):
        dirs[:] = [x for x in dirs if x not in ("__pycache__", "prebuilt") and not x.startswith(".")]
        for n in names:
            if n.startswith(".") or n.endswith((".pyc", ".pyo", ".so", ".dll", ".dylib",
                                                ".metallib", ".air")) or n == "FILES.json" and d == PKG:
                continue
            p = os.path.join(d, n)
            have[os.path.relpath(p, PKG).replace(os.sep, "/")] = hashlib.sha256(
                open(p, "rb").read()).hexdigest()
    assert have == m["files"], sorted(set(have.items()) ^ set(m["files"].items()))[:6]


def test_prebuilt_libraries_are_package_data():
    """pip builds a wheel from package-data only: without the library extensions a release tag's
    prebuilt/ folder would ship its HASHES.json and none of the binaries it describes."""
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    text = open(os.path.join(root, "pyproject.toml")).read()
    for ext in ('"*.so"', '"*.dylib"', '"*.dll"'):
        assert ext in text, "pyproject package-data lacks " + ext
