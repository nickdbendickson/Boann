"""The package stands alone and keeps a clean provenance."""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile

from common import Skip

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.join(os.path.dirname(HERE), "boann")
# the package prebuilt/<platform>/ sits under, so the package whose package-data must carry the
# library extensions
PREBUILT_PKG = "boann.hydro"
STDLIB = {"argparse", "ast", "atexit", "codecs", "collections", "contextlib", "copy", "csv", "ctypes", "dataclasses", "gc",
          "datetime", "enum", "errno", "fcntl", "functools", "glob", "hashlib", "heapq",
          "importlib", "io", "itertools", "json", "locale", "logging", "math", "os", "platform", "random",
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


def _strip_toml_comments(text):
    """`text` without its comments: from each unquoted # to the end of that line. A glob sitting in
    a comment is not package data, and must not be read as though it were."""
    out = []
    for line in text.splitlines():
        quoted = False
        for i, c in enumerate(line):
            if c == '"':
                quoted = not quoted
            elif c == "#" and not quoted:
                line = line[:i]
                break
        out.append(line)
    return "\n".join(out)


def _package_data_globs():
    """{key: [glob, ...]} from pyproject.toml's [tool.setuptools.package-data] table.

    Parsed from the text on purpose: this check must run on any Python the package supports, and
    Boann's own _mini_toml fallback (no tomllib, no tomli) does not read a quoted key like `"*"`.
    """
    root = os.path.dirname(HERE)
    with open(os.path.join(root, "pyproject.toml")) as f:
        text = _strip_toml_comments(f.read())
    m = re.search(r"^\[tool\.setuptools\.package-data\]\s*$(.*?)(?=^\[|\Z)", text, re.M | re.S)
    assert m, "pyproject.toml has no [tool.setuptools.package-data] table"
    out = {}
    for key, body in re.findall(r'^\s*(\S+?)\s*=\s*\[(.*?)\]', m.group(1), re.M | re.S):
        out[key.strip("\"'")] = re.findall(r'"([^"]*)"', body)
    return out


def test_prebuilt_libraries_are_package_data():
    """pip ships package data only, so without the library extensions a release tag's
    prebuilt/<platform>/ would reach the wheel as its HASHES.json and none of the binaries it
    describes. Asserts the parsed table, not the file's text: a token in a comment, a renamed
    table or a glob moved under a key that does not cover boann would all pass a substring check."""
    globs = _package_data_globs()
    # A package-data key is an exact package name; "" and "*" are every package. A sibling such as
    # boann.grid does not reach boann.hydro, which is the package prebuilt/<platform>/ sits under.
    covering = [k for k in globs if k in ("", "*", PREBUILT_PKG)]
    assert covering, "no package-data key covers {}: {}".format(PREBUILT_PKG, sorted(globs))
    pats = set()
    for k in covering:
        pats.update(globs[k])
    for ext in ("*.so", "*.dylib", "*.dll"):
        assert ext in pats, "package-data lacks {} (has {})".format(ext, sorted(pats))


def test_prebuilt_library_really_lands_in_a_wheel():
    """The declared globs are not the whole story: setuptools must also descend a bare `*.so` glob
    into prebuilt/<platform>/, which is not a package (no __init__.py). A regression there, or a
    change to that layout, would ship HASHES.json with none of its binaries while the declared
    globs still looked right -- so build a wheel over the real table and look inside it."""
    from boann.hydro import backends
    tag, ext = backends.platform_tag(), backends.library_ext()
    globs = _package_data_globs()
    table = "\n".join('"{}" = {}'.format(k, json.dumps(v)) for k, v in globs.items())
    lib = "libboann_probe" + ext

    with tempfile.TemporaryDirectory() as tmp:
        pkg = os.path.join(tmp, "boann", "hydro", "prebuilt", tag)
        os.makedirs(pkg)
        for p in (os.path.join(tmp, "boann", "__init__.py"),
                  os.path.join(tmp, "boann", "hydro", "__init__.py")):
            open(p, "w").close()
        with open(os.path.join(pkg, lib), "wb") as f:
            f.write(b"\x00probe")
        with open(os.path.join(pkg, "HASHES.json"), "w") as f:
            json.dump({lib: hashlib.sha256(b"\x00probe").hexdigest()}, f)
        with open(os.path.join(tmp, "pyproject.toml"), "w") as f:
            f.write(
                '[build-system]\nrequires = ["setuptools"]\nbuild-backend = "setuptools.build_meta"\n'
                '[project]\nname = "boann-packagedata-probe"\nversion = "0"\n'
                '[tool.setuptools.packages.find]\ninclude = ["boann*"]\n'
                '[tool.setuptools.package-data]\n' + table + '\n')
        out = os.path.join(tmp, "dist")
        # --no-build-isolation first: no network, and fast. It needs a local setuptools, and some
        # distributions patch theirs so an in-place build raises (Debian's install_layout), so fall
        # back to an isolated build, which fetches its own. Both are tried before giving up: a
        # missing or broken local setuptools must not skip the check while a build is still
        # possible. Skip only when neither can run.
        for extra in (["--no-build-isolation"], []):
            r = subprocess.run([sys.executable, "-m", "pip", "wheel", "--no-deps", "-q",
                                "-w", out] + extra + [tmp],
                               cwd=tmp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            if r.returncode == 0:
                break
        else:
            tail = r.stdout.decode("utf-8", "replace").strip().splitlines()
            raise Skip("cannot build a wheel here ({})".format(tail[-1] if tail else "pip failed"))
        wheels = [f for f in os.listdir(out) if f.endswith(".whl")]
        assert wheels, "pip wheel wrote no wheel"
        # closed before the temporary directory goes away: an open handle blocks its removal on
        # Windows, where this test also runs.
        with zipfile.ZipFile(os.path.join(out, wheels[0])) as z:
            names = z.namelist()
        want = "boann/hydro/prebuilt/{}/{}".format(tag, lib)
        assert want in names, (
            "the wheel carries no prebuilt library: {} is missing (wheel holds {})".format(
                want, [n for n in names if "prebuilt" in n]))
