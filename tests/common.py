"""Helpers shared by Boann's tests."""
import os

import numpy as np

from boann.hydro import backends as be

KERNEL_DIR = os.path.dirname(os.path.abspath(be.__file__))


class Skip(Exception):
    pass


def need_cpu_build():
    if be.prebuilt_available():
        return
    if not be.find_compiler():
        raise Skip("no C++ compiler for the CPU build")


def need_metal():
    ok, why = be.metal_available()
    if not ok:
        raise Skip("no Metal GPU here ({})".format(why))


def kernel_source(name):
    """Text of a Metal kernel file shipped in boann/hydro."""
    with open(os.path.join(KERNEL_DIR, name), encoding="utf-8") as f:
        return f.read()


def need_osgeo():
    try:
        from osgeo import gdal  # noqa: F401
    except ImportError:
        raise Skip("no GDAL (osgeo) in this Python")


def grid(folder, ext, root="run"):
    """A result grid (rows top to bottom) as float64, NoData kept as -9999."""
    with open(os.path.join(folder, "results", root + "." + ext)) as f:
        for _ in range(6):
            f.readline()
        return np.loadtxt(f, ndmin=2)


def same_files(a, b, skip=(".par", "_run.json")):   # run.json: wall time, threads, paths
    names = sorted(n for n in os.listdir(a) if not n.endswith(skip))
    other = sorted(n for n in os.listdir(b) if not n.endswith(skip))
    assert names == other, (names, other)
    diff = []
    for n in names:
        with open(os.path.join(a, n), "rb") as fa, open(os.path.join(b, n), "rb") as fb:
            if fa.read() != fb.read():
                diff.append(n)
    assert not diff, diff
    return names
