#!/usr/bin/env python3
"""Rerun the Boann benchmarks and check every result automatically.

    python verify.py                 every case (see --list)
    python verify.py --quick         the short cases only
    python verify.py --cases thacker,malpasset
    python verify.py --backend cpu   auto (default), metal, opencl or cpu
    python verify.py --latest        download the newest Boann first and test that one

'auto' is Metal on a Mac; elsewhere OpenCL when a graphics card works with it, else the CPU.

Each run is checked two ways:
  truth      against an exact solution, laboratory or field measurements, or published values.
  reference  against the result the same Boann version gave in the cloud (CPU build).
It ends with PASS or FAIL, writes REPORT.md and report.json into results/<computer>/, and exits
with 0 only when every check passed. A finished run is kept and not repeated; --fresh repeats it.
Needs Python 3.9 or later and numpy. The limits were fixed in this file and in
reference/reference.json before any run on your computers.
"""
import argparse
import hashlib
import io
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import zipfile

try:
    import numpy as np
except ImportError:
    sys.exit("This Python has no numpy: " + sys.executable)

HERE = os.path.dirname(os.path.abspath(__file__))
DECKS = os.path.join(HERE, "decks")
REFDIR = os.path.join(HERE, "reference")
G = 9.80665          # as in Boann, held here so that a wrong one in Boann is caught
FT = 0.3048


# ---------------------------------------------------------------- files

def read_grid(path):
    with open(path) as f:
        head = {}
        for _ in range(6):
            k, v = f.readline().split()[:2]
            head[k.lower()] = float(v)
        a = np.array(f.read().split(), float).reshape(int(head["nrows"]), int(head["ncols"]))
    return np.where(a <= -9990, np.nan, a), head


def write_grid(path, a, dx, xll=0.0, yll=0.0, fmt="%.6f"):
    with open(path, "w", newline="\n") as f:
        f.write("ncols {}\nnrows {}\nxllcorner {!r}\nyllcorner {!r}\ncellsize {!r}\n"
                "NODATA_value -9999\n".format(a.shape[1], a.shape[0], xll, yll, dx))
        for row in a:
            f.write(" ".join(fmt % v for v in row) + "\n")


def write_text(path, text):
    with open(path, "w", newline="\n") as f:
        f.write(text)


def cell(head, x, y):
    top = head["yllcorner"] + head["nrows"] * head["cellsize"]
    return (int((top - y) // head["cellsize"]), int((x - head["xllcorner"]) // head["cellsize"]))


def points(path):
    out = []
    with open(path) as f:
        next(f)
        for ln in f:
            if ln.strip():
                n, x, y = ln.strip().split(",")
                out.append((n, float(x), float(y)))
    return out


class Run:
    """The files of one finished run."""

    def __init__(self, folder, deck, save):
        self.folder, self.deck, self.save = folder, deck, save
        self.names = sorted(f for f in os.listdir(folder) if re.search(r"-\d+\.wd$", f))
        self.head = read_grid(self.file(".max"))[1]

    def file(self, ext):
        for f in sorted(os.listdir(self.folder)):
            if f.endswith(ext) and not f.startswith("."):
                return os.path.join(self.folder, f)
        raise IOError("no {} file in {}".format(ext, self.folder))

    def grid(self, ext):
        return read_grid(self.file(ext))[0]

    def frames(self):
        for f in self.names:
            yield (int(re.search(r"-(\d+)\.wd$", f).group(1)) * self.save,
                   read_grid(os.path.join(self.folder, f))[0])

    def series(self, pts):
        rc = [cell(self.head, x, y) for _, x, y in pts]
        t, v = [], []
        for s, a in self.frames():
            t.append(s)
            v.append([np.nan_to_num(a[i]) for i in rc])
        return np.array(t), np.array(v)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ---------------------------------------------------------------- cases that this file builds

def make_lake(d):
    n, dx = 60, 1.0
    x = (np.arange(n) + .5) * dx
    xx, yy = np.meshgrid(x, x)
    z = 0.8 * np.exp(-((xx - 20) ** 2 + (yy - 25) ** 2) / 60) + 1.6 * np.exp(
        -((xx - 42) ** 2 + (yy - 38) ** 2) / 40)
    write_grid(os.path.join(d, "dem.asc"), z, dx)
    write_grid(os.path.join(d, "start.asc"), np.clip(1.0 - z, 0, None), dx)
    write_text(os.path.join(d, "base.par"), "demfile dem.asc\nstartfile start.asc\nfpfric 0.03\n"
               "sim_time 300\ninitial_tstep 0.1\nsaveint 60\nmassint 60\n")


def lake_truth(run, solver):
    z, h = read_grid(os.path.join(run.deck, "dem.asc"))[0], None
    for t, h in run.frames():
        pass
    w = z < 0.99
    return {"level error, largest (m)": float(np.abs((z + h)[w] - 1.0).max()),
            "speed, largest (m/s)": float(np.nanmax(run.grid(".maxVc")))}


def make_ritter(d):
    nx, ny, dx = 400, 4, 5.0
    x = (np.arange(nx) + .5) * dx
    write_grid(os.path.join(d, "dem.asc"), np.zeros((ny, nx)), dx)
    write_grid(os.path.join(d, "start.asc"), np.tile(np.where(x < 1000, 1.0, 0.0), (ny, 1)), dx)
    write_text(os.path.join(d, "base.par"), "demfile dem.asc\nstartfile start.asc\nfpfric 0\n"
               "sim_time 60\ninitial_tstep 0.1\nsaveint 60\nmassint 10\n")


def ritter_truth(run, solver):
    for t, h in run.frames():
        pass
    x = (np.arange(h.shape[1]) + .5) * run.head["cellsize"]
    c0 = np.sqrt(G)
    s = (x - 1000.0) / t
    exact = np.where(s <= -c0, 1.0, np.where(s >= 2 * c0, 0.0, (2 * c0 - s) ** 2 / (9 * G)))
    return {"depth error, RMS (m)": rmse(h[1], exact)}


THACKER = {"a": 1.0, "h0": 0.5, "L": 4.0, "n": 400}


def thacker_exact(x, t):
    """Planar oscillation in a frictionless parabolic bowl (Thacker 1981, as in SWASHES)."""
    a, h0 = THACKER["a"], THACKER["h0"]
    w = np.sqrt(2 * G * h0) / a
    b = np.sqrt(2 * G * h0) / 2
    xc = x - THACKER["L"] / 2
    eta = -(b * b / (4 * G)) * np.cos(2 * w * t) - b * b / (4 * G) - (b * w / G) * np.cos(w * t) * xc
    z = h0 * ((xc / a) ** 2 - 1)
    return z, np.clip(eta - z, 0, None)


def thacker_period():
    return 2 * np.pi * THACKER["a"] / np.sqrt(2 * G * THACKER["h0"])


def make_thacker(d):
    nx, ny = THACKER["n"], 4
    dx = THACKER["L"] / nx
    x = (np.arange(nx) + .5) * dx
    z, h = thacker_exact(x, 0.0)
    write_grid(os.path.join(d, "dem.asc"), np.tile(z, (ny, 1)), dx)
    write_grid(os.path.join(d, "start.asc"), np.tile(h, (ny, 1)), dx)
    p = thacker_period()
    write_text(os.path.join(d, "base.par"), "demfile dem.asc\nstartfile start.asc\nfpfric 0\n"
               "sim_time {:.6f}\ninitial_tstep 0.001\nsaveint {:.6f}\nmassint {:.6f}\n".format(
                   3 * p + 1e-4, p / 8, p / 2))


def thacker_truth(run, solver):
    e, n = 0.0, 0
    for t, h in run.frames():
        x = (np.arange(h.shape[1]) + .5) * run.head["cellsize"]
        ex = thacker_exact(x, t)[1]
        w = (ex > 0) | (h[1] > 0.001)
        e += float(((h[1] - ex)[w] ** 2).sum())
        n += int(w.sum())
    return {"depth error over 3 swings, RMS (m)": float(np.sqrt(e / n))}


def copy_deck(name):
    def make(d):
        for f in os.listdir(os.path.join(DECKS, name)):
            shutil.copy(os.path.join(DECKS, name, f), os.path.join(d, f))
        par = [f for f in ("base.par", "case.par") if os.path.isfile(os.path.join(d, f))][0]
        with open(os.path.join(d, par)) as f:
            keep = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")
                    and ln.split()[0].lower() not in ("dirroot", "resroot", "elevoff")]
        os.remove(os.path.join(d, par))
        write_text(os.path.join(d, "base.par"), "\n".join(keep) + "\n")
    return make


def make_ea8a(d):
    """ACC runs with theta 0.9: at Boann's default, theta 1, the water in the deep pond at point 3
    keeps ringing and the peak there comes out twice too deep (Boann 14.18.0, 2026-12-22)."""
    copy_deck("ea8a")(d)
    with open(os.path.join(d, "base.par")) as f:
        write_text(os.path.join(d, "theta09.par"), f.read() + "theta 0.9\n")


def make_taumsauk(d):
    src = os.path.join(DECKS, "taumsauk")
    subprocess.check_call([sys.executable, os.path.join(src, "build_deck.py"),
                           os.path.join(src, "case01.dem"), d], stdout=subprocess.DEVNULL)
    for f in os.listdir(d):
        if f.endswith(".par"):
            with open(os.path.join(d, f)) as g:
                t = [ln for ln in g if ln.split()[0] not in ("dirroot", "resroot", "z_units",
                                                             "xy_units")]
            write_text(os.path.join(d, f), "".join(t))


# ---------------------------------------------------------------- truth, case by case

def ea_levels(run, ext=".mxe"):
    a = run.grid(ext)
    return {n: float(np.nan_to_num(a[cell(run.head, x, y)], nan=-9999.0))
            for n, x, y in points(os.path.join(run.deck, "points.csv"))}


def ea1_truth(run, solver):
    pts = points(os.path.join(run.deck, "points.csv"))
    t, v = run.series(pts)
    z = read_grid(os.path.join(run.deck, "dem.asc"))[0]
    lv = v + np.array([z[cell(run.head, x, y)] for _, x, y in pts])
    return {"level at 8 h, point 1 (m)": float(np.interp(8 * 3600, t, lv[:, 0])),
            "level at 20 h, point 1 (m)": float(np.interp(20 * 3600, t, lv[:, 0]))}


def ea2_truth(run, solver):
    d = ea_levels(run, ".max")
    return {"wetted points among 10, 11, 12": float(sum(d[k] > 0.005 for k in ("10", "11", "12"))),
            "wetted points among 13 to 16": float(sum(d[k] > 0.005 for k in
                                                      ("13", "14", "15", "16")))}


def ea3_truth(run, solver):
    return {"peak level in the first hollow (m)": ea_levels(run)["1"]}


def ea4_truth(run, solver):
    d = ea_levels(run, ".max")
    order = [d[k] for k in ("1", "2", "3", "4", "5")]
    return {"peak depth falls with distance (steps of 4)":
            float(sum(a > b for a, b in zip(order, order[1:])))}


def ea5_truth(run, solver):
    d = ea_levels(run)
    return {"peak level, point 1 (m)": d["1"], "peak level, point 3 (m)": d["3"],
            "peak speed, point 4 (m/s)": ea_levels(run, ".maxVc")["4"]}


def ea6_truth(run, solver):
    d = ea_levels(run, ".max")
    return {"peak depth, gauges 1 to 5, lowest (m)": min(d[k] for k in ("G1", "G2", "G3", "G4", "G5")),
            "peak depth, gauges 1 to 5, highest (m)": max(d[k] for k in
                                                          ("G1", "G2", "G3", "G4", "G5"))}


def ea8_truth(run, solver):
    d = ea_levels(run, ".max")
    return {"peak depth, point 1 (m)": d["1"], "peak depth, point 3 (m)": d["3"],
            "peak depth, points 2, 4 and 7, highest (m)": max(d["2"], d["4"], d["7"])}


def flume_truth(run, solver):
    g = {n: (x, y) for n, x, y in points(os.path.join(run.deck, "gauges.csv"))}
    names = ("G1", "G2", "G4", "G6")
    t, v = run.series([(n,) + g[n] for n in names])
    out = {}
    for k, n in enumerate(names):
        m = np.loadtxt(os.path.join(run.deck, n + ".csv"), delimiter=",", skiprows=1)
        m = m[m[:, 0] <= t[-1]]
        out["depth error at {}, RMS (m)".format(n)] = rmse(np.interp(m[:, 0], t, v[:, k]), m[:, 1])
    return out


def toce_truth(run, solver):
    pts = points(os.path.join(run.deck, "gauges.csv"))
    t, v = run.series(pts)
    m = np.genfromtxt(os.path.join(run.deck, "measured.txt"), skip_header=1)
    m = m[m[:, 0] <= t[-1]]
    e = [rmse(np.interp(m[:, 0], t, v[:, k]), m[:, k + 1]) for k in range(len(pts))]
    pk = [abs(float(v[:, k].max() - m[:, k + 1].max())) for k in range(len(pts))]
    return {"depth error, mean RMS of 9 gauges (m)": float(np.mean(e)),
            "peak depth error, mean of 9 gauges (m)": float(np.mean(pk))}


MALPASSET = [(4947, 4289, 40.3), (5717, 4407, 14.6), (6775, 3869, 24.0), (7128, 3162, 12.8),
             (8585, 3443, 11.8), (9674, 3085, 8.3), (10939, 3044, 10.1), (11724, 2810, 6.8),
             (12723, 2485, 5.4)]


def malpasset_truth(run, solver):
    """Depths at the cells that hold the gauges. The script of 25 November 2026 read one row (20 m)
    too far north and gave 4.36 (FV1) and 3.75 m (DG2); read correctly they are 4.70 and 5.00 m."""
    a = np.nan_to_num(run.grid(".max"))
    sim = [a[cell(run.head, x, y)] for x, y, _ in MALPASSET]
    # depths are saved every 200 s, so a travel time is known to about 200 s
    t, v = run.series([("A", 5550, 4400), ("B", 11900, 3250), ("C", 13000, 2700)])
    arr = [float(t[np.argmax(v[:, k] > 0.5)]) if (v[:, k] > 0.5).any() else 1e9 for k in range(3)]
    return {"peak depth error, RMS of 9 gauges (m)": rmse(sim, [m[2] for m in MALPASSET]),
            "travel time A to B (s, measured 1140)": arr[1] - arr[0],
            "travel time A to C (s, measured 1320)": arr[2] - arr[0]}


def taumsauk_truth(run, solver):
    sys.path.insert(0, os.path.join(DECKS, "taumsauk"))
    import score
    with open(os.path.join(DECKS, "taumsauk", "observations.json")) as f:
        obs = json.load(f)
    o = score.score(run.deck, run.folder, obs)
    return {"flood outline overlap (CSI)": o["outline"]["csi"],
            "mountain marks, RMS (m)": o["mountain"]["all"]["rmse"],
            "river marks, RMS (m)": o["river"]["rmse"],
            "river peak below the Shut-Ins (cfs, surveyed 90,000)": o["peaks"]["shut-ins"][0],
            "lower reservoir peak level (ft, recorded 751.1)": o["lake"]["max_ft"]}


# ---------------------------------------------------------------- the list
# truth limits: name of the figure -> (lowest, highest) allowed. A limit is either the tolerance of
# the benchmark itself (marked in KIND) or, for field and laboratory cases, the accuracy Boann had
# when the benchmark was first scored, plus a margin. INF means no limit on that side.
INF = float("inf")


class Case:
    def __init__(self, name, title, kind, make, truth, runs, quick=True, cells=""):
        self.name, self.title, self.kind = name, title, kind
        self.make, self.truth, self.runs, self.quick = make, truth, runs, quick


def same(lims, *solvers):
    return [(s, "base", lims) for s in solvers]


CASES = [
    Case("lake", "Lake at rest over two humps", "exact", make_lake, lake_truth,
         same({"level error, largest (m)": (0, 0.001), "speed, largest (m/s)": (0, 0.01)},
              "acc", "fv", "fv2", "dg2")),
    Case("ritter", "Dam break on a dry flat bed (Ritter)", "exact", make_ritter, ritter_truth,
         [("fv", "base", {"depth error, RMS (m)": (0, 0.012)}),
          ("fv2", "base", {"depth error, RMS (m)": (0, 0.005)}),
          ("dg2", "base", {"depth error, RMS (m)": (0, 0.004)})]),
    Case("thacker", "Water swinging in a bowl (Thacker)", "exact", make_thacker, thacker_truth,
         [("fv", "base", {"depth error over 3 swings, RMS (m)": (0, 0.021)}),
          ("dg2", "base", {"depth error over 3 swings, RMS (m)": (0, 0.014)})]),
    Case("ea1", "UK EA test 1, flooding a disconnected water body", "published", copy_deck("ea1"),
         ea1_truth, same({"level at 8 h, point 1 (m)": (10.34, 10.36),
                          "level at 20 h, point 1 (m)": (10.24, 10.27)}, "acc", "fv", "dg2")),
    Case("ea2", "UK EA test 2, filling of hollows", "published", copy_deck("ea2"), ea2_truth,
         same({"wetted points among 10, 11, 12": (3, 3), "wetted points among 13 to 16": (0, 0)},
              "acc", "fv")),
    Case("ea3", "UK EA test 3, momentum over a sill", "published", copy_deck("ea3"), ea3_truth,
         same({"peak level in the first hollow (m)": (9.95, 10.03)}, "fv", "dg2")),
    Case("ea4", "UK EA test 4, spreading over a flat plain", "published", copy_deck("ea4"),
         ea4_truth, same({"peak depth falls with distance (steps of 4)": (4, 4)}, "acc", "fv")),
    Case("ea5", "UK EA test 5, valley flood from a dam failure", "published", copy_deck("ea5"),
         ea5_truth, same({"peak level, point 1 (m)": (174.4, 175.0),
                          "peak level, point 3 (m)": (155.5, 156.1),
                          "peak speed, point 4 (m/s)": (1.5, 2.2)}, "acc"), quick=False),
    Case("ea6a", "UK EA test 6A, dam break in a flume", "published", copy_deck("ea6a"), ea6_truth,
         same({"peak depth, gauges 1 to 5, lowest (m)": (0.05, INF),
               "peak depth, gauges 1 to 5, highest (m)": (0, 0.20)}, "fv", "dg2")),
    Case("ea8a", "UK EA test 8A, rain and a burst main in a town", "published", make_ea8a, ea8_truth,
         [(v, p, {"peak depth, point 1 (m)": (0.5, 0.65), "peak depth, point 3 (m)": (0.70, 0.87),
                  "peak depth, points 2, 4 and 7, highest (m)": (0, 0.39)})
          for v, p in (("acc", "theta09"), ("fv", "base"))], quick=False),
    Case("flume", "Laboratory dam break round a building (Soares-Frazao and Zech)", "measured",
         copy_deck("flume"), flume_truth,
         same({"depth error at G6, RMS (m)": (0, 0.012), "depth error at G4, RMS (m)": (0, 0.045)},
              "fv", "dg2")),
    Case("toce", "Laboratory flood through a model town (Toce)", "measured", copy_deck("toce"),
         toce_truth, same({"depth error, mean RMS of 9 gauges (m)": (0, 0.022),
                           "peak depth error, mean of 9 gauges (m)": (0, 0.018)}, "fv", "dg2")),
    Case("malpasset", "Malpasset dam failure, France, 1959", "measured", copy_deck("malpasset"),
         malpasset_truth,
         [("fv", "base", {"peak depth error, RMS of 9 gauges (m)": (0, 5.2),
                          "travel time A to B (s, measured 1140)": (900, 1700),
                          "travel time A to C (s, measured 1320)": (900, 1700)}),
          ("dg2", "base", {"peak depth error, RMS of 9 gauges (m)": (0, 5.5),
                           "travel time A to B (s, measured 1140)": (900, 1700),
                           "travel time A to C (s, measured 1320)": (900, 1700)})], quick=False),
    Case("taumsauk", "Taum Sauk reservoir failure, Missouri, 2005", "measured", make_taumsauk,
         taumsauk_truth,
         [(s, p, {"flood outline overlap (CSI)": (0.70, 1), "mountain marks, RMS (m)": (0, 4.5),
                  "river marks, RMS (m)": (0, 3.2),
                  "lower reservoir peak level (ft, recorded 751.1)": (749.1, 753.1)})
          for s, p in (("fv", "usgs_n050"), ("fv", "ferc_n050"), ("fv", "usgs_zones"),
                       ("fv", "ferc_zones"), ("dg2", "usgs_zones"), ("dg2", "ferc_zones"))],
         quick=False),
]


# ---------------------------------------------------------------- running

def par_value(path, key, default):
    with open(path) as f:
        for ln in f:
            p = ln.split()
            if len(p) > 1 and p[0].lower() == key:
                return p[1]
    return default


def boann_version(boann):
    with open(os.path.join(boann, "boann", "hydro", "version.py"), encoding="utf-8") as f:
        return re.search(r'^BOANN_VERSION = "([^"]+)"', f.read(), re.M).group(1)


def fetch_latest():
    import urllib.request
    url = "https://codeload.github.com/nickdbendickson/boann/zip/refs/heads/main"
    print("Downloading the newest Boann ...")
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    dst = os.path.join(HERE, "boann-latest")
    shutil.rmtree(dst, ignore_errors=True)
    zipfile.ZipFile(io.BytesIO(data)).extractall(dst)
    return os.path.join(dst, os.listdir(dst)[0])


def engine_hash(boann):
    """So that a kept run is never taken for the run of another Boann with the same version."""
    h, d = hashlib.sha256(), os.path.join(boann, "boann", "hydro")
    for f in sorted(os.listdir(d)):
        if f.endswith((".py", ".metal", ".cpp", ".h")):
            with open(os.path.join(d, f), "rb") as g:
                h.update(f.encode() + g.read())
    return h.hexdigest()[:16]


def deck_hash(d):
    h = hashlib.sha256()
    for f in sorted(os.listdir(d)):
        p = os.path.join(d, f)
        if os.path.isfile(p) and not f.startswith("_"):
            with open(p, "rb") as g:
                h.update(f.encode() + b"\0" + g.read())
    return h.hexdigest()


def pick_backend(boann, asked, env):
    """Boann's own 'auto' never picks OpenCL. Off the Mac, take a graphics card when one works."""
    if asked != "auto" or platform.system() == "Darwin":
        return asked
    code = ("import sys; sys.path.insert(0, sys.argv[1])\n"
            "from boann.hydro import opencl_backend as o\n"
            "from boann.hydro.backends import make_backend\n"
            "assert any(d[4] for d in o.devices())\nmake_backend('opencl')")
    try:
        rc = subprocess.call([sys.executable, "-c", code, boann], env=env, timeout=300,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        rc = 1
    print("OpenCL graphics card: " + ("found, using it" if rc == 0 else "none works, using the CPU"))
    return "cpu" if rc else "opencl"


def threads(deck):
    """Cores worth using for this grid. A tiny grid is slower on many cores; the result is the same."""
    with open(os.path.join(deck, "_cells")) as f:
        cells = int(f.read())
    return str(max(1, min(os.cpu_count() or 1, cells // 10000)))


def solve(boann, version, case, solver, par, work, backend, env, fresh):
    deck = os.path.join(work, case.name, "deck")
    if not os.path.isdir(deck):
        os.makedirs(deck + ".new", exist_ok=True)
        case.make(deck + ".new")
        dem = [f for f in os.listdir(deck + ".new") if f in ("dem.asc", "bed.dem", "terrain.dem.asc")]
        with open(os.path.join(deck + ".new", dem[0])) as f:
            size = [int(float(f.readline().split()[1])) for _ in range(2)]
        write_text(os.path.join(deck + ".new", "_cells"), str(size[0] * size[1]))
        os.rename(deck + ".new", deck)
    name = solver + "_" + par
    out = os.path.join(work, case.name, name)
    mark = out + ".json"
    key = [version, engine_hash(boann), backend, deck_hash(deck)]
    if not fresh and os.path.isfile(mark):
        with open(mark) as f:
            old = json.load(f)
        if old.get("key") == key:
            return deck, out, old["stats"], True
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    with open(os.path.join(deck, par + ".par")) as f:
        text = f.read()
    # the run deck lives beside the deck folder's files, so relative names in it still work
    run_par = os.path.join(deck, "_run_" + name + ".par")
    write_text(run_par, text.rstrip("\n") + "\nz_units metres\nxy_units metres\nresroot run\n"
               "dirroot ../" + name + "\n")
    st = os.path.join(out, "_stats.json")
    log = out + ".log"
    if "OMP_NUM_THREADS" not in env:
        env = dict(env, OMP_NUM_THREADS=threads(deck))
    with open(log, "w") as f:
        rc = subprocess.call([sys.executable, os.path.join(boann, "boann.py"), "run", run_par,
                              "--solver", solver, "--backend", backend, "--outputs", "none",
                              "--stats-json", st], stdout=f, stderr=subprocess.STDOUT, env=env)
    if rc:
        with open(log, errors="replace") as f:
            tail = f.read().strip().splitlines()[-6:]
        raise RuntimeError("Boann stopped with exit code {}. Last lines of {}:\n    {}".format(
            rc, log, "\n    ".join(tail)))
    with open(st) as f:
        stats = json.load(f)
    write_text(mark, json.dumps({"key": key, "stats": stats}))
    return deck, out, stats, False


def compare_grid(run, ref, dx):
    """Peak depths against the stored cloud run: (RMS difference, 99th percentile, wet-area CSI)."""
    a = np.nan_to_num(run.grid(".max"))
    b = ref["peak_mm"].astype(float) / float(ref["scale"])
    if a.shape != b.shape:
        raise RuntimeError("the result grid has another size than the reference")
    t = float(ref["wet"])
    w = (a > t) | (b > t)
    d = np.abs(a - b)[w]
    both = ((a > t) & (b > t)).sum()
    return float(np.sqrt((d ** 2).mean())), float(np.percentile(d, 99)), float(both / w.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--cases", default="")
    ap.add_argument("--solvers", default="", help="only these solvers, e.g. fv,acc")
    ap.add_argument("--backend", default="auto", choices=("auto", "metal", "opencl", "cpu"))
    ap.add_argument("--boann", default=os.path.join(HERE, "boann"), help="folder that holds boann.py")
    ap.add_argument("--latest", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--work", default="")
    ap.add_argument("--write-reference", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    pick = [c for c in a.cases.split(",") if c]
    bad = set(pick) - {c.name for c in CASES}
    if bad:
        sys.exit("No such case: {}. Known: {}".format(", ".join(sorted(bad)),
                                                      ", ".join(c.name for c in CASES)))
    cases = [c for c in CASES if (c.name in pick if pick else (c.quick or not a.quick))]
    if a.list:
        for c in CASES:
            print("{:10s} {:6s} {:10s} {}  [{}]".format(
                c.name, "quick" if c.quick else "full", c.kind, c.title,
                ", ".join(sorted({r[0] for r in c.runs}))))
        return 0
    boann = fetch_latest() if a.latest else os.path.abspath(a.boann)
    version = boann_version(boann)
    host = re.sub(r"[^A-Za-z0-9]+", "-", platform.system() + "-" + platform.machine()).strip("-")
    work = os.path.abspath(a.work) if a.work else os.path.join(
        HERE, "results", "{}-{}-{}".format(host, a.backend, version))
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ)
    for k, sub in (("DAMSAFETY_MF_CACHE", "kernels"), ("PYTHONPYCACHEPREFIX", "pycache")):
        env[k] = os.path.join(HERE, "cache", sub)
        os.makedirs(env[k], exist_ok=True)
    backend = pick_backend(boann, a.backend, env)
    refs = {}
    rp = os.path.join(REFDIR, "reference.json")
    if os.path.isfile(rp):
        with open(rp) as f:
            refs = json.load(f)
    runs = [(c, r) for c in cases for r in c.runs
            if not a.solvers or r[0] in a.solvers.split(",")]
    print("Boann {} on {} {}, Python {}, backend {}".format(
        version, platform.system(), platform.machine(), platform.python_version(), backend))
    if refs and refs["boann_version"] != version:
        print("Note: the stored reference is Boann {}. A result that moved on purpose since then "
              "shows up as a reference FAIL.".format(refs["boann_version"]))
    print("{} runs. Results go to {}\n".format(len(runs), work))
    report, new = [], {"boann_version": version, "runs": {}}
    for i, (c, (solver, par, lims)) in enumerate(runs, 1):
        tag = "{}/{}{}".format(c.name, solver, "" if par == "base" else "_" + par)
        print("[{}/{}] {} ...".format(i, len(runs), tag), flush=True)
        row = {"run": tag, "case": c.title, "kind": c.kind, "checks": [], "ok": False}
        report.append(row)
        try:
            t0 = time.time()
            deck, out, stats, old = solve(boann, version, c, solver, par, work, backend, env, a.fresh)
            row.update(device=stats.get("device", "?"), backend=stats.get("backend", "?"),
                       seconds=stats.get("wall_s"), reused=old)
            run = Run(out, deck, float(par_value(os.path.join(deck, par + ".par"), "saveint", 1e9)))
            got = c.truth(run, solver)

            def check(kind, name, value, lo, hi):
                ok = bool(np.isfinite(value) and lo <= value <= hi)
                row["checks"].append({"type": kind, "name": name, "value": value,
                                      "low": None if lo == -INF else lo,
                                      "high": None if hi == INF else hi, "ok": ok})
            if backend != "auto":
                check("truth", "ran on the backend asked for", float(row["backend"] == backend), 1, 1)
            for n, (lo, hi) in lims.items():
                check("truth", n, got[n], lo, hi)
            moved = max(abs(stats.get("injected_m3") or 0) + abs(stats.get("initial_volume_m3") or 0)
                        + abs(stats.get("rain_m3") or 0), 1e-9)
            check("truth", "water lost or made (% of all water)",
                  100 * abs(stats["mass_error_m3"]) / moved, 0, 0.1)
            ref = (refs.get("runs") or {}).get(tag)
            gp = os.path.join(REFDIR, tag.replace("/", "_") + ".npz")
            if a.write_reference:
                p = np.nan_to_num(run.grid(".max"))
                scale = 10000.0 if p.max() < 5 else 1000.0
                wet = 0.001 if p.max() < 1 else 0.01 if p.max() < 5 else 0.05
                np.savez_compressed(gp, peak_mm=np.round(p * scale).astype(np.uint16 if p.max() * scale
                                    < 65000 else np.uint32), scale=scale, wet=wet)
                new["runs"][tag] = {"truth": got, "typical_depth_m":
                                    float(np.percentile(p[p > wet], 90)), "deck": deck_hash(deck)}
            elif ref is None or not os.path.isfile(gp):
                check("reference", "stored reference result present", 0.0, 1, 1)
            else:
                check("reference", "same input files as the cloud run",
                      float(deck_hash(deck) == ref["deck"]), 1, 1)
                with np.load(gp) as z:
                    r, p99, csi = compare_grid(run, z, run.head["cellsize"])
                lim = ref["limits"]
                check("reference", "peak depth difference, RMS (m)", r, 0, lim["rms_m"])
                check("reference", "flooded area in common (CSI)", csi, lim["csi"], 1)
                for n, v in ref["truth"].items():
                    if n in lim["figures"]:
                        s = lim["figures"][n]
                        check("reference", n + " as in the cloud", got[n], v - s, v + s)
                row["p99_m"] = p99
            row["ok"] = all(k["ok"] for k in row["checks"])
            print("    {}  {:.0f} s{} on {}".format("PASS" if row["ok"] else "FAIL",
                  row["seconds"] or time.time() - t0, " (kept from before)" if old else "",
                  row["device"]))
        except Exception as e:                       # one broken case must not hide the others
            row["error"] = "{}: {}".format(type(e).__name__, e)
            print("    FAIL  " + row["error"])
        for k in row["checks"]:
            if not k["ok"]:
                print("      {} {}: {:.5g} is outside {} to {}".format(
                    k["type"], k["name"], k["value"], k["low"], k["high"]))
        save(report, work, version, backend, len(runs))
    if a.write_reference:
        if os.path.isfile(rp):
            with open(rp) as f:
                before = json.load(f)
            if before["boann_version"] == version:
                new["runs"] = dict(before["runs"], **new["runs"])
        write_text(rp, json.dumps(new, indent=1, sort_keys=True))
    good = sum(r["ok"] for r in report)
    print("\n" + "=" * 60)
    print("{}: {} of {} runs passed every check".format(
        "PASS" if good == len(runs) and runs else "FAIL", good, len(runs)))
    print("Report: " + os.path.join(work, "REPORT.md"))
    return 0 if good == len(runs) and runs else 1


def save(report, work, version, backend, total):
    good = sum(r["ok"] for r in report)
    ln = ["# Boann benchmark check", "",
          "**{}**: {} of {} runs passed every check.".format(
              "PASS" if good == total else "FAIL" if len(report) == total else "UNFINISHED", good, total),
          "", "Boann {}, {} {}, Python {}, backend asked for: {}.".format(
              version, platform.system(), platform.machine(), platform.python_version(), backend), "",
          "| Run | Result | Seconds | Device |", "|---|---|---|---|"]
    for r in report:
        ln.append("| {} | {} | {} | {} |".format(r["run"], "PASS" if r["ok"] else "**FAIL**",
                  "" if r.get("seconds") is None else "{:.0f}".format(r["seconds"]),
                  r.get("device", "")))
    ln += ["", "## Every check", "", "| Run | Against | Check | Value | Allowed | |",
           "|---|---|---|---|---|---|"]
    for r in report:
        if r.get("error"):
            ln.append("| {} | | {} | | | **FAIL** |".format(
                r["run"], r["error"].replace("\n", " ").replace("|", "/")))
        for k in r["checks"]:
            ln.append("| {} | {} | {} | {:.5g} | {} to {} | {} |".format(
                r["run"], r["kind"] if k["type"] == "truth" else "cloud run", k["name"], k["value"],
                "" if k["low"] is None else "{:.6g}".format(k["low"]),
                "" if k["high"] is None else "{:.6g}".format(k["high"]), "ok" if k["ok"] else "**FAIL**"))
    with open(os.path.join(work, "REPORT.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(ln) + "\n")
    with open(os.path.join(work, "report.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"boann_version": version, "system": platform.platform(), "backend": backend,
                   "passed": good, "total": total, "runs": report}, f, indent=1)


if __name__ == "__main__":
    sys.exit(main())
