"""Score a Boann run of the Taum Sauk deck against what USGS and FERC measured. Needs only numpy.

usage: python3 score.py DECKDIR RESULTDIR [RESULTDIR ...]

RESULTDIR names start with <solver>_<usgs|ferc>_; writes compare.md and compare.json in DECKDIR.
"""
import json
import os
import sys

import numpy as np

FT = 0.3048
CFS = 0.3048 ** 3
T0 = {"usgs": 5 * 3600 + 16 * 60 + 35, "ferc": 5 * 3600 + 15 * 60}
SAVE = 120
BIN_WALL_ROW, NORTH_ROW, BREACH_COL = 766, 356, 510
LAKE_CELL = (1000, 440)


def grid(path):
    with open(path) as f:
        h = {k.lower(): float(v) for k, v in (f.readline().split() for _ in range(6))}
        a = np.array(f.read().split(), float).reshape(int(h["nrows"]), int(h["ncols"]))
    return np.where(a <= -9990, np.nan, a), h["xllcorner"], h["yllcorner"], h["cellsize"]


def inside(poly, x, y):
    m = np.zeros(x.shape, bool)
    for (ax, ay), (bx, by) in zip(poly, poly[1:] + poly[:1]):
        if ay == by:
            continue
        hit = (y > min(ay, by)) & (y <= max(ay, by))
        m[hit] ^= x[hit] < ax + (y[hit] - ay) * (bx - ax) / (by - ay)
    return m


def clock(s):
    return "{:02d}:{:02d}".format(*divmod(int(round(s / 60.0)), 60)) if s is not None else "never"


def stats(e):
    e = np.asarray(e, float)
    if not len(e):
        return None
    return {"n": len(e), "rmse": float(np.sqrt((e ** 2).mean())), "bias": float(e.mean()),
            "mae": float(np.abs(e).mean())}


def crossing(t, v, level):
    i = np.where(v >= level)[0]
    if not len(i):
        return None
    i = int(i[0])
    if i == 0:
        return float(t[0])
    return float(t[i - 1] + (level - v[i - 1]) / (v[i] - v[i - 1]) * (t[i] - t[i - 1]))


def score(deck, res, obs):
    z, x0, y0, c = grid(os.path.join(deck, "terrain.dem.asc"))
    h0 = grid(os.path.join(deck, "start.asc"))[0]
    ny, nx = z.shape
    top = y0 + ny * c
    k, r = np.meshgrid(np.arange(nx), np.arange(ny))
    x, y = x0 + (k + 0.5) * c, top - (r + 0.5) * c
    depth = np.nan_to_num(grid(os.path.join(res, "run.max"))[0])
    level = grid(os.path.join(res, "run.mxe"))[0]
    wet = (depth > 0.1) & np.isfinite(level)
    hyd = os.path.basename(os.path.normpath(res)).split("_")[1]
    out = {}

    # outline, above the bin wall, below USGS's upstream mapping limit
    flood = np.zeros(z.shape, bool)
    for p in obs["outline_utm15"]:
        flood |= inside(p, x, y)
    area = (r >= NORTH_ROW) & (r < BIN_WALL_ROW) & (k < BREACH_COL) & (h0 <= 0)
    a, b = wet & area, flood & area
    ac = c * c / 4046.86
    out["outline"] = {"csi": float((a & b).sum() / (a | b).sum()), "hit": float((a & b).sum() / b.sum()),
                      "false": float((a & ~b).sum() / a.sum()), "model_ac": float(a.sum() * ac),
                      "usgs_ac": float(b.sum() * ac)}

    # mountain marks: the nearest wet cell within 2 cells
    err, dry, side, floor = [], 0, [], []
    for s, mx, my, ml, _ in obs["mountain_marks"]:
        i, j = int((top - my) / c), int((mx - x0) / c)
        w = np.s_[max(0, i - 2):i + 3, max(0, j - 2):j + 3]
        floor.append(z[i, j] - ml)
        if not wet[w].any():
            dry += 1
            continue
        d = np.where(wet[w], (x[w] - mx) ** 2 + (y[w] - my) ** 2, np.inf)
        err.append(level[w].flat[d.argmin()] - ml)
        side.append(s)
    side = np.array(side)
    err = np.array(err)
    out["mountain"] = {"all": stats(err), "left": stats(err[side == "l"]),
                       "right": stats(err[side == "r"]), "dry": dry, "terrain": stats(floor)}

    # river marks: USGS bank averages against the mean peak level within 40 m of the centreline
    line = np.array(obs["river_line"], float)
    st = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))] / FT
    st *= 25900 / st[-1]
    prof = []
    for s, ml in obs["river_marks_ft"]:
        px, py = np.interp(s, st, line[:, 0]), np.interp(s, st, line[:, 1])
        near = wet & ((x - px) ** 2 + (y - py) ** 2 < 40 ** 2) if s < 25900 else np.zeros_like(wet)
        if near.any():
            prof.append((s, ml, float(level[near].mean() / FT)))
    prof = np.array(prof)
    above = prof[:, 0] > 11000
    out["river"] = stats((prof[above, 2] - prof[above, 1]) * FT)
    low = above & (prof[:, 0] < 19700)
    out["river_below_shutins"] = stats((prof[low, 2] - prof[low, 1]) * FT)
    up = prof[:, 0] >= 19700
    out["river_above_shutins"] = stats((prof[up, 2] - prof[up, 1]) * FT)
    out["profile"] = prof.round(1).tolist()

    # flows
    rows = []
    with open(os.path.join(res, "run.discharge")) as f:
        for ln in f:
            try:
                rows.append([float(v) for v in ln.split()])
            except ValueError:
                pass
    q = np.array([v for v in rows if len(v) == 6])
    t = q[:, 0] + T0[hyd]
    out["peaks"] = {n: [float(q[:, i].max() / CFS), clock(t[q[:, i].argmax()])]
                    for i, n in ((1, "breach foot"), (2, "mountain"), (3, "shut-ins"),
                                 (4, "lower river"), (5, "into lake"))}

    # lower reservoir
    i = 0
    lt, lv = [], []
    while True:
        p = os.path.join(res, "run-{:04d}.wd".format(i))
        if not os.path.isfile(p):
            break
        lt.append(i * SAVE + T0[hyd])
        lv.append((z[LAKE_CELL] + np.nan_to_num(grid(p)[0][LAKE_CELL])) / FT)
        i += 1
    lt, lv = np.array(lt, float), np.array(lv)
    m = np.array(obs["stage_hr_ft"])
    mt = np.arange(5.5 * 3600, lt[-1], 120.0)
    out["lake"] = {"start": clock(crossing(lt, lv, 736.6)), "at745": clock(crossing(lt, lv, 745.0)),
                   "at750": clock(crossing(lt, lv, 750.0)), "max_ft": float(lv.max()),
                   "end_ft": float(lv[-1]),
                   "curve_rmse_ft": float(np.sqrt(np.mean((np.interp(mt, lt, lv) - np.interp(
                       mt, m[:, 0] * 3600, m[:, 1])) ** 2)))}
    rise = m[m[:, 0] > 5.75]
    out["lake_obs"] = {n: clock(crossing(rise[:, 0] * 3600, rise[:, 1], v))
                       for n, v in (("start", 736.6), ("at745", 745.0), ("at750", 750.0))}
    return out


def main(deck, runs):
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "observations.json")) as f:
        obs = json.load(f)
    al = {os.path.basename(os.path.normpath(p)): score(deck, p, obs) for p in runs}
    first = next(iter(al.values()))
    names = list(al)
    m = lambda s: "{:.1f} / {:+.1f} m".format(s["rmse"], s["bias"]) if s else "none"
    pk = lambda n: (lambda o: "{:,.0f} at {}".format(*o["peaks"][n]))
    ob = first["lake_obs"]
    table = [
        ("Outline match (CSI)", "1.00", lambda o: "{:.2f}".format(o["outline"]["csi"])),
        ("Flooded area above bin wall, acres", "{:.0f}".format(first["outline"]["usgs_ac"]),
         lambda o: "{:.0f}".format(o["outline"]["model_ac"])),
        ("Outline covered / false share", "1.00 / 0.00",
         lambda o: "{:.2f} / {:.2f}".format(o["outline"]["hit"], o["outline"]["false"])),
        ("Mountain marks, RMSE / bias", "ground itself {}".format(m(first["mountain"]["terrain"])),
         lambda o: m(o["mountain"]["all"])),
        ("Mountain marks left dry", "0 of {}".format(len(obs["mountain_marks"])),
         lambda o: str(o["mountain"]["dry"])),
        ("River marks, RMSE / bias", "0", lambda o: m(o["river"])),
        ("River marks above the Shut-Ins", "0", lambda o: m(o["river_above_shutins"])),
        ("River marks below the Shut-Ins", "0", lambda o: m(o["river_below_shutins"])),
        ("Peak flow on the mountain, cfs", "about 289,000 to 297,000", pk("mountain")),
        ("River peak below the Shut-Ins, cfs", "90,000", pk("shut-ins")),
        ("River peak at 9,430 ft below Hwy N, cfs", "100,000", pk("lower river")),
        ("Lake starts to rise (736.6 ft)", ob["start"], lambda o: o["lake"]["start"]),
        ("Lake reaches 745 ft", ob["at745"], lambda o: o["lake"]["at745"]),
        ("Lake reaches 750 ft", ob["at750"], lambda o: o["lake"]["at750"]),
        ("Lake peak level, ft", "751.1", lambda o: "{:.1f}".format(o["lake"]["max_ft"])),
        ("Lake level curve, RMSE ft", "0", lambda o: "{:.1f}".format(o["lake"]["curve_rmse_ft"])),
    ]
    lines = ["| Measure | Observed | " + " | ".join(names) + " |", "|---" * (len(names) + 2) + "|"]
    lines += ["| {} | {} | {} |".format(a, b, " | ".join(f(al[n]) for n in names))
              for a, b, f in table]
    text = "# Taum Sauk 2005: Boann against the measured flood\n\n" + "\n".join(lines) + "\n"
    with open(os.path.join(deck, "compare.md"), "w") as f:
        f.write(text)
    with open(os.path.join(deck, "compare.json"), "w") as f:
        json.dump(al, f, indent=1)
    print(text)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2:])
