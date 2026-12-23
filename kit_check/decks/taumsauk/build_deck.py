"""Build the Taum Sauk 2005 embankment-failure deck for Boann. Needs only numpy.

usage: python3 build_deck.py case01.dem OUTDIR

case01.dem is the pre-failure 9.37 m ground from ORNL's TRITON v1.final test case (BSD-3-Clause).
The flood data are from USGS SIR 2006-5284 and the FERC staff report of 28 April 2006.
Output is byte-identical from run to run.
"""
import hashlib
import os
import sys

import numpy as np

FT = 0.3048
CFS = 0.3048 ** 3
DEM_SHA256 = "79e00786251fb5bc97b04dcd589b5d71607ec3e8cbdef1c3cfc810fd7139d7f5"

# Upper-reservoir outflow, m3/s each minute from 05:16:35 (USGS fig. 8, as tabulated by TRITON).
USGS_CMS = [226.5, 566.3, 3964.4, 5097.0, 6088.1, 7928.7, 8183.6, 8070.3, 7928.7, 7702.2, 7504.0, 7022.6,
5097.0, 4672.3, 4190.9, 3398.0, 2690.1, 1982.2, 1699.0, 1415.8, 1359.2, 1132.7, 707.9, 424.8,
396.4, 368.1, 339.8, 283.2, 141.6, 85.0, 56.6, 14.2, 11.3, 11.3, 11.2, 11.2, 11.1, 11.0, 11.0,
10.9, 10.9, 10.8, 10.8, 10.7, 10.6, 10.6, 10.5, 10.5, 10.4, 10.4, 10.3, 10.3, 10.2, 10.1, 10.1,
10.0, 10.0, 9.9, 9.9, 9.8, 9.7]
# Upper-reservoir outflow, (minutes after 05:00, cfs), FERC staff report fig. 8.6, as recorded.
FERC_CFS = [(15.65, 13456), (16.64, 25990), (17.64, 96293), (18.63, 177262), (19.62, 171423), (20.61,
247253), (21.6, 208793), (22.59, 268975), (23.58, 243361), (24.58, 251769), (25.59, 220627),
(26.58, 179598), (27.57, 164572), (28.56, 128837), (29.55, 124944), (30.54, 114356), (31.53,
77686), (32.52, 61648), (33.52, 38292), (34.51, 51683), (35.5, 36579), (36.49, 24589), (37.48,
19295), (38.47, 13067), (39.46, 12054), (40.46, 9719), (41.45, 8162), (42.43, 6527), (43.43,
3413), (44.42, 1077), (45.41, 843), (46.4, 688), (47.4, 688)]
# Centrelines in UTM 15N, listed going upstream: the river from the lower dam to Highway N, and
# the flood path on Proffit Mountain from the river to the breach.
RIVER = [[691208, 4151959], [691216, 4152009], [691223, 4152058], [691230, 4152108], [691237, 4152157],
[691255, 4152203], [691278, 4152247], [691301, 4152292], [691324, 4152336], [691347, 4152381],
[691370, 4152425], [691393, 4152469], [691416, 4152514], [691439, 4152558], [691462, 4152602],
[691485, 4152647], [691509, 4152691], [691509, 4152737], [691492, 4152784], [691475, 4152831],
[691458, 4152878], [691440, 4152925], [691422, 4152971], [691401, 4153016], [691379, 4153062],
[691357, 4153107], [691335, 4153152], [691313, 4153197], [691292, 4153242], [691270, 4153287],
[691248, 4153332], [691226, 4153377], [691205, 4153422], [691183, 4153467], [691161, 4153512],
[691134, 4153554], [691103, 4153592], [691071, 4153631], [691040, 4153670], [691008, 4153709],
[690977, 4153747], [690938, 4153779], [690896, 4153805], [690854, 4153832], [690812, 4153859],
[690769, 4153886], [690729, 4153915], [690690, 4153946], [690651, 4153978], [690621, 4154015],
[690608, 4154063], [690595, 4154111], [690584, 4154160], [690599, 4154207], [690613, 4154255],
[690628, 4154303], [690644, 4154350], [690662, 4154397], [690679, 4154444], [690697, 4154491],
[690715, 4154537], [690738, 4154582], [690762, 4154625], [690786, 4154669], [690810, 4154713],
[690827, 4154759], [690834, 4154809], [690841, 4154858], [690847, 4154908], [690854, 4154957],
[690857, 4155007], [690859, 4155057], [690861, 4155107], [690863, 4155157], [690877, 4155205],
[690891, 4155253], [690904, 4155301], [690942, 4155332], [690983, 4155361], [691024, 4155390],
[691065, 4155419], [691105, 4155448], [691144, 4155479], [691184, 4155510], [691212, 4155544],
[691196, 4155591], [691180, 4155639], [691153, 4155679], [691116, 4155713], [691080, 4155747],
[691043, 4155781], [691006, 4155814], [690968, 4155847], [690930, 4155879], [690892, 4155912],
[690854, 4155945], [690816, 4155977], [690778, 4156010], [690740, 4156043], [690720, 4156084],
[690715, 4156134], [690711, 4156183], [690749, 4156216], [690788, 4156248], [690826, 4156280],
[690866, 4156310], [690907, 4156339], [690948, 4156367], [690978, 4156404], [690994, 4156452],
[691010, 4156499], [691026, 4156546], [691039, 4156594], [691051, 4156643], [691063, 4156692],
[691074, 4156740], [691064, 4156788], [691051, 4156837], [691038, 4156885], [691005, 4156918],
[690961, 4156942], [690918, 4156967], [690871, 4156983], [690823, 4156997], [690775, 4157011],
[690727, 4157025], [690700, 4157067], [690675, 4157110], [690650, 4157154], [690625, 4157197],
[690600, 4157240], [690582, 4157287], [690564, 4157333], [690546, 4157380], [690522, 4157424],
[690497, 4157467], [690471, 4157510], [690445, 4157553], [690419, 4157595], [690394, 4157638],
[690380, 4157686], [690372, 4157735], [690364, 4157784], [690356, 4157834], [690386, 4157872],
[690420, 4157908], [690454, 4157945], [690482, 4157985], [690495, 4158033], [690507, 4158082],
[690520, 4158130], [690532, 4158179], [690544, 4158227], [690557, 4158276], [690569, 4158324],
[690578, 4158358]]
MOUNTAIN = [[690634, 4158006], [690683, 4158010], [690733, 4158014], [690783, 4158018], [690833, 4158022],
[690883, 4158025], [690933, 4158029], [690983, 4158028], [691032, 4158025], [691082, 4158021],
[691132, 4158018], [691182, 4158015], [691232, 4158012], [691278, 4157995], [691320, 4157969],
[691363, 4157943], [691405, 4157917], [691448, 4157891], [691491, 4157864], [691528, 4157832],
[691565, 4157797], [691601, 4157763], [691638, 4157729], [691674, 4157695], [691711, 4157661],
[691746, 4157626], [691772, 4157583], [691798, 4157540], [691824, 4157497], [691849, 4157454],
[691875, 4157411], [691901, 4157369], [691929, 4157327], [691958, 4157286], [691986, 4157245],
[692014, 4157204], [692042, 4157162], [692071, 4157122], [692100, 4157081], [692129, 4157040],
[692158, 4157000], [692187, 4156959], [692217, 4156918], [692249, 4156881], [692290, 4156852],
[692330, 4156822], [692370, 4156793], [692411, 4156763], [692457, 4156748], [692506, 4156737],
[692555, 4156726], [692604, 4156716], [692619, 4156713]]

CREST = 750.3 * FT            # lower dam spillway crest (USGS)
START = 736.1 * FT            # lower reservoir level before the flood (FERC)
POOL_BED = 720.0 * FT         # bed under the part of the lake the DEM shows as flat 750 ft water
SIM = 10800
T0 = {"usgs": 5 * 3600 + 16 * 60 + 35, "ferc": 5 * 3600 + 15 * 60}     # clock time of t = 0

# Manning's n: the middle of each range USGS used (mountain 0.08-0.125, river 0.045-0.125,
# lower reservoir 0.03-0.045). USGS set those ranges with this flood's marks, so they are not blind.
N_ZONES = {"mountain": 0.1025, "river": 0.085, "lake": 0.0375}
N_UNIFORM = 0.05              # Boann's own default, the blind run


def read_asc(path):
    with open(path, "rb") as f:
        raw = f.read()
    if hashlib.sha256(raw).hexdigest() != DEM_SHA256:
        sys.exit("case01.dem is not the file this deck was built from (checksum differs)")
    lines = raw.decode().split("\n", 6)
    h = {k.lower(): float(v) for k, v in (ln.split()[:2] for ln in lines[:6])}
    z = np.array(lines[6].split(), float).reshape(int(h["nrows"]), int(h["ncols"]))
    return z, h["xllcorner"], h["yllcorner"], h["cellsize"]


def write_asc(path, a, x0, y0, c, fmt="%.3f"):
    with open(path, "w", newline="\n") as f:
        f.write("ncols {}\nnrows {}\nxllcorner {!r}\nyllcorner {!r}\ncellsize {!r}\n"
                "NODATA_value -9999\n".format(a.shape[1], a.shape[0], x0, y0, c))
        for r in a:
            f.write(" ".join(fmt % v for v in r) + "\n")


def connected(ok, seed):
    s = np.zeros_like(ok)
    s[seed] = True
    while True:
        t = s.copy()
        t[1:] |= s[:-1]
        t[:-1] |= s[1:]
        t[:, 1:] |= s[:, :-1]
        t[:, :-1] |= s[:, 1:]
        t &= ok
        if (t == s).all():
            return s
        s = t


def d2(x, y, line):
    """Squared distance from every cell to a densified line."""
    p = np.array(line, float)
    p = np.vstack([p, (p[1:] + p[:-1]) / 2])
    out = np.full(x.shape, np.inf)
    for a, b in p:
        np.minimum(out, (x - a) ** 2 + (y - b) ** 2, out=out)
    return out


def main(dem, out):
    os.makedirs(out, exist_ok=True)
    z, x0, y0, c = read_asc(dem)
    ny, nx = z.shape
    top = y0 + ny * c
    cx = lambda k: x0 + (k + 0.5) * c
    cy = lambda r: top - (r + 0.5) * c

    # 1. TRITON raises 312 rim cells by 500 m to wall the upper reservoir; put them back.
    wall = z > 900
    z[wall] -= 500.0
    # 2. The lower dam: a 2-cell-thick crest line between the two abutments.
    dam = np.zeros(z.shape, bool)
    for t in np.linspace(0, 1, 200):
        r, k = 1060.5 + t * 8.0, 358.5 + t * 15.0
        dam[int(r):int(r) + 2, int(k):int(k) + 2] = True
    z[dam] = np.maximum(z[dam], CREST)
    # 3. The lake bed where the DEM holds a flat 750 ft water surface.
    seed = (1000, 400)
    ok = z <= CREST - 0.001
    lake = connected(ok & ~dam, seed)
    if lake[1075:].any():
        sys.exit("the lower dam leaks")
    pool = lake & (np.abs(z - 228.61) < 0.03)
    z[pool] = POOL_BED
    start = np.where(connected((z < START) & ~dam, seed), START - z, 0.0)

    cell = c * c
    af = lambda lev: (np.clip(lev - z, 0, None) * lake).sum() * cell / 1233.48
    print("grid {} x {} at {:.3f} m; wall cells lowered {}; pool cells given a bed {}".format(
        ny, nx, c, wall.sum(), pool.sum()))
    print("lake room 736.1 to 750 ft: {:.0f} acre-ft (USGS table about 3,600, FERC about 3,920)"
          .format(af(750 * FT) - af(START)))

    # 4. Roughness zones: nearest centreline, and the lake below its crest level.
    k, r = np.meshgrid(np.arange(nx), np.arange(ny))
    x, y = cx(k), cy(r)
    mtn = d2(x, y, MOUNTAIN) < d2(x, y, RIVER)
    n = np.where(mtn, N_ZONES["mountain"], N_ZONES["river"])
    n[lake & (r > 766)] = N_ZONES["lake"]

    write_asc(os.path.join(out, "terrain.dem.asc"), z, x0, y0, c)
    write_asc(os.path.join(out, "start.asc"), start, x0, y0, c, "%.4f")
    write_asc(os.path.join(out, "zones.n.asc"), n, x0, y0, c, "%.4f")

    # 5. Inflow: 16 cells (150 m, FERC's 496 ft breach floor) along the outer toe of the breach.
    rows = range(542, 558)
    with open(os.path.join(out, "taumsauk.bci"), "w", newline="\n") as f:
        for q in rows:
            f.write("P {:.3f} {:.3f} QVAR breach\n".format(cx(512), cy(q)))
        f.write("S {:.3f} {:.3f} FREE\n".format(x0, x0 + nx * c))
        f.write("W {:.3f} {:.3f} FREE\n".format(y0, top))
    usgs = [(60.0 * i, q) for i, q in enumerate(USGS_CMS)]
    ferc = [(0.0, 0.0)] + [(round((m - 15.0) * 60, 1), q * CFS) for m, q in FERC_CFS]
    for name, ser in (("usgs", usgs), ("ferc", ferc)):
        ser = ser + [(ser[-1][0] + 60, 0.0), (SIM + 1.0, 0.0)]
        t, q = np.array(ser).T
        print("{} hydrograph: peak {:,.0f} cfs, {:,.0f} acre-ft".format(
            name, q.max() / CFS, ((q[1:] + q[:-1]) / 2 * np.diff(t)).sum() / 1233.48))
        with open(os.path.join(out, name + ".bdy"), "w", newline="\n") as f:
            f.write("Taum Sauk upper reservoir outflow, m2/s per cell width, {}\nbreach\n{} seconds\n"
                    .format(name, len(ser)))
            for a, b in ser:
                f.write("{:.6f} {:.1f}\n".format(b / (c * len(rows)), a))

    # 6. Flow gauges: (x, y of the first cell, direction, width in cells).
    g = [(505, 520, "W", 60), (406, 426, "W", 42), (334, 550, "S", 34), (298, 631, "S", 40),
         (270, 830, "S", 65)]
    with open(os.path.join(out, "taumsauk.gauge"), "w", newline="\n") as f:
        f.write("{}\n".format(len(g)))
        for a, b, d, w in g:
            f.write("{:.3f} {:.3f} {} {:.3f}\n".format(cx(a), cy(b), d, w * c))

    for hyd in ("usgs", "ferc"):
        for rough in ("zones", "n050"):
            res = "{}_{}".format(hyd, rough)
            with open(os.path.join(out, res + ".par"), "w", newline="\n") as f:
                f.write("demfile terrain.dem.asc\nstartfile start.asc\nbcifile taumsauk.bci\n"
                        "bdyfile {}.bdy\ngaugefile taumsauk.gauge\nsim_time {}\ninitial_tstep 1\n"
                        "massint 10\nsaveint 120\nz_units metres\nxy_units metres\n".format(hyd, SIM))
                f.write("manningfile zones.n.asc\n" if rough == "zones" else
                        "fpfric {}\n".format(N_UNIFORM))
                f.write("resroot run\ndirroot results_{}\n".format(res))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
