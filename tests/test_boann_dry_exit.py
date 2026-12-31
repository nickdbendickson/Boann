"""The dry shortcuts of FV1, FV2, fv2h and DG2 against the full path they stand in for (Boann 17.0.12).

A face between two dry cells is not worked out (nothing passes it), and a dry cell that no face
brings water to, with no source and no rain, is not worked out either (it stays dry). On FV1, FV2
and DG2 a crest, structure or bridge face always runs in full. The kernels' claim is that each
shortcut leaves what the full path writes, to the bit. Here the CPU kernels are built twice: as
shipped, and with MF_DRY_FULL defined (MF_DRY_EXIT in the kernel files: no shortcut anywhere) and
run with the dry skips off, so every cell and face of the run window is worked out in full. Both
must write the same files byte for byte: on a valley flood over dry ground with a NoData hole and
open edges, on the same valley with a breakline, a gate, a bridge and a weir across it, in a box
whose culvert fills its dry half, and for a column of water let go on a steep, bumpy slope (cells
wet, dry again, and overdrawn within a step).

Not reached by these floods, and held by the kernels' own reasoning only: DG2's exit at the second
stage asks that the cell was dry at the step's start too (a cell emptied within the first stage and
then cut off from all water keeps half of what it had). Leaving that test out changed no file on
any flood tried here."""
import json
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import backends as be
from boann.hydro import culvert_cases as cc
from boann.hydro import engine_fv
from boann.hydro.cases import valley_deck, write_asc
from common import Skip, kernel_source, need_cpu_build

X0, Y0 = 500000.0, 5200000.0          # valley_deck's lower left corner
SOLVERS = (("fv1", {"order": 1}, be.FV_SPEC),
           ("fv2", {"order": 2}, be.FV2_SPEC),
           ("fv2h", {"order": 2, "one_stage": True}, be.FV2H_SPEC),
           ("dg2", {"order": 3}, be.DG2_SPEC))
SKIPS = ("DAMSAFETY_MF_SKIP", "DAMSAFETY_MF_CPU_TILES", "DAMSAFETY_MF_TILES")
FULL = "-DMF_DRY_FULL=1"
STATS = ("steps", "injected_m3", "outflow_m3", "final_volume_m3", "clipped_m3", "mass_error_m3")


def _lines(d):
    """valley_deck with a gate, a levee the flood overtops, a bridge and a weir across the channel."""
    os.makedirs(d, exist_ok=True)

    def gj(name, feats):
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": [
                {"type": "Feature", "properties": p,
                 "geometry": {"type": "LineString", "coordinates": c}} for p, c in feats]}, f)

    def across(x):
        return [[X0 + x, Y0 + 100.0], [X0 + x, Y0 + 1100.0]]

    gj("bl.geojson", [({"name": "levee", "crest_z": 305.0}, across(905.0))])
    gj("st.geojson", [({"type": "gate", "name": "g1", "sill": 305.2, "opening": 0.5}, across(505.0)),
                      ({"type": "weir", "name": "w1", "crest_z": 303.0}, across(1305.0))])
    with open(os.path.join(d, "run.bridge"), "w", encoding="utf-8") as f:
        f.write("b1 {:.1f} {:.1f} {:.1f} {:.1f} deck_top=304.4 low_chord=303.6 piers=2 "
                "pier_width=1.0\n".format(X0 + 1105.0, Y0 + 100.0, X0 + 1105.0, Y0 + 1100.0))
    return valley_deck(d, sim_s=2400.0, extra=("breaklinefile bl.geojson", "structurefile st.geojson",
                                               "bridgefile run.bridge"))


def _rough(d, ny=40, nx=40, dx=5.0, sim=240.0):
    """A closed box on a 5 % slope with bumps of up to 1.5 m, 2 m of water over its top quarter."""
    os.makedirs(d, exist_ok=True)
    xx = np.mgrid[0:ny, 0:nx][1].astype(float)
    z = 100.0 + 0.05 * (nx - xx) * dx + 1.5 * np.random.RandomState(7).rand(ny, nx)
    h0 = np.zeros_like(z)
    h0[:, :nx // 4] = 2.0
    write_asc(os.path.join(d, "run.dem.asc"), z, 0.0, 0.0, dx)
    write_asc(os.path.join(d, "run.start"), h0, 0.0, 0.0, dx)
    with open(os.path.join(d, "run.par"), "w", encoding="utf-8") as f:
        f.write("\n".join(["DEMfile run.dem.asc", "startfile run.start", "resroot run",
                           "dirroot results", "sim_time {:.1f}".format(sim), "initial_tstep 1.0",
                           "massint 30.0", "saveint {:.1f}".format(sim), "fpfric 0.03"]) + "\n")
    return os.path.join(d, "run.par")


DECKS = (("valley", lambda d: valley_deck(d, sim_s=1500.0)),
         ("lines", _lines),
         ("culvert", lambda d: cc.u2_box(d, dx=1.0, sim=300.0)),
         ("rough", _rough))


def _files(par):
    """{name: bytes} of every file the run at `par` wrote."""
    out = {}
    top = os.path.dirname(par)
    for dp, _dn, names in os.walk(top):
        if os.path.abspath(dp) == os.path.abspath(top):
            continue                              # the deck's own files
        for n in names:
            with open(os.path.join(dp, n), "rb") as f:
                out[os.path.relpath(os.path.join(dp, n), top)] = f.read()
    return out


def _all_runs(d, tag, skips):
    """Every deck on every solver under the CPU build of the current be.CPU_FLAGS; skips: the value
    of the three dry-skip switches (None: unset, as shipped)."""
    keep = {k: os.environ.get(k) for k in SKIPS}
    got = {}
    try:
        for k in SKIPS:
            os.environ.pop(k, None)
            if skips is not None:
                os.environ[k] = skips
        for deck, mk in DECKS:
            for name, how, _spec in SOLVERS:
                par = mk(os.path.join(d, "{}_{}_{}".format(tag, deck, name)))
                st = engine_fv.run_par(par, backend="cpu", **how)
                got[deck, name] = _files(par), {k: st[k] for k in STATS}
    finally:
        for k, v in keep.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    return got


def test_boann_dry_exit_every_shortcut_stands_behind_the_switch():
    """The full build has no dry shortcut left: each one in the three kernel files is written
    through MF_DRY_EXIT, which MF_DRY_FULL turns to false."""
    for name, sites in (("kernels_fv.metal", 3), ("kernels_fv2.metal", 6), ("kernels_dg2.metal", 3)):
        src = kernel_source(name).replace("\r\n", "\n")
        assert ("#if defined(MF_DRY_FULL)\n#define MF_DRY_EXIT(c) false\n#else\n"
                "#define MF_DRY_EXIT(c) (c)\n#endif\n") in src, name
        code = [ln.split("//", 1)[0] for ln in src.split("\n") if not ln.startswith("#define")]
        assert sum(ln.count("MF_DRY_EXIT(") for ln in code) == sites, name


def test_boann_dry_exit_gives_the_full_paths_files_byte_for_byte():
    need_cpu_build()
    if not be.find_compiler():
        raise Skip("no C++ compiler to build the kernels without their dry shortcuts")
    d = tempfile.mkdtemp(prefix="boann_dry_exit_")
    keep = be.CPU_FLAGS
    try:
        fast = _all_runs(d, "fast", None)
        shipped = {spec.name: be.build_cpu_library(spec) for _n, _h, spec in SOLVERS}
        be.CPU_FLAGS = keep + (FULL,)       # in the library's name, so a build of its own
        for _n, _h, spec in SOLVERS:
            path = be.build_cpu_library(spec)
            assert path != shipped[spec.name], (spec.name, path)
            assert FULL in be.cpu_build_command(spec, "c++", path), spec.name
        full = _all_runs(d, "full", "0")
    finally:
        be.CPU_FLAGS = keep
        shutil.rmtree(d, True)
    assert sorted(fast) == sorted(full) and len(fast) == len(DECKS) * len(SOLVERS)
    for key in sorted(fast):
        fa, sa = fast[key]
        fb, sb = full[key]
        assert sa["final_volume_m3"] > 0.0 and len(fa) >= 7, (key, sa, sorted(fa))
        assert sorted(fa) == sorted(fb), (key, sorted(set(fa) ^ set(fb)))
        for n in sorted(fa):
            assert fa[n] == fb[n], "{} on the {} deck: {} is not the full path's".format(
                key[1], key[0], n)
        assert sa == sb, (key, sa, sb)
