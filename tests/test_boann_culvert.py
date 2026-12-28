"""Boann culverts (DamSafety_Core/boann/hydro/culvert.py + the culvert link in kernels_acc9.metal):
the HDS-5 rating table against the direct solve, the culvert file reader, a closed box split by a
wall that a culvert must level with no loss and that stays still at rest, a deck with an empty
culvert file running exactly as one with none, and the flat-channel test (a fill with one box
culvert, 3 m3/s) holding the upstream pool at the HDS-5 headwater, on the float64 and float32
CPU builds."""

import os
import re
import shutil
import tempfile

import numpy as np

from boann.hydro import culvert as cv
from boann.hydro import culvert_cases as cc
from boann.hydro import engine_acc9 as e9
from common import kernel_source, need_cpu_build


def _quiet(*_a, **_k):
    pass


def _run(par, backend="cpu"):
    return e9.run_par(par, backend=backend, log=_quiet)


def _res(par, ext):
    return os.path.join(os.path.dirname(par), "res", "run" + ext)


def _box():
    return cv.Culvert("c1", 0.0, 5.0, 12.0, 5.0, "box", 3.5, 1.0, 0.5, 0.5, length=10.0,
                      n=0.012, ke=0.5)


def test_boann_culvert_hds5_hand_check():
    """3 m3/s through a 3.5 x 1 m box, 10 m long, tailwater 0.9 m over the invert: outlet
    control, headwater 0.97 m over the invert (1.47 m on the test channel's datum + 0.5)."""
    hw, inlet = _box().headwater(3.0, 0.9, False)
    assert not inlet, "expected outlet control"
    assert abs(hw - 0.972) < 0.002, hw


def test_boann_culvert_table_matches_direct_solve():
    """The rating table the kernel reads, against the direct HDS-5 solve, over the table: the
    head it implies is within 2 mm of the head the direct solve needs for that flow."""
    c = _box()
    hwmax, dhmax = 3.0, 3.0
    tab = c.rating_table(hwmax, dhmax, False)
    rng = np.random.default_rng(5)
    worst = 0.0
    for _ in range(60):
        hw = 0.05 + rng.random() * (hwmax - 0.1)
        dh = 0.01 + rng.random() * min(hw, dhmax - 0.05)
        q = cv.table_lookup(tab, hw, dh, hwmax, dhmax)
        if q <= 1e-6:
            continue
        hw_need, _ = c.headwater(q, max(hw - dh, 0.0), False)
        worst = max(worst, abs(hw_need - hw))
    assert worst < 0.002, worst


def test_boann_culvert_reader_refuses_bad_lines():
    d = tempfile.mkdtemp(prefix="culv_")
    try:
        bad = ["c1 0 0 10 0 shape=box span=2 rise=1 inv_up=0\n",           # no inv_dn
               "c1 0 0 10 x shape=box span=2 rise=1 inv_up=0 inv_dn=0\n",  # coordinate
               "c1 0 0 10 0 shape=arch span=2 rise=1 inv_up=0 inv_dn=0\n",  # shape
               "c1 0 0 10 0 shape=box span=2 rise=1 inv_up=0 inv_dn=0 colour=red\n"]
        for k, line in enumerate(bad):
            p = os.path.join(d, "c{}.culvert".format(k))
            with open(p, "w", encoding="utf-8") as f:
                f.write(line)
            try:
                cv.read_culverts(p)
            except cv.CulvertError:
                continue
            raise AssertionError("accepted: " + line)
    finally:
        shutil.rmtree(d, ignore_errors=True)


_FINITE = ("inv_up", "inv_dn", "span", "rise", "br", "tr")
_BAD_NUMBERS = (
    [("length", v, "a finite number above 0") for v in ("0", "-5", "nan", "inf")]
    + [("n", v, "a finite number above 0") for v in ("0", "-0.013", "nan", "inf")]
    + [("ke", v, "a finite number, 0 or more") for v in ("-0.5", "nan", "inf")]
    + [("wall", v, "a finite number, 0 or more") for v in ("-0.15", "nan", "inf")]
    + [(k, v, "a finite number") for k in _FINITE for v in ("nan", "inf", "-inf")])
_ENDS = ("x_up", "y_up", "x_dn", "y_dn")


def _refusal(f, *a, **k):
    """The message of the CulvertError f raises."""
    try:
        f(*a, **k)
    except cv.CulvertError as e:
        return str(e)
    raise AssertionError("accepted: {} {}".format(a, k))


def test_boann_culvert_refuses_bad_numbers():
    """A length or n that is 0, negative or not finite, a negative ke or wall, and any other
    number that is not finite: a CulvertError with the culvert, the key and the value. They used
    to end in a ZeroDivisionError or a NaN headwater, or to run."""
    good = dict(x_up=0.0, y_up=0.0, x_dn=10.0, y_dn=0.0, shape="box", span=2.0, rise=1.0,
                inv_up=0.0, inv_dn=0.0)
    bad = _BAD_NUMBERS + [(k, v, "a finite number") for k in _ENDS + ("barrels",)
                          for v in ("nan", "inf", "-inf")]
    for key, val, rule in bad:
        msg = _refusal(cv.Culvert, "c1", **dict(good, **{key: float(val)}))
        assert msg == "c1: {} must be {}, not {!r}".format(key, rule, float(val)), msg
    # the limits themselves are fine, and length None is the distance between the ends
    c = cv.Culvert("c1", ke=0.0, wall=0.0, br=0.0, tr=0.0, length=None, **good)
    assert c.length == 10.0 and c.ke == 0.0 and c.wall == 0.0
    assert np.isfinite(c.headwater(3.0, 0.9)[0])


def test_boann_culvert_reader_refuses_bad_numbers_with_the_line():
    """The same values in a culvert file: the message starts with the file and the line. A line
    without length takes the distance between the ends."""
    d = tempfile.mkdtemp(prefix="culv_")
    try:
        p = os.path.join(d, "run.culvert")

        def write(ends, kv):
            with open(p, "w", encoding="utf-8") as f:
                f.write("# two culverts\nok 0 9 10 9 shape=box span=2 rise=1 inv_up=0 inv_dn=0\n")
                f.write("c1 {} {}\n".format(" ".join(ends), " ".join(
                    "{}={}".format(k, v) for k, v in kv.items())))
        ends = ["0", "0", "10", "0"]
        good = dict(shape="box", span="2", rise="1", inv_up="0", inv_dn="0")
        write(ends, good)
        assert [c.length for c in cv.read_culverts(p)] == [10.0, 10.0]
        for key, val, rule in _BAD_NUMBERS:
            write(ends, dict(good, **{key: val}))
            msg = _refusal(cv.read_culverts, p)
            assert msg == "run.culvert line 3: c1: {} must be {}, not {!r}".format(
                key, rule, float(val)), msg
        for k, key in enumerate(_ENDS):
            write(ends[:k] + ["nan"] + ends[k + 1:], good)
            msg = _refusal(cv.read_culverts, p)
            assert msg == "run.culvert line 3: c1: {} must be a finite number, not nan".format(
                key), msg
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_engines_report_a_bad_number():
    """ACC, NIT, FV1 and sub-grid FV stop on a deck whose culvert has n=0 with an EngineError that
    carries the file, the line and the key."""
    need_cpu_build()
    from boann.hydro import engine_subfv as es

    def run_subfv(par):
        return es.run_par(par, backend="cpu", log=_quiet)
    for run, extra in ((_run, []), (_run_nit, ["subgrid 2"]), (_run_fv, []),
                       (run_subfv, ["subgrid 2"])):
        d = tempfile.mkdtemp(prefix="culv_")
        try:
            par = cc.u2_box(d, dx=1.0, sim=60.0, extra=extra)
            with open(os.path.join(d, "run.culvert"), "a", encoding="utf-8") as f:
                f.write("c2 17.5 6 22.5 6 shape=box span=1 rise=1 inv_up=0.2 inv_dn=0.2 n=0\n")
            try:
                run(par)
            except e9.EngineError as e:
                assert "run.culvert line 2: c2: n must be a finite number above 0, not 0.0" \
                    in str(e), str(e)
            else:
                raise AssertionError("the run started")
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_pipe_is_as_wide_as_its_diameter():
    """A pipe is round and its rise is the diameter. A span more than 1 % off it is refused: the
    flow was the 1 m pipe's while the patches were as wide as the span. One that differs by
    rounding takes the rise, so the width, the patches and the tables are the diameter's."""
    ends = dict(x_up=0.0, y_up=0.0, x_dn=10.0, y_dn=0.0, inv_up=0.0, inv_dn=0.0)
    for span, rise in ((3.0, 1.0), (1.0, 3.0), (1.2, 0.9), (1.012, 1.0), (0.988, 1.0),
                       (0.309, 0.3)):
        msg = _refusal(cv.Culvert, "c1", shape="pipe", span=span, rise=rise, **ends)
        assert msg == ("c1: a pipe is round, so its span must equal its rise (the diameter), "
                       "not span {:g} m and rise {:g} m".format(span, rise)), msg
        c = cv.Culvert("c1", shape="box", span=span, rise=rise, **ends)      # a box may
        assert (c.span, c.rise, c.width) == (span, rise, span)
    for span, rise in ((0.61, 0.6096), (0.46, 0.4572), (0.9144, 0.9144), (1.009, 1.0),
                       (3.02, 3.0), (1.01, 1.0), (0.99, 1.0), (0.505, 0.5)):
        c = cv.Culvert("c1", shape="pipe", span=span, rise=rise, barrels=3, wall=0.2, **ends)
        assert c.span == c.rise == c.sec.B == c.sec.D == rise
        assert abs(c.width - (3 * rise + 2 * 0.2)) < 1e-12, c.width
        for method in ("area", "energy"):           # the blocked twin is built the same way
            b = c.blocked(0.3, method)
            assert b.shape == "pipe" and b.span == b.rise == b.sec.D, (b.span, b.rise)
            assert abs(b.rise - (0.7 * rise if method == "area" else rise)) < 1e-12, b.rise


def test_boann_culvert_reader_refuses_an_unequal_pipe_with_the_line():
    """In a culvert file the message starts with the file and the line."""
    d = tempfile.mkdtemp(prefix="culv_")
    try:
        p = os.path.join(d, "run.culvert")
        line = "c1 0 0 10 0 shape={} span={} rise=1 inv_up=0 inv_dn=0\n"
        with open(p, "w", encoding="utf-8") as f:
            f.write("# a box and two pipes\n" + line.format("box", 3) + line.format("pipe", 1)
                    + line.format("PIPE", 3))
        msg = _refusal(cv.read_culverts, p)
        assert msg == ("run.culvert line 4: c1: a pipe is round, so its span must equal its rise "
                       "(the diameter), not span 3 m and rise 1 m"), msg
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_pipe_runs_and_an_unequal_one_stops():
    """A pipe under the wall carries water between the pools on ACC, NIT, FV1 and sub-grid
    FV; the same deck with a span of three diameters stops with the file and line."""
    need_cpu_build()
    from boann.hydro import engine_subfv as es

    def run_subfv(par):
        return es.run_par(par, backend="cpu", log=_quiet)
    for run, extra in ((_run, []), (_run_nit, ["subgrid 2"]), (_run_fv, []),
                       (run_subfv, ["subgrid 2"])):
        d = tempfile.mkdtemp(prefix="culv_")
        try:
            par = cc.u2_box(d, dx=1.0, sim=120.0, extra=extra)
            p = os.path.join(d, "run.culvert")
            with open(p, encoding="utf-8") as f:
                box = f.read()
            assert box.count("shape=box") == 1, box
            pipe = box.replace("shape=box", "shape=pipe")
            with open(p, "w", encoding="utf-8") as f:
                f.write(pipe)
            s = run(par)
            assert s["culverts"][0]["peak_q_m3s"] > 1.0, s["culverts"][0]
            with open(p, "w", encoding="utf-8") as f:
                f.write(re.sub(r"span=\S+", "span=3.6", pipe))
            try:
                run(par)
            except e9.EngineError as e:
                assert "run.culvert line 1: u2: a pipe is round" in str(e), str(e)
            else:
                raise AssertionError("the run started")
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_box_at_rest_stays_still():
    """Equal water both sides of the wall: no flow, nothing moves, float64 and float32."""
    need_cpu_build()
    for backend in ("cpu", "cpu32"):
        d = tempfile.mkdtemp(prefix="culv_")
        try:
            par = cc.u2_box(d, dx=1.0, sim=600.0, level=1.0, east=1.0)
            s = _run(par, backend)
            assert s["final_volume_m3"] == s["initial_volume_m3"], (backend, s)
            a = np.loadtxt(_res(par, ".culvert"), skiprows=1, ndmin=2)
            assert np.abs(a[:, 1]).max() == 0.0, (backend, a[:, 1])
            assert np.nanmax(np.loadtxt(_res(par, ".maxVc"), skiprows=6)) == 0.0, backend
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_box_levels_both_sides_without_loss():
    """2 m of water west of the wall, dry east: the culvert levels the two sides (1 m each) and
    the volume is unchanged to the last bit the mass check keeps."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="culv_")
    try:
        par = cc.u2_box(d, dx=1.0, sim=2400.0, extra=["theta 0.7"])
        s = _run(par)
        assert abs(s["mass_error_m3"]) <= 1e-9 * s["initial_volume_m3"], s
        h = np.loadtxt(os.path.join(d, "res", "run-0001.wd"), skiprows=6)
        xc = np.arange(h.shape[1]) + 0.5
        west, east = h[:, xc < 19.0].mean(), h[:, xc > 21.0].mean()
        assert abs(west - 1.0) < 0.01 and abs(east - 1.0) < 0.01, (west, east)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_empty_file_changes_nothing():
    """A deck with an empty culvert file runs bit for bit as the same deck with none."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="culv_")
    try:
        outs = []
        for k, with_file in enumerate((False, True)):
            sub = os.path.join(d, str(k))
            par = cc.u2_box(sub, dx=1.0, sim=300.0)
            lines = [ln for ln in open(par, encoding="utf-8") if not ln.startswith("culvertfile")]
            if with_file:
                open(os.path.join(sub, "empty.culvert"), "w").close()
                lines.append("culvertfile empty.culvert\n")
            with open(par, "w", encoding="utf-8") as f:
                f.writelines(lines)
            _run(par)
            outs.append([open(_res(par, ext), "rb").read() for ext in (".max", ".maxVc", ".mass")])
        assert outs[0] == outs[1]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _g1(d, backend, coupling="patch", dx=1.0):
    par = cc.g1_channel(d, dx, sim=1800.0, massint=2.0,
                        extra=["theta 0.7", "culvert_coupling " + coupling])
    _run(par, backend)
    a = np.loadtxt(_res(par, ".culvert"), skiprows=1)
    a = a[a[:, 0] > 1100.0]                  # steady: the last 700 s, every 2 s
    q, up, dn = a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean()
    hw = _box().headwater(q, dn - 0.5, False)[0] + 0.5
    return q, up, dn, hw


def test_boann_culvert_channel_holds_hds5_headwater():
    """The flat channel (3 m3/s through one box culvert under a fill, tailwater held at 1.9 m),
    1 m cells: the steady upstream pool (the culvert's level cells, one rise out from the fill,
    averaged over the last 700 s) is within 3 cm of the HDS-5 headwater for the flow and
    tailwater the run reaches, on the float64 and float32 builds; the float32 pool is within
    5 mm of the float64 one."""
    need_cpu_build()
    pools = []
    for backend in ("cpu", "cpu32"):
        d = tempfile.mkdtemp(prefix="culv_")
        try:
            q, up, dn, hw = _g1(d, backend)
            assert abs(q - 3.0) < 0.05, (backend, q)
            assert abs(up - hw) < 0.03, (backend, up, hw)
            pools.append(up)
        finally:
            shutil.rmtree(d, ignore_errors=True)
    assert abs(pools[0] - pools[1]) < 0.005, pools


# -- NIT and FV1 (Boann culverts on the other solvers) -------------------------------------------

def _run_nit(par, **kw):
    from boann.hydro import engine_nit as en
    return en.run_par(par, backend="cpu", log=_quiet, **kw)


def _run_fv(par, order=1):
    from boann.hydro import engine_fv as ef
    return ef.run_par(par, backend="cpu", log=_quiet, order=order)


def _run_dg2(par):
    return _run_fv(par, 3)


def _run_fv2(par):
    return _run_fv(par, 2)


def _run_fv2h(par):
    from boann.hydro import engine_fv as ef
    return ef.run_par(par, backend="cpu", log=_quiet, order=2, one_stage=True)


def _sides(par):
    h = np.loadtxt(os.path.join(os.path.dirname(par), "res", "run-0001.wd"), skiprows=6)
    xc = np.arange(h.shape[1]) + 0.5
    return h[:, xc < 19.0].mean(), h[:, xc > 21.0].mean()


def test_boann_culvert_nit_box_levels_both_sides_without_loss():
    """NIT, no sub-grid (r = 1) and r = 4 (one 4 m cell each end): the culvert levels the closed
    box to 1 m each side (within 1 cm at r = 1; within 5 cm at r = 4, where the undamped box
    still swings through the culvert at 40 min: NIT has no theta damping) with the volume
    unchanged to rounding."""
    need_cpu_build()
    for r, tol in ((1, 0.01), (4, 0.05)):
        d = tempfile.mkdtemp(prefix="culv_")
        try:
            par = cc.u2_box(d, dx=1.0, sim=2400.0, extra=["subgrid {}".format(r)])
            s = _run_nit(par)
            assert abs(s["mass_error_m3"]) <= 1e-9 * s["start_volume_m3"], (r, s)
            assert s["clipped_m3"] <= 1e-9 * s["start_volume_m3"], (r, s)
            west, east = _sides(par)
            assert abs(west - 1.0) < tol and abs(east - 1.0) < tol, (r, west, east)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_nit_box_at_rest_stays_still():
    """NIT, equal water both sides: no culvert flow and no volume change, float64 and float32."""
    need_cpu_build()
    for prec in (None, "f32"):
        d = tempfile.mkdtemp(prefix="culv_")
        try:
            par = cc.u2_box(d, dx=1.0, sim=600.0, level=1.0, east=1.0, extra=["subgrid 2"])
            s = _run_nit(par, precision=prec)
            a = np.loadtxt(_res(par, ".culvert"), skiprows=1, ndmin=2)
            assert np.abs(a[:, 1]).max() == 0.0, (prec, a[:, 1])
            assert s["final_volume_m3"] == s["start_volume_m3"], (prec, s)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_nit_ends_in_one_coarse_cell_are_left_out():
    """A culvert shorter than a NIT coarse cell joins that cell to itself: it is left out with a
    note, and the run is the run without it."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="culv_")
    try:
        par = cc.u2_box(d, dx=1.0, sim=60.0, extra=["subgrid 16"])
        with open(os.path.join(d, "run.culvert"), "w", encoding="utf-8") as f:
            f.write("short 17.5 6 18.5 6 shape=box span=1 rise=1 inv_up=0.2 inv_dn=0.2\n")
        s = _run_nit(par)
        assert "culverts" not in s, s
        assert any("left out" in n for n in s["notes"]), s["notes"]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_nit_and_fv1_empty_file_change_nothing():
    """NIT, FV1, FV2 and DG2: a deck with an empty culvert file runs bit for bit as the deck with
    none."""
    need_cpu_build()
    for runner in (_run_nit, _run_fv, _run_fv2, _run_fv2h, _run_dg2):
        d = tempfile.mkdtemp(prefix="culv_")
        try:
            outs = []
            for k, with_file in enumerate((False, True)):
                sub = os.path.join(d, str(k))
                par = cc.u2_box(sub, dx=1.0, sim=120.0)
                lines = [ln for ln in open(par, encoding="utf-8")
                         if not ln.startswith("culvertfile")]
                if with_file:
                    open(os.path.join(sub, "empty.culvert"), "w").close()
                    lines.append("culvertfile empty.culvert\n")
                with open(par, "w", encoding="utf-8") as f:
                    f.writelines(lines)
                runner(par)
                outs.append([open(_res(par, ext), "rb").read()
                             for ext in (".max", ".maxVc", ".mass")])
            assert outs[0] == outs[1], runner.__name__
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_fv1_box_levels_and_rests():
    """FV1 (float32): the culvert levels the closed box to 1 m each side, the volume kept to
    float32 rounding; with equal water both sides nothing flows."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="culv_")
    try:
        par = cc.u2_box(d, dx=1.0, sim=2400.0)
        s = _run_fv(par)
        assert abs(s["mass_error_m3"]) < 1e-3 and s["clipped_m3"] == 0.0, s
        west, east = _sides(par)
        assert abs(west - 1.0) < 0.01 and abs(east - 1.0) < 0.01, (west, east)
        d2 = os.path.join(d, "rest")
        par = cc.u2_box(d2, dx=1.0, sim=600.0, level=1.0, east=1.0)
        s = _run_fv(par)
        a = np.loadtxt(_res(par, ".culvert"), skiprows=1, ndmin=2)
        assert np.abs(a[:, 1]).max() == 0.0, a[:, 1]
        assert np.nanmax(np.loadtxt(_res(par, ".maxVc"), skiprows=6)) == 0.0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_fv1_channel_holds_hds5_headwater():
    """FV1, the flat channel at 1 m and 3.3 m cells: Q settles at 3 m3/s and the upstream pool is
    within 1 cm of the HDS-5 headwater for that flow and tailwater."""
    need_cpu_build()
    for dx in (1.0, 10.0 / 3.0):
        d = tempfile.mkdtemp(prefix="culv_")
        try:
            par = cc.g1_channel(d, dx, sim=1800.0, massint=2.0)
            _run_fv(par)
            a = np.loadtxt(_res(par, ".culvert"), skiprows=1)
            a = a[a[:, 0] > 1100.0]
            q, up, dn = a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean()
            hw = _box().headwater(q, dn - 0.5, False)[0] + 0.5
            assert abs(q - 3.0) < 0.02, (dx, q)
            assert abs(up - hw) < 0.01, (dx, up, hw)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_dg2_box_levels_and_rests():
    """DG2 (float32): the culvert levels the closed box to 1 m each side with the volume kept to
    float32 rounding and nothing clipped; with equal water both sides nothing flows and nothing
    moves (Boann 14.1.0)."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="culv_")
    try:
        par = cc.u2_box(d, dx=1.0, sim=2400.0)
        s = _run_dg2(par)
        assert abs(s["mass_error_m3"]) < 1e-3 and s["clipped_m3"] == 0.0, s
        west, east = _sides(par)
        assert abs(west - 1.0) < 0.01 and abs(east - 1.0) < 0.01, (west, east)
        d2 = os.path.join(d, "rest")
        par = cc.u2_box(d2, dx=1.0, sim=600.0, level=1.0, east=1.0)
        s = _run_dg2(par)
        a = np.loadtxt(_res(par, ".culvert"), skiprows=1, ndmin=2)
        assert np.abs(a[:, 1]).max() == 0.0, a[:, 1]
        assert np.nanmax(np.loadtxt(_res(par, ".maxVc"), skiprows=6)) == 0.0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_dg2_channel_holds_hds5_headwater():
    """DG2, the flat channel at 1 m and 3.3 m cells: Q settles at 3 m3/s and the upstream pool is
    within 1 cm of the HDS-5 headwater for that flow and tailwater (Boann 14.1.0)."""
    need_cpu_build()
    for dx in (1.0, 10.0 / 3.0):
        d = tempfile.mkdtemp(prefix="culv_")
        try:
            par = cc.g1_channel(d, dx, sim=1800.0, massint=2.0)
            _run_dg2(par)
            a = np.loadtxt(_res(par, ".culvert"), skiprows=1)
            a = a[a[:, 0] > 1100.0]
            q, up, dn = a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean()
            hw = _box().headwater(q, dn - 0.5, False)[0] + 0.5
            assert abs(q - 3.0) < 0.02, (dx, q)
            assert abs(up - hw) < 0.01, (dx, up, hw)
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_fv2_box_levels_and_rests():
    """FV2 (float32): the culvert levels the closed box to 1 m each side with the volume kept to
    float32 rounding and nothing clipped; with equal water both sides nothing flows and nothing
    moves (Boann 14.10.0)."""
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="culv_")
    try:
        par = cc.u2_box(d, dx=1.0, sim=2400.0)
        s = _run_fv2(par)
        assert abs(s["mass_error_m3"]) < 1e-3 and s["clipped_m3"] == 0.0, s
        west, east = _sides(par)
        assert abs(west - 1.0) < 0.01 and abs(east - 1.0) < 0.01, (west, east)
        d2 = os.path.join(d, "rest")
        par = cc.u2_box(d2, dx=1.0, sim=600.0, level=1.0, east=1.0)
        s = _run_fv2(par)
        a = np.loadtxt(_res(par, ".culvert"), skiprows=1, ndmin=2)
        assert np.abs(a[:, 1]).max() == 0.0, a[:, 1]
        assert np.nanmax(np.loadtxt(_res(par, ".maxVc"), skiprows=6)) == 0.0
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_fv2_channel_holds_hds5_headwater_and_fv1s_pool():
    """FV2, the flat channel at 1 m and 3.3 m cells: Q settles at 3 m3/s, the upstream pool is
    within 1 cm of the HDS-5 headwater for that flow and tailwater and within 5 mm of FV1's pool
    (Boann 14.10.0)."""
    need_cpu_build()
    for dx in (1.0, 10.0 / 3.0):
        pools = []
        for order in (1, 2):
            d = tempfile.mkdtemp(prefix="culv_")
            try:
                par = cc.g1_channel(d, dx, sim=1800.0, massint=2.0)
                _run_fv(par, order)
                a = np.loadtxt(_res(par, ".culvert"), skiprows=1)
                a = a[a[:, 0] > 1100.0]
                q, up, dn = a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean()
                hw = _box().headwater(q, dn - 0.5, False)[0] + 0.5
                assert abs(q - 3.0) < 0.02, (order, dx, q)
                assert abs(up - hw) < 0.01, (order, dx, up, hw)
                pools.append(up)
            finally:
                shutil.rmtree(d, ignore_errors=True)
        assert abs(pools[0] - pools[1]) < 0.005, (dx, pools)








# -- blockage scenario (10.12.0: reduced area, bottom-up) ------------------------------------------

def test_boann_culvert_blocked_table_matches_direct_solve():
    """A culvert blocked 40 % (reduced area, bottom-up: rise 0.6 m, inverts raised 0.4 m) gets
    tables on the open culvert's axes: their lookups equal the blocked culvert's own HDS-5 solve at
    the headwater and tailwater above the raised inverts within 1 %, and pass nothing until the
    water tops the sediment."""
    c = cv.Culvert("c1", 0.0, 5.0, 12.0, 5.0, "box", 3.5, 1.0, 0.5, 0.5, length=10.0, n=0.012,
                   ke=0.5, br=0.4)
    st = cv.Settings()
    assert st.blockage_for(c) == (0.4, 0.0, "area")
    cb = c.blocked(0.4)
    assert abs(cb.rise - 0.6) < 1e-12 and abs(cb.inv_up - 0.9) < 1e-12 and cb.span == 3.5
    hwmax, dhmax = 5.0, 5.0
    tab = cb.rating_table(hwmax, dhmax, shift=0.4)
    for hw, tw in ((0.3, 0.0), (0.8, 0.2), (1.2, 0.9), (2.0, 0.5), (3.0, 2.5)):
        got = cv.table_lookup(tab, hw, hw - tw, hwmax, dhmax)
        want = float(cb.q_direct(hw - 0.4, max(tw - 0.4, 0.0)))
        if hw <= 0.4:
            assert got == 0.0, (hw, got)
        else:
            assert abs(got - want) <= 0.01 * want + 1e-3, (hw, tw, got, want)


def _g1_blocked(d, run, br, tr, extra=()):
    par = cc.g1_channel(d, 1.0, sim=1800.0, massint=2.0,
                        extra=list(extra) + ["culvert_blockage {:g}".format(br),
                                             "culvert_blockage_trigger {:g}".format(tr)])
    s = run(par)
    a = np.loadtxt(_res(par, ".culvert"), skiprows=1)
    a = a[a[:, 0] > 1100.0]
    q, up, dn = a[:, 1].mean(), a[:, 2].mean(), a[:, 3].mean()
    return par, s, q, up, dn


def test_boann_culvert_blockage_raises_the_pool_to_the_blocked_hds5():
    """The flat channel with the culvert blocked half (culvert_blockage 0.5, from the start): the
    steady pool stands at the blocked culvert's HDS-5 headwater (rise 0.5 m on 0.5 m of sediment)
    within 1 cm on ACC, FV1, FV2 and DG2, about 20 cm above the open culvert's, and the run reports
    the culvert blocked."""
    need_cpu_build()
    from boann.hydro import engine_fv as ef
    for name, run, extra in (("acc", lambda p: e9.run_par(p, backend="cpu", log=_quiet),
                              ["theta 0.7"]),
                             ("fv1", lambda p: ef.run_par(p, backend="cpu", log=_quiet), []),
                             ("fv2", _run_fv2, []), ("fv2h", _run_fv2h, []), ("dg2", _run_dg2, [])):
        d = tempfile.mkdtemp(prefix="culvb_")
        try:
            _par, s, q, up, dn = _g1_blocked(d, run, 0.5, 0.0, extra)
            hw = _box().blocked(0.5).headwater(q, dn - 1.0, False)[0] + 1.0
            assert abs(q - 3.0) < 0.02, (name, q)
            assert abs(up - hw) < 0.01, (name, up, hw)
            assert up - (_box().headwater(q, dn - 0.5, False)[0] + 0.5) > 0.15, (name, up)
            assert s["culverts"][0]["blocked"] is True, s["culverts"][0]
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_blockage_not_triggered_changes_nothing():
    """A blockage whose trigger the water never reaches (50 rises) leaves every output file as
    the open culvert's, on ACC, NIT, FV1, FV2 and DG2, and the run reports it not blocked."""
    need_cpu_build()
    from boann.hydro import engine_fv as ef
    for name, run, extra in (("acc", lambda p: e9.run_par(p, backend="cpu", log=_quiet), []),
                             ("nit", lambda p: _run_nit(p), ["subgrid 2"]),
                             ("fv1", lambda p: ef.run_par(p, backend="cpu", log=_quiet), []),
                             ("fv2", _run_fv2, []), ("fv2h", _run_fv2h, []), ("dg2", _run_dg2, [])):
        d0, d1 = tempfile.mkdtemp(prefix="culv0_"), tempfile.mkdtemp(prefix="culv1_")
        try:
            p0 = cc.g1_channel(d0, 1.0, sim=300.0, extra=extra)
            p1 = cc.g1_channel(d1, 1.0, sim=300.0, extra=extra + ["culvert_blockage 0.5",
                                                                  "culvert_blockage_trigger 50"])
            run(p0)
            s1 = run(p1)
            assert s1["culverts"][0]["blocked"] is False, s1["culverts"][0]
            for ext in (".max", ".maxVc", ".mass", ".culvert"):
                a = open(_res(p0, ext), "rb").read()
                b = open(_res(p1, ext), "rb").read()
                assert a == b, (name, ext)
        finally:
            shutil.rmtree(d0, ignore_errors=True)
            shutil.rmtree(d1, ignore_errors=True)


def test_boann_culvert_energy_blockage_matches_the_published_loss():
    """The energy-loss method's blocked entrance loss k'e = ((1 + sqrt(ke)) / (1 - br) - 1)^2
    reproduces Ollett et al. (2017) Table 2 (ke 0.3 / 0.5 / 0.7 / 1.0 at 20, 50 and 80 % blocked,
    to the table's rounding); the area stays the full barrel's and inlet control passes
    (1 - br) of the open inlet's flow at the same headwater."""
    table = {(0.3, 0.2): 0.9, (0.5, 0.2): 1.3, (0.7, 0.2): 1.7, (1.0, 0.2): 2.3,
             (0.3, 0.5): 4.4, (0.5, 0.5): 5.8, (0.7, 0.5): 7.1, (1.0, 0.5): 9.0,
             (0.3, 0.8): 45.0, (0.5, 0.8): 55.0, (0.7, 0.8): 65.0, (1.0, 0.8): 80.0}
    for (ke, br), want in table.items():
        c = cv.Culvert("c", 0.0, 0.0, 10.0, 0.0, "box", 2.0, 1.0, 0.0, 0.0, ke=ke)
        got = c.blocked(br, "energy").ke
        tol = 0.05 if want < 3 else (0.05 * want if want < 20 else 2.6)
        assert abs(got - want) <= tol, (ke, br, got, want)
    c = _box()
    cb = c.blocked(0.5, "energy")
    assert cb.rise == c.rise and cb.inv_up == c.inv_up and cb.sec.A_full == c.sec.A_full
    hw_open = float(c.inlet_hw(1.5, 0.0))
    assert abs(float(cb.inlet_hw(0.75, 0.0)) - hw_open) < 1e-12


def test_boann_culvert_energy_blockage_raises_the_pool_to_the_blocked_hds5():
    """The flat channel (outlet control) with the culvert's entrance half blocked
    (culvert_blockage_method energy): the steady pool stands at the HDS-5 headwater with the
    blocked entrance loss within 1 cm on ACC, FV1, FV2 and DG2."""
    need_cpu_build()
    from boann.hydro import engine_fv as ef
    for name, run, extra in (("acc", lambda p: e9.run_par(p, backend="cpu", log=_quiet),
                              ["theta 0.7"]),
                             ("fv1", lambda p: ef.run_par(p, backend="cpu", log=_quiet), []),
                             ("fv2", _run_fv2, []), ("fv2h", _run_fv2h, []), ("dg2", _run_dg2, [])):
        d = tempfile.mkdtemp(prefix="culve_")
        try:
            _par, s, q, up, dn = _g1_blocked(d, run, 0.5, 0.0,
                                             extra + ["culvert_blockage_method energy"])
            hw = _box().blocked(0.5, "energy").headwater(q, dn - 0.5, False)[0] + 0.5
            assert abs(q - 3.0) < 0.02, (name, q)
            assert abs(up - hw) < 0.01, (name, up, hw)
            assert s["culverts"][0]["blocked"] is True, s["culverts"][0]
            assert s["culverts"][0]["blockage_method"] == "energy", s["culverts"][0]
        finally:
            shutil.rmtree(d, ignore_errors=True)


def test_boann_culvert_fv2_link_is_fv1s_byte_for_byte():
    """kernels_fv2.metal (Boann 14.10.0) carries copies of kernels_fv.metal's whole culvert and pump
    link (MF_CBLK to the end of mf_culvert_apply): each kernel file is compiled alone, so they
    cannot share one. The code of the copy (every line but the comment lines between the
    functions) must stay byte-identical."""
    def code(name):
        s = kernel_source(name)
        s = s[s.index("#define MF_CBLK"):s.index("\n}\n", s.index("inline float mf_culvert_apply(")) + 3]
        return [ln for ln in s.split("\n") if not ln.startswith("//")]
    fv, f2 = code("kernels_fv.metal"), code("kernels_fv2.metal")
    assert len(fv) > 180 and fv == f2


def test_boann_culvert_dg2_rating_lookup_is_fv1s_byte_for_byte():
    """kernels_dg2.metal carries copies of kernels_fv.metal's culvert table lookup (mf_ctab) and
    patch clear (mf_culvert_clear): each kernel file is compiled alone, so they cannot share one.
    The copies must stay byte-identical, so a change to one is a change to both."""
    def block(name, fn):
        s = kernel_source(name)
        a = s.index("inline " + fn)
        return s[a:s.index("\n}\n", a) + 3]
    for fn in ("float mf_ctab(", "void mf_culvert_clear(", "uint mf_cbase(", "uint mf_ctail("):
        fv, dg = block("kernels_fv.metal", fn), block("kernels_dg2.metal", fn)
        assert len(fv) > 40 and fv == dg, fn
