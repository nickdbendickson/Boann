"""BoannGrid: reconnect_crossings passes `conn` on to the flow step, and a fill that falls back
from the C++ priority-flood is reported every time (and named in condition()'s info)."""
import warnings

import numpy as np

from boann.grid import burn as B
from boann.grid import cases
from boann.grid import condition as C
from boann.grid import fill as F
from boann.grid import flow as FL
from boann.hydro import backends as be
from common import Skip


def _need_grid_build():
    if not (be.prebuilt_available(F.SPEC) or be.find_compiler()):
        raise Skip("no C++ compiler and no prebuilt fill library")


def _diagonal_valley(n=40):
    """A plane falling along a diagonal valley, whose only way down is across the corners, dammed
    near its foot: D8 gathers the valley's drainage without a D4 staircase."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    z = 300.0 - 0.1 * (yy + xx) + 0.5 * np.abs(yy - xx)
    k = 3 * n // 4
    z[(np.abs(yy + xx - 2 * k) <= 1) & (np.abs(yy - xx) <= 12)] += 6.0
    return z


class _Patched:
    """Set attributes for the length of a with block, and put them back."""

    def __init__(self, *what):
        self.what = what

    def __enter__(self):
        self.old = [(o, n, getattr(o, n)) for o, n, _v in self.what]
        for o, n, v in self.what:
            setattr(o, n, v)

    def __exit__(self, *_exc):
        for o, n, v in self.old:
            setattr(o, n, v)


def _no_library(_log=None):
    raise be.BackendError("test: no library")


def _without_library(metal=False):
    """fill_dem as on a machine whose C++ priority-flood cannot be built, Metal or not."""
    return _Patched((F, "_pf_library", _no_library),
                    (be, "metal_available", lambda: (metal, "test GPU" if metal else "test: none")))


def _spied_reconnect(z, **kw):
    """reconnect_crossings' result, and the conn of each fill and flow call it made itself."""
    seen = {"fill": [], "flow": []}
    fill, flow = F.fill_dem, FL.flow_accum
    depth = [0]

    def spy_fill(*a, **k):
        if not depth[0]:                       # not the fills flow_accum makes
            seen["fill"].append(k.get("conn"))
        return fill(*a, **k)

    def spy_flow(*a, **k):
        seen["flow"].append(k.get("conn"))
        depth[0] += 1
        try:
            return flow(*a, **k)
        finally:
            depth[0] -= 1

    with _Patched((F, "fill_dem", spy_fill), (FL, "flow_accum", spy_flow)):
        return B.reconnect_crossings(z, cell_m=10.0, backend="cpu", **kw), seen


def test_reconnect_passes_conn_to_the_fill_and_the_flow():
    _need_grid_build()
    z = cases.channel_with_barrier(ny=30, nx=60)
    for kw, conn in (({}, 4), ({"conn": 4}, 4), ({"conn": 8}, 8)):
        _res, seen = _spied_reconnect(z, **kw)
        assert seen == {"fill": [conn], "flow": [conn]}, (kw, seen)


def test_reconnect_conn_drainage_area_is_that_networks():
    """accum_cells of each carve is the peak drainage area of the D4 or D8 network asked for, and
    the result is the one a caller gets by passing that fill and flow in. The two networks differ
    here, so a flow step left at 4-way shows."""
    _need_grid_build()
    z = _diagonal_valley()
    peak = {}
    for conn in (4, 8):
        kw = dict(cell_m=10.0, backend="cpu", classes=None, max_cut_m=None, min_accum_cells=5)
        filled, _ = F.fill_dem(z, conn=conn)
        _d, accum, _i = FL.flow_accum(z, filled=filled, backend="cpu", conn=conn)
        want, want_rec = B.reconnect_crossings(z, filled=filled, accum=accum, **kw)
        got, rec = B.reconnect_crossings(z, conn=conn, **kw)
        assert got.tobytes() == want.tobytes(), conn
        assert rec == want_rec and rec, conn
        peak[conn] = max(r["accum_cells"] for r in rec)
    assert peak[4] != peak[8], peak


def test_reconnect_default_is_conn_4():
    _need_grid_build()
    rng = np.random.RandomState(5)
    for z in (cases.channel_with_barrier(ny=30, nx=60), _diagonal_valley(),
              300.0 + rng.standard_normal((40, 50))):
        kw = dict(cell_m=10.0, backend="cpu", classes=None, max_cut_m=None, min_accum_cells=3)
        a, ra = B.reconnect_crossings(z, **kw)
        b, rb = B.reconnect_crossings(z, conn=4, **kw)
        assert a.tobytes() == b.tobytes() and ra == rb


def test_every_python_fallback_is_logged():
    z = cases.pitted_plane(ny=12, nx=14)
    logs = []
    with _without_library():
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            for n in (1, 2, 3):
                _f, info = F.fill_dem(z, log=logs.append)
                assert info["backend"] == "python", info
                assert len(logs) == n, logs
    assert all("pure-Python" in m and "test: no library" in m for m in logs), logs
    assert not got, [str(w.message) for w in got]        # a logger: no warning as well


def test_every_python_fallback_warns_without_a_logger():
    z = cases.pitted_plane(ny=12, nx=14)
    with _without_library():
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            F.fill_dem(z)
            F.fill_dem(z)
    assert len(got) == 2, [str(w.message) for w in got]
    for w in got:
        assert issubclass(w.category, RuntimeWarning) and "pure-Python" in str(w.message)
        assert w.filename == __file__, w.filename        # points at the caller of fill_dem


def test_every_metal_fallback_is_reported():
    """The Metal branch, with the relaxation itself stubbed so that it needs no Mac."""
    z = cases.pitted_plane(ny=12, nx=14)
    asked, logs = [], []

    def relax(a, _eps, backend, *_rest):
        asked.append(backend)
        return a, {"backend": backend, "method": "relax"}

    with _without_library(metal=True), _Patched((F, "_fill_relax", relax)):
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            for log in (logs.append, logs.append, None, None):
                F.fill_dem(z, log=log)
    assert asked == ["metal"] * 4, asked
    assert len(logs) == 2 and all("Metal relaxation" in m for m in logs), logs
    assert len(got) == 2 and all("Metal relaxation" in str(w.message) for w in got), got


def test_explicit_priority_flood_still_raises():
    logs = []
    with _without_library():
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            try:
                F.fill_dem(cases.pitted_plane(ny=12, nx=14), method="priority-flood",
                           log=logs.append)
            except be.BackendError:
                pass
            else:
                raise AssertionError("priority-flood fell back instead of raising")
    assert not logs and not got, (logs, got)


def test_condition_info_names_the_fill_backend():
    """The C++ fill and the Python fallback share "fill_method"; "fill_backend" tells them apart.
    The conditioned ground is the same."""
    _need_grid_build()
    z = cases.channel_with_barrier(ny=30, nx=60)
    out, rec, info = C.condition(z, cell_m=10.0, backend="cpu", method="priority-flood")
    assert info["fill_backend"] == "cpu" and info["fill_method"] == "priority-flood", info
    logs = []
    with _without_library():
        out_py, rec_py, info_py = C.condition(z, cell_m=10.0, backend="cpu", log=logs.append)
    assert sum("pure-Python" in m for m in logs) == 1, logs
    assert info_py["fill_backend"] == "python", info_py
    assert out_py.tobytes() == out.tobytes() and rec_py == rec
    assert dict(info_py, fill_backend="cpu") == info, (info_py, info)
    _o, _r, info_rx = C.condition(z, cell_m=10.0, backend="cpu", method="relax")
    assert info_rx["fill_backend"] == "cpu" and info_rx["fill_method"] == "relax", info_rx
