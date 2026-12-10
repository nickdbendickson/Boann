"""Minimal BoannGrid tests that run in this standalone repo (no DamSafety host)."""
import numpy as np

from common import Skip
from boann.grid import cases, fill


def test_fill_pitted_plane_python_fallback():
    """Priority-flood (auto) raises pits and is deterministic; uses the pure-Python twin when
    the C++ library is unavailable."""
    z = cases.pitted_plane(ny=40, nx=60)
    f1, info = fill.fill_dem(z, method="auto")
    f2, _ = fill.fill_dem(z, method="auto")
    assert info["method"] in ("priority-flood", "relax")
    assert f1.shape == z.shape
    assert np.all(np.isfinite(f1))
    assert np.all(f1 + 1e-4 >= z)
    assert np.allclose(f1, f2)


def test_nested_basins_fill_level():
    """Enclosed basins fill to the outer spill (priority-flood / Python twin)."""
    z, meta = cases.nested_basins()
    filled, info = fill.fill_dem(z, method="auto")
    assert info.get("converged", True) or info["method"] == "priority-flood"
    enclosed = meta["enclosed"]
    # filled surface over the enclosed region reaches the outer rim (within a float32 step)
    assert float(np.nanmin(filled[enclosed])) >= meta["fill_level"] - 1e-3


def test_grid_available_reports_honestly():
    from boann.grid import available
    ok, why = available()
    assert isinstance(ok, bool) and why
    if ok:
        assert "GPU" in why or "CPU" in why
    else:
        assert "no" in why.lower()
