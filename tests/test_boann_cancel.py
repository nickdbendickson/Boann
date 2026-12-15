"""L11 / M3 (audit 2026-12-15): a cancelled run.

When a run is cancelled mid-loop it must (1) raise Cancelled, (2) not leave the tracker's NetCDF
frame file behind as a half-written product that a later reader could mistake for a finished result
(M3: Tracker.abort drops the handle and removes the file), and (3) leave nothing that stops the same
case from being run again to completion (no leaked open file, no corrupt state). Before M3 the frame
file was created in the tracker's constructor and left on disk (its handle leaked) when the loop
raised; this test fails on that behaviour and passes on the fix."""
import os
import shutil
import tempfile

from boann.hydro import backends as mfb
from boann.hydro import engine_fv
from boann.hydro import outputs as o
from boann.hydro.cases import valley_deck
from boann.hydro.deckio import Cancelled
from common import Skip


def _quiet(*_a, **_k):
    pass


def _need_cpu_build():
    if mfb.prebuilt_available():
        return
    if os.name == "nt":
        raise Skip("the engine's CPU build is not made on Windows (a release ships it prebuilt)")
    if not mfb.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")


def test_boann_cancelled_run_drops_netcdf_and_can_rerun():
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_cancel_")
    try:
        # a metre CRS so the SI gate (enforce_si) passes without an advisory
        par = valley_deck(os.path.join(tmp, "case"), sim_s=5400.0,
                          extra=["sampleint 60", "crs EPSG:26914"])
        nc = os.path.join(os.path.dirname(par), "results", "run_results.nc")

        calls = [0]

        def cancel():
            calls[0] += 1
            return calls[0] >= 3        # let the loop take a few steps, then cancel

        saved = o.ACTIVE
        o.ACTIVE = {"nc"}               # ask for the NetCDF product, as `boann run` would
        try:
            raised = False
            try:
                engine_fv.run_par(par, backend="cpu", cancel=cancel, log=_quiet, order=1)
            except Cancelled:
                raised = True
            assert raised, "a cancelled run must raise Cancelled"
            assert calls[0] >= 3, "the cancel callback was never polled"
            assert not os.path.exists(nc), \
                "a cancelled run left a NetCDF frame file that looks like a finished product: " + nc
        finally:
            o.ACTIVE = saved

        # the same case runs to completion afterwards: nothing was left open or half-written
        st = engine_fv.run_par(par, backend="cpu", log=_quiet, order=1)
        assert st["steps"] > 0 and st["sim_time_s"] > 0.0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
