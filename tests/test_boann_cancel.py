"""L11 / M3 (audit 2026-12-15): a cancelled run, and the resume-safe abort path.

When a run is cancelled mid-loop it must (1) raise Cancelled, (2) not leave the tracker's NetCDF
frame file behind as a half-written product that a later reader could mistake for a finished result
(M3: Tracker.abort drops the handle and removes the file), and (3) leave nothing that stops the same
case from being run again to completion (no leaked open file, no corrupt state). Before M3 the frame
file was created in the tracker's constructor and left on disk (its handle leaked) when the loop
raised; the engine test fails on that behaviour and passes on the fix. It runs the FV, ACC9 and NIT
engines, which all share tracker.for_run + Tracker.abort.

The abort path also has to tell apart a file this run CREATED from one it RESUMED. A resumed frame
file holds the earlier session's frames (NetcdfFrames reopens it r+b and keeps them); removing it on
a cancel/error after a checkpoint would destroy recoverable progress. The unit test below pins that
contract directly: abort keeps a resumed file, removes a fresh one (Boann audit follow-up 2026-12-15).
"""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import backends as mfb
from boann.hydro import engine_acc9, engine_fv, engine_nit
from boann.hydro import outputs as o
from boann.hydro.cases import valley_deck
from boann.hydro.deckio import Cancelled
from boann.hydro.outputs import NetcdfFrames
from boann.hydro.tracker import Tracker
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


# one runner per engine; all take (par_path, cancel_or_None) and share the abort path
_ENGINES = {
    "fv": lambda par, c: engine_fv.run_par(par, backend="cpu", cancel=c, log=_quiet, order=1),
    "acc9": lambda par, c: engine_acc9.run_par(par, backend="cpu", cancel=c, log=_quiet),
    "nit": lambda par, c: engine_nit.run_par(par, backend="cpu", cancel=c, log=_quiet),
}


def test_boann_cancelled_run_drops_netcdf_and_can_rerun():
    _need_cpu_build()
    for name, run in sorted(_ENGINES.items()):
        tmp = tempfile.mkdtemp(prefix="boann_cancel_{}_".format(name))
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
                    run(par, cancel)
                except Cancelled:
                    raised = True
                assert raised, "{}: a cancelled run must raise Cancelled".format(name)
                assert calls[0] >= 3, "{}: the cancel callback was never polled".format(name)
                # every engine writes the first frame at t = 0, before its loop, so by the time
                # cancel fires the file exists -- the assertion below is not vacuous.
                assert not os.path.exists(nc), \
                    "{}: a cancelled run left a NetCDF frame file that looks finished: {}".format(
                        name, nc)
            finally:
                o.ACTIVE = saved

            # the same case runs to completion afterwards: nothing was left open or half-written
            st = run(par, None)
            assert isinstance(st, dict) and st, "{}: re-run after cancel did not complete".format(name)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


_FRAME_VARS = [("depth", "m", "water depth", None),
               ("wse", "m", "water surface elevation", None),
               ("u", "m/s", "velocity, east component", None),
               ("v", "m/s", "velocity, north component", None)]


def _frames(path, resume):
    return NetcdfFrames(path, 3, 3, 0.0, 0.0, 1.0, None, frame_vars=_FRAME_VARS, fixed_vars=(),
                        resume=resume)


class _Holder(object):
    pass


def test_boann_tracker_abort_keeps_resumed_file_removes_fresh():
    """Tracker.abort must preserve a RESUMED frame file (it carries the earlier session's frames)
    and remove a freshly CREATED one. This is the resume-safe half of the M3 abort contract."""
    tmp = tempfile.mkdtemp(prefix="boann_abort_")
    try:
        p = os.path.join(tmp, "run_results.nc")
        grids = {n: np.zeros((3, 3), np.float64) for n in ("depth", "wse", "u", "v")}

        # a checkpoint the process stopped at: two frames written, the file never finished
        fr = _frames(p, resume=False)
        assert fr.resumed is False
        fr.add(0.0, grids)
        fr.add(60.0, grids)
        assert os.path.exists(p) and os.path.getsize(p) > 0
        raw = fr.f
        fr.f = None
        raw.flush()
        raw.close()                         # as an interrupted process's handle would be closed

        # reopen as a resume would: the frames are kept and the file is marked resumed
        fr2 = _frames(p, resume=True)
        assert fr2.resumed is True, "a reopened (resumed) frame file must be marked resumed"
        assert os.path.exists(p)

        # abort on a RESUMED tracker: the earlier session's frames must survive
        h = _Holder()
        h.nc = fr2
        Tracker.abort(h)
        assert os.path.exists(p), "abort removed a RESUMED frame file; earlier frames were lost"
        assert fr2.f is None, "abort must drop the open handle"

        # abort on a FRESH tracker before its first frame: the earlier run's file is untouched
        with open(p, "rb") as f:
            was = f.read()
        h2 = _Holder()
        h2.nc = _frames(p, resume=False)
        Tracker.abort(h2)
        h2.nc.close()                       # an aborted file is never made
        with open(p, "rb") as f:
            assert f.read() == was, "a run that wrote no frame changed the earlier file"

        # and after one: the partial file must be removed
        fr3 = _frames(p, resume=False)      # made at the first frame -> resumed False
        assert fr3.resumed is False
        fr3.add(0.0, grids)
        h2.nc = fr3
        Tracker.abort(h2)
        assert not os.path.exists(p), "abort must remove a freshly created partial frame file"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
