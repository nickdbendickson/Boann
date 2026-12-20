"""deckio.read_bdy reads every time unit the other .bdy reader (bc9.py) accepts and refuses an
unknown one (Boann audit #43, 2026-12-19): it used to map only 'hours' and 'days' and read any
other word -- 'minutes', 'mins', 'hrs', 'h', singular 'hour' -- as seconds, so the NIT solver
(which loads its .bdy through deckio) ran a minutes hydrograph 60x too fast, and the ensemble's
qscale rewrite (deckio.read_bdy, then a '<n> seconds' header) compressed every member's series
for every solver, with no message."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import bc9
from boann.hydro import deckio
from boann.hydro.deckio import EngineError


def _write(d, name, text):
    p = os.path.join(d, name)
    with open(p, "w") as f:
        f.write(text)
    return p


def test_boann_bdy_units_match_bc9():
    d = tempfile.mkdtemp(prefix="boann_bdy_units_")
    try:
        for unit, secs in (("seconds", 1.0), ("s", 1.0), ("minutes", 60.0), ("mins", 60.0),
                           ("min", 60.0), ("hours", 3600.0), ("hour", 3600.0), ("hrs", 3600.0),
                           ("hr", 3600.0), ("h", 3600.0), ("days", 86400.0), ("day", 86400.0),
                           ("MINUTES", 60.0)):
            p = _write(d, "u.bdy", "comment\ninflow\n3 {}\n0 0\n5 1\n0 2\n".format(unit))
            ts, vs = deckio.read_bdy(p)["inflow"]
            assert np.allclose(ts, np.array([0.0, 1.0, 2.0]) * secs), (unit, ts)
            assert np.allclose(vs, [0.0, 5.0, 0.0]), (unit, vs)
            # the same file through the ACC/FV family's reader gives the same seconds
            s = bc9.read_bdy(p)["inflow"]
            assert np.allclose(s.t, ts), (unit, s.t, ts)
        # no unit word: seconds, as before
        ts, _ = deckio.read_bdy(_write(d, "n.bdy", "c\nq\n2\n1 0\n1 30\n"))["q"]
        assert np.allclose(ts, [0.0, 30.0]), ts
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_bdy_unknown_unit_is_refused():
    d = tempfile.mkdtemp(prefix="boann_bdy_units_")
    try:
        p = _write(d, "bad.bdy", "c\nq\n2 fortnights\n1 0\n1 1\n")
        try:
            deckio.read_bdy(p)
        except ValueError as e:
            assert "fortnights" in str(e) and "unknown time unit" in str(e), e
        else:
            raise AssertionError("an unknown time unit was read as seconds")
        # through deckio._load (the engines' path) it is an EngineError that names the file
        try:
            deckio._load("boundary series file", deckio.read_bdy, p)
        except EngineError as e:
            assert "bad.bdy" in str(e) and "fortnights" in str(e), e
        else:
            raise AssertionError("deckio._load let an unknown time unit through")
    finally:
        shutil.rmtree(d, ignore_errors=True)
