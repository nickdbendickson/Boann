"""deckio.read_rain and losses.read_series read every time unit the .bdy reader accepts and
refuse an unknown one (Boann audit #43 follow-up). read_bdy was fixed in #43/#46 to route its
header unit through deckio._time_scale; these two readers still mapped only 'minutes'/'hours'/
'days' and read every other word -- 'min', 'hr', 'h', singular 'hour', a typo -- as seconds with
no message. A '6 h' rainfall event ran as 6 s (~3600x too little rain) and a snowmelt series in
'hr' ran 3600x too fast, both silent hazard understatements, on NIT and the whole FV1/FV2/DG2/FVQ
family (which read .rain through deckio.read_rain) and on every solver's snowmelt input."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import bc9
from boann.hydro import deckio
from boann.hydro import losses
from boann.hydro.deckio import EngineError


def _write(d, name, text):
    p = os.path.join(d, name)
    with open(p, "w") as f:
        f.write(text)
    return p


# the units deckio._time_scale must accept, and seconds per unit
_UNITS = (("seconds", 1.0), ("second", 1.0), ("secs", 1.0), ("sec", 1.0), ("s", 1.0),
          ("minutes", 60.0), ("minute", 60.0), ("mins", 60.0), ("min", 60.0),
          ("hours", 3600.0), ("hour", 3600.0), ("hrs", 3600.0), ("hr", 3600.0), ("h", 3600.0),
          ("days", 86400.0), ("day", 86400.0), ("HOURS", 3600.0))


def test_boann_time_units_table_matches_bc9():
    # the reader shared by read_rain / read_series / read_bdy is byte-identical to the ACC/ACCQ
    # family's table, so no solver reads a unit another understands differently
    assert deckio._TIME_UNITS == bc9._UNITS


def test_boann_rain_units_scale_the_time_axis():
    d = tempfile.mkdtemp(prefix="boann_rain_units_")
    try:
        for unit, secs in _UNITS:
            # 10 mm/hr held flat over times 0 and 2 <unit>
            p = _write(d, "u.rain", "comment\n2 {}\n10 0\n10 2\n".format(unit))
            ts, rate = deckio.read_rain(p)
            assert np.allclose(ts, np.array([0.0, 2.0]) * secs), (unit, ts)
            assert np.allclose(rate, 10.0 / (1000.0 * 3600.0)), (unit, rate)
        # no unit word: seconds, as before
        ts, _ = deckio.read_rain(_write(d, "n.rain", "c\n2\n1 0\n1 30\n"))
        assert np.allclose(ts, [0.0, 30.0]), ts
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_rain_unknown_unit_is_refused():
    d = tempfile.mkdtemp(prefix="boann_rain_units_")
    try:
        p = _write(d, "bad.rain", "c\n2 fortnights\n1 0\n1 1\n")
        try:
            deckio.read_rain(p)
        except ValueError as e:
            assert "fortnights" in str(e) and "unknown time unit" in str(e), e
        else:
            raise AssertionError("read_rain read an unknown time unit as seconds")
        # through deckio._load (the engines' path) it is an EngineError that names the file
        try:
            deckio._load("rainfall file", deckio.read_rain, p)
        except EngineError as e:
            assert "bad.rain" in str(e) and "fortnights" in str(e), e
        else:
            raise AssertionError("deckio._load let an unknown rainfall time unit through")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_losses_series_units_scale_the_time_axis():
    d = tempfile.mkdtemp(prefix="boann_losses_units_")
    try:
        for unit, secs in _UNITS:
            p = _write(d, "m.snow", "comment\n2 {}\n3 0\n3 4\n".format(unit))
            ts, vs = losses.read_series(p)
            assert np.allclose(ts, np.array([0.0, 4.0]) * secs), (unit, ts)
            assert np.allclose(vs, [3.0, 3.0]), (unit, vs)
        ts, _ = losses.read_series(_write(d, "n.snow", "c\n2\n1 0\n1 30\n"))
        assert np.allclose(ts, [0.0, 30.0]), ts
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_losses_unknown_unit_is_refused():
    d = tempfile.mkdtemp(prefix="boann_losses_units_")
    try:
        p = _write(d, "bad.snow", "c\n2 fortnights\n1 0\n1 1\n")
        try:
            losses.read_series(p)
        except ValueError as e:
            assert "fortnights" in str(e) and "unknown time unit" in str(e), e
        else:
            raise AssertionError("losses.read_series read an unknown time unit as seconds")
        # through deckio._load (the engines' path) it is an EngineError that names the file
        try:
            deckio._load("snowmelt file", losses.read_series, p)
        except EngineError as e:
            assert "bad.snow" in str(e) and "fortnights" in str(e), e
        else:
            raise AssertionError("deckio._load let an unknown snowmelt time unit through")
    finally:
        shutil.rmtree(d, ignore_errors=True)
