"""deckio.read_rain and losses.read_series read every time unit the .bdy reader accepts and
refuse an unknown one (Boann audit #43 follow-up). These two readers mapped only 'minutes'/'hours'/
'days' and read every other word -- 'min', 'hr', 'h', singular 'hour', a typo -- as seconds with
no message. A '6 h' rainfall event ran as 6 s (~3600x too little rain) and a snowmelt series in
'hr' ran 3600x too fast, both silent hazard understatements, on NIT and the whole FV1/FV2/DG2/FVQ
family (which read .rain through deckio.read_rain) and on every solver's snowmelt input. From 18.0.0
every solver reads a series with bc9's reader, which also refuses rows past the file's count."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import bc9
from boann.hydro import deckio
from boann.hydro import engine_nit
from boann.hydro import fvdeck
from boann.hydro import losses
from boann.hydro.cases import valley_deck
from boann.hydro.deckio import EngineError


def _write(d, name, text):
    p = os.path.join(d, name)
    with open(p, "w") as f:
        f.write(text)
    return p


# the units a series header may name, and seconds per unit
_UNITS = (("seconds", 1.0), ("second", 1.0), ("secs", 1.0), ("sec", 1.0), ("s", 1.0),
          ("minutes", 60.0), ("minute", 60.0), ("mins", 60.0), ("min", 60.0),
          ("hours", 3600.0), ("hour", 3600.0), ("hrs", 3600.0), ("hr", 3600.0), ("h", 3600.0),
          ("days", 86400.0), ("day", 86400.0), ("HOURS", 3600.0))


def test_boann_a_series_with_more_rows_than_its_count_is_refused():
    """A storm made longer with its count forgotten ran without its last rows, in silence: the rain
    of every solver but ACC, NIT's inflow, and the snowmelt of all."""
    d = tempfile.mkdtemp(prefix="boann_stale_count_")
    try:
        par = valley_deck(d, ny=12, nx=16, sim_s=600.0, extra=["rainfall run.rain"])
        _write(d, "run.rain", "c\n2 hours\n10 0\n10 1\n")
        fvdeck.Deck(par), engine_nit.Deck(par)                  # right as they are
        _write(d, "run.rain", "c\n2 hours\n10 0\n10 1\n50 2\n0 3\n")
        snow = _write(d, "m.snow", "c\n1 h\n3 0\n9 1\n")

        def refused(f, *says):
            try:
                f()
            except EngineError as e:
                assert all(s in str(e) for s in says), e
            else:
                raise AssertionError("rows past the count were left out in silence: " + says[0])

        refused(lambda: fvdeck.Deck(par), "run.rain", "line 5", "count")
        refused(lambda: deckio._load("snowmelt file", losses.read_series, snow), "m.snow", "line 4")
        _write(d, "run.rain", "c\n1 h\n0 0\n")
        with open(os.path.join(d, "run.bdy")) as f:
            text = f.read().rstrip("\n") + "\n"
        _write(d, "run.bdy", text + "99 1e6\n")
        refused(lambda: engine_nit.Deck(par), "run.bdy", "line {}".format(text.count("\n") + 1), "count")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_series_layouts_that_ran_still_run():
    """What one of the readers took and the other did not: a blank comment line, a count of '2.0', a
    '#' line after the rows, a file in Windows-1252, and after a blank line a comment that looks like
    a count or a name. A rain or snowmelt file may end in a note with no digit in it."""
    d = tempfile.mkdtemp(prefix="boann_series_layouts_")
    try:
        for head, tail in (("\n{}2 h", ""), ("\nc\n{}2 h", ""), ("c\n{}2.0 h", ""),
                           ("c\n{}2 h", "# end\n"), ("20\u00b0\n{}2 h", ""),
                           ("\n24 hour storm\n{}2 h", ""), ("\ninflow\n{}2 h", ""),
                           ("c\n{}2 h", "// source: NOAA\nend\n\x1a")):
            for name, read in (("", deckio.read_rain),
                               ("", lambda p: (bc9.read_rain(p).t, bc9.read_rain(p).v)),
                               ("", lambda p: np.divide(losses.read_series(p), [[1.0], [3.6e6]])),
                               ("q\n", lambda p: np.divide(deckio.read_bdy(p)["q"], [[1.0], [3.6e6]])),
                               ("1\n", lambda p: np.divide(deckio.read_bdy(p)["1"], [[1.0], [3.6e6]]))):
                if name and "end\n\x1a" in tail:
                    continue                    # in a .bdy it would be a series' name
                p = os.path.join(d, "a.txt")
                with open(p, "w", encoding="cp1252") as f:
                    f.write(head.format(name) + "\n5 0\n7 1\n" + tail)
                t, v = read(p)
                assert np.allclose(t, [0.0, 3600.0]) and np.allclose(v, [5 / 3.6e6, 7 / 3.6e6]), (head, t, v)
    finally:
        shutil.rmtree(d, ignore_errors=True)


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
