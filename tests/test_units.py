"""The DEM unit contract (deckio.resolve_units + cli.run): Boann solves in metres, so a
feet-declared deck is refused, an undeclared unit warns and is recorded as an unverified
assumption, and the resolved basis is stamped into the run stats."""
import os
import tempfile
import warnings

from boann.hydro import cases, cli, deckio, tomldeck
from common import grid, need_cpu_build   # noqa: F401 (grid kept for parity)


def test_resolve_units_declared_undeclared_and_refused():
    assert deckio.resolve_units({"z_units": "metres", "xy_units": "m"}) == (
        "metres (declared)", "metres (declared)")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        z, xy = deckio.resolve_units({})
    assert z == xy == "metres (assumed; unverified)"
    assert any("assuming metres" in str(x.message) for x in w)

    for bad in ({"z_units": "feet"}, {"xy_units": "us-ft"}, {"z_units": "US_Survey_Foot"}):
        try:
            deckio.resolve_units(bad)
            assert False, "expected refusal for {}".format(bad)
        except deckio.EngineError as e:
            assert "feet" in str(e)

    try:
        deckio.resolve_units({"z_units": "cubits"})
        assert False, "expected refusal for an unknown unit"
    except deckio.EngineError as e:
        assert "not a known unit" in str(e)


def test_cli_run_refuses_a_feet_deck():
    """A feet declaration stops the run before any solver work (no CPU build needed)."""
    d = tempfile.mkdtemp(prefix="boann_feet_")
    par = os.path.join(d, "run.par")
    with open(par, "w") as f:
        f.write("DEMfile run.dem.asc\nresroot run\ndirroot results\n"
                "sim_time 60\ninitial_tstep 5\nz_units feet\n")
    try:
        cli.run(par, solver="acc", backend="cpu", quiet=True)
        assert False, "a feet deck should raise CliError"
    except cli.CliError as e:
        assert "feet" in str(e) and "metres" in str(e)


def test_declared_metres_is_stamped_into_stats():
    need_cpu_build()
    d = tempfile.mkdtemp(prefix="boann_metres_")
    par = cases.valley_deck(os.path.join(d, "acc"), sim_s=120.0)
    with open(par) as f:
        txt = f.read()
    with open(par, "w") as f:
        f.write(txt + "z_units metres\nxy_units metres\n")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        st = cli.run(par, solver="acc", backend="cpu", quiet=True)
    assert st["z_units"] == "metres (declared)"
    assert st["xy_units"] == "metres (declared)"
    assert not any("assuming metres" in str(x.message) for x in w)



def test_feet_messages_name_the_right_fix_for_each_axis():
    try:
        deckio.resolve_units({"z_units": "feet"})
        assert False, "z feet should be refused"
    except deckio.EngineError as e:
        m = str(e)
        # `boann run` checks the coordinate system first, so a .prj with heights in feet has
        # stopped it before this, with its own route. Here the case's system gives the heights
        # in metres, or nothing of them: a reprojection from it converted nothing, so the
        # message never counts one as the conversion (14.1.0 review)
        assert m.index("are in metres, only change the declaration") < m.index("0.3048"), m
        assert "convert them once" in m and "do not count one as their conversion" in m, m
        assert "already in metres" not in m and "as a coordinate-system stop advised" not in m, m
        # `boann run` reads no heights from a system with no vertical part, or from an EPSG code
        # newer than its lists, and a reprojection from a system in feet after multiplying
        # converts them again
        assert "nor from an EPSG code newer than its lists" in m and "converts them again" in m, m
        assert "0.3048006" in m and "--type=Float32" in m, m
        assert "-s_srs" not in m and "26914+5703" not in m, m
        # from a vertical system in metres, or from none, a reprojection converts nothing but
        # can move the heights to another vertical datum (about 24 m for EGM96) or to ellipsoidal
        # heights; the message said it left them as they are (14.1.0 review)
        assert ("from one in metres, or from none, it does not convert them (it can shift them "
                "to another vertical datum or to ellipsoidal heights, unless given -novshift)"
                in m), m
        assert "leaves them as they are" not in m, m
        assert "'z_units metres'" in m and '[domain] z_units = "metres"' in m, m
    try:
        deckio.resolve_units({"xy_units": "us-ft"})
        assert False, "xy feet should be refused"
    except deckio.EngineError as e:
        m = str(e)
        # the case's crs or .prj is not in feet here (one in feet stopped `boann run` first),
        # so the route names the CRS the grid is really in, never the .prj beside it
        assert "reproject the grid from the CRS it is really in" in m, m
        assert '[domain] xy_units = "metres"' in m and "-s_srs EPSG:2265" in m, m
        assert "<the grid's .prj" not in m, m
        assert "EPSG:26914+5703" in m and "ellipsoidal" in m and "-novshift" in m, m
        # the example carries -novshift itself, and the datum route says to leave it out, as
        # GDAL converts heights in feet only without it (Boann 14.1.0 review)
        assert "-t_srs EPSG:26914 -novshift -ot Float32" in m, m
        assert "and leave out -novshift" in m and "(with -novshift it does not)" in m, m
        assert "If the grid is in metres, only change the declaration" in m, m
        assert "compound codes), so a code newer than them passes it" in m, m


def _toml_case(d, units):
    with open(os.path.join(d, "dem.asc"), "w") as f:
        f.write("ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 10\n"
                "NODATA_value -9999\n1 1\n1 1\n")
    case = os.path.join(d, "case.toml")
    with open(case, "w") as f:
        f.write('[domain]\ndem = "dem.asc"\n' + units + '[time]\nsim_time = 60\n')
    return case


def test_a_toml_case_declares_units_into_its_par():
    d = tempfile.mkdtemp(prefix="boann_toml_units_")
    case = _toml_case(d, 'z_units = "metres"\nxy_units = "metres"\n')
    par = os.path.join(d, "case.par")
    tomldeck.write_par(case, par)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = deckio.resolve_units(deckio.read_par(par))
    assert got == ("metres (declared)", "metres (declared)"), got
    assert not any("assuming metres" in str(x.message) for x in w)


def test_a_toml_case_declaring_feet_is_refused_by_run():
    d = tempfile.mkdtemp(prefix="boann_toml_feet_")
    case = _toml_case(d, 'z_units = "feet"\n')
    try:
        cli.run(case, solver="acc", backend="cpu", quiet=True)
        assert False, "a TOML case declaring feet should raise CliError"
    except cli.CliError as e:
        assert "feet" in str(e) and "0.3048" in str(e)


def test_a_toml_unit_is_a_name():
    d = tempfile.mkdtemp(prefix="boann_toml_bad_")
    for bad in ('z_units = 3\n', 'xy_units = ""\n', 'z_units = "metres\\nmanning 0"\n'):
        case = _toml_case(d, bad)
        try:
            tomldeck.read_case(case)
            assert False, "expected TomlError for {}".format(bad)
        except tomldeck.TomlError as e:
            assert "unit name" in str(e)
    # a name of several words reaches resolve_units, which names feet as feet
    case = _toml_case(d, 'z_units = "US survey feet"\n')
    par = os.path.join(d, "case.par")
    tomldeck.write_par(case, par)
    try:
        deckio.resolve_units(deckio.read_par(par))
        assert False, "US survey feet should be refused"
    except deckio.EngineError as e:
        assert "'US survey feet' is feet" in str(e) and "0.3048" in str(e), str(e)


def test_the_feet_messages_name_the_breakline_inputs():
    """The declaration covers breakline heights and files too (breakline.load checks them)."""
    for axis, words in (("z_units", "Convert a breaklinedem and breakline heights"),
                        ("xy_units", "Reproject a breakline file and a breaklinedem")):
        try:
            deckio.resolve_units({axis: "feet"})
            assert False, "feet should be refused"
        except deckio.EngineError as e:
            assert words in str(e), (axis, str(e))


if __name__ == "__main__":
    test_resolve_units_declared_undeclared_and_refused()
    print("ok resolve_units")
    test_cli_run_refuses_a_feet_deck()
    print("ok cli.run refuses feet")
    test_feet_messages_name_the_right_fix_for_each_axis()
    test_a_toml_case_declares_units_into_its_par()
    test_a_toml_case_declaring_feet_is_refused_by_run()
    test_a_toml_unit_is_a_name()
    test_the_feet_messages_name_the_breakline_inputs()
    print("ok messages and TOML units")
    from common import Skip
    try:
        test_declared_metres_is_stamped_into_stats()
        print("ok stamped in stats")
    except Skip as e:
        print("skip stamped ({})".format(e))
