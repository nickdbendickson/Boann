"""The DEM unit contract (deckio.resolve_units + cli.run): Boann solves in metres, so a
feet-declared deck is refused, an undeclared unit warns and is recorded as an unverified
assumption, and the resolved basis is stamped into the run stats."""
import os
import tempfile
import warnings

from boann.hydro import cases, cli, deckio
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


if __name__ == "__main__":
    test_resolve_units_declared_undeclared_and_refused()
    print("ok resolve_units")
    test_cli_run_refuses_a_feet_deck()
    print("ok cli.run refuses feet")
    from common import Skip
    try:
        test_declared_metres_is_stamped_into_stats()
        print("ok stamped in stats")
    except Skip as e:
        print("skip stamped ({})".format(e))
