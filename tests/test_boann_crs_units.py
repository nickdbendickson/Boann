"""Boann 12.5.0 (2026-12-07 CRS and units review), more .prj texts 13.5.1: a case in feet or
degrees stops before the run.

Boann reads a case's cell size and heights as metres. A grid whose coordinate system is in feet
or in degrees used to run and give a wrong flood whose GeoTIFFs said metres.

- boann_crs_unit_from_epsg_and_wkt: the unit of a coordinate system from its EPSG code (the
  registry's lists in crs_units.py) and from WKT 1 / WKT 2 text, heights in feet included (a
  vertical system in feet stops; one in metres runs); a geographic or feet system inside a
  compound or bound system; the EPSG code is the horizontal system's own, else a compound's own,
  never a height system's; Crs.geographic follows the registry (EPSG:6318 yes, EPSG:4487 no).
- boann_crs_unit_mercator_local_arcinfo_and_datums: Mercator and Plate Carree (WKT, and a
  sample of the registered codes), a local system in feet, a local system in metres with heights
  in feet (converted, not reprojected), the old ArcInfo keyword .prj, the vertical datum a
  reprojection keeps, the routes the stop message gives, and a .prj with a byte-order mark.
- boann_run_stops_on_feet_or_degrees: `boann run` stops with a message that names the system and
  the remedy, before any result file is written, for a crs key and for a .prj beside the DEM;
  a metre system and a case with no crs run as before.
- boann_run_checks_the_coordinate_system_before_the_declaration (14.1.0): the coordinate system
  is checked before the deck's z_units / xy_units, so a .prj in feet gets its own route.
- boann_crs_stop_says_what_its_route_does_to_heights_declared_in_feet (14.1.0): when the deck
  also declares feet, the stop says whether its route converts the heights (a vertical system in
  feet kept on NAVD88 / NGVD29) or they are to be multiplied once (a vertical system in metres,
  none, -novshift, a local or ArcInfo system), and a crs key's system is named for gdalwarp
  (a code with no vertical datum gets a target with none; a key file, saved without a
  byte-order mark) and the key changed after; the xy note follows the system's own unit.
- boann_crs_compound_epsg_codes (14.1.0): a compound EPSG code is judged by its parts
  (crs_units.COMPOUND: EPSG:8707, ND North ft + NAVD88 ft, stops on its horizontal part; one in
  metres runs), and the table agrees with GDAL's registry where GDAL has the code (the
  horizontal code, the heights' unit and the NAVD88 / NGVD29 datum).
- boann_crs_key_codes_reach_gdal_as_the_stop_names_them (14.1.0, GDAL 3.8 or later): a bare
  code is named with --config OSR_USE_NON_DEPRECATED NO (GDAL reads EPSG:6871 as World
  Mercator, 21 km off, without it) and a horizontal one with -novshift (EPSG:4957's heights).
- boann_crs_esri_codes (14.1.0): a bare ESRI code in feet (102720) or degrees stops, named
  ESRI:, and one in metres (102003) writes its GeoTIFFs (which GDAL reads as a local system, so
  run.json warns and says how to assign it), and its GeoJSON and NetCDF files name ESRI:102003;
  with GDAL, the ESRI lists agree with it.
- boann_crs_esri_codes_below_37000_and_the_esri_key (14.1.0): the 34 codes below 37000 PROJ has
  only as ESRI's (26788, NAD27 Michigan North ft, among them) are read as ESRI's and stop when in
  feet or degrees; the key takes ESRI:102003 (and boann ensemble keeps it) and refuses ESRI: on a
  code EPSG has, saying why for ESRI:4812 and from 900000 up.
- boann_crs_esri_metre_case_runs_and_run_json_warns (14.1.0, CPU build): a case on an ESRI code
  in metres runs, and run.json warns of its GeoTIFFs (the GeoJSON named only when written).
- boann_crs_wkt_route_keeps_a_3d_geographic_systems_heights (14.1.0, GDAL): a 3D geographic
  system given as a key file or .prj gets -novshift for its target with no vertical CRS, which
  keeps its heights.
- boann_crs_stop_routes_convert_declared_feet_heights_once (14.1.0, GDAL 3.8 or later):
  following the stops for a deck in feet on EPSG:4269+5703, EPSG:2265+5703 and
  EPSG:26914+6360, with a crs key naming an ArcInfo .prj in State Plane feet, and with a crs key
  of EPSG:8707 (running the gdalwarp command the stop gives), ends with the grid where it
  belongs and the heights in metres, converted once."""
import json
import os
import shutil
import tempfile

from boann.hydro import cli
from boann.hydro import crs_units as cu
from boann.hydro import outputs as o
from boann.hydro.cases import valley_deck
from common import Skip

GEOG = ('GEOGCS["NAD83",DATUM["North_American_Datum_1983",SPHEROID["GRS 1980",6378137,'
        '298.257222101]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]')
ND_FT = ('PROJCS["NAD83 / North Dakota North (ft)",' + GEOG + ',PROJECTION['
         '"Lambert_Conformal_Conic_2SP"],PARAMETER["false_easting",1968503.937],'
         'UNIT["foot",0.3048],AXIS["Easting",EAST],AXIS["Northing",NORTH]]')
# a key file whose WKT names its own codes (GDAL's WKT 1): its EPSG code is the horizontal
# system's, 2265, and it keeps its vertical datum, NAVD88 in US survey feet
ND_FT_IDS = ('COMPD_CS["NAD83 / North Dakota North (ft) + NAVD88 height (ftUS)",' + ND_FT[:-1]
             + ',AUTHORITY["EPSG","2265"]],VERT_CS["NAVD88 height (ftUS)",VERT_DATUM["North '
             'American Vertical Datum 1988",2005],UNIT["US survey foot",0.304800609601219],'
             'AXIS["Up",UP],AUTHORITY["EPSG","6360"]]]')
MERC_FT = ('PROJCS["Mercator (ftUS)",' + GEOG + ',PROJECTION["Mercator_1SP"],PARAMETER['
           '"central_meridian",-100],UNIT["US survey foot",0.3048006096012192]]')
ARC_MERC_FT = "Projection    MERCATOR\nDatum         NAD83\nZunits        NO\nUnits         FEET\nParameters\n"
UTM_M = ('PROJCS["NAD83 / UTM zone 14N",' + GEOG + ',PROJECTION["Transverse_Mercator"],'
         'PARAMETER["false_easting",500000],UNIT["metre",1],AXIS["Easting",EAST]]')
# metres across, US survey feet up: the heights are in feet, so this one stops too
COMPOUND = ('COMPD_CS["UTM 14N + NAVD88 height (ftUS)",' + UTM_M + ',VERT_CS["NAVD88 height '
            '(ftUS)",VERT_DATUM["North American Vertical Datum 1988",2005],'
            'UNIT["US survey foot",0.3048006096012192],AXIS["Up",UP]]]')
COMPOUND_M = ('COMPD_CS["UTM 14N + NAVD88 height",' + UTM_M + ',VERT_CS["NAVD88 height",'
              'VERT_DATUM["North American Vertical Datum 1988",2005],UNIT["metre",1,'
              'AUTHORITY["EPSG","9001"]],AXIS["Up",UP],AUTHORITY["EPSG","5703"]]]')
GEOG_HEIGHT = ('COMPD_CS["NAD83 + NAVD88 height",' + GEOG + ',VERT_CS["NAVD88 height",'
               'VERT_DATUM["North American Vertical Datum 1988",2005],UNIT["metre",1],'
               'AXIS["Up",UP],AUTHORITY["EPSG","5703"]]]')
ESRI_UTM_M = ('PROJCS["NAD_1983_UTM_Zone_14N",GEOGCS["GCS_North_American_1983",DATUM['
              '"D_North_American_1983",SPHEROID["GRS_1980",6378137.0,298.257222101]],PRIMEM['
              '"Greenwich",0.0],UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
              'PARAMETER["False_Easting",500000.0],PARAMETER["Central_Meridian",-99.0],'
              'PARAMETER["Scale_Factor",0.9996],UNIT["Meter",1.0]]')
ESRI_VERT_FTUS = ('VERTCS["NAVD_1988",VDATUM["North_American_Vertical_Datum_1988"],PARAMETER['
                  '"Vertical_Shift",0.0],PARAMETER["Direction",1.0],UNIT["Foot_US",0.3048006096012192]]')
WKT2_FT = ('PROJCRS["x",BASEGEOGCRS["NAD83",DATUM["d",ELLIPSOID["GRS 1980",6378137,298.257,'
           'LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]]],'
           'CONVERSION["c",METHOD["Transverse Mercator"],PARAMETER["False easting",1640416.667,'
           'LENGTHUNIT["US survey foot",0.304800609601219]]],CS[Cartesian,2],AXIS["easting (X)",'
           'east],AXIS["northing (Y)",north],LENGTHUNIT["US survey foot",0.304800609601219]]')


# PROJ 9.4's WKT2 for EPSG:8801 (the area and scope left out): only the compound has an ID
WKT2_COMPOUND_M = (
    'COMPOUNDCRS["NAD83 / Alabama East + NAVD88 height",PROJCRS["NAD83 / Alabama East",'
    'BASEGEOGCRS["NAD83",DATUM["North American Datum 1983",ELLIPSOID["GRS 1980",6378137,'
    '298.257222101,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",'
    '0.0174532925199433]],ID["EPSG",4269]],CONVERSION["SPCS83 Alabama East zone (meter)",'
    'METHOD["Transverse Mercator",ID["EPSG",9807]],PARAMETER["Latitude of natural origin",'
    '30.5,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8801]],PARAMETER["Longitude of '
    'natural origin",-85.8333333333333,ANGLEUNIT["degree",0.0174532925199433],ID["EPSG",8802]],'
    'PARAMETER["Scale factor at natural origin",0.99996,SCALEUNIT["unity",1],ID["EPSG",8805]],'
    'PARAMETER["False easting",200000,LENGTHUNIT["metre",1],ID["EPSG",8806]],PARAMETER['
    '"False northing",0,LENGTHUNIT["metre",1],ID["EPSG",8807]]],CS[Cartesian,2],AXIS['
    '"easting (X)",east,ORDER[1],LENGTHUNIT["metre",1]],AXIS["northing (Y)",north,ORDER[2],'
    'LENGTHUNIT["metre",1]]],VERTCRS["NAVD88 height",VDATUM["North American Vertical Datum '
    '1988"],CS[vertical,1],AXIS["gravity-related height (H)",up,LENGTHUNIT["metre",1]]],'
    'ID["EPSG",8801]]')

def test_boann_crs_unit_from_epsg_and_wkt():
    for code in (26914, 26913, 32614, 5070, 6344, 4487, 2759):
        assert cu.unit_problem(o.Crs(epsg=code)) == "", code
    for code in (2265, 2266, 2264, 3359, 6515, 32020, 2277):
        assert "not measure in metres" in cu.unit_problem(o.Crs(epsg=code)), code
    for code in (4326, 4269, 6318, 4979):
        c = o.Crs(epsg=code)
        assert c.geographic and "degrees" in cu.unit_problem(c), code
    assert not o.Crs(epsg=4487).geographic and not o.Crs(epsg=26914).geographic
    assert cu.unit_problem(o.Crs()) == "" and cu.unit_problem(None) == ""
    assert cu.wkt_linear_unit(ND_FT) == ("foot", 0.3048)
    assert cu.wkt_linear_unit(UTM_M) == ("metre", 1.0)
    assert cu.wkt_linear_unit(COMPOUND) == ("metre", 1.0)
    assert cu.wkt_linear_unit(WKT2_FT)[0] == "US survey foot"
    assert cu.wkt_linear_unit(GEOG) is None
    assert "foot (0.3048 m)" in cu.unit_problem(o.Crs(wkt=ND_FT))
    assert "US survey foot" in cu.unit_problem(o.Crs(wkt=WKT2_FT))
    assert cu.unit_problem(o.Crs(wkt=UTM_M)) == "" and cu.unit_problem(o.Crs(wkt=COMPOUND_M)) == ""
    # heights in feet stop: Boann reads the DEM's values as metres
    assert "measures heights in US survey foot" in cu.unit_problem(o.Crs(wkt=COMPOUND))
    assert "Foot_US" in cu.unit_problem(o.Crs(wkt=ESRI_UTM_M + ',' + ESRI_VERT_FTUS))
    # a compound or bound system wraps the geographic one (USGS 3DEP: NAD83 + NAVD88 height)
    for w in (GEOG_HEIGHT, 'BOUNDCRS[SOURCECRS[GEOGCRS["NAD83",DATUM["d",ELLIPSOID["GRS 1980",'
              '6378137,298.257222101]],CS[ellipsoidal,2],ANGLEUNIT["degree",0.0174532925199433]]],'
              'TARGETCRS[GEOGCRS["WGS 84"]],ABRIDGEDTRANSFORMATION["t",METHOD["m"]]]'):
        assert o.Crs(wkt=w).geographic and "degrees" in cu.unit_problem(o.Crs(wkt=w)), w
    # only the projected object's own unit: not a bound system's target or its transformation
    assert "US survey foot" in cu.unit_problem(o.Crs(wkt='BOUNDCRS[SOURCECRS[' + WKT2_FT + '],'
        'TARGETCRS[GEOGCRS["WGS 84",DATUM["d",ELLIPSOID["WGS 84",6378137,298.257223563,'
        'LENGTHUNIT["metre",1]]]]],ABRIDGEDTRANSFORMATION["t",METHOD["m"],PARAMETER["X-axis '
        'translation",0,LENGTHUNIT["metre",1]]]]'))
    # the horizontal system's own code, not the last authority in the text (a height system's)
    utm_navd88 = 'COMPD_CS["x",' + o.builtin_wkt(26914) + COMPOUND_M[COMPOUND_M.index(',VERT_CS'):]
    assert o._wkt_epsg(COMPOUND_M) is None and o._wkt_epsg(utm_navd88) == 26914
    assert o._wkt_epsg(utm_navd88[:-1] + ',AUTHORITY["EPSG","99999"]]') == 26914
    # WKT2 gives a registered compound one code, its own, and its parts none (PROJ 9.4, EPSG:8801,
    # NAD83 / Alabama East + NAVD88 height, metres): that code, so its GeoTIFFs keep a projected
    # system (GDAL reads it back as EPSG:26929), and it runs
    assert o._wkt_epsg(WKT2_COMPOUND_M) == 8801
    assert cu.unit_problem(o.parse_crs(WKT2_COMPOUND_M)) == ""
    assert "degrees" in cu.unit_problem(o.Crs(wkt=GEOG))
    # the WKT is read before the code: a .prj in feet that names a metre code still stops
    assert cu.unit_problem(o.Crs(epsg=26914, wkt=ND_FT))
    for code in (26914, 32614, 4326, 4269):
        assert cu.unit_problem(o.Crs(epsg=code, wkt=o.builtin_wkt(code))) == \
            cu.unit_problem(o.Crs(epsg=code))


WEBMERC = ('PROJCS["WGS_1984_Web_Mercator_Auxiliary_Sphere",' + GEOG + ',PROJECTION['
           '"Mercator_Auxiliary_Sphere"],PARAMETER["False_Easting",0.0],UNIT["Meter",1.0]]')
PLATE = 'PROJCS["World_Plate_Carree",' + GEOG + ',PROJECTION["Plate_Carree"],UNIT["Meter",1.0]]'
LOCAL_FTUS = ('LOCAL_CS["Site grid (ftUS)",LOCAL_DATUM["Site",32767],UNIT["US survey foot",'
              '0.304800609601219],AXIS["Easting",EAST],AXIS["Northing",NORTH]]')
LOCAL_M = ('LOCAL_CS["Site grid",LOCAL_DATUM["Site",32767],UNIT["metre",1],AXIS["Easting",EAST],'
           'AXIS["Northing",NORTH]]')
ENG_FT = ('ENGCRS["Site",EDATUM["Site"],CS[Cartesian,2],AXIS["x",east,LENGTHUNIT["foot",0.3048]],'
          'AXIS["y",north,LENGTHUNIT["foot",0.3048]]]')
# a local system in metres with heights in US survey feet: WKT 1 and WKT 2
VERT_FTUS = ('VERT_CS["NAVD88 height (ftUS)",VERT_DATUM["North American Vertical Datum 1988",2005],'
             'UNIT["US survey foot",0.304800609601219],AXIS["Up",UP]]')
LOCAL_M_VFT = 'COMPD_CS["Site + NAVD88 height (ftUS)",' + LOCAL_M + ',' + VERT_FTUS + ']'
ENG_M_VFT = ('COMPOUNDCRS["Site + NAVD88 height (ftUS)",ENGCRS["Site",EDATUM["Site"],CS[Cartesian,2],'
             'AXIS["x",east,LENGTHUNIT["metre",1]],AXIS["y",north,LENGTHUNIT["metre",1]]],'
             'VERTCRS["NAVD88 height (ftUS)",VDATUM["North American Vertical Datum 1988"],'
             'CS[vertical,1],AXIS["gravity-related height (H)",up,'
             'LENGTHUNIT["US survey foot",0.304800609601219]]]]')
ARC_SP_FT = "Projection    STATEPLANE\nFipszone      3301\nDatum         NAD83\nUnits         FEET\nZunits        NO\nParameters\n"
ARC_GEOG = "Projection    GEOGRAPHIC\nDatum         NAD83\nZunits        NO\nUnits         DD\nParameters\n"
ARC_UTM_M = "Projection    UTM\nZone          14\nDatum         NAD83\nZunits        NO\nUnits         METERS\nParameters\n"
NGVD29_FTUS = ('COMPD_CS["UTM 14N + NGVD29 height (ftUS)",' + UTM_M + ',VERT_CS["NGVD29 height (ftUS)",'
               'VERT_DATUM["National Geodetic Vertical Datum 1929",2005],UNIT["US survey foot",'
               '0.304800609601219]]]')
ELLIPS_FTUS = (ESRI_UTM_M + ',VERTCS["NAD_1983",DATUM["D_North_American_1983",SPHEROID["GRS_1980",'
               '6378137.0,298.257222101]],PARAMETER["Vertical_Shift",0.0],UNIT["Foot_US",0.3048006096012192]]')


def test_boann_crs_unit_mercator_local_arcinfo_and_datums():
    # Mercator and Plate Carree: a grid metre (east-west, for Plate Carree) is about 0.67 m on
    # the ground in North Dakota
    for c in (o.Crs(epsg=3857), o.Crs(wkt=WEBMERC), o.Crs(epsg=3395), o.Crs(epsg=3832),
              o.Crs(epsg=5641), o.Crs(epsg=53004)):      # bare codes: the registry's list
        assert "a Mercator projection" in cu.unit_problem(c), c.label()
    for c in (o.Crs(wkt=PLATE), o.Crs(epsg=4087), o.Crs(epsg=32662), o.Crs(epsg=4088),
              o.Crs(epsg=32663), o.Crs(epsg=54002), o.Crs(epsg=102434)):
        assert "whose east-west grid metres" in cu.unit_problem(c), c.label()
    assert cu.unit_problem(o.Crs(wkt=UTM_M)) == ""            # transverse Mercator is fine
    # a local (site) system in feet stops, and is rescaled rather than reprojected
    for w in (LOCAL_FTUS, ENG_FT):
        problem = cu.unit_problem(o.Crs(wkt=w))
        msg = cu.stop_message(problem, "run.dem.prj")
        assert "local (site) system" in problem and "Rescale the grid" in msg, w
        assert "gdalwarp" not in msg and "EPSG:26914" not in msg, msg
    assert cu.unit_problem(o.Crs(wkt=LOCAL_M)) == ""
    # a local system in metres with heights in feet: convert the heights only (no reprojection)
    for w in (LOCAL_M_VFT, ENG_M_VFT):
        problem = cu.unit_problem(o.Crs(wkt=w))
        msg = cu.stop_message(problem, "run.dem.prj")
        assert "local (site) coordinate system measures heights in US survey foot" in problem, w
        assert "convert only the heights" in msg and "0.3048" in msg, msg
        assert "gdalwarp" not in msg and "Rescale the grid" not in msg, msg
    assert cu.unit_problem(o.Crs(wkt=LOCAL_M_VFT.replace(
        'UNIT["US survey foot",0.304800609601219]', 'UNIT["metre",1]'))) == ""
    # the old ArcInfo .prj: feet, degrees and Zunits in feet stop; metres run
    assert "Units FEET" in cu.unit_problem(o.Crs(wkt=ARC_SP_FT))
    assert "degrees" in cu.unit_problem(o.Crs(wkt=ARC_GEOG))
    assert "Zunits FEET" in cu.unit_problem(o.Crs(wkt=ARC_UTM_M.replace("Zunits        NO", "Zunits        FEET")))
    assert cu.unit_problem(o.Crs(wkt=ARC_UTM_M)) == ""
    msg = cu.stop_message(cu.unit_problem(o.Crs(wkt=ARC_SP_FT)))
    assert "no -s_srs" in msg and "change FT or FOOT to FEET" in msg and "Zunits" in msg
    # GDAL ignores an ArcInfo dem.prj saved with a byte-order mark (gdalwarp then only
    # relabels the grid), and Boann reads one, so the route says to save it without
    assert "saved with a byte-order mark (save it without one" in msg, msg
    # the vertical datum: a target keeps NAVD88 or NGVD29; anything else gets -novshift
    assert cu.vertical_datum(COMPOUND) == "NAVD88" and cu.vertical_datum(NGVD29_FTUS) == "NGVD29"
    assert cu.vertical_datum(ESRI_UTM_M + ',' + ESRI_VERT_FTUS) == "NAVD88"
    assert cu.vertical_datum(ELLIPS_FTUS) == "" and cu.vertical_datum(UTM_M) == ""
    msg = cu.stop_message(cu.unit_problem(o.Crs(wkt=NGVD29_FTUS)))
    for words in ("-s_srs", "EPSG:26914+5703", "EPSG:26914+7968", "-novshift", "-ot Float32",
                  "--type=Float32", "byte-order mark", "do not convert them again"):
        assert words in msg, (words, msg)
    # a .prj saved with a byte-order mark: read, and no mark left in the WKT the results carry
    tmp = tempfile.mkdtemp(prefix="boann_crs_bom_")
    try:
        path = os.path.join(tmp, "dem.prj")
        with open(path, "wb") as f:
            f.write(b"\xef\xbb\xbf" + ND_FT.encode())
        c = o.parse_crs(path)
        assert not c.wkt.startswith("\ufeff") and "foot" in cu.unit_problem(c)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _need_cpu_build():
    from boann.hydro import backends as mfb
    if mfb.prebuilt_available():
        return
    if os.name == "nt":
        raise Skip("the engine's CPU build is not made on Windows (a release ships it prebuilt)")
    if not mfb.find_compiler():
        raise Skip("no C++ compiler for the engine's CPU build")


def _stops(par, *words):
    try:
        cli.run(par, solver="fv", backend="cpu", quiet=True)
    except cli.CliError as e:
        msg = str(e)
        for w in words + ("Boann computes in metres", "Reproject"):
            assert w in msg, (w, msg)
        rdir = os.path.join(os.path.dirname(par), "results")
        assert not os.path.isdir(rdir) or not os.listdir(rdir), "stopped before any result"
        return
    raise AssertionError("ran: {}".format(par))


def test_boann_run_stops_on_feet_or_degrees():
    tmp = tempfile.mkdtemp(prefix="boann_crs_units_")
    try:
        _stops(valley_deck(os.path.join(tmp, "ft"), sim_s=600.0, extra=["crs EPSG:2265"]),
               "EPSG:2265")
        _stops(valley_deck(os.path.join(tmp, "deg"), sim_s=600.0, extra=["crs 4326"]),
               "EPSG:4326", "degrees")
        # a compound code (14.1.0): ND North ft + NAVD88 ft ran before, read as metres
        _stops(valley_deck(os.path.join(tmp, "cmp"), sim_s=600.0, extra=["crs EPSG:8707"]),
               "EPSG:8707, whose horizontal part is EPSG:2265", "does not measure in metres")
        p = valley_deck(os.path.join(tmp, "prj"), sim_s=600.0)
        with open(os.path.join(tmp, "prj", "run.dem.prj"), "w") as f:
            f.write(ND_FT)
        _stops(p, "foot (0.3048 m)", "run.dem.prj")
        # the stop comes before the solver's build, so the rest needs the CPU build
        _need_cpu_build()
        ok = valley_deck(os.path.join(tmp, "m"), sim_s=600.0, extra=["crs EPSG:26914"])
        cli.run(ok, solver="fv", backend="cpu", quiet=True)
        assert os.path.isfile(os.path.join(tmp, "m", "results", "run_peak_depth.tif"))
        none = valley_deck(os.path.join(tmp, "none"), sim_s=600.0)
        cli.run(none, solver="fv", backend="cpu", quiet=True)
        assert os.path.isfile(os.path.join(tmp, "none", "results", "run.max"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_run_checks_the_coordinate_system_before_the_declaration():
    """Boann 14.1.0 on 13.5.1: a deck that declares feet, on a case whose .prj is in feet, stops
    on the coordinate system's message with the route for that system (a local or ArcInfo system
    cannot take a gdalwarp -s_srs route), and with no "units not declared" warning before it.
    Once that route has converted the heights, the declaration's stop says only the declaration
    is left to change, and offers no second conversion. A deck that declares feet on a .prj in
    metres is told to reproject from the CRS the grid is really in, not from that .prj."""
    import warnings
    tmp = tempfile.mkdtemp(prefix="boann_crs_units_")

    def deck(name, prj, *words):
        par = valley_deck(os.path.join(tmp, name), sim_s=600.0, extra=list(words))
        with open(os.path.join(tmp, name, "run.dem.prj"), "w") as f:
            f.write(prj)
        return par

    def stop(par):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                cli.run(par, solver="fv", backend="cpu", quiet=True)
            except cli.CliError as e:
                return str(e), [str(x.message) for x in w]
        raise AssertionError("ran: {}".format(par))

    try:
        for name, prj, words, says in (
                ("local", LOCAL_FTUS, ["xy_units feet"], "Rescale the grid instead"),
                ("arcinfo", ARC_SP_FT, ["xy_units feet"], "(no -s_srs)"),
                ("heights", COMPOUND, ["z_units feet"], "the vertical part"),
                ("local_vft", LOCAL_M_VFT, ["z_units feet"], "convert only the heights"),
                ("both", COMPOUND, ["z_units feet", "xy_units feet"], "the vertical part"),
                ("undeclared", COMPOUND, [], "the vertical part")):
            m, warned = stop(deck(name, prj, *words))
            assert says in m and not m.startswith("the deck's"), (name, m)
            assert not any("not declared" in x for x in warned), (name, warned)
            for axis in ("z", "xy"):
                note = "The deck also declares {}_units feet".format(axis)
                assert (note in m) == ("{}_units feet".format(axis) in words), (name, m)
        # past the coordinate system: it gives the heights in metres, so a reprojection from
        # it converted nothing, and the message does not count one as the conversion
        m, _w = stop(deck("converted", COMPOUND_M, "z_units feet"))
        assert m.startswith("the deck's z_units 'feet' is feet"), m
        assert m.index("are in metres, only change the declaration") < m.index("0.3048"), m
        assert "do not count one as their conversion" in m and "already in" not in m, m
        assert "-s_srs" not in m and "26914+5703" not in m, m
        m, _w = stop(deck("metre_prj", UTM_M, "xy_units feet"))
        assert m.startswith("the deck's xy_units 'feet' is feet"), m
        assert "-s_srs EPSG:2265" in m and "<the grid's .prj" not in m, m
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


ND_FT_HEIGHT_M = ('COMPD_CS["NAD83 / North Dakota North (ft) + NAVD88 height",' + ND_FT
                  + ',VERT_CS["NAVD88 height",VERT_DATUM["North American Vertical Datum 1988",'
                  '2005],UNIT["metre",1],AXIS["Up",UP]]]')


def test_boann_crs_stop_says_what_its_route_does_to_heights_declared_in_feet():
    """Boann 14.1.0 review: a deck in feet on a .prj in degrees or feet whose heights are in
    metres (EPSG:4269+5703, 2265+5703) took the stop's reprojection for the conversion, and ran
    with heights 3.28 times too high. The stop now says what its route does to the heights."""
    from boann.hydro import deckio
    assert deckio.declared_feet({"z_units": "US survey feet", "xy_units": "m"}) == ("z",)
    assert deckio.declared_feet({"z_units": "metres", "xy_units": "ft"}) == ("xy",)
    assert deckio.declared_feet({"z_units": "dm"}) == () and deckio.declared_feet({}) == ()
    one = "multiply them once by 0.3048"
    for name, crs, declared, says, never in (
            ("4269+5703", o.Crs(wkt=GEOG_HEIGHT), ("z",), "the route above does not convert", "converts them, so"),
            ("2265+5703", o.Crs(wkt=ND_FT_HEIGHT_M), ("z",), "the route above does not convert", "converts them, so"),
            ("navd88 ftUS", o.Crs(wkt=COMPOUND), ("z",), "keeping NAVD88 in metres, converts them, so do not multiply", one),
            ("ellipsoidal ftUS", o.Crs(wkt=ELLIPS_FTUS), ("z",), "with -novshift, does not convert them", "converts them, so"),
            ("local, heights ftUS", o.Crs(wkt=LOCAL_M_VFT), ("z",), "no reprojection converts them here", "converts them, so"),
            ("arcinfo, Zunits NO", o.Crs(wkt=ARC_SP_FT), ("z",), "Boann reads no unit for the heights", "converts them, so"),
            ("degrees, no heights", o.Crs(wkt=GEOG), ("z",), "Boann reads no unit for the heights", "converts them, so"),
            ("feet across", o.Crs(wkt=ND_FT), ("xy",), "is not in metres either", "not in feet"),
            ("degrees across", o.Crs(wkt=GEOG), ("xy",), "horizontal axes are not in feet", "not in metres either"),
            # the xy note follows the system's unit, not the problem's words (14.1.0 review):
            # Mercator in feet stops as Mercator, its axes in feet; a code or a local system
            ("Mercator in feet", o.Crs(wkt=MERC_FT), ("xy",), "is not in metres either", "not in feet"),
            ("ArcInfo Mercator in feet", o.Crs(wkt=ARC_MERC_FT), ("xy",), "is not in metres either", "not in feet"),
            ("a code in feet", o.Crs(epsg=2265), ("xy",), "is not in metres either", "not in feet"),
            ("a local system in feet", o.Crs(wkt=LOCAL_FTUS), ("xy",), "is not in metres either", "not in feet"),
            ("Mercator in metres", o.Crs(epsg=3857), ("xy",), "horizontal axes are not in feet", "not in metres either"),
            # a vertical system in metres: the route (same datum, or -novshift) leaves the heights
            ("UTM + NAVD88 m", o.Crs(wkt=COMPOUND_M.replace("UNIT[\"metre\",1]", "UNIT[\"foot\",0.3048]", 1)),
             ("z",), "(on the same vertical datum in metres, or with -novshift, it leaves them as they are)",
             "converts them, so")):
        problem = cu.unit_problem(crs)
        assert problem, name
        m = cu.stop_message(problem, "run.dem.prj", crs=crs, declared=declared)
        assert says in m and never not in m, (name, m)
        if says != "keeping NAVD88 in metres, converts them, so do not multiply" and declared == ("z",):
            assert one in m, (name, m)
        axis = declared[0]
        assert "Then set {0}_units metres in the deck ([domain] {0}_units".format(axis) in m, m
        assert m.endswith("correct the crs key or the .prj beside the DEM."), m
    # a crs key: gdalwarp is told its system (it does not read the deck), and the key changed
    key = o.Crs(epsg=2265, source="crs key")
    m = cu.stop_message(cu.unit_problem(key), "crs key", crs=key, key=True, declared=("z",))
    # a bare code: GDAL told to read a deprecated code as itself, and -novshift (a 3D
    # geographic code's heights move to the target's datum without it)
    assert ("gdalwarp --config OSR_USE_NON_DEPRECATED NO -s_srs EPSG:2265 -t_srs EPSG:26914 "
            "-novshift -ot Float32") in m and "26914+5703" not in m, m
    assert "naming its .prj" not in m and "set the key to the system gdalwarp wrote" in m, m
    assert "Boann reads no unit for the heights" in m and one in m, m
    assert "byte-order mark" not in m, m
    g3d = o.Crs(epsg=4957, source="crs key")                      # NAD83(HARN) 3D, degrees
    m = cu.stop_message(cu.unit_problem(g3d), "crs key", crs=g3d, key=True, declared=("z",))
    assert "-s_srs EPSG:4957 -t_srs EPSG:26914 -novshift" in m and one in m, m
    path = os.path.join("cases", "ft.prj")
    filed = o.Crs(wkt=ND_FT, source=path)
    m = cu.stop_message(cu.unit_problem(filed), path, crs=filed, key=True)
    assert "gdalwarp -s_srs {} -t_srs EPSG:26914+5703".format(path) in m and "set the key" in m, m
    # GDAL refuses a WKT file saved with a byte-order mark, which Boann reads (14.1.0 review)
    assert "saved with a byte-order mark: save it without one" in m, m
    assert "OSR_USE_NON_DEPRECATED" not in m, m                    # a WKT is read as written
    inline = o.Crs(wkt=ND_FT, source="crs key")
    m = cu.stop_message(cu.unit_problem(inline), "crs key", crs=inline, key=True)
    assert "-s_srs <the crs key's WKT, saved to a file>" in m, m
    assert "saved with a byte-order mark: save it without one" in m, m
    # a key file whose WKT names its own EPSG code (2265) keeps its file and its vertical
    # datum: it is not a bare code
    ids = o.parse_crs(ND_FT_IDS)
    assert ids.epsg == 2265 and ids.wkt, ids.as_dict()
    keyed = o.Crs(epsg=ids.epsg, wkt=ids.wkt, source=path)
    m = cu.stop_message(cu.unit_problem(keyed), path, crs=keyed, key=True, declared=("z",))
    assert "gdalwarp -s_srs {} -t_srs EPSG:26914+5703".format(path) in m, m
    assert "This code has no vertical datum" not in m and "-s_srs EPSG:2265" not in m, m
    assert "keeping NAVD88 in metres, converts them, so do not multiply them" in m, m
    # ESRI codes the stop knows go to gdalwarp as ESRI: (PROJ has no EPSG:102100); 900913 is
    # PROJ's EPSG:900913
    for code, name in ((102100, "ESRI:102100"), (54004, "ESRI:54004"), (102421, "ESRI:102421"),
                       (900913, "EPSG:900913"), (3857, "EPSG:3857")):
        c = o.Crs(epsg=code, source="crs key")
        m = cu.stop_message(cu.unit_problem(c), "crs key", crs=c, key=True)
        assert "-s_srs {} -t_srs EPSG:26914 -novshift -ot".format(name) in m, (code, m)
    # an ArcInfo file the key names: GDAL reads it only beside the DEM, so it is copied there
    arc = o.Crs(wkt=ARC_SP_FT, source=os.path.join("cases", "site.prj"))
    m = cu.stop_message(cu.unit_problem(arc), arc.source, crs=arc, key=True, declared=("z",))
    assert "Copy the file the crs key names there first" in m and "(no -s_srs)" in m, m
    assert "set the key to the system gdalwarp wrote" in m, m
    # GDAL ignores the copy if it has a byte-order mark, and gdalwarp only relabels the grid
    # (14.1.0 review): the mark is named before the copy
    bom = m.find("saved with a byte-order mark (save it without one")
    assert 0 <= bom < m.find("Copy the file the crs key names"), m
    assert "Copy the file" not in cu.stop_message(cu.unit_problem(arc), "run.dem.prj", crs=arc)
    # a local system cannot be reprojected: the key becomes the site system in metres
    site = o.Crs(wkt=LOCAL_FTUS, source=os.path.join("cases", "site.prj"))
    m = cu.stop_message(cu.unit_problem(site), site.source, crs=site, key=True)
    assert "set the key to the site system as it then is, in metres" in m, m
    assert "crs EPSG:26914" not in m and "gdalwarp wrote" not in m, m
    # a Zunits number (units per metre) is named as the unit it is
    zn = o.Crs(wkt=ARC_UTM_M.replace("Zunits        NO", "Zunits        3.2808"))
    m = cu.stop_message(cu.unit_problem(zn), "run.dem.prj", crs=zn, declared=("z",))
    assert "gives the heights in a unit of 0.304804 m (Zunits 3.2808) too" in m, m
    # through `boann run`: a crs key in feet, and a .prj in degrees with heights in metres
    tmp = tempfile.mkdtemp(prefix="boann_crs_units_")
    try:
        par = valley_deck(os.path.join(tmp, "key"), sim_s=600.0,
                          extra=["crs EPSG:2265", "z_units feet", "xy_units feet"])
        try:
            cli.run(par, solver="fv", backend="cpu", quiet=True)
            raise AssertionError("ran")
        except cli.CliError as e:
            m = str(e)
        assert m.startswith("the coordinate system (EPSG:2265)"), m
        assert "-s_srs EPSG:2265 -t_srs EPSG:26914 -novshift -ot" in m and "set the key" in m, m
        assert "Then set z_units metres" in m and "Then set xy_units metres" in m, m
        par = valley_deck(os.path.join(tmp, "geog"), sim_s=600.0, extra=["z_units feet"])
        with open(os.path.join(tmp, "geog", "run.dem.prj"), "w") as f:
            f.write(GEOG_HEIGHT)
        try:
            cli.run(par, solver="fv", backend="cpu", quiet=True)
            raise AssertionError("ran")
        except cli.CliError as e:
            m = str(e)
        assert "degrees" in m and "the route above does not convert them" in m, m
        assert "set the key" not in m and "naming its .prj with -s_srs" in m, m
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_crs_compound_epsg_codes():
    """Boann 14.1.0: the lists (12.5.0's projected codes not in metres and geographic codes,
    13.5.1's Mercator and Plate Carree codes) held no compound code, so a crs key with one
    (EPSG:8707, ND North ft + NAVD88 ft; EPSG:5498, NAD83 + NAVD88) passed and ran in feet or
    degrees. COMPOUND lists the registry's compound codes whose
    horizontal part the lists stop, with their heights' unit and vertical datum."""
    assert len(cu.COMPOUND) == 245
    for code, (h, (name, factor), datum) in cu.COMPOUND.items():
        assert cu.unit_problem(cu._Code(h)), (code, h)          # every horizontal part stops
        assert name in ("metre", "foot", "US survey foot") and datum in ("", "NAVD88", "NGVD29")
    for code, says, height, datum in (
            (8707, "(EPSG:8707, whose horizontal part is EPSG:2265) does not measure in metres",
             ("foot", 0.3048), "NAVD88"),
            (5498, "(EPSG:5498, whose horizontal part is EPSG:4269) is in degrees", ("metre", 1.0),
             "NAVD88"),
            (7406, "(EPSG:7406, whose horizontal part is EPSG:4267) is in degrees",
             ("US survey foot", 0.3048006096012192), "NGVD29"),
            (6871, "(EPSG:6871, whose horizontal part is EPSG:3857) is a Mercator projection",
             ("metre", 1.0), "")):
        c = o.Crs(epsg=code, source="crs key")
        assert says in cu.unit_problem(c), (code, cu.unit_problem(c))
        assert cu.height_unit(c) == height and cu._datum(c) == datum, code
    # a compound code in metres (KKJ / Finland Uniform Coordinate System + N60 height) runs
    assert cu.unit_problem(o.Crs(epsg=3901)) == "" and cu.height_unit(o.Crs(epsg=3901)) is None
    # metres across and heights in feet: none in the registry yet, so a made-up code
    cu.COMPOUND[99999] = (26914, ("US survey foot", 0.3048006096012192), "NAVD88")
    try:
        p = cu.unit_problem(o.Crs(epsg=99999))
        assert p.startswith("the vertical part of the coordinate system (EPSG:99999) measures "
                            "heights in US survey foot"), p
    finally:
        del cu.COMPOUND[99999]
    # the key keeps the compound's datum: no 2D target, and the reprojection converts the heights
    c = o.Crs(epsg=8707, source="crs key")
    m = cu.stop_message(cu.unit_problem(c), "crs key", crs=c, key=True, declared=("z", "xy"))
    assert ("gdalwarp --config OSR_USE_NON_DEPRECATED NO -s_srs EPSG:8707 -t_srs "
            "EPSG:26914+5703") in m, m
    assert "This code has no vertical datum" not in m and "multiply them once" not in m, m
    assert ("heights in a unit of 0.3048 m (foot) too: the reprojection above, keeping NAVD88 in "
            "metres, converts them, so do not multiply them as well") in m, m
    assert "is not in metres either" in m and "set the key to the system gdalwarp wrote" in m, m
    # against GDAL's registry, for each code it has (PROJ before 9.8 has fewer); checked with
    # GDAL 3.8 (PROJ 9.4, EPSG v11.004)
    try:
        from osgeo import gdal, osr
    except ImportError:
        return
    if int(gdal.VersionInfo()) < 3080000:
        return

    def kind(problem):
        return [k for k in ("degrees", "does not measure in metres", "Mercator", "Plate Carree")
                if k in problem]

    checked = 0
    was = gdal.GetConfigOption("OSR_USE_NON_DEPRECATED")
    gdal.SetConfigOption("OSR_USE_NON_DEPRECATED", "NO")    # the code itself, not its successor
    gdal.PushErrorHandler("CPLQuietErrorHandler")             # codes GDAL's registry lacks
    try:
        found = []
        for code in sorted(cu.COMPOUND):
            s = osr.SpatialReference()
            try:
                if s.ImportFromEPSG(code) == 0:
                    found.append((code, s))
            except RuntimeError:
                pass
    finally:
        gdal.PopErrorHandler()
        gdal.SetConfigOption("OSR_USE_NON_DEPRECATED", was)
    for code, s in found:
        h, (name, factor), datum = cu.COMPOUND[code]
        assert s.IsCompound(), code
        # the horizontal part's code: an older registry gives ETRS89's compounds the old
        # ETRS89, 4258 (EPSG v12 gave them 10875: EPSG:5942, 6144, 9883, 20001), of one kind
        hk = int(s.GetAuthorityCode("COMPD_CS|PROJCS") or s.GetAuthorityCode("COMPD_CS|GEOGCS"))
        assert hk == h or (h, hk) == (10875, 4258), (code, h, hk)
        assert kind(cu.unit_problem(cu._Code(hk))) == kind(cu.unit_problem(cu._Code(h))), code
        assert abs(s.GetTargetLinearUnits("COMPD_CS|VERT_CS") - factor) < 1e-9, code
        # the table records a datum only where its registry named one. A newer registry may name
        # NAVD88/NGVD29 in the vertical system of a code the table left blank -- e.g. EPSG:10920,
        # absent from PROJ 9.4 -- which is added detail, not a defect: _datum reads the live WKT,
        # so a raster carrying that WKT still gets the datum. A blank table entry the registry
        # fills is allowed; a table entry the registry does not confirm (an over-claim) is not.
        got = cu.vertical_datum(s.ExportToWkt())                            # NAVD88, NGVD29
        assert got == datum or (datum == "" and got in ("NAVD88", "NGVD29")), (code, datum, got)
        checked += 1
    # PROJ 9.4 (EPSG v11.004) has 222 of them, PROJ 8.2 (v10.041) 199
    assert checked > (200 if osr.GetPROJVersionMajor() >= 9 else 150), checked


def test_boann_crs_stop_routes_convert_declared_feet_heights_once():
    """Boann 14.1.0 review, with GDAL: a deck declaring feet whose heights are in feet, on a .prj
    in degrees or feet across with heights in metres (EPSG:4269+5703, 2265+5703), or in metres
    across with heights in US survey feet (26914+6360). Doing what the stops say (the route's
    gdalwarp, multiplying when the note says so, then the declaration) ends with the heights in
    metres: once converted, not twice, not left in feet."""
    try:
        from osgeo import gdal, osr
    except ImportError:
        raise Skip("needs GDAL")
    if int(gdal.VersionInfo()) < 3080000:
        raise Skip("the routes were followed with GDAL 3.8 or later")
    import numpy as np
    from boann.hydro import deckio
    tmp = tempfile.mkdtemp(prefix="boann_crs_units_")

    def opts(**kw):
        return dict(kw, format="AAIGrid", outputType=gdal.GDT_Float32)

    def read(path):
        ds = gdal.Open(path)
        a = ds.GetRasterBand(1).ReadAsArray().astype(float)
        return a, ds.GetGeoTransform(), ds.RasterXSize, ds.RasterYSize

    def setpar(par, key, value):
        with open(par) as f:
            lines = [ln for ln in f.read().splitlines() if not ln.lower().startswith(key + " ")]
        with open(par, "w") as f:
            f.write("\n".join(lines + ["{} {}".format(key, value)]) + "\n")

    def stop(par):
        try:
            cli.run(par, solver="fv", backend="cpu", quiet=True)
        except cli.CliError as e:
            return str(e)
        raise AssertionError("ran: {}".format(par))

    try:
        for code, tr in (("EPSG:4269+5703", 0.0002), ("EPSG:2265+5703", 60.0),
                         ("EPSG:26914+6360", 20.0)):
            d = os.path.join(tmp, code.replace(":", "").replace("+", "_"))
            par = valley_deck(d, sim_s=600.0, extra=["z_units feet"], hole=False, pond=False,
                              nfile=False, gauge=False, free="")
            dem = os.path.join(d, "run.dem.asc")
            truth = os.path.join(d, "truth.asc")
            shutil.copy(dem, truth)
            # the case as it came: in the .prj's horizontal system, heights in feet
            src = gdal.Warp("", truth, format="MEM", srcSRS="EPSG:26914",
                            dstSRS=code.split("+")[0], xRes=tr, yRes=tr, dstNodata=-9999,
                            outputType=gdal.GDT_Float32)
            b = src.GetRasterBand(1)
            a = b.ReadAsArray()
            ft = 0.3048006096012192 if code.endswith("6360") else 0.3048
            b.WriteArray(np.where(a == -9999, a, a / ft).astype(np.float32))
            gdal.Translate(dem, src, **opts())
            src = None
            s = osr.SpatialReference()
            s.SetFromUserInput(code)
            with open(os.path.join(d, "run.dem.prj"), "w") as f:
                f.write(s.ExportToWkt(["FORMAT=WKT1_ESRI"]))
            first = stop(par)
            assert "The deck also declares z_units feet" in first, (code, first)
            # the route's gdalwarp, keeping NAVD88 in metres
            out = os.path.join(d, "w.asc")
            gdal.Warp(out, dem, srcSRS=os.path.join(d, "run.dem.prj"),
                      dstSRS="EPSG:26914+5703", xRes=10, yRes=10, dstNodata=-9999, **opts())
            shutil.copy(out, dem)
            shutil.copy(os.path.join(d, "w.prj"), os.path.join(d, "run.dem.prj"))
            if "multiply them once" in first:
                ds = gdal.Open(dem)
                a = ds.GetRasterBand(1).ReadAsArray()
                mem = gdal.Translate("", ds, format="MEM")
                ds = None
                mem.GetRasterBand(1).WriteArray(np.where(a == -9999, a, a * 0.3048))
                gdal.Translate(dem, mem, **opts())
                mem = None
                shutil.copy(os.path.join(d, "w.prj"), os.path.join(d, "run.dem.prj"))
            second = stop(par)
            assert second.startswith("the deck's z_units 'feet' is feet"), (code, second)
            setpar(par, "z_units", "metres")
            c = o.case_crs(deckio.read_par(par), d)
            assert cu.unit_problem(c) == "", (code, c.wkt)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")         # xy_units is not declared
                assert deckio.resolve_units(deckio.read_par(par))[0] == "metres (declared)"
            # the heights against the truth, on the final grid
            a, gt, nx, ny = read(dem)
            t = gdal.Warp("", truth, format="MEM", srcSRS="EPSG:26914", dstSRS="EPSG:26914",
                          outputBounds=(gt[0], gt[3] + ny * gt[5], gt[0] + nx * gt[1], gt[3]),
                          width=nx, height=ny, resampleAlg="bilinear",
                          dstNodata=-9999).ReadAsArray().astype(float)
            ok = (a != -9999) & (t != -9999) & (t > 0)
            assert ok.sum() > 100, (code, ok.sum())
            ratio = float(np.median(a[ok] / t[ok]))
            assert abs(ratio - 1.0) < 0.002, (code, ratio, first)
        # a crs key naming an ArcInfo .prj (State Plane, Units FEET, Zunits NO), none beside the
        # DEM: gdalwarp cannot read it through -s_srs, and without a .prj beside the DEM it only
        # relabels the grid, so the stop has the file copied there first
        d = os.path.join(tmp, "arcinfo_key")
        par = valley_deck(d, sim_s=600.0, extra=["z_units feet", "xy_units feet", "crs site.prj"],
                          hole=False, pond=False, nfile=False, gauge=False, free="")
        dem = os.path.join(d, "run.dem.asc")
        truth = os.path.join(d, "truth.asc")
        shutil.copy(dem, truth)
        src = gdal.Warp("", truth, format="MEM", srcSRS="EPSG:26914", dstSRS="EPSG:2265",
                        xRes=60.0, yRes=60.0, dstNodata=-9999, outputType=gdal.GDT_Float32)
        b = src.GetRasterBand(1)
        a = b.ReadAsArray()
        b.WriteArray(np.where(a == -9999, a, a / 0.3048006096012192).astype(np.float32))
        gdal.Translate(dem, src, **opts())
        src = None
        if os.path.exists(os.path.join(d, "run.dem.prj")):
            os.remove(os.path.join(d, "run.dem.prj"))
        with open(os.path.join(d, "site.prj"), "w") as f:
            f.write(ARC_SP_FT)
        first = stop(par)
        assert "Copy the file the crs key names there first" in first, first
        assert "multiply them once" in first and "gdalwarp wrote (for example crs EPSG:26914)" in first
        shutil.copy(os.path.join(d, "site.prj"), os.path.join(d, "run.dem.prj"))
        out = os.path.join(d, "w.asc")
        gdal.Warp(out, dem, dstSRS="EPSG:26914", xRes=10, yRes=10, dstNodata=-9999, **opts())
        shutil.copy(out, dem)
        shutil.copy(os.path.join(d, "w.prj"), os.path.join(d, "run.dem.prj"))
        ds = gdal.Open(dem)
        a = ds.GetRasterBand(1).ReadAsArray()
        mem = gdal.Translate("", ds, format="MEM")
        ds = None
        mem.GetRasterBand(1).WriteArray(np.where(a == -9999, a, a * 0.3048))
        gdal.Translate(dem, mem, **opts())
        mem = None
        shutil.copy(os.path.join(d, "w.prj"), os.path.join(d, "run.dem.prj"))
        setpar(par, "crs", "EPSG:26914")
        assert stop(par).startswith("the deck's "), "the declaration is left"
        setpar(par, "z_units", "metres")
        setpar(par, "xy_units", "metres")
        c = o.case_crs(deckio.read_par(par), d)
        assert cu.unit_problem(c) == "" and c.epsg == 26914, c.as_dict()
        assert deckio.resolve_units(deckio.read_par(par)) == ("metres (declared)",) * 2
        a, gt, nx, ny = read(dem)
        t = gdal.Warp("", truth, format="MEM", srcSRS="EPSG:26914", dstSRS="EPSG:26914",
                      outputBounds=(gt[0], gt[3] + ny * gt[5], gt[0] + nx * gt[1], gt[3]),
                      width=nx, height=ny, resampleAlg="bilinear",
                      dstNodata=-9999).ReadAsArray().astype(float)
        ok = (a != -9999) & (t != -9999) & (t > 0)
        assert ok.sum() > 100, ("the grid is not where the truth is", gt, ok.sum())
        ratio = float(np.median(a[ok] / t[ok]))
        assert abs(ratio - 1.0) < 0.002, ("arcinfo key", ratio, first)
        # a crs key of EPSG:8707 (ND North ft + NAVD88 ft), no .prj: the gdalwarp command the stop
        # gives is run as it is written
        import re
        d = os.path.join(tmp, "compound_key")
        par = valley_deck(d, sim_s=600.0, extra=["z_units feet", "xy_units feet", "crs EPSG:8707"],
                          hole=False, pond=False, nfile=False, gauge=False, free="")
        dem = os.path.join(d, "run.dem.asc")
        truth = os.path.join(d, "truth.asc")
        shutil.copy(dem, truth)
        src = gdal.Warp("", truth, format="MEM", srcSRS="EPSG:26914", dstSRS="EPSG:2265",
                        xRes=60.0, yRes=60.0, dstNodata=-9999, outputType=gdal.GDT_Float32)
        b = src.GetRasterBand(1)
        a = b.ReadAsArray()
        b.WriteArray(np.where(a == -9999, a, a / 0.3048).astype(np.float32))
        gdal.Translate(dem, src, **opts())
        src = None
        if os.path.exists(os.path.join(d, "run.dem.prj")):
            os.remove(os.path.join(d, "run.dem.prj"))
        first = stop(par)
        cmd = re.search(r"gdalwarp --config (\S+) (\S+) -s_srs (\S+) -t_srs (\S+) -ot Float32 "
                        r"-tr 10 10", first)
        assert cmd and cmd.groups() == ("OSR_USE_NON_DEPRECATED", "NO", "EPSG:8707",
                                        "EPSG:26914+5703"), first
        assert "do not multiply them as well" in first and "multiply them once" not in first
        out = os.path.join(d, "w.asc")
        with gdal.config_option(cmd.group(1), cmd.group(2)):
            gdal.Warp(out, dem, srcSRS=cmd.group(3), dstSRS=cmd.group(4), xRes=10, yRes=10,
                      dstNodata=-9999, **opts())
        shutil.copy(out, dem)
        shutil.copy(os.path.join(d, "w.prj"), os.path.join(d, "run.dem.prj"))
        setpar(par, "crs", "EPSG:26914")               # the system gdalwarp wrote
        assert stop(par).startswith("the deck's "), "the declaration is left"
        setpar(par, "z_units", "metres")
        setpar(par, "xy_units", "metres")
        c = o.case_crs(deckio.read_par(par), d)
        assert cu.unit_problem(c) == "" and c.epsg == 26914, c.as_dict()
        assert deckio.resolve_units(deckio.read_par(par)) == ("metres (declared)",) * 2
        a, gt, nx, ny = read(dem)
        t = gdal.Warp("", truth, format="MEM", srcSRS="EPSG:26914", dstSRS="EPSG:26914",
                      outputBounds=(gt[0], gt[3] + ny * gt[5], gt[0] + nx * gt[1], gt[3]),
                      width=nx, height=ny, resampleAlg="bilinear",
                      dstNodata=-9999).ReadAsArray().astype(float)
        ok = (a != -9999) & (t != -9999) & (t > 0)
        assert ok.sum() > 100, ("the grid is not where the truth is", gt, ok.sum())
        ratio = float(np.median(a[ok] / t[ok]))
        assert abs(ratio - 1.0) < 0.002, ("EPSG:8707 key", ratio, first)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_crs_key_codes_reach_gdal_as_the_stop_names_them():
    """Boann 14.1.0 review, with GDAL 3.8: a bare code in a crs key is named for gdalwarp with
    --config OSR_USE_NON_DEPRECATED NO, as GDAL reads a deprecated code as its replacement by
    default (EPSG:6871, Pseudo-Mercator + EGM2008, as World Mercator: the grid lands 21 km
    north at 47.5 N; EPSG:7408, Amersfoort degrees + NAP, as RD New metres; 86 of the 2D codes
    of the lists with PROJ 9.4), and a code of a horizontal system with -novshift (GDAL moves
    the heights of EPSG:4957, NAD83(HARN) 3D, by 0.8 m without it)."""
    try:
        from osgeo import gdal, osr
    except ImportError:
        raise Skip("needs GDAL")
    if int(gdal.VersionInfo()) < 3080000:
        raise Skip("the routes were followed with GDAL 3.8 or later")
    import re
    import numpy as np
    pat = re.compile(r"gdalwarp ((?:--config \S+ \S+ )*)-s_srs (\S+) -t_srs (\S+)( -novshift)? "
                     r"-ot Float32 -tr 10 10")

    def command(code):
        c = o.Crs(epsg=code, source="crs key")
        m = cu.stop_message(cu.unit_problem(c), "crs key", crs=c, key=True, declared=("z",))
        g = pat.search(m)
        assert g, (code, m)
        w = g.group(1).split()
        cfg = dict((w[i + 1], w[i + 2]) for i in range(0, len(w), 3))
        return cfg, g.group(2), g.group(3), bool(g.group(4))

    def code_of(srs, cfg=None):
        with gdal.config_options(cfg or {}):
            s = osr.SpatialReference()
            if s.SetFromUserInput(srs) != 0:            # GDAL's exceptions are left off
                raise RuntimeError(srs)
        return s.GetAuthorityCode(None)

    def grid(path, srs, x0, y0, dx):
        s = osr.SpatialReference()
        s.SetFromUserInput(srs)
        d = gdal.GetDriverByName("GTiff").Create(path, 20, 20, 1, gdal.GDT_Float32)
        d.SetGeoTransform((x0, dx, 0, y0, 0, -dx))
        d.SetProjection(s.ExportToWkt())
        d.GetRasterBand(1).WriteArray(np.full((20, 20), 1000.0, np.float32))
        d = None

    def warp(src, cfg, srs, dst, novshift):
        with gdal.config_options(cfg):
            ds = gdal.Warp("", src, format="MEM", srcSRS=srs, dstSRS=dst, xRes=10, yRes=10,
                           outputType=gdal.GDT_Float32,
                           options=["-novshift"] if novshift else [])
        return ds.GetGeoTransform(), ds.GetRasterBand(1).ReadAsArray()

    tmp = tempfile.mkdtemp(prefix="boann_crs_units_")
    gdal.PushErrorHandler("CPLQuietErrorHandler")      # GDAL warns of each deprecated code
    try:
        for code, default in ((6871, "6893"), (7408, "7415")):
            cfg, srs, dst, novshift = command(code)
            assert cfg == {"OSR_USE_NON_DEPRECATED": "NO"} and srs == "EPSG:{}".format(code)
            assert code_of(srs, cfg) == str(code) and code_of(srs) == default, code
        # a Pseudo-Mercator grid (the horizontal part of EPSG:6871) lands where EPSG:3857 puts it
        # (its other datum, EGM2008: -t_srs EPSG:26914 -novshift)
        pm = os.path.join(tmp, "pm.tif")
        grid(pm, "EPSG:3857", -10909310.0, 6024072.0, 10.0)
        cfg, srs, _dst, _nv = command(6871)
        got, _ = warp(pm, cfg, srs, "EPSG:26914", True)
        want, _ = warp(pm, {}, "EPSG:3857", "EPSG:26914", True)
        assert abs(got[0] - want[0]) < 1.0 and abs(got[3] - want[3]) < 1.0, (got, want)
        shifted, _ = warp(pm, {}, srs, "EPSG:26914", True)         # GDAL's default
        assert abs(shifted[3] - want[3]) > 10000.0, (shifted, want)
        # a 3D geographic code: -novshift keeps the heights
        cfg, srs, dst, novshift = command(4957)
        assert (srs, dst, novshift) == ("EPSG:4957", "EPSG:26914", True), (srs, dst, novshift)
        g3 = os.path.join(tmp, "g3.tif")
        grid(g3, "EPSG:4957", -100.01, 47.01, 0.0005)
        _, a = warp(g3, cfg, srs, dst, novshift)
        assert abs(float(np.median(a[a > 0])) - 1000.0) < 1e-3, float(np.median(a[a > 0]))
        _, a = warp(g3, cfg, srs, dst, False)             # GDAL's default, no -novshift
        d = abs(float(np.median(a[a > 0])) - 1000.0)
        # PROJ 9.4 applies an unwanted vertical change here that the -novshift above prevents; a
        # newer PROJ may leave a 3D-geographic -> 2D-projected warp untouched (default == the
        # -novshift result). Either way the -novshift warp above kept the declared heights, which
        # is what the stop relies on. A partial shift (neither kept nor fully moved) would be the
        # surprise worth catching.
        assert d > 0.1 or d < 1e-3, float(np.median(a[a > 0]))
        # every 2D code of the lists GDAL swaps by default reaches it as itself with the stop's
        # --config
        swapped = 0
        for lo, hi in cu.NOT_METRE + cu.GEOGRAPHIC:
            for code in range(lo, min(hi, 36999) + 1):
                try:
                    if code_of("EPSG:{}".format(code)) == str(code):
                        continue
                except RuntimeError:
                    continue                            # a code GDAL's registry lacks
                cfg, srs, _dst, _nv = command(code)
                assert code_of(srs, cfg) == str(code), (code, srs, cfg)
                swapped += 1
        assert swapped > (50 if osr.GetPROJVersionMajor() >= 9 else 0), swapped
    finally:
        gdal.PopErrorHandler()
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_crs_esri_codes():
    """Boann 14.1.0 review (a gap from 12.5.0): a bare ESRI code. ArcGIS shows ND North ft as
    102720; `crs 102720` passed (the lists held EPSG codes only), ran in feet and failed writing
    its first GeoTIFF (a GeoKey is a SHORT). The lists hold ESRI's projected codes not in metres
    and its geographic codes from 37000 up, the stop names them ESRI:, and an ESRI code in metres
    (102003) runs, its GeoTIFFs written with a user-defined GeoKey that names it. With GDAL, the
    ESRI codes of the lists GDAL has are in feet (or another unit) or in degrees there."""
    import numpy as np
    for value in ("102720", "EPSG:102720"):
        c = o.parse_crs(value)
        assert c.label() == "ESRI:102720", c.label()
        p = cu.unit_problem(c)
        assert p.startswith("the coordinate system (ESRI:102720) does not measure in metres"), p
        m = cu.stop_message(p, "crs key", crs=c, key=True)
        assert "-s_srs ESRI:102720 -t_srs EPSG:26914 -novshift" in m, m
    for code in (104145, 104199, 37001):          # NAD83(2011), WGS 84 auxiliary sphere, WGS 66
        p = cu.unit_problem(o.Crs(epsg=code))
        assert p == "the coordinate system (ESRI:{}) is in degrees of longitude and latitude".format(
            code), p
    metre = o.parse_crs("102003")                  # USA Contiguous Albers Equal Area, metres
    assert cu.unit_problem(metre) == "" and metre.label() == "ESRI:102003"
    keys, cit = o._geokeys(metre)
    assert all(0 <= k <= 65535 for k in keys) and 32767 in keys and cit == "ESRI:102003|", keys
    assert o._geokeys(o.Crs(epsg=26914))[0][-1] == 26914          # an EPSG code is kept
    tmp = tempfile.mkdtemp(prefix="boann_crs_units_")
    try:
        tif = os.path.join(tmp, "a.tif")
        o.write_geotiff(tif, np.ones((3, 3)), 0.0, 0.0, 10.0, crs=metre)     # struct.error before
        # the GeoJSON and NetCDF files name the code's own authority: OGR read a GeoJSON naming
        # EPSG:102003, which PROJ does not have, as WGS 84 with no error
        gj = os.path.join(tmp, "a.geojson")
        o.write_geojson(gj, [({"band": 1}, [[[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0),
                                               (0.0, 0.0)]]])], crs=metre)
        with open(gj) as f:
            assert json.load(f)["crs"]["properties"]["name"] == "urn:ogc:def:crs:ESRI::102003"
        nc_path = os.path.join(tmp, "a.nc")
        nc = o.NetcdfFrames(nc_path, 3, 3, 0.0, 0.0, 10.0, metre,
                            frame_vars=[("depth", "m", "water depth", None)])
        nc.add(0.0, {"depth": np.ones((3, 3))})
        nc.close()
        with open(nc_path, "rb") as f:
            raw = f.read()
        assert b"ESRI:102003" in raw and b"EPSG:102003" not in raw
        # a GeoKey holds only an EPSG code below 32767, so run.json warns that GDAL reads the
        # GeoTIFFs as a local system and says how to assign the system (an ESRI code, a WKT
        # with no EPSG code); not when no GeoTIFF is written, nor for an EPSG code
        w = o.manifest_warnings({}, 0.0, metre, tif=True)
        assert len(w) == 1 and "the GeoTIFFs name ESRI:102003 in a user-defined GeoKey" in w[0] \
            and "gdal_edit.py -a_srs ESRI:102003 <the .tif>" in w[0] and "GeoJSON" not in w[0], w
        w = o.manifest_warnings({}, 0.0, metre, tif=True, geojson=True)
        assert len(w) == 1 and w[0].endswith("; the GeoJSON files name it"), w
        wkt_only = o.parse_crs(UTM_M)                  # a WKT with no authority
        assert wkt_only.epsg is None, wkt_only.epsg
        w = o.manifest_warnings({}, 0.0, wkt_only, tif=True)
        assert len(w) == 1 and "a WKT with no EPSG code a GeoKey holds" in w[0] \
            and "gdal_edit.py -a_srs <the .prj> <the .tif>" in w[0], w
        assert o.manifest_warnings({}, 0.0, metre, tif=False) == []
        assert o.manifest_warnings({}, 0.0, o.parse_crs("EPSG:26914"), tif=True) == []
        _stops(valley_deck(os.path.join(tmp, "esri"), sim_s=600.0, extra=["crs 102720"]),
               "(ESRI:102720) does not measure in metres", "-s_srs ESRI:102720")
        try:
            from osgeo import gdal, osr
        except ImportError:
            return
        if int(gdal.VersionInfo()) >= 3080000:         # as the README and warning say it
            sr = gdal.Open(tif).GetSpatialRef()
            # GDAL reads the user-defined key as a local system with that name, no georeference
            assert sr.GetName() == "ESRI:102003" and sr.IsLocal() and not sr.IsProjected()
            ds = gdal.Open(tif, gdal.GA_Update)         # the warning's gdal_edit.py -a_srs
            a_srs = osr.SpatialReference()
            a_srs.SetFromUserInput("ESRI:102003")
            ds.SetSpatialRef(a_srs)
            ds = None
            sr = gdal.Open(tif).GetSpatialRef()
            assert sr.IsProjected() and "Albers" in sr.GetName(), sr.ExportToWkt()
        nm = gg = 0
        gdal.PushErrorHandler("CPLQuietErrorHandler")
        try:
            for ranges, geographic in ((cu._ranges(cu._ESRI_NOT_METRE_TEXT), False),
                                       (cu._ranges(cu._ESRI_GEOGRAPHIC_TEXT), True)):
                for lo, hi in ranges:
                    for code in range(lo, hi + 1):
                        s = osr.SpatialReference()
                        try:
                            if s.SetFromUserInput("ESRI:{}".format(code)) != 0:
                                continue                # newer than GDAL's registry
                        except RuntimeError:
                            continue
                        if geographic:
                            assert s.IsGeographic(), code
                            gg += 1
                        else:
                            assert s.IsProjected() and abs(s.GetLinearUnits() - 1.0) > 1e-4, code
                            nm += 1
        finally:
            gdal.PopErrorHandler()
        assert nm > 600 and gg > 300, (nm, gg)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_crs_esri_codes_below_37000_and_the_esri_key():
    """Boann 14.1.0 review round 4: below 37000 an ArcGIS WKID is the EPSG code of the same
    system, but 34 codes there PROJ has only as ESRI's (ESRI_BELOW), among them NAD27 Michigan,
    Hawaii, Puerto Rico and St Croix in feet: `crs 26788` ran in feet, its GeoTIFFs naming an
    EPSG code PROJ does not have. They stop now and are named ESRI:, and a metre one is written
    with a user-defined GeoKey; ESRI:4305 is geographic; 4812 stays EPSG's (EPSG:4812 is another
    system than ESRI:4812). The key takes `ESRI:102003`, the form Boann names a code in, and
    refuses `ESRI:` on a code below 37000 that EPSG has. With GDAL, each of ESRI_BELOW is a
    system as ESRI's and none as EPSG's."""
    for code in (26761, 26765, 26788, 26789, 26790, 32059, 32060):
        c = o.parse_crs(str(code))
        assert c.authority == "ESRI" and c.label() == "ESRI:{}".format(code), c.label()
        p = cu.unit_problem(c)
        assert p.startswith("the coordinate system (ESRI:{}) does not measure in metres".format(
            code)), p
        m = cu.stop_message(p, "crs key", crs=c, key=True)
        assert "-s_srs ESRI:{} -t_srs EPSG:26914 -novshift".format(code) in m, m
    p = cu.unit_problem(o.parse_crs("4305"))
    assert p == "the coordinate system (ESRI:4305) is in degrees of longitude and latitude", p
    for code in (31491, 2181, 24721):                # ESRI's only, in metres
        c = o.Crs(epsg=code)
        assert c.authority == "ESRI" and cu.unit_problem(c) == "", code
        keys, cit = o._geokeys(c)
        assert 32767 in keys and code not in keys and cit == "ESRI:{}|".format(code), keys
    c = o.parse_crs("4812")
    assert c.label() == "EPSG:4812" and cu.unit_problem(c) == "" and c.in_geokey
    for value in ("ESRI:102003", "esri: 102003", " ESRI:102003 "):
        c = o.parse_crs(value)
        assert c.epsg == 102003 and c.label() == "ESRI:102003" and c.source == "crs key", value
    assert cu.unit_problem(o.parse_crs("ESRI:102720")).startswith(
        "the coordinate system (ESRI:102720) does not measure in metres")
    assert o.parse_crs("ESRI:26788").label() == "ESRI:26788"
    for value, says in (
            ("ESRI:26914", "below 37000 Boann reads a code as EPSG's"),
            ("esri:26914", "give crs EPSG:26914 if that is the system"),
            # ESRI:4812 (Voirol 1960 Paris, grads) is not EPSG:4812 (a Gauss-Kruger zone in metres)
            ("ESRI:4812", "ESRI:4812 (GCS_Voirol_Unifie_1960_Paris, in grads) is another system "
                          "than EPSG:4812"),
            ("ESRI:900913", "ESRI has no code from 900000 up")):
        try:
            o.parse_crs(value)
        except ValueError as e:
            assert says in str(e), (value, str(e))
            assert value == "ESRI:4812" or "EPSG:4812" not in str(e), str(e)
            assert value not in ("ESRI:4812", "ESRI:900913") or "give crs EPSG" not in str(e), \
                str(e)
        else:
            raise AssertionError("read: " + value)
    assert set(cu.ESRI_NOT_EPSG) == {4812} and not any(
        a <= c <= b for c in cu.ESRI_NOT_EPSG for a, b in cu.ESRI_BELOW)
    tmp = tempfile.mkdtemp(prefix="boann_crs_units_")
    try:
        # boann ensemble keeps a code as it is in each member's deck (it took ESRI:102003 for a
        # file name beside the case)
        from boann.hydro import ensemble
        from boann.hydro.deckio import read_par
        for value, label in (("ESRI:102003", "ESRI:102003"), ("esri: 31917", "ESRI:31917"),
                             ("102003", "ESRI:102003"), ("EPSG:26914", "EPSG:26914")):
            case = valley_deck(os.path.join(tmp, "ens", value.replace(":", "_").replace(" ", "")),
                               sim_s=600.0, extra=["crs " + value])
            member = ensemble.write_member(case, {"name": "a"},
                                           os.path.join(os.path.dirname(case), "member"))
            par = read_par(member)
            assert par["crs"] == value.strip(), (value, par["crs"])
            assert o.parse_crs(par["crs"], os.path.dirname(member)).label() == label, value
        _stops(valley_deck(os.path.join(tmp, "michigan"), sim_s=600.0, extra=["crs 26788"]),
               "(ESRI:26788) does not measure in metres", "-s_srs ESRI:26788")
        _stops(valley_deck(os.path.join(tmp, "esri_key"), sim_s=600.0,
                           extra=["crs ESRI:102720"]),
               "(ESRI:102720) does not measure in metres", "-s_srs ESRI:102720")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    try:
        from osgeo import gdal, osr
    except ImportError:
        return
    # the registry's ESRI codes below 37000 are ESRI_BELOW and ESRI_NOT_EPSG in PROJ 9.4 to 9.8.1
    # (PROJ 8.2 to 9.3 list more, ESRI:20002 and 20003 among them, which EPSG 9.2 also has for
    # other systems; a later registry may add one, which the lists would then need)
    below = {int(i.code) for i in osr.GetCRSInfoListFromDatabase("ESRI")
             if i.code.isdigit() and int(i.code) < 37000}
    listed = {c for a, b in cu.ESRI_BELOW for c in range(a, b + 1)} | set(cu.ESRI_NOT_EPSG)
    if (9, 4) <= (osr.GetPROJVersionMajor(), osr.GetPROJVersionMinor()) <= (9, 8):
        assert below <= listed, sorted(below - listed)
    gdal.PushErrorHandler("CPLQuietErrorHandler")
    try:
        for code in cu.ESRI_NOT_EPSG:                # EPSG has the number, for another system
            e, r = osr.SpatialReference(), osr.SpatialReference()
            if e.SetFromUserInput("EPSG:{}".format(code)) == 0 and \
                    r.SetFromUserInput("ESRI:{}".format(code)) == 0:
                assert e.IsGeographic() != r.IsGeographic(), code
        for lo, hi in cu.ESRI_BELOW:
            for code in range(lo, hi + 1):
                s = osr.SpatialReference()
                try:
                    ok = s.SetFromUserInput("EPSG:{}".format(code)) == 0
                except RuntimeError:
                    ok = False
                assert not ok, ("EPSG has", code)
                s = osr.SpatialReference()
                assert s.SetFromUserInput("ESRI:{}".format(code)) == 0, ("ESRI lacks", code)
                if cu.epsg_geographic(code):
                    assert s.IsGeographic(), code
                elif cu.epsg_not_metre(code):
                    assert s.IsProjected() and abs(s.GetLinearUnits() - 1.0) > 1e-4, code
                else:
                    assert s.IsProjected() and abs(s.GetLinearUnits() - 1.0) < 1e-9, code
    finally:
        gdal.PopErrorHandler()


def test_boann_crs_esri_metre_case_runs_and_run_json_warns():
    """Boann 14.1.0 review rounds 4-5, a real run (CPU build): a case on an ESRI code in metres
    (ESRI:31491, below 37000; ESRI:102003 written with its prefix) runs, and run.json warns that
    GDAL reads its GeoTIFFs as a local system and how to assign the system, naming the GeoJSON
    files only when they are written; no warning when no GeoTIFF is written, nor on an EPSG
    code."""
    _need_cpu_build()
    tmp = tempfile.mkdtemp(prefix="boann_crs_units_")
    try:
        for name, crs, products, says in (
                ("tif", "31491", "tif", "the GeoTIFFs name ESRI:31491"),
                ("tifgj", "ESRI:102003", "tif,geojson", "the GeoTIFFs name ESRI:102003"),
                ("csv", "31491", "csv", None),
                ("epsg", "EPSG:26914", "tif", None)):
            case = valley_deck(os.path.join(tmp, name), sim_s=600.0,
                               extra=["crs " + crs, "z_units metres", "xy_units metres"])
            st = cli.run(case, solver="fv", backend="cpu", quiet=True, products=products)
            with open(st["run_json"]) as f:
                warnings = json.load(f)["warnings"]
            geo = [w for w in warnings if "user-defined GeoKey" in w]
            if says is None:
                assert not geo, (name, warnings)
                continue
            assert len(geo) == 1 and geo[0].startswith(says), (name, warnings)
            assert ("GeoJSON" in geo[0]) == ("geojson" in products), (name, geo)
            assert any(f.endswith(".tif") for f in os.listdir(os.path.dirname(st["run_json"])))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_boann_crs_wkt_route_keeps_a_3d_geographic_systems_heights():
    """Boann 14.1.0 review round 4, with GDAL: a 3D geographic system (EPSG:4957, NAD83(HARN) 3D)
    given as a crs key file, in the ESRI form ArcGIS writes or as WKT2, stops for degrees, and
    its route said "with no vertical CRS -t_srs EPSG:26914" with no -novshift: GDAL then moved
    the heights to the target's datum while the note said the route does not convert them. The
    .prj and key-file routes give -novshift for a system with no vertical CRS too, and following
    it keeps the heights."""
    try:
        from osgeo import gdal, osr
    except ImportError:
        raise Skip("needs GDAL")
    if int(gdal.VersionInfo()) < 3080000:
        raise Skip("the routes were followed with GDAL 3.8 or later")
    import numpy as np
    g3d = osr.SpatialReference()
    g3d.ImportFromEPSG(4957)
    esri = g3d.Clone()
    esri.MorphToESRI()
    tmp = tempfile.mkdtemp(prefix="boann_crs_units_")
    try:
        for name, wkt in (("esri", esri.ExportToWkt()),
                          ("wkt2", g3d.ExportToWkt(["FORMAT=WKT2_2019"]))):
            key = os.path.join(tmp, name + ".prj")
            with open(key, "w") as f:
                f.write(wkt)
            c = o.parse_crs(key)
            p = cu.unit_problem(c)
            assert "degrees of longitude and latitude" in p, (name, p)
            for k in (True, False):                   # the key file, or a .prj beside the DEM
                m = cu.stop_message(p, key, crs=c, key=k, declared=("z",))
                assert "For any other vertical CRS, or none, use -t_srs EPSG:26914 -novshift" \
                    in m, (name, m)
                assert "with no vertical CRS -t_srs EPSG:26914;" not in m, (name, m)
                assert "the route above does not convert them" in m, (name, m)
            src = gdal.GetDriverByName("MEM").Create("", 20, 20, 1, gdal.GDT_Float32)
            src.SetGeoTransform((-97.6, 0.01, 0.0, 32.6, 0.0, -0.01))
            src.GetRasterBand(1).Fill(300.0)
            out = gdal.Warp("", src, format="MEM", srcSRS=key, dstSRS="EPSG:26914",
                            options=["-novshift"], outputType=gdal.GDT_Float32,
                            dstNodata=-9999)
            a = out.GetRasterBand(1).ReadAsArray()
            a = a[a != -9999]
            assert a.size and np.allclose(a, 300.0, atol=1e-3), (name, a.min(), a.max())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# -- 14.2.1 (2026-12-09 audit): six inputs that reached the solver or mis-instructed ----------
# ArcInfo Units words other than FEET (F1); the horizontal (F2) / vertical (F3) unit read from a
# parameter rather than the axis when the WKT is written in an uncommon order; a bound system read
# from its metre target rather than its real source (F4); an ArcInfo stop that multiplied heights
# already in metres (F5); a .prj saved as UTF-16 (F6). Each of these ran a grid in feet or degrees,
# or told the user to shrink metre heights, on merged Boann 14.1.0.
WKT2_FT_AXES_FIRST = (
    'PROJCRS["ND North (ftUS)",BASEGEOGCRS["NAD83",DATUM["d",ELLIPSOID["GRS 1980",6378137,'
    '298.257222101,LENGTHUNIT["metre",1]]]],CS[Cartesian,2],AXIS["easting (X)",east],'
    'AXIS["northing (Y)",north],LENGTHUNIT["US survey foot",0.304800609601219],CONVERSION["c",'
    'METHOD["Lambert Conic Conformal (2SP)"],PARAMETER["False easting",500000,'
    'LENGTHUNIT["metre",1.0]]]]')
VERT_FT_PARAM_FIRST = (
    'COMPD_CS["UTM 14N + NAVD88 (ftUS)",' + UTM_M + ',VERT_CS["NAVD88 height (ftUS)",'
    'VERT_DATUM["North American Vertical Datum 1988",2005],PARAMETER["Vertical shift",0.0,'
    'UNIT["metre",1.0]],UNIT["US survey foot",0.304800609601219],AXIS["Up",UP]]]')
TARGET_UTM_M = (
    'PROJCRS["UTM14N",BASEGEOGCRS["WGS84",DATUM["d",ELLIPSOID["WGS 84",6378137,298.257223563,'
    'LENGTHUNIT["metre",1]]]],CONVERSION["c",METHOD["Transverse Mercator"],PARAMETER['
    '"False easting",500000,LENGTHUNIT["metre",1]]],CS[Cartesian,2],AXIS["e",east],'
    'AXIS["n",north],LENGTHUNIT["metre",1]]')
BOUND_DEG_SRC = (
    'BOUNDCRS[SOURCECRS[GEOGCRS["NAD83",DATUM["d",ELLIPSOID["GRS 1980",6378137,298.257222101,'
    'LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["lat",north,ANGLEUNIT["degree",'
    '0.0174532925199433]],AXIS["lon",east,ANGLEUNIT["degree",0.0174532925199433]]]],TARGETCRS['
    + TARGET_UTM_M + '],ABRIDGEDTRANSFORMATION["t",METHOD["m"]]]')
BOUND_FT_SRC = ('BOUNDCRS[SOURCECRS[' + WKT2_FT + '],TARGETCRS[' + TARGET_UTM_M +
                '],ABRIDGEDTRANSFORMATION["t",METHOD["m"]]]')
BOUND_M_SRC = ('BOUNDCRS[SOURCECRS[' + UTM_M + '],TARGETCRS[GEOGCRS["WGS 84"]],'
               'ABRIDGEDTRANSFORMATION["t",METHOD["m"]]]')
# A COMPOUNDCRS whose VERTICAL member is a BOUNDCRS -- the standard GDAL / PROJ form for a
# NAVD88 geoid-grid height: the horizontal system is a sibling of the bound vertical, not inside
# it. The horizontal part decides the units; the bound vertical's own SOURCECRS is only the metre
# height. _BOUNDVERT is that vertical member, shared by the feet, degree and metre horizontals.
_BOUNDVERT = (
    'BOUNDCRS[SOURCECRS[VERTCRS["NAVD88 height",VDATUM["NAVD88"],CS[vertical,1],'
    'AXIS["H",up,LENGTHUNIT["metre",1]]]],TARGETCRS[GEOGCRS["WGS 84 (G1762)",DATUM["d",'
    'ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],CS[ellipsoidal,3],'
    'AXIS["lat",north,ANGLEUNIT["degree",0.0174532925199433]],AXIS["lon",east,'
    'ANGLEUNIT["degree",0.0174532925199433]],AXIS["h",up,LENGTHUNIT["metre",1]]]],'
    'ABRIDGEDTRANSFORMATION["g","GravityRelatedHeight to Geographic3D"]]')
_GEOG_DEG = ('GEOGCRS["NAD83",DATUM["d",ELLIPSOID["GRS 1980",6378137,298.257222101,'
             'LENGTHUNIT["metre",1]]],CS[ellipsoidal,2],AXIS["lat",north,'
             'ANGLEUNIT["degree",0.0174532925199433]],AXIS["lon",east,'
             'ANGLEUNIT["degree",0.0174532925199433]]]')
COMPOUND_FT_BOUNDVERT = 'COMPOUNDCRS["ftUS + NAVD88 geoid",' + WKT2_FT + ',' + _BOUNDVERT + ']'
COMPOUND_DEG_BOUNDVERT = 'COMPOUNDCRS["deg + NAVD88 geoid",' + _GEOG_DEG + ',' + _BOUNDVERT + ']'
COMPOUND_M_BOUNDVERT = 'COMPOUNDCRS["UTM + NAVD88 geoid",' + UTM_M + ',' + _BOUNDVERT + ']'
# Three more non-metre shapes a follow-up pass found still reaching the solver on 14.2.0.
# A DERIVEDPROJCRS in feet: \bPROJ does not match inside the word, so it was read as no system at
# all and ran; its base system and deriving conversion are in metres and must not stand in for the
# foot axis unit. A stray byte before a top-level BOUNDCRS, and a BOUNDCRS two levels deep: the
# metre TARGETCRS was read in place of the degree SOURCECRS.
_FT_LU = 'LENGTHUNIT["US survey foot",0.304800609601219]'
_M_LU = 'LENGTHUNIT["metre",1]'
DERIVEDPROJ_FT = ('DERIVEDPROJCRS["Site (ftUS)",BASEPROJCRS["b",BASEGEOGCRS["NAD83",DATUM["d",'
                  'ELLIPSOID["GRS 1980",6378137,298.257222101,' + _M_LU + ']]],CONVERSION["c",'
                  'METHOD["Transverse Mercator"],PARAMETER["False easting",500000,' + _M_LU + ']]],'
                  'DERIVINGCONVERSION["a",METHOD["Affine"],PARAMETER["A0",1.0,' + _M_LU + ']],'
                  'CS[Cartesian,2],AXIS["e",east],AXIS["n",north],' + _FT_LU + ']')
DERIVEDPROJ_M = DERIVEDPROJ_FT.replace(_FT_LU, _M_LU)
STRAY_BOUND_DEG = ('xBOUNDCRS[SOURCECRS[' + _GEOG_DEG + '],TARGETCRS[' + UTM_M + '],'
                   'ABRIDGEDTRANSFORMATION["t",METHOD["m"]]]')
TWO_LEVEL_BOUND_DEG = ('BOUNDCRS[SOURCECRS[BOUNDCRS[SOURCECRS[' + _GEOG_DEG + '],TARGETCRS[' + UTM_M +
                       '],ABRIDGEDTRANSFORMATION["i",METHOD["m"]]]],TARGETCRS[' + UTM_M + '],'
                       'ABRIDGEDTRANSFORMATION["o",METHOD["m"]]]')
ARC_SP_FT_ZM = ("Projection    STATEPLANE\nFipszone      3301\nDatum         NAD83\n"
                "Units         FEET\nZunits        METERS\nParameters\n")
ARC_SP_FT_ZFT = ("Projection    STATEPLANE\nFipszone      3301\nDatum         NAD83\n"
                 "Units         FEET\nZunits        FEET\nParameters\n")
ARC_FOOTUS = ("Projection    STATEPLANE\nFipszone      3301\nDatum         NAD83\n"
              "Units         FOOT_US\nZunits        NO\nParameters\n")


def test_boann_crs_arcinfo_unit_words_other_than_feet_stop():
    """14.2.1: an ArcInfo .prj Units word other than FEET (FOOT_US, US-FEET, FOOT_CLARKE,
    KILOMETERS, LINKS, CHAINS) used to run as metres, because GDAL's ESRI reader -- and Boann's
    table -- knew only FEET and a number. The spellings now stop, and a word neither recognises
    stops too rather than run."""
    for word in ("FOOT_US", "US-FEET", "Foot_US", "FOOT_CLARKE", "KILOMETERS", "LINKS", "CHAINS"):
        prj = "Projection STATEPLANE\nUnits {}\nZunits NO\nParameters\n".format(word)
        assert "(an ArcInfo .prj)" in cu.unit_problem(o.Crs(wkt=prj)), word
    # a word neither Boann nor GDAL recognises: stop and ask, do not assume metres
    bogus = cu.unit_problem(o.Crs(wkt="Projection STATEPLANE\nUnits SMOOTS\nZunits NO\nParameters\n"))
    assert "does not recognise as the metre" in bogus and "set Units METERS" in bogus, bogus
    # metres, a metre synonym, a number per metre and degrees are unchanged
    assert cu.unit_problem(o.Crs(wkt=ARC_UTM_M)) == ""
    assert cu.unit_problem(o.Crs(wkt=ARC_UTM_M.replace("METERS", "Meter"))) == ""
    assert "0.3048" in cu.unit_problem(o.Crs(wkt="Projection UTM\nUnits 3.280833333\nParameters\n"))
    assert "degrees" in cu.unit_problem(o.Crs(wkt=ARC_GEOG))
    # the US survey foot's factor, not the international foot's
    assert "0.304801" in cu.unit_problem(o.Crs(wkt=ARC_FOOTUS))


def test_boann_crs_projected_unit_is_the_axis_not_a_parameter():
    """14.2.1: wkt_linear_unit reads the projected system's own axis unit, not whichever
    LENGTHUNIT comes last -- a false-easting parameter in metres written after the axes used to
    hide a foot grid."""
    assert cu.wkt_linear_unit(WKT2_FT_AXES_FIRST) == ("US survey foot", 0.304800609601219)
    assert "US survey foot" in cu.unit_problem(o.Crs(wkt=WKT2_FT_AXES_FIRST))
    # the canonical order (parameter before the axes) is unchanged, and a true metre grid runs
    assert "US survey foot" in cu.unit_problem(o.Crs(wkt=WKT2_FT))
    assert cu.unit_problem(o.Crs(wkt=UTM_M)) == ""


def test_boann_crs_vertical_unit_is_the_axis_not_a_parameter():
    """14.2.1: wkt_vertical_unit reads the vertical system's axis unit, not whichever LENGTHUNIT
    comes first -- a vertical-shift parameter in metres written before the foot axis used to hide
    heights in feet."""
    assert cu.wkt_vertical_unit(VERT_FT_PARAM_FIRST) == ("US survey foot", 0.304800609601219)
    assert "measures heights in US survey foot" in cu.unit_problem(o.Crs(wkt=VERT_FT_PARAM_FIRST))
    assert cu.unit_problem(o.Crs(wkt=COMPOUND_M)) == ""          # heights truly in metres run


def test_boann_crs_bound_system_reads_its_source_not_its_target():
    """14.2.1: a BOUNDCRS is judged by its SOURCECRS (the data's own system), not its TARGETCRS
    (the datum-shift hub). A degree or feet source behind a metre target used to run."""
    cdeg = o.Crs(wkt=BOUND_DEG_SRC)
    assert cdeg.geographic and "degrees" in cu.unit_problem(cdeg)
    assert "US survey foot" in cu.unit_problem(o.Crs(wkt=BOUND_FT_SRC))
    assert cu.unit_problem(o.Crs(wkt=BOUND_M_SRC)) == ""         # a metre source still runs
    # Only a top-level BOUNDCRS is unwrapped. A COMPOUNDCRS whose VERTICAL member is a BOUNDCRS
    # (the NAVD88 geoid-grid form) must still be judged by its horizontal part: the bound vertical
    # narrowing used to hijack every horizontal reader and let a feet or degree grid run.
    assert "US survey foot" in cu.unit_problem(o.Crs(wkt=COMPOUND_FT_BOUNDVERT))
    cdv = o.Crs(wkt=COMPOUND_DEG_BOUNDVERT)
    assert cdv.geographic and "degrees" in cu.unit_problem(cdv)
    assert cu.unit_problem(o.Crs(wkt=COMPOUND_M_BOUNDVERT)) == ""  # metre horizontal + metre heights run


def test_boann_crs_derived_and_wrapped_systems_do_not_run():
    """14.2.1 (follow-up): three more non-metre shapes stop. A DERIVEDPROJCRS in feet is read as a
    projected system (its metre base and deriving conversion do not hide the foot axis). A bound
    system's metre TARGETCRS can no longer be read in place of a feet or degree SOURCECRS: every
    TARGETCRS hub is cut out, so a stray byte before a top-level BOUNDCRS, and a BOUNDCRS nested two
    levels deep, both stop. A fully metre derived CRS still runs."""
    assert cu.wkt_linear_unit(DERIVEDPROJ_FT) == ("US survey foot", 0.304800609601219)
    assert "US survey foot" in cu.unit_problem(o.Crs(wkt=DERIVEDPROJ_FT))
    assert cu.unit_problem(o.Crs(wkt=DERIVEDPROJ_M)) == ""       # a metre derived CRS runs
    assert "degrees" in cu.unit_problem(o.Crs(wkt=STRAY_BOUND_DEG))
    assert "degrees" in cu.unit_problem(o.Crs(wkt=TWO_LEVEL_BOUND_DEG))


def test_boann_crs_foot_name_with_metre_or_absent_factor_stops():
    """14.2.1 (follow-up): a LENGTHUNIT / UNIT whose NAME is a known non-metre spelling stops even
    when its factor claims the metre (1) or is absent -- a feet grid read as metres is a 3.28x
    error and a foot name with a metre or missing factor is self-contradictory WKT GDAL never
    writes. The metre (with or without a factor) and an unknown name with a metre factor run."""
    skel = ('PROJCRS["x",BASEGEOGCRS["NAD83",DATUM["d",ELLIPSOID["GRS 1980",6378137,298.257222101,'
            'LENGTHUNIT["metre",1]]]],CONVERSION["c",METHOD["Transverse Mercator"],'
            'PARAMETER["F",500000,LENGTHUNIT["metre",1]]],CS[Cartesian,2],AXIS["e",east],'
            'AXIS["n",north],{}]')
    for axis in ('LENGTHUNIT["US survey foot",1]', 'LENGTHUNIT["Foot_US"]', 'UNIT["US survey foot"]'):
        assert "US survey foot" in cu.unit_problem(o.Crs(wkt=skel.format(axis))) or \
            "foot" in cu.unit_problem(o.Crs(wkt=skel.format(axis))).lower(), axis
    assert cu.unit_problem(o.Crs(wkt=skel.format('LENGTHUNIT["metre",1]'))) == ""
    assert cu.unit_problem(o.Crs(wkt=skel.format('LENGTHUNIT["metre"]'))) == ""
    assert cu.unit_problem(o.Crs(wkt=skel.format('LENGTHUNIT["Custom unit",1]'))) == ""


def test_boann_crs_trailing_metre_after_foot_axes_stops():
    """14.4.1 (review of #704): a metre LENGTHUNIT written AFTER the foot axes -- a CS-level unit,
    or any metre unit outside the PARAMETER / CONVERSION / base sub-objects that _axis_length_units
    cuts -- used to become the axis unit again (the readers took units[-1]) and a feet grid ran. The
    projected, vertical and local readers now take the first non-metre unit, so each stops; a true
    metre system (only metre units) still runs. wkt_vertical_unit also reads the SOURCECRS, so a
    metre VERTCRS that lives only in a bound system's TARGETCRS is not read as the data's heights."""
    proj = ('PROJCRS["ND ft",CS[Cartesian,2],AXIS["E",east,LENGTHUNIT["foot",0.3048]],'
            'AXIS["N",north,LENGTHUNIT["foot",0.3048]],LENGTHUNIT["metre",1]]')
    vert = ('VERTCRS["H ft",VDATUM["d"],CS[vertical,1],AXIS["H",up,LENGTHUNIT["foot",0.3048]],'
            'LENGTHUNIT["metre",1]]')
    loc = ('ENGCRS["site ft",EDATUM["d"],CS[Cartesian,2],AXIS["X",east,LENGTHUNIT["foot",0.3048]],'
           'AXIS["Y",north,LENGTHUNIT["foot",0.3048]],LENGTHUNIT["metre",1]]')
    boundvert = ('BOUNDCRS[SOURCECRS[PROJCRS["ft",CS[Cartesian,2],'
                 'AXIS["E",east,LENGTHUNIT["foot",0.3048]],AXIS["N",north,LENGTHUNIT["foot",0.3048]]]],'
                 'TARGETCRS[VERTCRS["v",VDATUM["d"],CS[vertical,1],AXIS["H",up,LENGTHUNIT["metre",1]]]],'
                 'ABRIDGEDTRANSFORMATION["t",METHOD["m"]]]')
    projm = ('PROJCRS["ND m",CS[Cartesian,2],AXIS["E",east,LENGTHUNIT["metre",1]],'
             'AXIS["N",north,LENGTHUNIT["metre",1]],LENGTHUNIT["metre",1]]')
    assert cu.wkt_linear_unit(proj) == ("foot", 0.3048)
    assert cu.wkt_vertical_unit(vert) == ("foot", 0.3048)
    assert cu.wkt_local_unit(loc) == ("foot", 0.3048)
    for w in (proj, vert, loc):
        assert cu.unit_problem(o.Crs(wkt=w)) != "", w
    assert cu.wkt_vertical_unit(boundvert) is None               # target's metre not read as heights
    assert cu.unit_problem(o.Crs(wkt=boundvert)) != ""           # still stops on the feet source
    assert cu.unit_problem(o.Crs(wkt=projm)) == ""               # a true metre system still runs


def test_boann_crs_arcinfo_metre_heights_are_not_multiplied():
    """14.2.1: an ArcInfo .prj in feet with Zunits METERS has metre heights; the stop no longer
    tells the user to multiply them (which would shrink true heights 3.28x). Zunits in feet, or
    absent, still gets the multiply instruction."""
    cm = o.Crs(wkt=ARC_SP_FT_ZM)
    m = cu.stop_message(cu.unit_problem(cm), "run.dem.prj", crs=cm)
    assert "the heights are already in metres" in m, m
    assert "multiply heights in feet" not in m and "set Zunits to METERS" not in m, m
    for wkt in (ARC_SP_FT, ARC_SP_FT_ZFT):            # Zunits NO, Zunits FEET: still multiply
        c = o.Crs(wkt=wkt)
        m = cu.stop_message(cu.unit_problem(c), "run.dem.prj", crs=c)
        assert "multiply heights in feet" in m, wkt


def test_boann_crs_prj_file_in_utf16_stops_or_errors():
    """14.2.1: a .prj saved as UTF-16 (some Windows tools do) read as UTF-8 split every unit word
    with NULs and passed every check. parse_crs now decodes a byte-order mark, and a BOM-less
    UTF-16 file raises rather than run."""
    tmp = tempfile.mkdtemp(prefix="boann_crs_utf16_")
    try:
        for enc in ("utf-8", "utf-16"):               # utf-16 writes a byte-order mark
            path = os.path.join(tmp, "dem_%s.prj" % enc)
            with open(path, "wb") as f:
                f.write(ND_FT.encode(enc))
            assert "foot" in cu.unit_problem(o.parse_crs(path)), enc
        path = os.path.join(tmp, "dem_nobom.prj")
        with open(path, "wb") as f:
            f.write(ND_FT.encode("utf-16-le"))        # no byte-order mark
        try:
            o.parse_crs(path)
            raise AssertionError("a BOM-less UTF-16 .prj was read, not refused")
        except ValueError as e:
            assert "NUL bytes" in str(e), e
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
