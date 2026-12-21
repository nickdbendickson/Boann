"""The `python -m boann.grid fill` command's own ESRI ASCII reader and writer (boann/grid/
__main__.py; Boann audit #45, 2026-12-19): NODATA_value is optional in the format, and the
reader took exactly six header lines, so a five-line grid either crashed (a normal width: the
first data row is not two tokens) or, for a two-column grid, lost its first data row into the
header and was written back one row short of its own nrows. NoData is now matched within a
tolerance, as the solvers match it, and the writer declares the rows it writes."""
import os
import shutil
import tempfile

import numpy as np

from boann.grid import __main__ as gm
from boann.hydro import deckio


def _write(path, text):
    with open(path, "w") as f:
        f.write(text)
    return path


def test_boann_grid_cli_reads_a_five_line_header():
    d = tempfile.mkdtemp(prefix="boann_grid_asc_")
    try:
        # a normal-width grid without NODATA_value: used to raise ValueError in the header loop
        p = _write(os.path.join(d, "five.asc"),
                   "ncols 3\nnrows 2\nxllcorner 10\nyllcorner 20\ncellsize 5\n"
                   "1 2 3\n4 -9999 6\n")
        a, hdr = gm._read_asc(p)
        assert a.shape == (2, 3), a.shape
        assert np.isnan(a[1, 1]) and np.allclose(np.nan_to_num(a, nan=-1.0),
                                                 [[1, 2, 3], [4, -1, 6]]), a
        assert hdr["xllcorner"] == 10.0 and hdr["yllcorner"] == 20.0 and hdr["cellsize"] == 5.0
        # a two-column grid without NODATA_value: the first data row used to vanish into the
        # header, and the writer then declared nrows from the header, one more than written
        p = _write(os.path.join(d, "two.asc"),
                   "ncols 2\nnrows 3\nxllcorner 0\nyllcorner 0\ncellsize 1\n"
                   "7 8\n9 10\n11 12\n")
        a, hdr = gm._read_asc(p)
        assert a.shape == (3, 2) and np.allclose(a, [[7, 8], [9, 10], [11, 12]]), a
        out = os.path.join(d, "two_out.asc")
        gm._write_asc(out, a, hdr)
        back, xll, yll, dx, nod = deckio._read_asc(out)        # the solvers' reader accepts it
        assert back.shape == (3, 2) and np.allclose(back, a), back
        assert (xll, yll, dx) == (0.0, 0.0, 1.0), (xll, yll, dx)
        # a six-line header still reads, and NoData within the solvers' tolerance is NoData
        p = _write(os.path.join(d, "six.asc"),
                   "ncols 2\nnrows 2\nxllcorner 0\nyllcorner 0\ncellsize 1\nNODATA_value -9999\n"
                   "-9999.0001 1\n2 3\n")
        a, hdr = gm._read_asc(p)
        assert np.isnan(a[0, 0]) and np.allclose(a[0, 1:], [1.0]) and np.allclose(a[1], [2, 3]), a
        # a grid short of its own header is refused, not read as something else
        p = _write(os.path.join(d, "short.asc"),
                   "ncols 2\nnrows 3\nxllcorner 0\nyllcorner 0\ncellsize 1\n7 8\n9 10\n")
        try:
            gm._read_asc(p)
        except ValueError as e:
            assert "3 rows x 2 columns" in str(e), e
        else:
            raise AssertionError("a grid one row short of its header was read")
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_boann_grid_cli_writer_declares_the_rows_it_writes():
    d = tempfile.mkdtemp(prefix="boann_grid_asc_")
    try:
        hdr = {"ncols": 2.0, "nrows": 5.0, "xllcorner": 1.0, "yllcorner": 2.0, "cellsize": 3.0}
        a = np.array([[1.0, np.nan], [2.0, 3.0]])
        out = os.path.join(d, "w.asc")
        gm._write_asc(out, a, hdr)                    # a stale header must not win
        with open(out) as f:
            head = [f.readline().split() for _ in range(6)]
        assert head[0] == ["ncols", "2"] and head[1] == ["nrows", "2"], head
        assert head[5][0] == "NODATA_value", head
        back, _x, _y, _dx, _nod = deckio._read_asc(out)
        assert back.shape == (2, 2) and back[0, 1] == -9999.0 and back[1, 1] == 3.0, back
    finally:
        shutil.rmtree(d, ignore_errors=True)
