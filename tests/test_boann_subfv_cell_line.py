"""Sub-grid FV, a narrow channel along the line between two coarse cells (Boann 18.0.0).

Each cell holds the channel's water on a strip one fine row wide, and the face between them is a whole
cell long. Up to 17.1.7 the step did not look at that and the water jumped from cell to cell, growing
each step: here 0.1 m (r 4) to 0.8 m (r 8) too deep and up to six times too fast, with no message."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import backends as mfb
from boann.hydro import engine_fv as ef
from boann.hydro import engine_subfv as es
from boann.hydro import subfv_backend as sb
from boann.hydro import subfv_hllc_ref as hv
from boann.hydro import subgrid as sg
from boann.hydro.cases import read_asc
from boann.hydro.culvert_cases import _asc
from common import need_cpu_build

DX = 2.0


def _channel(r, rows=(-1, 0), slope=0.005):
    """Ground with a channel 3 m deep along the line of coarse cells of r: its fine rows, counted from
    the line. 2 cm of noise in the bed: two cells that mirror each other exactly swap no water."""
    line = 32 // r // 2 * r
    ny, nx = 2 * line, 96 // r * r
    yy, xx = np.mgrid[0:ny, 0:nx]
    ch = np.zeros((ny, nx), bool)
    ch[line + rows[0]:line + rows[-1] + 1] = True
    z = 10.0 - slope * xx * DX + 0.05 * np.abs(yy - line + 0.5) * DX
    z = np.where(ch, z - 3.0, z) + np.random.default_rng(1).uniform(-0.02, 0.02, z.shape)
    h = np.where(ch & (xx < nx // 2), 2.5, np.where(ch, 1.0, 0.0))
    return z, h, ch


def _peaks(mod, z, h, ch, edge, extra):
    """The peak depth and speed along the channel, clear of the grid's ends."""
    d = tempfile.mkdtemp(prefix="boann_cell_line_")
    try:
        _asc(os.path.join(d, "dem.asc"), z, DX)
        _asc(os.path.join(d, "start.asc"), h, DX)
        with open(os.path.join(d, "run.bci"), "w") as f:
            f.write("{} 0 1e9 FREE\n".format(edge) if edge else "")
        with open(os.path.join(d, "run.par"), "w") as f:
            f.write("DEMfile dem.asc\nstartfile start.asc\nbcifile run.bci\nsim_time 150\nsaveint 150\n"
                    "massint 150\nfpfric 0.035\ndirroot res\nresroot run\n" + "\n".join(extra) + "\n")
        mod.run_par(os.path.join(d, "run.par"), backend="cpu")
        return [read_asc(os.path.join(d, "res", "run." + e))[ch] for e in ("max", "maxVc")]
    finally:
        shutil.rmtree(d, True)


def test_boann_subfv_channel_on_a_cell_line_does_not_slosh():
    """The channel as two rows either side of the line, and as three, runs as it does at a step a tenth
    of a wave long and as FV1 runs it on the fine grid, along x and along y."""
    need_cpu_build()
    for r, rows, edge in ((4, (-1, 0), "E"), (5, (-1, 0), "S"), (6, (-1, 0), "E"), (7, (-1, 0), "S"),
                          (8, (-1, 0), "E"), (8, (-2, 0), "S")):
        z, h, ch = _channel(r, rows)
        if edge == "S":
            z, h, ch = z.T, h.T, ch.T
        depth, speed = _peaks(es, z, h, ch, edge, ("subgrid {}".format(r),))
        for mod, extra, by, off in ((es, ("subgrid {}".format(r), "cfl 0.1"), 0.03, 0.1), (ef, (), 0.1, 0.4)):
            d1, v1 = _peaks(mod, z, h, ch, edge, extra)
            at = (r, rows, edge, mod.__name__)
            assert abs(depth.mean() - d1.mean()) < by, at + (depth.mean(), d1.mean())
            assert abs(speed.mean() - v1.mean()) < off, at + (speed.mean(), v1.mean())


def test_boann_subfv_channel_on_a_cell_line_under_overbank_water():
    """With water on both banks the cells are wet all over, but nearly all they hold still stands on the
    strip: what swaps is its momentum, and the speed across the channel flipped and grew each step."""
    need_cpu_build()
    for r, deep, film in ((4, 6.0, 0.5), (8, 3.0, 0.4)):
        yy, xx = np.mgrid[0:8 * r, 0:160]
        ch = np.abs(yy - 4 * r + 0.5) < 1
        z = 20.0 - 0.0005 * xx * DX - deep * ch + np.random.default_rng(3).uniform(-0.02, 0.02, ch.shape)
        h = film + deep * ch + 0.1 * (xx < 53)
        (depth, speed), (d1, v1) = [_peaks(es, z, h, ch, None, ("subgrid {}".format(r),) + extra)
                                    for extra in ((), ("cfl 0.1",))]
        assert abs(depth - d1).max() < 0.06, (r, abs(depth - d1).max())
        assert abs(speed.mean() - v1.mean()) < 0.1, (r, speed.mean(), v1.mean())
        assert speed.max() < 1.2 * v1.max(), (r, speed.max(), v1.max())


def test_boann_subfv_still_ditches_settle():
    """Water let go in a hump over ditches on the cell lines, in a closed box: it comes to rest level. Two
    rows a cell apart make a cell that swaps water on both sides; a diagonal clips cells at a corner."""
    need_cpu_build()
    for r in (4, 8):
        n = 8 * r
        yy, xx = np.mgrid[0:n, 0:n]
        noise = np.random.default_rng(1).uniform(-0.02, 0.02, (n, n))
        for name, ch in (("rows", (yy % r == 0) | (yy % r == r - 1)), ("diagonal", np.abs(yy - xx) < 2)):
            h = np.where(ch, 2.0 + 1.5 * (np.hypot(yy - n / 2, xx - n / 2) < 2.5 * r), 0.0)
            depth, speed = _peaks(es, np.where(ch, 10.0, 16.0) + noise, h, ch, None, ("subgrid {}".format(r),))
            assert depth.max() < 3.6 and speed.max() < 2.5, (r, name, depth.max(), speed.max())


def test_boann_subfv_reference_takes_the_kernel_s_steps_on_a_cell_line():
    """subfv_hllc_ref.py picks the step by the same rule: both reach the same time in the same steps, with
    the same levels."""
    need_cpu_build()
    r, steps = 8, 150
    z, h, _ch = _channel(r)
    t = sg.build_from_fine(z, np.full(z.shape, 0.035), DX * r, r)
    v0 = DX * DX * h.reshape(t.ny, r, t.nx, r).sum((1, 3))
    ref = hv.SubFVHLLCRef(t)
    ref.V = v0.copy()
    back = mfb.CpuBackend(sb.SUBFV_SPEC)
    a = back.allocate(sb.subfv_buffer_layout(t.ny, t.nx, 1, 1, 1, r))
    for name, v in zip(("s", "nc2", "V", "zfx", "nf2x", "zfy", "nf2y"),
                       (t.s, t.ncell ** 2, v0) + sg.all_faces(t)):
        a[name][:] = v.reshape(-1).astype(np.float32)
    a["ok"][:], a["arr"][:], a["ser_off"][:] = 1, -9999.0, (0, 1)
    a["st"].view(np.float32)[es.S_WMAX] = ref.max_wave_speed()
    back.run_batch(sb.SubFVParams(
        nx=t.nx, ny=t.ny, wr=t.ny, wc=t.nx, n_src=1, n_series=1, r=r, m=r * r, dx=t.dx, alpha=hv.CFL_CAP,
        g=sg.G, dry=1e-3, arr_depth=0.05, t_end=1e9, wsub=t.wsub), steps)
    went, taken, step = float(a["st"].view(np.float32)[es.S_T]), [], ref.step
    ref.step = lambda dt, src=None: (taken.append(dt), step(dt, src))[1]
    ref.run(went)
    assert abs(len(taken) - steps) <= 1, len(taken)
    off = np.abs(a["eta"].reshape(t.ny, t.nx) - ref.eta).max()
    assert off < 5e-3, off
