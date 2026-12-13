"""The 'advection' keyword (Boann 8.1.0-8.x, Runner model.acc_advection).

Boann 9.0.0 drops the ACC advection option (Boann 9 spec decision 4: Segais showed the convective
term moves arrival 10 minutes or less): a deck that asks for it runs plain ACC, bit for bit, and
the run log says so. Runner 3.135.0 retired its model.acc_advection setting
(test_boann_source_cfl.runner_retired_source_cfl_and_advection_settings)."""
import os
import shutil
import tempfile

import numpy as np

from boann.hydro import engine as mfe
from boann.hydro.cases import _inflow_deck, read_asc
from test_boann_dry_skip import _need_cpu_build

DX = 10.0
NY, NX = 40, 150
PEAK = 250.0          # m3/s
SIM_S = 3600.0


def _bed():
    """A 2 % slope west to east; a 3-cell channel 2 m deep meanders +-12 cells on a 600 m
    wavelength (tight bends at 10 m cells); the floor rises 3 % away from the channel."""
    yy, xx = np.mgrid[0:NY, 0:NX].astype(float)
    centre = NY / 2.0 + 12.0 * np.sin(2.0 * np.pi * xx * DX / 600.0)
    off = np.abs(yy - centre) * DX
    z = 200.0 - 0.02 * xx * DX + 0.03 * off
    z -= np.where(off <= 1.5 * DX, 2.0, 0.0)
    return z, int(round(NY / 2.0))


def _deck(folder, extra):
    z, r0 = _bed()
    return _inflow_deck(folder, z, DX, (r0, 2), PEAK, SIM_S, "E", 0.05, extra)


def _grid(folder, ext):
    g = read_asc(os.path.join(folder, "results", "run." + ext))
    return np.asarray(g[0] if isinstance(g, tuple) else g, float)


def test_boann_acc_advection_deck_runs_plain_acc_and_says_so():
    """An 'advection' deck gives the same .max, bit for bit, as the deck without it, and the
    engine logs that the keyword is not part of the 9.0 ACC engine."""
    _need_cpu_build()
    root = tempfile.mkdtemp()
    try:
        notes = []
        a = os.path.join(root, "plain")
        b = os.path.join(root, "adv")
        mfe.run_par(_deck(a, ()), backend="cpu")
        mfe.run_par(_deck(b, ("advection",)), backend="cpu", log=notes.append)
        assert np.array_equal(_grid(a, "max"), _grid(b, "max"))
        assert any("advection" in n and "plain ACC" in n for n in notes), notes
    finally:
        shutil.rmtree(root, True)
