"""Start an in-terrain breach when the water stands high enough for long enough (Boann 14.13.0).

Optional keys in a breach file (`breachfile`, version 1), read by every engine that cuts the
notch (FV1 / FV2 / DG2 through fvdeck.TerrainBreach, ACC and the quadtree solvers through
bc9.Breach):

  trigger_level_m     water surface (m, the DEM's datum) that starts the breach
  trigger_duration_s  how long it must stay at or above that level first (s, default 0)

Without trigger_level_m nothing changes: the breach starts at start_s as before. With it,
start_s is the earliest time the breach may start, and the water level is checked at
start_s, start_s + update_s, start_s + 2 update_s, ... (the bed-update grid the run already
lands on). The level checked is the highest water surface (depth + bed) at the breach cells and
their four neighbours, so it sees the pool standing against the embankment before it overtops,
and trigger_level_m at the crest means "fail once overtopped". The breach starts at the first
check where the level has been at or above trigger_level_m at every check since one
that is trigger_duration_s or more earlier; it then forms exactly as a fixed start_s breach
would from that time. A breach whose level never gets there is never cut, and the run record
says so (triggered_at_s null).

With rain (or snowmelt) on the grid, only water joined to standing water counts (Boann 14.16.1,
Watch): every cell is wet then, and until 14.16.1 the film on a dry crest, or on a higher abutment
beside it, met the trigger with the pool well below. Standing water is DEEP_M deep, or half as deep
as the bank is high where that is less, on ground no higher than the breach cells. A cell counts
when it is standing water or when standing water near it stands above its bed and wet cells join
the two, and its level is then no higher than that water's. So a trigger set below the crest waits
until the river stands that deep beside the bank, and rain ponded that deep in a hollow of the
crest is still taken for the pool. Without rain every wet cell at the breach counts, as before.

After Shustikova (2020, PhD thesis, University of Bologna, ch. 4): a levee breach triggered by
a threshold level held for a set duration. Unlike there, the notch still grows over
formation_s (a zero formation_s is her instantaneous drop), and its outflow comes from the 2-D
solver on the lowered bed, not from a weir formula. The duration is resolved to update_s.
"""
import math

import numpy as np


class TriggerError(ValueError):
    pass


def watch_cells(rows, cols, valid):
    """rows, cols (int64) of the breach cells and their four neighbours on valid cells, each
    once, in raster order: the cells whose water level a trigger reads."""
    valid = np.asarray(valid, bool)
    ny, nx = valid.shape
    r = np.asarray(rows, np.int64)
    c = np.asarray(cols, np.int64)
    rr = np.concatenate([r, r - 1, r + 1, r, r])
    cc = np.concatenate([c, c, c, c - 1, c + 1])
    ok = (rr >= 0) & (rr < ny) & (cc >= 0) & (cc < nx)
    rr, cc = rr[ok], cc[ok]
    keep = valid[rr, cc]
    flat = np.unique(rr[keep] * nx + cc[keep])
    return flat // nx, flat % nx


DEEP_M = 0.3            # m, standing water rather than a film or a trickle
SHALLOW_M = 0.05        # m, and at a low bank never less than this
NEAR_M, NEAR_CELLS = 50.0, 5    # how far from the breach cells it is looked for (the larger)


class Watch:
    """The water level at the breach. rows, cols: the valid cells whose depth and bed surface()
    wants: the breach cells and their neighbours and, with rain, the ground near them."""

    def __init__(self, rows, cols, valid, dx, rain):
        valid = np.asarray(valid, bool)
        ny, nx = valid.shape
        self.rows, self.cols = watch_cells(rows, cols, valid)
        self.rain = bool(rain)
        if not self.rain:
            return
        n = max(NEAR_CELLS, int(math.ceil(NEAR_M / float(dx))))
        near = np.zeros((ny, nx), bool)
        for r, c in zip(np.asarray(rows, np.int64), np.asarray(cols, np.int64)):
            near[max(0, r - n):r + n + 1, max(0, c - n):c + n + 1] = True
        r, c = np.nonzero(near & valid)
        num = np.full((ny + 2, nx + 2), r.size, np.int64)       # r.size: no cell there
        num[r + 1, c + 1] = np.arange(r.size)
        self.next_to = np.stack([num[r, c + 1], num[r + 2, c + 1],
                                 num[r + 1, c], num[r + 1, c + 2]])
        self.at = num[self.rows + 1, self.cols + 1]             # the cells whose level is read
        own = num[np.asarray(rows, np.int64) + 1, np.asarray(cols, np.int64) + 1]
        self.own = own[own < r.size]                            # the breach cells
        self.rows, self.cols = r, c

    def surface(self, h, z):
        """Highest water surface at the breach, with rain only of water joined to standing water;
        -inf for none."""
        h, z = np.asarray(h, np.float64), np.asarray(z, np.float64)
        if not self.rain:
            return surface(h, z)
        top = float(z[self.own].max()) if self.own.size else float(z[self.at].max())
        deep = min(max(0.5 * (top - float(z.min())), SHALLOW_M), DEEP_M)
        wet = h > 0
        eta = np.where(wet, z + h, -np.inf)
        body = h >= deep
        body[z > top] = False
        body[self.at] |= h[self.at] >= DEEP_M
        # spread its head over the wet cells it stands above, never rising on the way
        head = np.append(np.where(body, eta, -np.inf), -np.inf)
        took = np.nonzero(body)[0]
        while took.size:
            cell = np.unique(self.next_to[:, took])
            cell = cell[cell < h.size]
            cell = cell[wet[cell]]
            up = head[self.next_to[:, cell]].max(axis=0)
            new = np.where(up > z[cell], np.minimum(up, eta[cell]), -np.inf)
            more = new > head[cell]
            took = cell[more]
            head[took] = new[more]
        return float(head[self.at].max()) if self.at.size else -math.inf


def surface(h, z):
    """Highest water surface h + z over the wet cells (h > 0); -inf when none is wet."""
    h = np.asarray(h, np.float64)
    wet = h > 0
    return float((h + np.asarray(z, np.float64))[wet].max()) if wet.any() else -math.inf


class LevelTrigger:
    """Level-and-duration start rule; observe() once per check time, in time order."""

    def __init__(self, level, duration):
        self.level = float(level)
        self.duration = float(duration)
        self.since = None
        self.fired_at = None
        self.peak = -math.inf

    @classmethod
    def from_spec(cls, spec):
        """None when the spec has no trigger_level_m; TriggerError on a bad value."""
        if spec.get("trigger_level_m") is None:
            if spec.get("trigger_duration_s") is not None:
                raise TriggerError("the breach file has trigger_duration_s but no "
                                   "trigger_level_m")
            return None
        vals = {}
        for k, default in (("trigger_level_m", None), ("trigger_duration_s", 0.0)):
            v = spec.get(k, default)
            try:
                f = float(v)
            except (TypeError, ValueError):
                raise TriggerError("the breach file's {} is not a number ({!r})".format(k, v))
            if not math.isfinite(f):
                raise TriggerError("the breach file's {} is not finite ({!r})".format(k, v))
            vals[k] = f
        if vals["trigger_duration_s"] < 0.0:
            raise TriggerError("the breach file's trigger_duration_s is negative")
        return cls(vals["trigger_level_m"], vals["trigger_duration_s"])

    def observe(self, t, level):
        """Record the water level at check time t; True the first time the rule is met."""
        if self.fired_at is not None:
            return False
        t = float(t)
        level = float(level)
        if math.isfinite(level):
            self.peak = max(self.peak, level)
        if math.isfinite(level) and level >= self.level:
            if self.since is None:
                self.since = t
            if t - self.since >= self.duration - 1e-9:
                self.fired_at = t
                return True
        else:
            self.since = None
        return False

    def stats(self):
        return {"trigger_level_m": self.level, "trigger_duration_s": self.duration,
                "triggered_at_s": self.fired_at,
                "peak_checked_level_m": None if self.peak == -math.inf else self.peak}
