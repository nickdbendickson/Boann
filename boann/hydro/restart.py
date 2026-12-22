"""Restart files: a run's whole state every `restartint` seconds of simulated time, and a run
that picks up from one (`restartfile` in the case, or `boann run --restart FILE`).

A restart file (`<resroot>.restart.npz`, replaced each time) holds every engine buffer, the run
loop's counters, the text of the result logs written so far and the product samplers' state.
On the CPU build a resumed run writes the same result files, byte for byte, as a run that never
stopped (tests/test_boann_restart.py); on a GPU it continues the same state. Checkpoints are
taken at batch ends, so taking them changes no result.

A restart file is refused for a different case (its .par lines, and the contents of every input
file it names: SHA-256), option that changes the scheme (DG2's limiter), solver, Boann version, grid
or backend precision, and when any of its members is missing. Where the files lie is not part of the
case, so a moved case folder resumes. A run with an in-terrain breach file cannot write or use one
yet.
"""
import hashlib
import json
import os

import numpy as np

from . import outputs
from .tracker import past
from .version import BOANN_VERSION

FORMAT = 2                  # 2: input files, options and members recorded

# set by `boann run --restart` while it runs (cli.py); a case's restartfile key also works
RESUME = None
# the case's own .par while `boann run` runs the deck derived from it for a reservoir
CASE = None


class RestartError(RuntimeError):
    pass


def _case_sha(par_path, files):
    """SHA-256 of the .par without its restartfile line and without the paths of the input files
    (files: their deck words), whose contents are compared instead."""
    h = hashlib.sha256()
    with open(par_path, "rb") as f:
        for line in f.read().replace(b"\xef\xbb\xbf", b"", 1).splitlines():
            word = (line.split(b"#", 1)[0].split() or [b""])[0].decode("utf-8", "replace").lower()
            if word == "restartfile":
                continue
            h.update((word.encode() if word in files else line) + b"\n")
    return h.hexdigest()


def frame_sums(trk):
    """The checksums of the NetCDF frames a restart file's tracker state counts; empty without any."""
    return [int(v) for v in trk["frame_sums"]] if trk else []


class Checkpoints(object):
    """One run's restart files. engine: the solver's name; shape: its grid; options: what changes
    the scheme and is not in the .par."""

    def __init__(self, par_path, par, root, engine, shape, precision, breach=False, options=None):
        self.root = root
        base = os.path.dirname(os.path.abspath(par_path))
        v = par.get("restartint")
        self.interval = float(v) if v not in (None, True, "") else 0.0
        self.next_t = self.interval if self.interval > 0 else float("inf")
        rf = RESUME or par.get("restartfile")
        self.resume_path = None
        if rf not in (None, True, ""):
            self.resume_path = rf if os.path.isabs(rf) else os.path.join(base, rf)
        if breach and (self.interval > 0 or self.resume_path):
            raise RestartError("restart files do not cover an in-terrain breach yet: remove "
                               "restartint / restartfile, or the breach file")
        self.inputs = outputs.input_files(par_path, par)        # for run.json too: hashed once
        # not the .prj: it names the outputs' coordinate system (crs_units checks its units)
        self.files = {e["key"]: e for e in self.inputs
                      if e["key"] not in ("case", "restartfile", "prj")}
        words, self.derived = set(self.files), ()
        if CASE:
            from .deckio import read_par
            own = outputs.input_files(CASE, read_par(CASE), self.inputs)
            self.inputs = self.inputs + own
            self.derived = ("bcifile", "bdyfile")        # written by the routing
            self.files.update(("the case's " + e["key"], e) for e in own
                              if e["key"] not in ("case", "restartfile", "prj"))
        self.meta = {"boann_version": BOANN_VERSION, "format": FORMAT, "engine": engine,
                     "case_sha256": _case_sha(par_path, words), "shape": list(shape),
                     "precision": str(np.dtype(precision)), "options": options or {},
                     "inputs": {k: e["sha256"] for k, e in self.files.items()}}
        self.path = root + ".restart.npz"
        self.written = 0

    @property
    def active(self):
        return self.interval > 0 or self.resume_path is not None

    def due(self, t):
        return t >= self.next_t - 1e-9 * max(1.0, t)

    def save(self, t, arrays, state, logs=None, tracker=None):
        """Write the restart file for time t (atomically: a crash mid-write keeps the last)."""
        # by key, so a backend that copies on demand reads each buffer back first
        blob = {"a__" + k: np.array(arrays[k], copy=True) for k in list(arrays.keys())}
        st = dict(state)
        st["t"] = float(t)
        blob["state"] = np.frombuffer(json.dumps(st, default=_jsonable).encode(), np.uint8)
        for k, text in (logs or {}).items():
            blob["log__" + k] = np.frombuffer(text.encode("utf-8"), np.uint8)
        if tracker is not None:
            tracker.flush()                     # the frames it counts are on disk before it is
            for k, v in tracker.state().items():
                blob["trk__" + k] = np.asarray(v)
        meta = dict(self.meta, t=float(t), members=sorted(blob))
        blob["meta"] = np.frombuffer(json.dumps(meta).encode(), np.uint8)
        tmp = self.path + ".part.npz"
        try:
            np.savez(tmp, **blob)
            if tracker is not None:
                tracker.checkpointed = True     # a cancel from here on keeps the frames
            os.replace(tmp, self.path)
        except BaseException:                   # disk full, a cancel: no half file stays behind
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        self.written += 1
        self.next_t = past(self.next_t, self.interval, t)

    def load(self):
        """(t, arrays, state, logs, tracker state) of the restart file to resume from; None for a
        run that starts afresh. An engine calls it before it opens a result file, so a restart
        file that is refused touches none."""
        p = self.resume_path
        if p is None:
            return None
        if not os.path.isfile(p):
            raise RestartError("no restart file {}".format(p))
        try:
            with np.load(p, allow_pickle=False) as z:
                meta = json.loads(bytes(z["meta"]).decode())
                state = json.loads(bytes(z["state"]).decode())
                arrays = {k[3:]: z[k].copy() for k in z.files if k.startswith("a__")}
                logs = {k[5:]: bytes(z[k]).decode("utf-8") for k in z.files
                        if k.startswith("log__")}
                trk = {k[5:]: z[k].copy() for k in z.files if k.startswith("trk__")}
                lost = sorted(set(meta.get("members") or ()) - set(z.files))
                if lost:
                    raise ValueError("it is damaged: it lacks " + ", ".join(lost))
        except Exception as e:                  # cut short, damaged or no restart file at all
            raise RestartError("{} cannot be read as a restart file ({}: {})".format(
                p, type(e).__name__, e))
        for k in ("boann_version", "format", "engine", "case_sha256", "shape", "precision"):
            if meta.get(k) != self.meta[k]:
                raise RestartError("restart file {} is for a different {} ({} here, {} in the "
                                   "file): resume with the case, solver and Boann version that "
                                   "wrote it, or run the case from the start".format(
                                       p, k.replace("_", " "), self.meta[k], meta.get(k)))
        self._same_inputs(p, meta["inputs"])
        for k, v in self.meta["options"].items():
            if meta["options"].get(k) != v:
                raise RestartError("restart file {} was written by a run with {} {}, and this run "
                                   "has {}: resume with the option it had, or run the case from "
                                   "the start".format(p, k, meta["options"].get(k), v))
        t = float(state["t"])
        if self.interval > 0:
            self.next_t = past(self.interval, self.interval, t)
        return t, arrays, state, logs, trk

    def _same_inputs(self, p, was):
        """Stop when an input file is not the one the first run read: the water already on the grid
        came from that one."""
        now = self.meta["inputs"]
        differ = {k for k in set(was) | set(now) if was.get(k) != now.get(k)}
        bad = ["{} {}".format(k, "({}) has changed".format(self.files[k]["path"])
                              if k in was and k in now else "was there and is not now"
                              if k in was else "({}) was not there".format(self.files[k]["path"]))
               for k in sorted(differ) if k not in self.derived or differ <= set(self.derived)]
        if bad and differ <= set(self.derived):
            raise RestartError("restart file {} is for another reservoir outflow than the routing "
                               "gives now, though the case's files are the same. Resume with the "
                               "solver and backend that wrote it, or run the case from the start"
                               .format(p))
        if bad:
            raise RestartError("restart file {} is for other input files than the case has now: {}. "
                               "Put the first run's back, or run the case from the start".format(
                                   p, "; ".join(bad)))


def restore_arrays(dst, saved):
    """Copy saved buffers into the engine's (in place, so a GPU / OpenCL backend sees them)."""
    lost = sorted(set(dst.keys()) - set(saved))
    if lost:
        raise RestartError("the restart file lacks the engine's buffer(s) " + ", ".join(lost))
    for k, v in saved.items():
        a = dst[k]
        if a.shape != v.shape or a.dtype != v.dtype:
            raise RestartError("restart buffer {} is {} {}, the engine's {} {}".format(
                k, v.shape, v.dtype, a.shape, a.dtype))
        a[...] = v


def _jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError("not JSON: {!r}".format(type(o)))


def for_run(par_path, root, engine, shape, precision, breach=False, options=None):
    """Checkpoints for this run, or None when it neither writes nor resumes a restart file."""
    from .deckio import read_par
    par = read_par(par_path)
    if RESUME is None and par.get("restartint") in (None, True, "") and \
            par.get("restartfile") in (None, True, ""):
        return None
    ck = Checkpoints(par_path, par, root, engine, shape, precision, breach, options)
    return ck if ck.active else None
