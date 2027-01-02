"""One team of threads for a batch of steps on the CPU build: mf_batch and mf_team in mf_shim.h
(Boann 17.1.5; every solver since 18.0.1).

Up to 17.1.4 every dispatch that went over the cores started a team of threads of its own and
joined it again, two to seven times a step. FV1, FV2, fv2h, DG2 and ACC (17.1.5), and NIT, the
sub-grid FV and the two quadtree solvers (18.0.1), now run the steps of one batch in one team: the
thread that was called runs the steps, the others wait for a dispatch to be made known, take rows
of it, and go to sleep when none has come for a while. The result must not know: every thread of
every dispatch is called exactly once, by whichever core.

Three builds beside the shipped one make the rare orders of events common: one whose threads go
to sleep the moment they have nothing to do (MF_AWAKE_US=0: every dispatch has to wake them), one
whose threads give their core away, or hold it a while, at every joint of the team's own code
(MF_TEAM_JITTER), and one without the team (MF_NO_TEAM).

- boann_cpu_team_calls_every_thread_of_every_dispatch_once: batches of dispatches through a test
  hook (mf_team_selftest), for the finite-volume solvers' tile marks and for ACC's, with a plan
  and without, on 2, 3, 4, 7 and 16 threads (more than most machines have cores, so that threads
  are put aside in the middle of a row). The dispatches of a batch are of two kinds taken in
  turn, as a step's kernels are, and each thread of a dispatch keeps its core busy for a
  different while, so the rows end in another order every time. After every dispatch the counts
  must stand at exactly that dispatch's number more for the threads the marks allow and at
  nothing for the others. On the shipped build, the sleepy one with a master that idles between
  the steps, the jittery one, with the team switched off, and on the build without it. The other
  threads do take rows (the master is not left to run them all), they sleep when a batch leaves
  them idle, and a dispatch after a batch has no team.
- boann_cpu_team_floods_are_the_same_with_the_team_and_without: every result file of a valley
  flood is the same byte for byte, and the volumes booked are the same, for ACC (float64 and
  float32), FV1, FV2, fv2h, DG2, NIT (float64 and float32), the sub-grid FV, the quadtree FV and
  the quadtree ACC (float64 and float32): the team on 1, 2, 3, 4 and 13 threads, and the jittery
  build on 4 and 13, against the run that starts a team for every dispatch (DAMSAFETY_MF_TEAM=0).
  NIT and the sub-grid FV share the rows of their coarse grid, so their flood is on a grid whose
  coarse one is large enough to go over the cores; and every solver's floods must have made teams.
- boann_cpu_team_is_one_team_a_batch_not_one_a_dispatch: when a team is made, counted exactly
  through the hook: none for a batch whose dispatches stay on one core, one from the step after
  the first dispatch that wants the cores, one from the first step on when the batch before
  ended with its team at work. And a flood does run in teams: most of its dispatches that go
  over the cores go over a batch's team, a team serves many dispatches, and with
  DAMSAFETY_MF_TEAM=0 no team is made at all.
- boann_cpu_team_under_the_thread_sanitizer: the team's own code, with plain threads in place of
  the OpenMP runtime's, makes some thousands of passes of two kinds over two grids without a lock
  (tests/cpu_team_tsan.cpp), as shipped, sleepy, jittery and both. The thread sanitizer must have
  nothing to report and the grids must be those of the same passes made on one thread. Linux with
  g++ only, where the sanitizer is at hand; a skip elsewhere.
- boann_cpu_team_leaves_the_kernel_loops_their_helpers: with the team's code in the file, GCC's
  allowance for the growth of a file ran out before four of ACC's helpers had been built into the
  kernels, and one core lost 3 to 4 % (FV1, FV2 and DG2 had been calling their Riemann solver and
  slopes that way all along). mf_rows now builds a kernel's loop over a row with all that the
  kernel calls (mf_span). In the libraries as built here, no such loop calls one of the helpers
  that every wet face or cell goes through, and ACC's loops do call the three helpers of rare
  faces that its driver keeps out of them. The same for NIT's two face helpers, which mf_span
  alone does not take (the compiler has made clones of them by then): its drivers declare them
  always_inline, and without that one core took 16 % more instructions in the team. And NIT's
  loops call the two helpers of rare work that its drivers keep out of them. Linux with GCC and
  objdump; a skip elsewhere.

That the files are the same on 1, 3 and 4 cores for every solver is test_boann_pcores.py; which
threads a plan calls is test_boann_cpu_rows.py.
"""
import ctypes
import faulthandler
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from boann.hydro import acc9_backend as ab
from boann.hydro import backends as be
from boann.hydro import nit_backend as nb
from boann.hydro import subfv_backend as sb
from boann.hydro import cli
from boann.hydro.cases import valley_deck
from common import Skip, same_files
from test_boann_cpu_rows import TS, _allowed, _grid_allowed, _marks, _p
from test_boann_pcores import _Env, _need_omp_build

HERE = os.path.dirname(os.path.abspath(__file__))
SLEEPY = "-DMF_AWAKE_US=0"          # threads of a team sleep as soon as they have nothing to do
JITTER = "-DMF_TEAM_JITTER=1"       # threads give their core away at the joints of the team's code
NO_TEAM = "-DMF_NO_TEAM=1"
STATS = ("steps", "injected_m3", "rain_m3", "outflow_m3", "final_volume_m3", "clipped_m3",
         "mass_error_m3")
SOLVERS = (("acc", None, ab.ACC9_SPEC), ("acc", "single", ab.ACC9_GPU_SPEC),
           ("fv", None, be.FV_SPEC), ("fv2", None, be.FV2_SPEC), ("fv2h", None, be.FV2H_SPEC),
           ("dg2", None, be.DG2_SPEC),
           ("nit", None, nb.NIT_SPEC), ("nit", "single", nb.NIT_SPEC_F32),
           ("subfv", None, sb.SUBFV_SPEC), ("fvq", None, be.FVQ_SPEC),
           ("accq", None, ab.ACCQ_SPEC), ("accq", "single", ab.ACCQ_GPU_SPEC))
ROUNDS, STEPS = 2, 9                # the batches of one case of the first test, and their steps


class _Flags:
    """be.CPU_FLAGS with more flags (one string, blanks between them): another library, cached
    under another name."""

    def __init__(self, flags):
        self.flags = tuple(flags.split())

    def __enter__(self):
        self.was = be.CPU_FLAGS
        be.CPU_FLAGS = tuple(self.was) + self.flags

    def __exit__(self, *exc):
        be.CPU_FLAGS = self.was


class _Limit:
    """Threads that wait for each other can wait for ever when the code is wrong. Then the run ends
    here, with every thread's traceback, and not hours later at the CI job's own limit."""

    def __init__(self, seconds=2700):
        self.seconds = seconds

    def __enter__(self):
        faulthandler.dump_traceback_later(self.seconds, exit=True)

    def __exit__(self, *exc):
        faulthandler.cancel_dump_traceback_later()


def _cores():
    """The cores this process may run on."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def _lib(spec=be.FV_SPEC):
    lib = ctypes.CDLL(be.build_cpu_library(spec))
    if not hasattr(lib, "mf_team_selftest"):
        raise Skip("this CPU library has no mf_team_selftest")
    u32p = ctypes.POINTER(ctypes.c_uint32)
    u32 = ctypes.c_uint32
    lib.mf_team_selftest.argtypes = [ctypes.c_int, u32p, u32, u32, u32, u32, u32, u32, u32, u32,
                                     ctypes.c_int, u32p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_int]
    lib.mf_team_selftest.restype = ctypes.c_longlong
    lib.mf_rows_selftest.argtypes = [ctypes.c_int, u32p, u32, u32, u32, u32, u32, u32, u32, u32,
                                     ctypes.c_int, u32p, u32p, ctypes.c_int]
    lib.mf_rows_selftest.restype = ctypes.c_longlong
    lib.mf_team_stat.argtypes = [ctypes.c_int]
    lib.mf_team_stat.restype = ctypes.c_longlong
    lib.mf_team_on.argtypes = [ctypes.c_int]
    lib.mf_team_on.restype = ctypes.c_int
    lib.mf_threads.argtypes = [ctypes.c_int]
    lib.mf_threads.restype = ctypes.c_int
    return lib


def _stat(lib):
    """(teams made, dispatches a team ran, dispatches with a region of their own, sleeps, rows of
    the teams' dispatches, those of them that a thread other than the master ran)"""
    return tuple(int(lib.mf_team_stat(k)) for k in range(6))


def _since(lib, before):
    return tuple(b - a for a, b in zip(before, _stat(lib)))


def _batches(lib, marks, wc, wr, w, hgt, plan, grid=None, rounds=ROUNDS, steps=STEPS, work=24,
             idle=0):
    """rounds batches of steps dispatches of w x hgt threads; the count of each thread at the end,
    and the library's count of wrong counts after any dispatch."""
    calls = np.zeros((hgt, w), dtype=np.uint32)
    marks = np.ascontiguousarray(marks, dtype=np.uint32)
    c0, r0, nc = grid if grid is not None else (0, 0, 0)
    bad = lib.mf_team_selftest(0 if grid is None else 1, _p(marks), wc, wr, TS, c0, r0, nc, w, hgt,
                               plan, _p(calls), rounds, steps, work, idle)
    return calls, int(bad)


def _added(rounds=ROUNDS, steps=STEPS):
    """What a thread's count stands at after those batches: the dispatches of a batch add 1 and 3
    in turn."""
    return rounds * sum(3 if s & 1 else 1 for s in range(steps))


def _stress(lib, cores_list, rng, idle=0):
    """The dispatches of the first test on one library."""
    nx, ny = 240, 171                      # ACC's grid for the marks of kind 1
    nc, nr = nx // TS + 1, ny // TS + 1
    n = _added()
    for cores in cores_list:
        got = lib.mf_threads(cores)
        for wc, wr, share in ((160, 96, 0.3), (203, 131, 1.0), (64, 201, 0.06), (97, 8, 1.0)):
            ton = _marks(rng, wc, wr, share)
            for w, hgt in ((wc, wr), (wc + 1, wr + 1)):
                for plan in (1, 0):
                    calls, bad = _batches(lib, ton, wc, wr, w, hgt, plan, idle=idle)
                    what = "{} threads, window {} x {}, marks {:.0%}, grid {} x {}, plan {}".format(
                        got, wc, wr, share, w, hgt, plan)
                    assert bad == 0, what + ": {} counts were wrong after a dispatch".format(bad)
                    want = _allowed(ton, w, hgt) if plan else np.ones((hgt, w), dtype=bool)
                    assert np.array_equal(calls, np.where(want, n, 0)), \
                        what + ": not every allowed thread in every dispatch, and no other"
        for c0, r0, wc, wr, share in ((13, 5, 200, 160, 0.4), (139, 90, nx - 139, ny - 90, 1.0)):
            run = (rng.random_sample((nr, nc)) < share).astype(np.uint32)
            for w, hgt in ((wc, wr), (wc + 1, wr + 1)):
                calls, bad = _batches(lib, run, wc, wr, w, hgt, 1, grid=(c0, r0, nc), idle=idle)
                what = "{} threads, ACC window {} x {} at ({}, {}), grid {} x {}".format(
                    got, wc, wr, c0, r0, w, hgt)
                assert bad == 0, what + ": {} counts were wrong after a dispatch".format(bad)
                assert np.array_equal(calls, np.where(_grid_allowed(run, c0, r0, w, hgt), n, 0)), what


def _quick(lib, cores_list, rng):
    """Some hundreds of dispatches with no work in them, one on the heels of the other: a thread
    that comes late to one is still looking through its counters when the next is made known.
    With a plan cut for the team's cores (1), for one core more (2) and one fewer (3), whose
    blocks the team must not take, and with no plan (0)."""
    rounds, steps = 3, 150
    for cores in cores_list:
        got = lib.mf_threads(cores)
        for wc, wr, share, plan in ((64, 40, 1.0, 1), (48, 90, 0.6, 2), (56, 73, 0.8, 3),
                                    (70, 64, 1.0, 0)):
            ton = _marks(rng, wc, wr, share)
            for w, hgt in ((wc, wr), (wc + 1, wr + 1)):
                calls, bad = _batches(lib, ton, wc, wr, w, hgt, plan, rounds=rounds, steps=steps,
                                      work=0)
                what = "{} threads, {} quick dispatches of {} x {}, plan {}".format(
                    got, rounds * steps, w, hgt, plan)
                assert bad == 0, what + ": {} counts were wrong after a dispatch".format(bad)
                want = _allowed(ton, w, hgt) if plan else np.ones((hgt, w), dtype=bool)
                assert np.array_equal(calls, np.where(want, _added(rounds, steps), 0)), what


def _short(lib, cores_list, rng):
    """Some hundreds of batches of two quick dispatches each: a team is ended while its threads
    are on their way to sleep (where they sleep at once), and begun while the threads of the one
    before are leaving."""
    rounds, steps = 300, 2
    for cores in cores_list:
        got = lib.mf_threads(cores)
        for wc, wr, plan in ((64, 40, 1), (70, 64, 0)):
            ton = _marks(rng, wc, wr, 1.0)
            calls, bad = _batches(lib, ton, wc, wr, wc, wr, plan, rounds=rounds, steps=steps, work=0)
            what = "{} threads, {} batches of {} quick dispatches of {} x {}, plan {}".format(
                got, rounds, steps, wc, wr, plan)
            assert bad == 0, what + ": {} counts were wrong after a dispatch".format(bad)
            assert np.all(calls == _added(rounds, steps)), what


def _others_took_rows(d, what):
    """d: the team's numbers for a stretch of work (_since). Dispatches went over a team, and the
    master was not left to run nearly every row of them (where there is a second core to run one)."""
    assert d[0] > 0 and d[1] > 0 and d[4] > 0, "{}: no dispatch went over a team: {}".format(what, d)
    if _cores() >= 2:
        assert 10 * d[5] >= d[4], \
            "{}: the other threads ran {} of the {} rows of the teams' dispatches".format(what, d[5], d[4])


def test_boann_cpu_team_calls_every_thread_of_every_dispatch_once():
    _need_omp_build()
    with _Limit():
        with _Env(DAMSAFETY_MF_OPENMP="1"):
            # as shipped: the threads stay awake between the dispatches of a batch
            lib = _lib()
            was = lib.mf_threads(0)
            rng = np.random.RandomState(41)
            try:
                lib.mf_team_on(1)
                before = _stat(lib)
                _stress(lib, (2, 3, 4, 7, 16), rng)
                _quick(lib, (2, 4, 7, 16), rng)
                _short(lib, (2, 4, 16), rng)
                _others_took_rows(_since(lib, before), "as shipped")
                # more threads asked for than a team has blocks (256): the team is made of 256, and a
                # plan cut for the 300 is run in blocks of equal height
                if lib.mf_threads(300) == 300:
                    ton = _marks(rng, 160, 96, 0.5)
                    for plan in (1, 0):
                        calls, bad = _batches(lib, ton, 160, 96, 161, 97, plan, work=4)
                        want = _allowed(ton, 161, 97) if plan else np.ones((97, 161), dtype=bool)
                        assert bad == 0 and np.array_equal(calls, np.where(want, _added(), 0)), \
                            "300 threads, plan {}: {} counts were wrong after a dispatch".format(plan, bad)
                # a dispatch that is in no batch has no team: it makes a region of its own
                lib.mf_threads(4)
                ton = np.ones((12, 20), dtype=np.uint32)
                calls = np.zeros((96, 160), dtype=np.uint32)
                before = _stat(lib)
                assert lib.mf_rows_selftest(0, _p(ton), 160, 96, TS, 0, 0, 0, 160, 96, 1, _p(calls),
                                            None, 0) == 0
                d = _since(lib, before)
                assert d[:3] == (0, 0, 1) and np.all(calls == 1), \
                    "a dispatch after a batch went over that batch's team: {}".format(d)
                # a master that idles for long between the steps: the others go to sleep meanwhile,
                # and each dispatch wakes them. 3 ms is fifteen times MF_AWAKE_US, but how long a
                # thread really takes to go to sleep is the machine's affair: once it offers its
                # core between looks, it reads the clock only after every 32nd offer, and an offer
                # lasts as long as whoever takes the core keeps it (macOS puts the thread that
                # offered below every other one for up to 10 ms). Where an offer takes 100 us or
                # more, no thread sleeps in twelve idles of 3 ms: a Mac runner did that once, with
                # the numbers a Linux machine gives when its sched_yield is made that slow. So the
                # idle grows until a thread has slept, and only a team none of whose threads sleeps
                # in a whole second with nothing to do fails.
                for idle, rounds, steps in ((3000, 3, 4), (30000, 2, 4), (1000000, 1, 3)):
                    before = _stat(lib)
                    calls, bad = _batches(lib, ton, 160, 96, 160, 96, 1, rounds=rounds, steps=steps,
                                          idle=idle)
                    d = _since(lib, before)
                    assert bad == 0 and np.all(calls == _added(rounds, steps)), \
                        (idle, bad, calls.min(), calls.max())
                    if d[3] > 0:
                        break
                assert d[3] > 0, "no thread of an idle team went to sleep: {}".format(d)
                _others_took_rows(d, "after the team slept")
                # the team switched off: every dispatch over the cores makes a region of its own
                lib.mf_team_on(0)
                before = _stat(lib)
                _stress(lib, (3, 4), rng)
                d = _since(lib, before)
                assert d[0] == 0 and d[1] == 0 and d[2] > 0, \
                    "switched off, a team was made all the same: {}".format(d)
            finally:
                lib.mf_team_on(1)
                lib.mf_threads(was)
            # threads that sleep at once, and a master that idles between the steps: every dispatch
            # has to wake the team. Then threads that give their cores away at the team's joints, and
            # both at once.
            for flag, cores_list, idle in ((SLEEPY, (2, 4, 7), 150), (JITTER, (2, 3, 4, 7, 16), 0),
                                           (SLEEPY + " " + JITTER, (2, 5, 16), 0)):
                with _Flags(flag):
                    lib = _lib()
                    was = lib.mf_threads(0)
                    try:
                        before = _stat(lib)
                        _stress(lib, cores_list, rng, idle=idle)
                        _quick(lib, cores_list, rng)
                        _short(lib, cores_list, rng)
                        d = _since(lib, before)
                        _others_took_rows(d, "built with " + flag)
                        assert SLEEPY not in flag or d[3] > 0, \
                            "no thread of a team went to sleep: {}".format(d)
                    finally:
                        lib.mf_threads(was)
            # a build without the team
            with _Flags(NO_TEAM):
                lib = _lib()
                was = lib.mf_threads(0)
                try:
                    before = _stat(lib)
                    _stress(lib, (3, 4), rng)
                    d = _since(lib, before)
                    assert d[0] == 0 and d[1] == 0, d
                finally:
                    lib.mf_threads(was)


def _flood(d, name, solver, precision, threads, team):
    f = os.path.join(d, name)
    # (NIT and the sub-grid FV share their coarse grid's rows, a quarter of the cells each way: a
    # grid that gives them rows enough to go over the cores)
    par = valley_deck(f, ny=300, nx=420, sim_s=500.0) if solver in ("nit", "subfv") \
        else valley_deck(f, ny=110, nx=170, sim_s=700.0)
    with _Env(DAMSAFETY_MF_OPENMP="1", DAMSAFETY_MF_THREADS=str(threads),
              DAMSAFETY_MF_TEAM=None if team else "0"):
        st = cli.run(par, solver=solver, backend="cpu", quiet=True, precision=precision)
    return st, os.path.join(f, "results")


def _teams_on_again():
    """(a flood run with DAMSAFETY_MF_TEAM=0 leaves its library switched off for this process)"""
    with _Env(DAMSAFETY_MF_OPENMP="1"):
        for _solver, _precision, spec in SOLVERS:
            ctypes.CDLL(be.build_cpu_library(spec)).mf_team_on(1)


def test_boann_cpu_team_floods_are_the_same_with_the_team_and_without():
    _need_omp_build()
    with _Limit():
        d = tempfile.mkdtemp(prefix="boann_team_")
        try:
            for solver, precision, spec in SOLVERS:
                tag = solver + ("32" if precision else "")
                s0, f0 = _flood(d, tag + "_off", solver, precision, 4, False)
                for flag, threads_list in (("", (1, 2, 3, 4, 13)), (JITTER, (4, 13))):
                    with _Flags(flag):
                        with _Env(DAMSAFETY_MF_OPENMP="1"):
                            lib = _lib(spec)
                        base = _stat(lib)
                        for threads in threads_list:
                            what = "{} on {} threads {}".format(tag, threads, flag)
                            st, f = _flood(d, "{}_{}{}".format(tag, threads, "j" if flag else ""),
                                           solver, precision, threads, True)
                            same_files(f0, f)
                            for k in STATS:     # (a solver without rain or clipping has no such total)
                                assert st.get(k) == s0.get(k), (what, k, st.get(k), s0.get(k))
                            assert st["steps"] > 0 and "final_volume_m3" in st, (what, sorted(st))
                        now = _stat(lib)
                        assert now[0] > base[0] and now[1] > base[1], \
                            "{} {}: the floods made no team ({} -> {})".format(tag, flag, base, now)
        finally:
            _teams_on_again()
            shutil.rmtree(d, True)


def test_boann_cpu_team_is_one_team_a_batch_not_one_a_dispatch():
    _need_omp_build()
    with _Limit():
        # counted exactly, through the hook: a window whose dispatch wants the cores (all of its
        # 15,360 cells are called) and one whose dispatch stays on one core (576 cells)
        with _Env(DAMSAFETY_MF_OPENMP="1"):
            lib = _lib()
        was = lib.mf_threads(0)
        try:
            lib.mf_team_on(1)
            lib.mf_threads(4)
            big = (np.ones((12, 20), dtype=np.uint32), 160, 96, 160, 96, 1)
            small = (np.ones((3, 3), dtype=np.uint32), 24, 24, 24, 24, 1)

            def run(case, rounds, steps):
                before = _stat(lib)
                calls, bad = _batches(lib, *case, rounds=rounds, steps=steps, work=2)
                assert bad == 0 and np.all(calls == _added(rounds, steps)), (bad, calls.min(), calls.max())
                return _since(lib, before)[:3]

            run(small, 2, 3)                     # (whatever ran on this thread before: none at work now)
            assert run(small, 2, 3) == (0, 0, 0), "batches on one core made a team"
            # the first batch's first dispatch makes a region of its own and the team begins at the
            # next step; the two batches after it begin in a team
            assert run(big, 3, 4) == (3, 11, 1)
            # a batch with nothing for its team tells the next one to begin without
            assert run(small, 2, 3) == (1, 0, 0)
            # a batch that ends with its first dispatch over the cores makes no team, and tells the
            # next one to begin in one
            assert run(big, 3, 1) == (2, 2, 1)
            assert run(small, 1, 3) == (1, 0, 0)
            # switched off in the middle: no team from the next batch on
            lib.mf_team_on(0)
            assert run(big, 2, 3) == (0, 0, 6)
        finally:
            lib.mf_team_on(1)
            lib.mf_threads(was)
        d = tempfile.mkdtemp(prefix="boann_team_")
        try:
            for solver, precision, spec in (SOLVERS[0], SOLVERS[2]):
                with _Env(DAMSAFETY_MF_OPENMP="1"):
                    lib = _lib(spec)
                a = _stat(lib)
                _flood(d, solver + "_on", solver, precision, 4, True)
                b = _stat(lib)
                teams, over, own = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                assert teams > 0, (solver, a, b)
                assert over > 4 * teams, "{}: {} dispatches over {} teams".format(solver, over, teams)
                assert over > 4 * own, \
                    "{}: {} dispatches over a team, {} with a region of their own".format(solver, over, own)
                _others_took_rows(tuple(y - x for x, y in zip(a, b)), solver + " flood")
                _flood(d, solver + "_off", solver, precision, 4, False)
                c = _stat(lib)
                assert c[0] == b[0] and c[1] == b[1] and c[2] > b[2], (solver, b, c)
        finally:
            _teams_on_again()
            shutil.rmtree(d, True)


def test_boann_cpu_team_under_the_thread_sanitizer():
    if not sys.platform.startswith("linux"):
        raise Skip("the thread sanitizer run is made on Linux")
    cxx = shutil.which("g++")
    if not cxx:
        raise Skip("no g++ for the thread sanitizer build")
    d = tempfile.mkdtemp(prefix="boann_team_tsan_")
    try:
        # (threads, passes, and the passes to a team where not about 40)
        for flag, runs in (("", (("6", "6000"), ("2", "2000"), ("13", "2000"))),
                           (SLEEPY, (("5", "3000", "6"),)),
                           (JITTER, (("6", "6000"), ("3", "3000"), ("13", "2000", "9"))),
                           (SLEEPY + " " + JITTER, (("4", "4000", "4"), ("9", "2000", "3")))):
            exe = os.path.join(d, "cpu_team_tsan" + re.sub(r"\W", "", flag))
            cmd = [cxx, "-std=c++14", "-O1", "-g", "-fsanitize=thread", "-fopenmp",
                   "-I", os.path.dirname(be.SHIM), os.path.join(HERE, "cpu_team_tsan.cpp"),
                   "-o", exe] + flag.split()
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if r.returncode != 0:
                if "tsan" in r.stderr or "sanitize" in r.stderr:
                    raise Skip("this g++ has no thread sanitizer: " + r.stderr.strip()[-200:])
                raise AssertionError("cpu_team_tsan.cpp did not compile:\n" + r.stderr[-3000:])
            for args in runs:
                r = subprocess.run([exe] + list(args), capture_output=True, text=True, timeout=600)
                if "unexpected memory mapping" in r.stderr or "FATAL: ThreadSanitizer" in r.stderr:
                    raise Skip("the thread sanitizer cannot start here: " + r.stderr.strip()[-200:])
                what = "cpu_team_tsan {} {}".format(" ".join(args), flag)
                assert "ThreadSanitizer" not in r.stderr, what + ":\n" + r.stderr[-4000:]
                assert r.returncode == 0 and " 0 cells differ" in r.stdout, \
                    what + ": " + r.stdout[-400:] + r.stderr[-400:]
                m = re.search(r"(\d+) passes in \d+ teams, (\d+) over a team, \d+ sleeps, "
                              r"(\d+) of \d+ rows", r.stdout)
                assert m and m.group(1) == m.group(2) and int(m.group(3)) > 0, \
                    what + ": not every pass went over a team, or the master ran every row: " + r.stdout
    finally:
        shutil.rmtree(d, True)


# The helpers that every wet face or cell of a solver goes through: a kernel's loop over a row
# holds them, it does not call them. And the helpers of rare faces that ACC's drivers and NIT's
# keep calls.
_A9_HOT = ("a9_face", "a9_fric", "a9_bface", "a9_zfind", "a9_shown")
_A9_RARE = ("a9_bridge", "a9_culverts", "a9_share")
_NIT_HOT = ("nit_face_p", "nit_drop_p", "nit_face_dry")
_NIT_RARE = ("nit_structure", "nit_culverts")
HELPERS = ((ab.ACC9_SPEC, _A9_HOT, _A9_RARE), (ab.ACC9_GPU_SPEC, _A9_HOT, _A9_RARE),
           (be.FV_SPEC, ("mf_hllc", "mf_srm"), ()),
           (be.FV2_SPEC, ("mf_hllc", "mf_slopes", "mf_open"), ()),
           (be.DG2_SPEC, ("mf_hllc", "mf_srm", "mf_visc_open", "mf_dg2_fric"), ()),
           (nb.NIT_SPEC, _NIT_HOT, _NIT_RARE), (nb.NIT_SPEC_F32, _NIT_HOT, _NIT_RARE))


def _loop_calls(lib, objdump):
    """{kernel: the functions that its loop over a row calls, by name} for a CPU library: the
    calls inside the library's mf_span functions."""
    r = subprocess.run([objdump, "-d", "-C", "--no-show-raw-insn", lib], capture_output=True,
                       text=True, timeout=300)
    if r.returncode != 0:
        raise Skip("objdump cannot read the CPU library: " + r.stderr.strip()[-200:])
    calls, kernel = {}, None
    for line in r.stdout.splitlines():
        m = re.match(r"^[0-9a-f]+ <(.*)>:$", line)
        if m:
            k = re.search(r"&\(?(k_\w+)", m.group(1))
            kernel = k.group(1) if k and "mf_span<" in m.group(1) else None
            if kernel:
                calls.setdefault(kernel, set())
            continue
        # (a call, or a jump to another function's start; a jump within the function has an offset)
        m = re.search(r"\b(?:callq?|jmpq?|bl|b)\s+[0-9a-f]+ <(.*)>$", line)
        if m and kernel and not re.search(r"\+0x[0-9a-f]+$", m.group(1)):
            calls[kernel].add(re.sub(r"[(@].*", "", m.group(1)).strip())
    return calls


def test_boann_cpu_team_leaves_the_kernel_loops_their_helpers():
    if not sys.platform.startswith("linux"):
        raise Skip("the kernels' loops are looked at on Linux")
    _need_omp_build()
    cxx, objdump = be.find_compiler(), shutil.which("objdump")
    if not cxx or not objdump:
        raise Skip("no compiler, or no objdump, to look at the CPU library with")
    version = subprocess.run([cxx, "--version"], capture_output=True, text=True, timeout=60).stdout
    if "Free Software Foundation" not in version or "clang" in version:
        raise Skip("mf_span builds the helpers in for GCC only: " + version.splitlines()[0][:80])
    with _Env(DAMSAFETY_MF_OPENMP="1"):
        for spec, hot, rare in HELPERS:
            source = spec.text(spec.kernel_source)
            for name in hot + rare:
                assert re.search(r"^inline\b[^\n(]*\b" + name + r"\(", source, re.M), \
                    "{}: the kernel source has no helper {} any more".format(spec.name, name)
            calls = _loop_calls(be.build_cpu_library(spec), objdump)
            assert len(calls) >= 4, \
                "{}: only {} kernels have a loop of their own (mf_span)".format(spec.name, sorted(calls))
            for kernel, names in sorted(calls.items()):
                held = sorted(n for n in names if n in hot)
                assert not held, \
                    "{}: the loop of {} calls {} (helpers that every wet cell goes through)".format(
                        spec.name, kernel, ", ".join(held))
            called = set().union(*calls.values())
            for name in rare:
                assert name in called, \
                    "{}: {} is built into a kernel's loop, not called from it".format(spec.name, name)
