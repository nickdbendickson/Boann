"""Boann 16.1.4: runs that all need a CPU library nobody has built yet share one build.

Three workers of a batch tool started their first dams after an update together. Each compiled
the library; on Windows the first to finish loaded its copy and the others could not put theirs
over a loaded DLL, so one went on to the one-core build and the last stopped with "built the CPU
library but could not replace the cached copy".

- boann_cpu_build_threads_build_once: threads of one process compile as often as one thread does
  and all get the same library.
- boann_cpu_build_uses_the_copy_another_process_published: where the library cannot be replaced
  because another process put its own there and has it open, that copy is used: the same library
  and the same ".failed" marks as a build alone (none, and no one-core build, where the compiler
  has OpenMP).
- boann_cpu_build_still_says_when_the_copy_cannot_be_replaced: with nothing usable there, the old
  message stays.
"""
import os
import shutil
import tempfile
import threading

from boann.hydro import backends as mfb
from common import Skip


class _FreshCache:
    """An empty build cache and no prebuilt library, counting the compiler's runs."""

    def __enter__(self):
        if not mfb.find_compiler():
            raise Skip("no C++ compiler for the CPU build")
        self.dirs = [tempfile.mkdtemp(prefix="boann_once_"), tempfile.mkdtemp(prefix="boann_once_")]
        self.was = (mfb.PREBUILT_DIR, os.environ.get("DAMSAFETY_MF_CACHE"), mfb.cpu_build_command,
                    mfb.PUBLISH_WAIT_S, os.replace)
        mfb.PREBUILT_DIR, os.environ["DAMSAFETY_MF_CACHE"] = self.dirs
        self.cache = self.dirs[1]
        self.builds = []
        real = self.was[2]

        def counted(*a, **k):
            self.builds.append(k.get("openmp"))
            return real(*a, **k)

        mfb.cpu_build_command = counted
        return self

    def __exit__(self, *exc):
        mfb.PREBUILT_DIR, cache, mfb.cpu_build_command, mfb.PUBLISH_WAIT_S, os.replace = self.was
        if cache is None:
            os.environ.pop("DAMSAFETY_MF_CACHE", None)
        else:
            os.environ["DAMSAFETY_MF_CACHE"] = cache
        for d in self.dirs:
            shutil.rmtree(d, True)

    def libraries(self):
        return sorted(n for n in os.listdir(self.cache) if n.endswith(mfb.library_ext()))

    def marks(self):
        """The ".failed" marks: one for OpenMP where this compiler has none, else none."""
        return sorted(n for n in os.listdir(self.cache) if n.endswith(".failed"))


def test_boann_cpu_build_threads_build_once():
    with _FreshCache() as one:
        alone = os.path.basename(mfb.build_cpu_library(mfb.FV_SPEC))
        n_alone = len(one.builds)
    with _FreshCache() as c:
        got, errs = [], []
        go = threading.Barrier(3)

        def work():
            try:
                go.wait()
                got.append(mfb.build_cpu_library(mfb.FV_SPEC))
            except Exception as e:                      # a thread's error must reach the assert
                errs.append(e)

        threads = [threading.Thread(target=work) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errs, errs
        assert len(got) == 3 and len(set(got)) == 1, got
        assert os.path.basename(got[0]) == alone, (got[0], alone)
        assert len(c.builds) == n_alone, (c.builds, n_alone)
        assert c.libraries() == [alone], c.libraries()      # no temporary build left behind
        assert mfb._cache_verified(got[0])


def _refuse_replace(publish):
    """os.replace as Windows answers over a library that is open in another process; publish:
    that process's copy is put there first, with its hash, as it would have been."""
    def replace(src, dst):
        if publish:
            shutil.copyfile(src, dst)
            mfb._write_cache_hash(dst)
        raise PermissionError(13, "Access is denied", src, 5, dst)
    return replace


def test_boann_cpu_build_uses_the_copy_another_process_published():
    with _FreshCache() as one:
        alone = os.path.basename(mfb.build_cpu_library(mfb.FV_SPEC))
        n_alone, marks_alone = len(one.builds), one.marks()
    with _FreshCache() as c:
        os.replace = _refuse_replace(publish=True)
        said = []
        out = mfb.build_cpu_library(mfb.FV_SPEC, log=said.append)
        # the library a build alone gives: not the one-core build where the compiler has OpenMP,
        # and no ".failed" mark that a build alone does not leave
        assert os.path.basename(out) == alone, (out, alone)
        assert len(c.builds) == n_alone, (c.builds, n_alone)
        assert c.marks() == marks_alone, (c.marks(), marks_alone)
        assert mfb._cache_verified(out)
        assert not any("could not replace" in s for s in said), said


def test_boann_cpu_build_still_says_when_the_copy_cannot_be_replaced():
    with _FreshCache():
        mfb.PUBLISH_WAIT_S = 0.2
        os.replace = _refuse_replace(publish=False)
        try:
            mfb.build_cpu_library(mfb.FV_SPEC)
        except mfb.BackendError as e:
            assert "could not replace the cached copy" in str(e), e
        else:
            raise AssertionError("a library that could not be put in the cache was returned")
