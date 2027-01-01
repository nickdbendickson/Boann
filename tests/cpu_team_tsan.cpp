// The batch team of the CPU build (mf_team in boann/hydro/mf_shim.h, Boann 17.1.5) on its own,
// for the thread sanitizer. tests/test_boann_cpu_team.py compiles this file with
// -fsanitize=thread and runs it; it is no part of the engine.
//
// The team's threads are plain std::threads here, which the sanitizer can follow from start to
// end (it cannot see inside an OpenMP runtime). The main thread is the master: it dispatches
// `jobs` passes over two grids through mf_rows, as a kernel's dispatch does, in teams of some
// `batch` passes each, as the batches of a run are (a team is started, its threads wait for work,
// and it is ended while some of them are on their way to sleep). A pass reads three rows of one
// grid and writes one row of the other, with no lock and no atomic, which is sound only if the
// team runs every row of a pass exactly once, lets no row of an earlier pass run late, and ends a
// pass before the next begins. The passes are of two kinds, taken in turn, each with a rule and a
// row function of its own, as the kernels of a step are: a row of one pass run as a row of the
// other would show in the grids. The sanitizer reports any two threads that touch a cell without
// that order; and the grids must come out as the same passes made on one thread.
//
// usage: cpu_team_tsan [threads [jobs [batch]]]    exit 0: the grids agree (the sanitizer sets
//                                                  its own exit code when it has a report)
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

// (mf_shim.h defines a few words of the kernel language away, and one of them is the last word of
// this type's name: it gets another name before the shim is read)
typedef std::thread worker_t;

#include "mf_shim.h"

static const uint W = 48, HMAX = 80, TS = 8;

// row y of dst from rows y - 1, y, y + 1 of src (the first and last row stand in for the rows
// beyond them), columns x0 to x1 - 1: the rule of the passes with an even number, and of the others
static inline void pass_even(const std::vector<uint>& src, std::vector<uint>& dst, uint hgt, uint y,
                             uint x0, uint x1, uint j) {
    const uint n = y > 0u ? y - 1u : y, s = y + 1u < hgt ? y + 1u : y;
    for (uint x = x0; x < x1 && x < W; ++x) {
        dst[y * W + x] = src[n * W + x] + 3u * src[y * W + x] + src[s * W + x] + j;
    }
}
static inline void pass_odd(const std::vector<uint>& src, std::vector<uint>& dst, uint hgt, uint y,
                            uint x0, uint x1, uint j) {
    const uint n = y > 0u ? y - 1u : y, s = y + 1u < hgt ? y + 1u : y;
    for (uint x = x0; x < x1 && x < W; ++x) {
        dst[y * W + x] = (src[n * W + x] ^ (src[s * W + x] >> 3)) + 5u * src[y * W + x] + 7u * j + y;
    }
}

int main(int argc, char** argv) {
    const int threads = argc > 1 ? atoi(argv[1]) : 6;
    const int jobs = argc > 2 ? atoi(argv[2]) : 3000;
    const int batch = argc > 3 ? atoi(argv[3]) : 40;
    if (threads < 2 || threads > MF_MAX_BLOCKS || jobs < 1 || batch < 1) {
        fprintf(stderr, "usage: cpu_team_tsan [threads 2..%d [jobs [batch]]]\n", MF_MAX_BLOCKS);
        return 2;
    }
    std::vector<uint> a(W * HMAX), b(W * HMAX), ra, rb;
    for (uint i = 0; i < W * HMAX; ++i) a[i] = i * 2654435761u;
    ra = a;
    rb = b;

    // every tile marked: a plan whose rows call every cell, in `threads` blocks; and the same plan
    // cut for one thread more and for one fewer, which the team must not take its blocks from
    const uint ntx = W / TS, nty = HMAX / TS;
    std::vector<uint> ton(ntx * nty, 1u);
    mf_plan plan, more, fewer;
    plan.build(ton.data(), ntx, nty, TS, W, HMAX, threads);
    more.build(ton.data(), ntx, nty, TS, W, HMAX, threads + 1);
    fewer.build(ton.data(), ntx, nty, TS, W, HMAX, threads - 1);

    uint seed = 12345u;
    int j = 0, teams = 0;
    while (j < jobs) {
        // one team: 1 to 2 * batch - 1 passes
        seed = seed * 1664525u + 1013904223u;
        const int last = j + 1 + (int)((seed >> 11) % (uint)(2 * batch - 1));
        mf_team team;
        team.cores = threads;
        std::vector<worker_t> pool;
        for (int t = 1; t < threads; ++t) {
            pool.emplace_back([&team, t] { team.work(t); });
        }
        mf_team_cur = &team;
        for (; j < jobs && j < last; ++j) {
            seed = seed * 1664525u + 1013904223u;
            const bool planned = (seed >> 9) % 3u == 0u;             // a dispatch with a plan
            const uint which = (seed >> 20) % 4u;                    // (its own blocks, twice in four)
            const mf_plan* const pl = !planned ? nullptr : which == 2u ? &more : which == 3u ? &fewer : &plan;
            const uint hgt = planned ? HMAX : 2u + (seed >> 16) % (HMAX - 1u);
            std::vector<uint>& src = (j & 1) ? b : a;
            std::vector<uint>& dst = (j & 1) ? a : b;
            std::vector<uint>& rsrc = (j & 1) ? rb : ra;
            std::vector<uint>& rdst = (j & 1) ? ra : rb;
            // (a dispatch without a plan goes over the cores from 4096 threads: w is wide enough)
            if ((j & 1) == 0) {
                mf_rows(pl, planned ? W : 4096u, hgt,
                        [&](uint y, uint x0, uint x1) { pass_even(src, dst, hgt, y, x0, x1, (uint)j); });
                for (uint y = 0; y < hgt; ++y) {
                    pass_even(rsrc, rdst, hgt, y, 0u, W, (uint)j);
                }
            } else {
                mf_rows(pl, planned ? W : 4096u, hgt,
                        [&](uint y, uint x0, uint x1) { pass_odd(src, dst, hgt, y, x0, x1, (uint)j); });
                for (uint y = 0; y < hgt; ++y) {
                    pass_odd(rsrc, rdst, hgt, y, 0u, W, (uint)j);
                }
            }
            if ((seed >> 4) % 97u == 0u) {   // a pause in which the team's other threads go to sleep
                std::this_thread::sleep_for(std::chrono::microseconds(3 * (MF_AWAKE_US) + 300));
            }
        }
        mf_team_cur = nullptr;
        team.stop();
        for (worker_t& t : pool) {
            t.join();
        }
        ++teams;
    }
    size_t bad = 0;
    for (uint i = 0; i < W * HMAX; ++i) {
        bad += (a[i] != ra[i]) + (b[i] != rb[i]);
    }
    printf("cpu_team_tsan: %d threads, %d passes in %d teams, %lld over a team, %lld sleeps, "
           "%lld of %lld rows by the other threads, %zu cells differ\n",
           threads, jobs, teams, mf_team_stat(1), mf_team_stat(3), mf_team_stat(5), mf_team_stat(4), bad);
    return bad == 0 ? 0 : 1;
}
