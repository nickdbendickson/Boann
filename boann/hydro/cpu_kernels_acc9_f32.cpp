// CPU build of kernels_acc9.metal (float32: the GPU's arithmetic on the CPU, for tests).
// Each kernel is called once per "thread" in the order a GPU runs the dispatches of one step;
// rows of a dispatch are spread over the cores with OpenMP (mf_shim.h). Every total the kernels
// make is summed per row and then in row order (kernels_acc9.metal, k_end), so the result is the
// same bit for bit on any number of cores. backends.CpuBackend compiles this file at first use.
#include <algorithm>
#include "mf_shim.h"
// The rows of one dispatch go over the cores by mf_rows (mf_shim.h, Boann 17.1.3): each core has
// its own block of rows, of about the same number of called cells, and takes rows from the others
// when it is through. Until then the rows were handed out two at a time (schedule(dynamic, 2)),
// which kept the cores busy but moved a row from core to core. Row order of the totals is fixed
// by the row accumulators, not by which core ran a row.
#include "kernels_acc9.metal"

// pl: the plan of the rows for the tiles k_tiles marked for this step (mf_plan, mf_shim.h), for
// a kernel that returns at once outside them (the dry-tile skip): the threads of the other tiles
// are then not called at all, which changes the time only, not a bit of the result. nullptr:
// every thread, as the GPU dispatches them.
template <void (*K)(const float*, const float*, const uchar*, float*, float*, float*, float*, float*, float*, float*, float*, float*, float*, float*, float*, float*, const uint*, const uint*, const uint*, const float*, const uint*, const uint*, float*, uint*, float*, uint*, float*, const Params&, uint2)>
static void a9_dispatch(void** b, const Params& p, uint w, uint hgt, const mf_plan* pl = nullptr) {
    mf_rows(pl, w, hgt, [&](uint y, uint x0, uint x1) {
        for (uint x = x0; x < x1; ++x) {
            uint2 g = {x, y};
            K((const float*)b[0], (const float*)b[1], (const uchar*)b[2], (float*)b[3], (float*)b[4], (float*)b[5], (float*)b[6], (float*)b[7], (float*)b[8], (float*)b[9], (float*)b[10], (float*)b[11], (float*)b[12], (float*)b[13], (float*)b[14], (float*)b[15], (const uint*)b[16], (const uint*)b[17], (const uint*)b[18], (const float*)b[19], (const uint*)b[20], (const uint*)b[21], (float*)b[22], (uint*)b[23], (float*)b[24], (uint*)b[25], (float*)b[26], p, g);
        }
    });
}

extern "C" {

int mf_abi_version(void) { return 1; }

int mf_params_size(void) { return (int)sizeof(Params); }

int a9_real_size(void) { return (int)sizeof(real); }

// n steps of the plan in acc9_backend._plan (mode 0), the t = 0 sample (mode 1), or the end of
// the last step (mode 2)
int mf_run_batch(void** b, const Params* pp, int nsteps) {
    const Params& p = *pp;
    if (p.mode == 1u || p.mode == 3u) {      // 3: the level edges' wave speed before a batch
        a9_dispatch<k_obs>(b, p, p.wc, p.wr);
        a9_dispatch<k_head>(b, p, 1, 1);
        return 0;
    }
    if (p.mode == 2u) {
        a9_dispatch<k_head>(b, p, 1, 1);
        return 0;
    }
    const uint tnc = a9_tcols(p);
    const uint* trun = (const uint*)b[25] + a9_trows(p) * tnc;   // the tiles' marks for the step
    mf_plan plan;
    for (int s = 0; s < nsteps; ++s) {
        a9_dispatch<k_head>(b, p, 1, 1);
        a9_dispatch<k_tiles>(b, p, ((p.c0 + p.wc) >> A9_TSH) - (p.c0 >> A9_TSH) + 1,
                             ((p.r0 + p.wr) >> A9_TSH) - (p.r0 >> A9_TSH) + 1);
        plan.build_grid(trun, tnc, A9_TSH, p.c0, p.r0, p.wc, p.wr, mf_threads(0));
        if (p.ndep != 0u) a9_dispatch<k_ndep>(b, p, p.wc, p.wr);   // Boann 14.6.0 (_plan)
        a9_dispatch<k_faces>(b, p, p.wc + 1, p.wr + 1, &plan);
        a9_dispatch<k_scale>(b, p, p.wc, p.wr, &plan);
        if (p.n_culv != 0u) a9_dispatch<k_draw>(b, p, 1, 1);
        a9_dispatch<k_update>(b, p, p.wc, p.wr, &plan);
        a9_dispatch<k_obs>(b, p, p.wc, p.wr, &plan);
    }
    return 0;
}
}
