// CPU build of kernels_fvq.metal (the quadtree FV1, Boann quadtree phase Q2): the same kernel
// source, called once per "thread" in the order the GPU runs the dispatches of one step.
// backends.CpuBackend compiles it with the system C++ compiler and calls mf_run_batch.
#include <algorithm>
#include "mf_shim.h"
#include "kernels_fvq.metal"

typedef void (*FvqKernel)(const float*, const float*, float*, float*, float*, float*, float*,
                          float*, float*, float*, const float*, const uint*, const uint*,
                          const uint*, const float*, const float*, uint*, uint*, float*, float*,
                          float*, float*, const uint*, const uint*, const uint*, const float*,
                          const float*, const uint*, const uint*, uint*,
                          const Params&, uint2);

template <FvqKernel K>
static void mf_dispatch(void** b, const Params& p, uint w, uint hgt) {
    mf_rows(nullptr, w, hgt, [&](uint y, uint x0, uint x1) {
        MF_ROW_COPY(q, pr, b, p, 30);    // this row's own copy of the addresses and the parameters
        for (uint x = x0; x < x1; ++x) {
            uint2 g = {x, y};
            K((const float*)q[0], (const float*)q[1], (float*)q[2], (float*)q[3], (float*)q[4],
              (float*)q[5], (float*)q[6], (float*)q[7], (float*)q[8], (float*)q[9],
              (const float*)q[10], (const uint*)q[11], (const uint*)q[12], (const uint*)q[13],
              (const float*)q[14], (const float*)q[15], (uint*)q[16], (uint*)q[17],
              (float*)q[18], (float*)q[19], (float*)q[20], (float*)q[21], (const uint*)q[22],
              (const uint*)q[23], (const uint*)q[24], (const float*)q[25], (const float*)q[26],
              (const uint*)q[27], (const uint*)q[28], (uint*)q[29], pr, g);
        }
    });
}

extern "C" {

int mf_abi_version(void) { return 1; }

int mf_params_size(void) { return (int)sizeof(Params); }

// n steps; the same dispatch order as backends._fvq_plan
int mf_run_batch(void** b, const Params* pp, int nsteps) {
    const Params& p = *pp;
    const uint nsh = mf_share_cells((const uint*)b[11], (const float*)b[15], p);
    const uint gw = p.gw > 0u ? p.gw : 1u;
    const uint hf = (p.nf + gw - 1u) / gw, hc = (p.nc + gw - 1u) / gw;
    mf_batch(nsteps, [&](int) {      // one team of threads for the batch (mf_shim.h)
        mf_dispatch<k_begin_fvq>(b, p, 1, 1);
        if (p.n_culv != 0u) mf_dispatch<k_culv_plan_fvq>(b, p, 1, 1);
        mf_dispatch<k_faces_fvq>(b, p, gw, hf);
        if (nsh != 0u) {                       // links that share cells
            mf_dispatch<k_culv_room_fvq>(b, p, nsh, 1);
            mf_dispatch<k_culv_draw_fvq>(b, p, 1, 1);
            mf_dispatch<k_culv_book_fvq>(b, p, p.n_culv, 1);
        }
        mf_dispatch<k_cont_fvq>(b, p, gw, hc);
        mf_dispatch<k_end_fvq>(b, p, 1, 1);
    });
    return 0;
}
}
