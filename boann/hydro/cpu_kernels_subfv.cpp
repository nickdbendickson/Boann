// CPU build of kernels_subfv.metal (the sub-grid HLLC engine): the same kernel source, called once
// per "thread" in the order the GPU would run the dispatches of one step. backends.CpuBackend
// compiles this with the system C++ compiler at first use and calls mf_run_batch through ctypes.
#include "mf_shim.h"
#include "kernels_subfv.metal"

// the sub-grid MF_ARGS_SUBFV signature: 30 buffers (0..29) then const Params& and uint2
template <void (*K)(const float*, const float*, float*, float*, float*, float*, float*, float*,
                    float*, float*, float*, const uchar*, const uint*, const uint*, const uint*,
                    const float*, const float*, uint*, uint*, float*, float*, float*, float*,
                    float*, float*, const float*, const float*, const float*, const float*,
                    float*, const Params&, uint2)>
static void mf_dispatch(void** b, const Params& p, uint w, uint hgt) {
    mf_rows(nullptr, w, hgt, [&](uint y, uint x0, uint x1) {
        MF_ROW_COPY(q, pr, b, p, 30);    // this row's own copy of the addresses and the parameters
        for (uint x = x0; x < x1; ++x) {
            uint2 g = {x, y};
            K((const float*)q[0], (const float*)q[1], (float*)q[2], (float*)q[3], (float*)q[4],
              (float*)q[5], (float*)q[6], (float*)q[7], (float*)q[8], (float*)q[9], (float*)q[10],
              (const uchar*)q[11], (const uint*)q[12], (const uint*)q[13], (const uint*)q[14],
              (const float*)q[15], (const float*)q[16], (uint*)q[17], (uint*)q[18], (float*)q[19],
              (float*)q[20], (float*)q[21], (float*)q[22], (float*)q[23], (float*)q[24],
              (const float*)q[25], (const float*)q[26], (const float*)q[27], (const float*)q[28],
              (float*)q[29], pr, g);
        }
    });
}

extern "C" {

int mf_abi_version(void) { return 1; }

int mf_params_size(void) { return (int)sizeof(Params); }

int mf_run_batch(void** b, const Params* pp, int nsteps) {
    const Params& p = *pp;
    mf_batch(nsteps, [&](int) {      // one team of threads for the batch (mf_shim.h)
        mf_dispatch<k_begin_subfv>(b, p, 1, 1);
        mf_dispatch<k_eta_subfv>(b, p, p.wc, p.wr);
        if (p.n_culv != 0u) {
            mf_dispatch<k_culv_rate_subfv>(b, p, p.n_culv, 1);
            mf_dispatch<k_culv_apply_subfv>(b, p, 1, 1);
        }
        mf_dispatch<k_faces_subfv>(b, p, p.wc + 1, p.wr + 1);
        mf_dispatch<k_limit_subfv>(b, p, p.wc, p.wr);
        if (p.n_culv != 0u) mf_dispatch<k_culv_draw_subfv>(b, p, 1, 1);
        mf_dispatch<k_cont_subfv>(b, p, p.wc, p.wr);
        mf_dispatch<k_end_subfv>(b, p, 1, 1);
    });
    return 0;
}
}
