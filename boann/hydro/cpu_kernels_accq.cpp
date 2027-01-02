// CPU build of kernels_accq.metal (the quadtree ACC, Boann quadtree phase Q5), float64: the
// reference and the CPU engine. Each kernel runs once per "thread" in the order a GPU runs one
// step's dispatches; every total is summed per row, then in row order, so a run is the same bit
// for bit on any number of cores. backends.CpuBackend compiles it at first use.
#include <algorithm>
#include "mf_shim.h"
// the rows of one dispatch go across the cores through mf_rows (mf_shim.h), in the batch's team of
// threads; the totals' order is fixed by the row accumulators, not by which core ran a row
#define A9_F64 1
#include "kernels_accq.metal"

typedef void (*AqKernel)(const real*, const real*, const uchar*, real*, real*, real*, real*,
                         real*, real*, real*, real*, real*, real*, real*, const uint*,
                         const uint*, const uint*, const real*, real*, uint*, real*, real*,
                         const real*, const uint*, const uint*, const real*, const real*,
                         const uint*, const uint*, uint*, const Params&, uint2);

template <AqKernel K>
static void aq_dispatch(void** b, const Params& p, uint w, uint hgt) {
    mf_rows(nullptr, w, hgt, [&](uint y, uint x0, uint x1) {
        MF_ROW_COPY(q, pr, b, p, 30);    // this row's own copy of the addresses and the parameters
        for (uint x = x0; x < x1; ++x) {
            uint2 g = {x, y};
            K((const real*)q[0], (const real*)q[1], (const uchar*)q[2], (real*)q[3], (real*)q[4],
              (real*)q[5], (real*)q[6], (real*)q[7], (real*)q[8], (real*)q[9], (real*)q[10],
              (real*)q[11], (real*)q[12], (real*)q[13], (const uint*)q[14], (const uint*)q[15],
              (const uint*)q[16], (const real*)q[17], (real*)q[18], (uint*)q[19], (real*)q[20],
              (real*)q[21], (const real*)q[22], (const uint*)q[23], (const uint*)q[24],
              (const real*)q[25], (const real*)q[26], (const uint*)q[27], (const uint*)q[28], (uint*)q[29], pr,
              g);
        }
    });
}

extern "C" {

int mf_abi_version(void) { return 1; }

int mf_params_size(void) { return (int)sizeof(Params); }

int a9_real_size(void) { return (int)sizeof(real); }

// n steps of the plan in acc9_backend._accq_plan (mode 0), the t = 0 sample (mode 1), or the end
// of the last step (mode 2)
int mf_run_batch(void** b, const Params* pp, int nsteps) {
    const Params& p = *pp;
    const uint gw = p.gw > 0u ? p.gw : 1u;
    const uint hf = (p.nf + gw - 1u) / gw, hc = (p.nc + gw - 1u) / gw;
    if (p.mode == 1u || p.mode == 3u) {      // 3: the level edges' wave speed before a batch
        aq_dispatch<k_obs>(b, p, gw, hc);
        aq_dispatch<k_head>(b, p, 1, 1);
        return 0;
    }
    if (p.mode == 2u) {
        aq_dispatch<k_head>(b, p, 1, 1);
        return 0;
    }
    mf_batch(nsteps, [&](int) {      // one team of threads for the batch (mf_shim.h)
        aq_dispatch<k_head>(b, p, 1, 1);
        aq_dispatch<k_faces>(b, p, gw, hf);
        aq_dispatch<k_scale>(b, p, gw, hc);
        aq_dispatch<k_fscale>(b, p, gw, hf);
        if (p.n_culv != 0u) aq_dispatch<k_draw>(b, p, 1, 1);
        aq_dispatch<k_cont>(b, p, gw, hc);
        aq_dispatch<k_obs>(b, p, gw, hc);
    });
    return 0;
}
}
