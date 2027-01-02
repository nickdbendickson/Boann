// CPU build of kernels_nit.metal (Boann 9.0.0 NIT): the same kernel source in double precision
// (nreal = double; the float64 CPU path, spec "Precision"), each kernel called once per "thread" in
// the order the GPU runs one step's dispatches. backends.CpuBackend compiles this at first use and
// calls mf_run_batch through ctypes. The kernels use no atomics and reduce totals row by row in a
// fixed order, so the answer is the same bit for bit on any number of cores.
#include "mf_shim.h"
#ifndef NIT_REAL
#define NIT_REAL double
#endif
#include "kernels_nit.metal"
// the face helpers of the hot loops stay built into them (mf_shim.h mf_span cannot take the clones
// the compiler makes of them, and its allowance for the file's growth is spent by then). The face
// under a weir, a road or a gate and the culverts' pass over their table stay calls, as ACC's do
// (cpu_kernels_acc9.cpp): few faces meet the one, and one thread a step the other.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wattributes"
__attribute__((always_inline)) inline decltype(nit_face_p) nit_face_p;
__attribute__((always_inline)) inline decltype(nit_drop_p) nit_drop_p;
#if NIT_DRY      // (kernels_nit.metal, "dry faces": the test that spares a dry face its sums)
__attribute__((always_inline)) inline decltype(nit_face_dry) nit_face_dry;
#endif
__attribute__((noinline)) extern decltype(nit_structure) nit_structure;
__attribute__((noinline)) extern decltype(nit_culverts) nit_culverts;
#pragma GCC diagnostic pop
#endif

typedef void (*nit_kernel)(const nreal*, const nreal*, const nreal*, const nreal*, const nreal*,
                           nreal*, nreal*, nreal*, nreal*, nreal*, const uchar*, nreal*,
                           const uint*, const nreal*, const uint*, const uint*, const uint*,
                           const uint*, nreal*, const uint*, const nreal*, const nreal*,
                           const uint*, nreal*, nreal*, nreal*, nreal*, nreal*, nreal*,
                           nreal*, const Params&, uint2);

template <nit_kernel K>
static void nit_dispatch(void** b, const Params& p, uint w, uint hgt) {
    mf_rows(nullptr, w, hgt, [&](uint y, uint x0, uint x1) {
        MF_ROW_COPY(q, pr, b, p, 30);    // this row's own copy of the addresses and the parameters
        for (uint x = x0; x < x1; ++x) {
            uint2 g = {x, y};
            K((const nreal*)q[0], (const nreal*)q[1], (const nreal*)q[2], (const nreal*)q[3],
              (const nreal*)q[4], (nreal*)q[5], (nreal*)q[6], (nreal*)q[7], (nreal*)q[8],
              (nreal*)q[9], (const uchar*)q[10], (nreal*)q[11], (const uint*)q[12],
              (const nreal*)q[13], (const uint*)q[14], (const uint*)q[15], (const uint*)q[16],
              (const uint*)q[17], (nreal*)q[18], (const uint*)q[19], (const nreal*)q[20],
              (const nreal*)q[21], (const uint*)q[22], (nreal*)q[23], (nreal*)q[24],
              (nreal*)q[25], (nreal*)q[26], (nreal*)q[27], (nreal*)q[28], (nreal*)q[29], pr, g);
        }
    });
}

extern "C" {

int mf_abi_version(void) { return 1; }

int mf_params_size(void) { return (int)sizeof(Params); }

int nit_real_size(void) { return (int)sizeof(nreal); }

int mf_run_batch(void** b, const Params* pp, int nsteps) {
    const Params& p = *pp;
    uint fw = p.nx + 1u, fh = p.ny + 1u;
    bool over = false;               // k_begin_nit found no step left to take: the batch ends there
    mf_batch(nsteps, [&](int) {      // one team of threads for the batch (mf_shim.h)
        if (over) return;
        nit_dispatch<k_begin_nit>(b, p, 1, 1);
        if (((nreal*)b[23])[C_DT] <= 0) {
            over = true;
            return;
        }
        nit_dispatch<k_faces_nit>(b, p, fw, fh);
        nit_dispatch<k_limit_nit>(b, p, p.nx, p.ny);
        nit_dispatch<k_scale_nit>(b, p, fw, fh);
        if (p.n_culv != 0u) nit_dispatch<k_draw_nit>(b, p, 1, 1);
        nit_dispatch<k_cont_nit>(b, p, p.nx, p.ny);
        nit_dispatch<k_point_nit>(b, p, 1, 1);
        nit_dispatch<k_eta_nit>(b, p, p.nx, p.ny);
        nit_dispatch<k_track_nit>(b, p, p.nx, p.ny);
        nit_dispatch<k_rows_nit>(b, p, 1, p.ny);
        nit_dispatch<k_end_nit>(b, p, 1, 1);
    });
    return 0;
}
}
