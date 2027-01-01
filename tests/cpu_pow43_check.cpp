// mf_shim.h's quick pow(x, 4.0f / 3.0f) (MF_POW43) against the C library's powf and against
// rounded true values, over as many floats as asked for: all of them, with every 1 of 1 mantissas.
// Built with -DMF_POW43=1 as a library and called from tests/test_boann_cpu_pow43.py and
// tools/pow43_check.py; the calls below go through the shim's own pow macro, as a kernel's do.
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
// pow in doubles, named before the shim makes pow( a macro
static double p43_pow_d(double x, double y) { return std::pow(x, y); }
#include "mf_shim.h"

#if !MF_POW43
#error "build this file with -DMF_POW43=1"
#endif

static inline float p43_float(uint32_t u) {
    float x;
    std::memcpy(&x, &u, sizeof x);
    return x;
}
static inline uint32_t p43_bits(float x) {
    uint32_t u;
    std::memcpy(&u, &x, sizeof u);
    return u;
}
// the C library's powf, called where the compiler cannot see which function it is
static float (*volatile p43_libm)(float, float) = static_cast<float (*)(float, float)>(std::pow);
// whether a call with these bits takes the quick way's own float (the test of mf_pow, word for word)
static inline bool p43_sure(uint32_t u, float* got) {
    const uint32_t e = (u >> 23) - 63u;
    if (e >= 128u) return false;
    const double v = mf_pow43_est(u, e);
    const float lo = (float)(v * (1.0 - MF_P43_RUN)), hi = (float)(v * (1.0 + MF_P43_RUN));
    *got = lo;
    return lo == hi;
}

// The x87 unit at its full 64 bits for a stretch. Windows starts a thread's x87 unit at 53 bits
// unless the program's own start-up widens it (MinGW's does, Python's need not), and powl and
// sums of long doubles are then no finer than doubles; the estimate's error can only be measured
// against the full width. p43_x87 reports what the threads here have.
struct p43_wide {
#if defined(__x86_64__) || defined(__i386__)
    unsigned short was;
    p43_wide() {
        __asm__ __volatile__("fnstcw %0" : "=m"(was));
        const unsigned short cw = (unsigned short)(was | 0x0300u);
        __asm__ __volatile__("fldcw %0" : : "m"(cw));
    }
    ~p43_wide() { __asm__ __volatile__("fldcw %0" : : "m"(was)); }
#endif
};
// the x87 unit's precision in this thread, in bits (0: not an x86)
static inline int p43_x87_now() {
#if defined(__x86_64__) || defined(__i386__)
    unsigned short cw;
    __asm__ __volatile__("fnstcw %0" : "=m"(cw));
    const int pc = (cw >> 8) & 3;
    return pc == 3 ? 64 : (pc == 2 ? 53 : 24);
#else
    return 0;
#endif
}

struct p43_count {
    long long calls, sure, differ;
    uint32_t first;       // the bits of the smallest x that differed
};
// one float: what 0 the shim's pow against the C library's powf (every call, sure or not);
// 1 against (float)pow in doubles and 2 against (float)powl, both only where the quick way is sure
static inline void p43_one(int what, uint32_t u, p43_count& c) {
    const float x = p43_float(u);
    float q = 0.0f;
    const bool sure = p43_sure(u, &q);
    c.calls++;
    c.sure += sure ? 1 : 0;
    bool bad;
    if (what == 0) {
        const float a = pow(x, 4.0f / 3.0f), b = p43_libm(x, MF_P43_Y);
        bad = p43_bits(a) != p43_bits(b) || (sure && p43_bits(a) != p43_bits(q));
    } else if (!sure) {
        return;
    } else if (what == 1) {
        bad = p43_bits(q) != p43_bits((float)p43_pow_d((double)x, (double)MF_P43_Y));
    } else {
        bad = p43_bits(q) != p43_bits((float)powl((long double)x, (long double)MF_P43_Y));
    }
    if (bad) {
        c.differ++;
        if (u < c.first) c.first = u;
    }
}

extern "C" {
// the numbers as this build holds them: 5 coefficients, 128 powers of two, 128 pairs (389 doubles)
void p43_tables(double* out) {
    const double coef[5] = {MF_P43_1, MF_P43_2, MF_P43_3, MF_P43_4, MF_P43_5};
    std::memcpy(out, coef, sizeof coef);
    std::memcpy(out + 5, MF_P43_E, sizeof MF_P43_E);
    std::memcpy(out + 5 + 128, MF_P43_C, sizeof MF_P43_C);
}
int p43_ldbl_bits(void) { return LDBL_MANT_DIG; }
int p43_threads(void) {
#if defined(_OPENMP)
    return omp_get_max_threads();
#else
    return 1;
#endif
}
// Which MinGW-w64 this is: out[0].out[1] its version (0 when the compiler is not MinGW-w64), out[2]
// 1 when it is built on the UCRT, whose powf is Microsoft's, and 0 on the older MSVCRT, where
// MinGW-w64 links its own x87 powf.
void p43_runtime(int* out) {
    out[0] = out[1] = out[2] = 0;
#if defined(__MINGW64_VERSION_MAJOR)
    out[0] = (int)__MINGW64_VERSION_MAJOR;
    out[1] = (int)__MINGW64_VERSION_MINOR;
#if defined(_UCRT)
    out[2] = 1;
#endif
#endif
}
// The x87 unit's precision in bits: out[0] in the calling thread, out[1] and out[2] the least and
// the most among the threads of a parallel loop (where the engine's kernels run).
void p43_x87(int* out) {
    int low = p43_x87_now(), high = low;
    out[0] = low;
#if defined(_OPENMP)
#pragma omp parallel for schedule(static, 1) reduction(min : low) reduction(max : high)
#endif
    for (int k = 0; k < 64; k++) {
        const int b = p43_x87_now();
        if (b < low) low = b;
        if (b > high) high = b;
    }
    out[1] = low;
    out[2] = high;
}
// the shim's pow (as switched by mf_pow43_on) and the C library's, for one pair
float p43_pow(float x, float y) { return pow(x, y); }
float p43_lib(float x, float y) { return p43_libm(x, y); }
// 1 if the float with these bits takes the quick way's own answer
int p43_is_sure(uint32_t u) {
    float q;
    return p43_sure(u, &q) ? 1 : 0;
}

// Every step-th mantissa from `first`, for the exponents e0 <= e < e1 (0 .. 127 is 2^-64 .. 2^63).
// out: calls, calls the quick way is sure of, calls that differ, bits of the smallest that differs.
void p43_sweep(int what, uint32_t e0, uint32_t e1, uint32_t first, uint32_t step, long long* out) {
    long long calls = 0, sure = 0, differ = 0, low = 0xffffffffll;
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : calls, sure, differ) reduction(min : low)
#endif
    for (int e = (int)e0; e < (int)e1; e++) {
        p43_count c = {0, 0, 0, 0xffffffffu};
        for (uint64_t m = first; m < (1u << 23); m += step)
            p43_one(what, (((uint32_t)e + 63u) << 23) | (uint32_t)m, c);
        calls += c.calls;
        sure += c.sure;
        differ += c.differ;
        if ((long long)c.first < low) low = (long long)c.first;
    }
    out[0] = calls;
    out[1] = sure;
    out[2] = differ;
    out[3] = low;
}
// the ends and the middle of every piece of the mantissa's table, for every exponent, and the
// floats either side of the tables' range and of each power of two
void p43_edges(int what, long long* out) {
    p43_count c = {0, 0, 0, 0xffffffffu};
    const uint32_t at[] = {0u, 1u, 2u, 0x7ffeu, 0x7fffu, 0x8000u, 0x8001u, 0xfffdu, 0xfffeu, 0xffffu};
    for (uint32_t e = 0; e < 128u; e++)
        for (uint32_t i = 0; i < 128u; i++)
            for (uint32_t a : at) p43_one(what, ((e + 63u) << 23) | (i << 16) | a, c);
    out[0] = c.calls;
    out[1] = c.sure;
    out[2] = c.differ;
    out[3] = (long long)c.first;
}
// The estimate's largest error against powl, as a multiple of 2^-53 of the value, over the same
// floats as p43_sweep (only where long double is wider than double: p43_ldbl_bits() == 64).
double p43_worst(uint32_t e0, uint32_t e1, uint32_t first, uint32_t step) {
    double worst = 0.0;
#if defined(_OPENMP)
#pragma omp parallel for schedule(dynamic, 1) reduction(max : worst)
#endif
    for (int e = (int)e0; e < (int)e1; e++) {
        const p43_wide wide;
        for (uint64_t m = first; m < (1u << 23); m += step) {
            const uint32_t u = (((uint32_t)e + 63u) << 23) | (uint32_t)m;
            const long double t = powl((long double)p43_float(u), (long double)MF_P43_Y);
            const long double d = ((long double)mf_pow43_est(u, (uint32_t)e) - t) / t;
            const double a = (double)fabsl(d) * 9007199254740992.0;
            if (a > worst) worst = a;
        }
    }
    return worst;
}
// Nanoseconds a call over 65,536 depths between 1 mm and 10 m (tools/cpu_math_bench.cpp's), on
// this thread: quick 0 the C library's powf, 1 the shim's pow as switched. The fastest of reps
// passes; *sum takes the sum of the last pass, so both ways can be seen to add up the same.
double p43_time(int quick, int reps, double* sum) {
    enum { N = 65536 };
    static float x[N];
    uint32_t s = 12345u;
    for (int i = 0; i < N; i++) {
        s = s * 1664525u + 1013904223u;
        x[i] = 0.001f + 9.999f * (float)((s >> 8) * (1.0 / 16777216.0));
    }
    double best = 1e30, total = 0.0;
    for (int r = 0; r < reps; r++) {
        double acc = 0.0;
        const auto t0 = std::chrono::steady_clock::now();
        if (quick) {
            for (int k = 0; k < 16; k++)
                for (int i = 0; i < N; i++) acc += (double)pow(x[(i + k + r) & (N - 1)], 4.0f / 3.0f);
        } else {
            for (int k = 0; k < 16; k++)
                for (int i = 0; i < N; i++) acc += (double)p43_libm(x[(i + k + r) & (N - 1)], MF_P43_Y);
        }
        const double ns = (double)std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now() - t0).count() / (16.0 * N);
        if (ns < best) best = ns;
        total = acc;
    }
    *sum = total;
    return best;
}
}
