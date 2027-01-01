// What the maths functions of this C++ toolchain cost, and a fingerprint of powf's results.
//
// The CPU build of the FV1, FV2 and DG2 kernels calls pow(depth, 4/3) for the friction of every wet
// cell, and a C library is free in how it computes it. glibc's powf takes 5 to 10 ns on a cloud
// machine. The powf that MinGW-w64 links on Windows works through the x87 unit
// (exp2l(y * log2l(x))) and may take ten times that. This prints what each call costs here, with
// the CPU build's own flags:
//
//   g++ -O3 -std=c++14 -fno-strict-aliasing -ffp-contract=off -fno-math-errno tools/cpu_math_bench.cpp -o cpu_math_bench
//   (on Windows add -static, as the CPU build does)
//
// The fingerprint is of powf(x, 4/3f) over 65,536 depths from 1 mm to 10 m. It is 84737222dc1abbcd
// where every result is the exact power rounded once to a float, and 04ac70a112662dcc with glibc
// 2.39, whose powf is a last bit away in 43 of the 65,536.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static unsigned bits(float f) { unsigned u; std::memcpy(&u, &f, 4); return u; }

int main() {
    const int N = 1 << 16, R = 200;
    std::vector<float> x(N);
    std::vector<double> xd(N);
    unsigned s = 12345u;
    for (int i = 0; i < N; i++) {
        s = s * 1664525u + 1013904223u;
        x[i] = 0.001f + 9.999f * (float)((s >> 8) * (1.0 / 16777216.0));
        xd[i] = x[i];
    }
    volatile float yv = 4.0f / 3.0f;
    volatile double ydv = 4.0 / 3.0;
    const float y = yv;
    const double yd = ydv;
#if defined(__MINGW64_VERSION_MAJOR)
    std::printf("mingw-w64 %d.%d", (int)__MINGW64_VERSION_MAJOR, (int)__MINGW64_VERSION_MINOR);
#if defined(_UCRT)
    std::printf(", UCRT");
#else
    std::printf(", MSVCRT");
#endif
#if defined(__MSVCRT_VERSION__)
    std::printf(", __MSVCRT_VERSION__ 0x%x", (unsigned)__MSVCRT_VERSION__);
#endif
    std::printf("\n");
#endif
    std::printf("compiler %s, %d-bit\n", __VERSION__, (int)(8 * sizeof(void*)));
    // three timings of each, the fastest kept; every sum is printed, so no call can be left out
#define MF_TIME(name, expr) { \
        double best = 1e30, all = 0; \
        for (int k = 0; k < 3; k++) { \
            auto t0 = std::chrono::steady_clock::now(); \
            double acc = 0; \
            for (int r = 0; r < R; r++) \
                for (int j = 0; j < N; j++) { const int i = (j + r + k) & (N - 1); acc += (expr); } \
            double ns = std::chrono::duration<double, std::nano>( \
                std::chrono::steady_clock::now() - t0).count() / (double(N) * R); \
            if (ns < best) best = ns; \
            all += acc; \
        } \
        std::printf("%-22s %7.1f ns a call   (sum %.9g)\n", name, best, all); }
    MF_TIME("x * x  (no call)", x[i] * x[i])
    MF_TIME("sqrtf(x)", std::sqrt(x[i]))
    MF_TIME("powf(x, 4/3f)", std::pow(x[i], y))
    MF_TIME("pow(x, 4/3)  double", std::pow(xd[i], yd))
    MF_TIME("cbrtf(x)", std::cbrt(x[i]))
    MF_TIME("cbrt(x)  double", std::cbrt(xd[i]))
    MF_TIME("expf(x)", std::exp(x[i]))
    MF_TIME("logf(x)", std::log(x[i]))
    MF_TIME("exp(x)  double", std::exp(xd[i]))
    MF_TIME("log(x)  double", std::log(xd[i]))
    unsigned long long h = 1469598103934665603ull;
    for (int i = 0; i < N; i++) { h ^= bits(std::pow(x[i], y)); h *= 1099511628211ull; }
    std::printf("powf fingerprint %08x%08x\n", (unsigned)(h >> 32), (unsigned)(h & 0xffffffffu));
    std::printf("samples:");
    for (int i = 0; i < 6; i++)
        std::printf("  powf(%.9g)=%08x", (double)x[i * 9973], bits(std::pow(x[i * 9973], y)));
    std::printf("\n");
    return 0;
}
