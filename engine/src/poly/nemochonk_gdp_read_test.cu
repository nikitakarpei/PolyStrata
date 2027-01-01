// src/poly/nemochonk_gdp_read_test.cu - gdp_read() against the four kernels it stands in for: how far apart, and the time.
#include "nemochonk_gdp_read.hpp"
#include "nemochonk_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace strata::poly::nemochonk;
namespace {
constexpr int H = 24, D = 128, V = 64, R = 3;
constexpr size_t Q = H * D, K = R * H * D, W = R * H * V;
std::mt19937 rng(5);
void ok(cudaError_t e) {
    if (e != cudaSuccess) std::printf("CUDA: %s FAILED\n", cudaGetErrorString(e)), std::exit(1);
}
float* dev(const std::vector<float>& x) {
    float* p = nullptr;
    ok(cudaMalloc(&p, x.size() * 4)), ok(cudaMemcpy(p, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    return p;
}
float* dev(size_t n) { return dev(std::vector<float>(n)); }
std::vector<float> host(const float* p, size_t n) {
    std::vector<float> x(n);
    ok(cudaMemcpy(x.data(), p, n * 4, cudaMemcpyDeviceToHost));
    return x;
}
// Rows that follow one another look alike, as a text's do: `same` of a row comes from the one before.
std::vector<float> rows(size_t n, size_t width, float scale, float same, float mean = 0.0f) {
    std::normal_distribution<float> g;
    std::vector<float> x(n * width);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (i < width ? 0.0f : same * x[i - width]) + std::sqrt(1 - same * same) * g(rng);
    for (float& f : x) f = mean + scale * f;
    return x;
}
double apart(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, s = 0;
    for (size_t i = 0; i < a.size(); ++i) d += std::pow((double) a[i] - b[i], 2), s += std::pow((double) b[i], 2);
    return std::sqrt(d / std::max(s, 1e-30));
}
template <class F> double timed(const F& f) {
    double best = 1e9;
    for (int i = 0; i < 8; ++i) {
        ok(cudaDeviceSynchronize());
        const auto t = std::chrono::steady_clock::now();
        f(), ok(cudaDeviceSynchronize());
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    }
    return best;
}
struct State { float *conv, *s; };
}  // namespace

int main() {
    int bad = 0;
    for (const float same : {0.0f, 0.9f})
        for (const int n : {16, 17, 31, 299, 1024, 2048}) {
            rng.seed(5);
            const size_t T = (size_t) n;
            float *q = dev(rows(T, Q, 1, same)), *k = dev(rows(T, K, 1, same)), *v = dev(rows(T, W, 1, same)), *gate = dev(rows(T, H * V, 1, same));
            float *alpha = dev(rows(T, H, 1, same, -3)), *beta = dev(rows(T, H * R, 1, same, -1)), *w = dev(rows(1, 4 * (Q + K + W), 0.5f, 0));
            float *dt = dev(rows(1, H, 0.5f, 0, -1)), *a = dev(rows(1, H, 0.1f, 0, -1)), *norm = dev(rows(1, H * V, 0.1f, 0, 1));
            const auto conv0 = rows(1, 3 * (Q + K + W), 1, 0), s0 = rows(1, (size_t) H * V * D, 0.1f, 0);
            const State x{dev(conv0), dev(s0)}, y{dev(conv0), dev(s0)};
            float *c = dev(T * (Q + K + W)), *o = dev(T * H * V), *ox = dev(T * H * V), *oy = dev(T * H * V);
            const auto today = [&] {
                float *kc = c + T * Q, *vc = kc + T * K;
                gdp_conv3_silu_rows(q, k, v, x.conv, x.conv + 3 * Q, x.conv + 3 * (Q + K), w, w + 4 * Q, w + 4 * (Q + K), c, kc, vc, (int) Q,
                                    (int) K, (int) W, n, false, nullptr);
                l2_norm_qk_decode(c, kc, n * H, n * R * H, D, 1e-6f, 1.0f / std::sqrt((float) D), 1.0f, nullptr);
                gdp_recurrence(c, kc, vc, alpha, beta, dt, a, x.s, o, n, H, D, V, R, 1e-6f, nullptr, nullptr, 0, 0, false);
                gdp_gate_norm(o, gate, norm, ox, n, H, V, 1e-6f, nullptr);
            };
            const auto read = [&] {
                return gdp_read({q, k, v, gate, alpha, beta, y.conv, y.conv + 3 * Q, y.conv + 3 * (Q + K), w, w + 4 * Q, w + 4 * (Q + K), dt, a,
                                 norm, y.s, oy, n, H, D, V, 1e-6f}, nullptr);
            };
            today();
            if (!read()) { std::puts("gdp_read: not on this card FAILED"); return 1; }
            const double out = apart(host(oy, T * H * V), host(ox, T * H * V)), st = apart(host(y.s, s0.size()), host(x.s, s0.size()));
            const bool conv = host(y.conv, conv0.size()) == host(x.conv, conv0.size()), fail = !(out < 0.02 && st < 0.02 && conv);
            bad += fail;
            const double t0 = timed(today), t1 = timed([&] { read(); });
            std::printf("read %4d rows, alike %.1f: apart %.5f, state %.5f, conv state %s | today %6.3f ms, now %6.3f ms%s\n", n, same, out, st,
                        conv ? "same" : "DIFFERS", t0, t1, fail ? " FAIL" : "");
            std::fflush(stdout);
            for (float* p : {q, k, v, gate, alpha, beta, w, dt, a, norm, x.conv, x.s, y.conv, y.s, c, o, ox, oy}) cudaFree(p);
        }
    std::puts(bad ? "FAILED" : "PASSED");
    return bad != 0;
}
