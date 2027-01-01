// poly_nemochonk_ends_test - nemochonk_ends.cu against the kernels it stands in for, to the bit, and the time of both.
#include "nemochonk_ends.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace strata::poly::nemochonk;

namespace {
constexpr int E = kEndsEmbd, L = kEndsLatent, K = 10;
int bad = 0;
std::mt19937 rng(5);

template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    if (cudaMalloc((void**) &p, h.size() * sizeof(T)) != cudaSuccess) std::printf("out of memory\n"), std::exit(2);
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
std::vector<float> noise(size_t n, float s = 1.f) {
    std::normal_distribution<float> d(0.f, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
float* rnd(size_t n, float s = 1.f) { return dev(noise(n, s)); }
uint8_t* blank(size_t n) { return dev(std::vector<uint8_t>(n, 0x5a)); }
std::vector<uint8_t> host(const void* p, size_t n) {
    std::vector<uint8_t> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), p, n, cudaMemcpyDeviceToHost);
    return h;
}
float timed(const std::function<void()>& f) {
    for (int i = 0; i < 10; ++i) f();
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    float best = 1e9f;
    for (int r = 0; r < 7; ++r) {
        cudaEventRecord(a);
        for (int i = 0; i < 100; ++i) f();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        best = std::min(best, ms * 10.f);
    }
    return best;
}
struct Out { void *was, *is; size_t bytes; };
void same(const char* name, const std::vector<Out>& outs, const std::function<void()>& was, const std::function<void()>& is,
          const std::function<void()>& before) {
    before(), was(), is();
    size_t diff = 0, odd = 0;
    for (const auto& o : outs) {
        const auto a = host(o.was, o.bytes), b = host(o.is, o.bytes);
        for (size_t i = 0; i < a.size(); ++i) diff += a[i] != b[i], odd += a[i] != 0x5a;
    }
    const bool fail = diff || !odd;
    bad += fail;
    const float t0 = timed(was), t1 = timed(is);
    std::printf("%-26s was %5.2f us, is %5.2f us  %s (%zu bytes differ)\n", name, t0, t1, fail ? "FAIL" : "ok", diff);
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return std::puts("SKIP (no GPU)"), 77;
    std::printf("%-26s %5.2f us\n", "an empty launch", timed([t = (unsigned long long*) blank(8)] { bell_stamp(t, nullptr); }));
    const float eps = 1e-5f;
    const auto r0 = noise(3 * E, 3.f);
    float *ra = dev(r0), *rb = dev(r0);
    float *w3 = rnd(3), *m3 = rnd(3), *mix = rnd(9, .1f), *wr = rnd(3, .1f), *na = rnd(E), *nm = rnd(E), *up = rnd(E), *fo = rnd(E);
    const size_t qe = E / 32 * 36, ql = L / 32 * 36;
    const auto nothing = [] {};
    uint8_t *x[2], *s[2], *q[2], *p[2], *lat[2];
    for (int i = 0; i < 2; ++i) x[i] = blank(E * 4), s[i] = blank(E * 4), q[i] = blank(qe), p[i] = blank(qe), lat[i] = blank(ql);
    const auto f = [](uint8_t* v) { return (float*) v; };
    same("pre-norm, experts", {{x[0], x[1], E * 4}, {s[0], s[1], E * 4}, {q[0], q[1], qe}, {p[0], p[1], qe}},
         [&] { hc3_pre_norm(ra, w3, na, m3, nm, f(x[0]), f(s[0]), q[0], E, 1, eps, nullptr, p[0]); },
         [&] { pre_norm1(ra, w3, na, m3, nm, f(x[1]), f(s[1]), q[1], p[1], eps, nullptr); }, nothing);
    same("pre-norm, plain", {{x[0], x[1], E * 4}, {q[0], q[1], qe}},
         [&] { hc3_pre_norm(ra, m3, na, nullptr, nullptr, f(x[0]), nullptr, q[0], E, 1, eps, nullptr, nullptr); },
         [&] { pre_norm1(ra, m3, na, nullptr, nullptr, f(x[1]), nullptr, q[1], nullptr, eps, nullptr); }, nothing);
    same("write and norm", {{ra, rb, 3 * E * 4}, {x[0], x[1], E * 4}, {q[0], q[1], qe}},
         [&] { hc3_write_ffn_norm(ra, mix, wr, up, w3, na, f(x[0]), q[0], E, 1, eps, nullptr); },
         [&] { write_norm1(rb, mix, wr, up, w3, na, f(x[1]), q[1], eps, nullptr); }, nothing);

    // the experts' sum: ten picks, two of them the host's, one without a weight
    DecodeBell* bell = nullptr;
    float* hy = nullptr;
    cudaHostAlloc((void**) &bell, sizeof(*bell), cudaHostAllocDefault), cudaHostAlloc((void**) &hy, L * 4, cudaHostAllocDefault);
    std::memset((void*) bell, 0, sizeof(*bell)), bell->ack = 7;
    const auto h = noise(L);
    std::copy(h.begin(), h.end(), hy);
    std::vector<const void*> table(64, nullptr);
    std::vector<int32_t> ids;
    std::vector<float> w;
    for (int k = 0; k < K; ++k) ids.push_back((k * 7 + 3) % 64), w.push_back(k == 4 ? 0.f : 1.f / (k + 2));
    for (int k = 0; k < K; ++k) table[ids[k]] = k == 2 || k == 6 ? nullptr : bell;
    std::vector<uint8_t> up8((size_t) E * L / 32 * 34);
    for (auto& b : up8) b = (uint8_t) rng();
    std::uniform_real_distribution<float> scale(1e-4f, 1e-3f);
    for (size_t at = 0; at < up8.size(); at += 34) {
        const uint16_t d = __half_as_ushort(__float2half(scale(rng)));
        std::memcpy(&up8[at], &d, 2);
    }
    float *out = rnd((size_t) K * L), *norm = rnd(L), *cpu = f(blank(L * 4)), *dw = dev(w);
    const auto* dt = dev(table);
    const int32_t* di = dev(ids);
    const uint8_t* du = dev(up8);
    for (const uint32_t miss : {1u, 0u}) {
        const uint32_t* seq = dev(std::vector<uint32_t>{7u, miss});
        const float none = 0.f;
        cudaMemcpy(ra, r0.data(), 3 * E * 4, cudaMemcpyHostToDevice), cudaMemcpy(rb, r0.data(), 3 * E * 4, cudaMemcpyHostToDevice);
        const auto take = [&] { bell_take(out, di, dw, dt, K, hy, bell, seq, cpu, L, nullptr); };
        const auto take1 = [&] { take_norm(out, di, dw, dt, K, hy, bell, seq, norm, lat[1], eps, nullptr); };
        same(miss ? "experts' end, host's share" : "experts' end, card only", {{ra, rb, 3 * E * 4}},
             [&] { take(), decode_moe_combine_latent_hc3(out, &none, 0, cpu, norm, du, ra, fo, mix, wr, lat[0], E, L, eps, nullptr); },
             [&] { take1(), up_write(du, lat[1], rb, fo, mix, wr, nullptr); }, nothing);
        std::printf("    of that the sum: was %5.2f us, is %5.2f us (with its norm)\n", timed(take), timed(take1));
    }
    std::printf("%s\n", bad ? "FAILED" : "PASSED");
    return bad != 0;
}
