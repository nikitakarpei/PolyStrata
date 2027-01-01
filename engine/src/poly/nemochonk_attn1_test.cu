// poly_nemochonk_attn1_test - nemochonk_attn1.cu against plain host sums, and its time beside what it replaces.
#include "nemochonk_attn1.hpp"
#include "nemochonk_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

using namespace strata::poly::nemochonk;

namespace {
int bad = 0;
std::mt19937 rng(7);

template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    if (cudaMalloc((void**) &p, h.size() * sizeof(T)) != cudaSuccess) std::printf("out of memory\n"), std::exit(2);
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> std::vector<T> host(const T* p, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
std::vector<float> noise(size_t n, float s) {
    std::normal_distribution<float> d(0.f, s);
    std::vector<float> v(n);
    for (auto& x : v) x = d(rng);
    return v;
}
void check(const char* what, bool ok, double err) {
    std::printf("%s %-28s %.3g\n", ok ? "ok  " : "FAIL", what, err);
    bad += !ok;
}
double worst(const std::vector<float>& a, const std::vector<double>& b) {
    double e = 0, m = 1e-30;
    for (size_t i = 0; i < b.size(); ++i) e = std::max(e, std::fabs(a[i] - b[i])), m = std::max(m, std::fabs(b[i]));
    return e / m;
}
// us a launch, 200 in a row on the null stream
void timed(const char* what, const std::function<void()>& f) {
    for (int i = 0; i < 20; ++i) f();
    cudaEvent_t a, b;
    cudaEventCreate(&a), cudaEventCreate(&b);
    float best = 1e9f;
    for (int r = 0; r < 5; ++r) {
        cudaEventRecord(a);
        for (int i = 0; i < 200; ++i) f();
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        best = std::min(best, ms * 5.0f);
    }
    std::printf("time %-34s %7.1f us\n", what, best);
}
uint16_t bf(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) (u >> 16);
}
float unbf(uint16_t h) {
    const uint32_t u = (uint32_t) h << 16;
    float x;
    std::memcpy(&x, &u, 4);
    return x;
}

void inputs() {
    const int N = 3072;
    const auto x = noise(N, 1.f), xq = noise(N, 1.f), ln = noise(128, 1.f), lb = noise(128, .2f), ip = noise(4 * N, .02f);
    const auto mat = [&](int rows) {
        std::vector<uint16_t> w;
        for (float v : noise((size_t) rows * N, .02f)) w.push_back(bf(v));
        return w;
    };
    const auto wk = mat(256), wv = mat(256), ik = mat(128), iq = mat(512);
    const auto mul = [&](const std::vector<uint16_t>& w, int rows, const std::vector<float>& v) {
        std::vector<double> y(rows, 0.0);
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < N; ++i) y[r] += (double) unbf(w[(size_t) r * N + i]) * v[i];
        return y;
    };
    Attn1Inputs in{};
    in.wk = dev(wk), in.wv = dev(wv), in.ik = dev(ik), in.iq = dev(iq), in.ip = dev(ip);
    in.x = dev(x), in.x_query = dev(xq), in.ik_norm = dev(ln), in.ik_bias = dev(lb);
    in.k_codes = dev(std::vector<int8_t>(256)), in.v_codes = dev(std::vector<int8_t>(256));
    in.k_scales = dev(std::vector<uint16_t>(8)), in.v_scales = dev(std::vector<uint16_t>(8));
    in.idx_keys = dev(std::vector<uint16_t>(128)), in.idx_q = dev(std::vector<float>(512)), in.idx_w = dev(std::vector<float>(4));
    float* work = dev(std::vector<float>(640));
    attn1_inputs(in, N, 1e-6f, work, nullptr);
    const auto stored = [&](const char* what, const std::vector<double>& y, const int8_t* c, const uint16_t* s) {
        const auto hc = host(c, 256);
        const auto hs = host(s, 8);
        double e = 0;
        for (int g = 0; g < 8; ++g) {
            double top = 0;
            for (int i = 0; i < 32; ++i) top = std::max(top, std::fabs(y[g * 32 + i]));
            const float d = __half2float(__ushort_as_half(hs[g]));
            for (int i = 0; i < 32; ++i) e = std::max(e, std::fabs(hc[g * 32 + i] * d - y[g * 32 + i]) / (top / 127.0));
        }
        check(what, e < 0.6, e);   // in steps of the code
    };
    stored("K stored", mul(wk, 256, x), in.k_codes, in.k_scales);
    stored("V stored", mul(wv, 256, x), in.v_codes, in.v_scales);
    auto key = mul(ik, 128, x);
    double mean = 0, var = 0;
    for (double v : key) mean += v / 128;
    for (double v : key) var += (v - mean) * (v - mean) / 128;
    for (int i = 0; i < 128; ++i) key[i] = (key[i] - mean) / std::sqrt(var + 1e-6) * ln[i] + lb[i];
    std::vector<float> got;
    for (uint16_t h : host(in.idx_keys, 128)) got.push_back(__half2float(__ushort_as_half(h)));
    double e = worst(got, key);
    check("index key", e < 1e-3, e);
    e = worst(host(in.idx_q, 512), mul(iq, 512, xq));
    check("index query", e < 1e-5, e);
    std::vector<double> w(4, 0.0);
    for (int r = 0; r < 4; ++r)
        for (int i = 0; i < N; ++i) w[r] += (double) ip[(size_t) r * N + i] * x[i];
    e = worst(host(in.idx_w, 4), w);
    check("index weights", e < 1e-5, e);
    timed("inputs, all", [&] { attn1_inputs(in, N, 1e-6f, work, nullptr); });
    Attn1Inputs s = in;
    s.iq = nullptr;
    timed("inputs, short chat", [&] { attn1_inputs(s, N, 1e-6f, work, nullptr); });
}

void select(int n, int kind) {
    auto s = noise(n, 1.f);
    if (kind == 1) for (auto& v : s) v = std::max(v, 0.f);              // many zeros
    if (kind == 2) for (auto& v : s) v = std::round(v * 4.f) / 4.f;      // many ties
    if (kind == 3) std::fill(s.begin(), s.end(), 0.f);
    std::vector<int32_t> want(n);
    for (int i = 0; i < n; ++i) want[i] = i;
    std::stable_sort(want.begin(), want.end(), [&](int a, int b) { return s[a] > s[b]; });
    want.resize(2048);
    std::sort(want.begin(), want.end());
    const size_t room = 4 * (size_t) n + 8000;
    float *ds = dev(s), *work = dev(std::vector<float>(room));
    int32_t* d = dev(std::vector<int32_t>(2048, -1));
    attn1_select(ds, n, d, 2048, work, room, nullptr);
    char name[64];
    std::snprintf(name, sizeof name, "select %d kind %d", n, kind);
    const auto got = host(d, 2048);
    int off = 0;
    for (int i = 0; i < 2048; ++i) off += got[i] != want[i];
    check(name, off == 0, off);
    if (kind == 0) timed(name, [&] { attn1_select(ds, n, d, 2048, work, room, nullptr); });
    cudaFree(ds), cudaFree(d), cudaFree(work);
}

void score(int n) {
    const auto q = noise(4 * 128, 1.f), w = noise(4, 1.f);
    std::vector<uint16_t> keys;
    std::vector<float> kf;
    for (float v : noise((size_t) n * 128, 1.f)) keys.push_back(__half_as_ushort(__float2half(v))), kf.push_back(__half2float(__float2half(v)));
    std::vector<double> want(n, 0.0);
    for (int k = 0; k < n; ++k)
        for (int h = 0; h < 4; ++h) {
            double d = 0;
            for (int i = 0; i < 128; ++i) d += (double) q[h * 128 + i] * kf[(size_t) k * 128 + i];
            want[k] += std::max(d, 0.0) * w[h] / 22.6;
        }
    const float *dq = dev(q), *dw = dev(w);
    const uint16_t* dk = dev(keys);
    float* out = dev(std::vector<float>(n));
    char name[64];
    std::snprintf(name, sizeof name, "score %d", n);
    attn1_score(dq, dw, dk, out, n, 1.f / 22.6f, nullptr);
    double e = worst(host(out, n), want);
    check(name, e < 1e-5, e);
    timed(name, [&] { attn1_score(dq, dw, dk, out, n, 1.f / 22.6f, nullptr); });
    timed("  the old one", [&] { idx_score4(dq, dw, dk, out, n, 1, n - 1, 1.f / 22.6f, nullptr); });
    cudaFree((void*) dk);
}

void look(int n_keys, int held, bool picked) {
    const auto q = noise(16 * 256, 1.f);
    std::vector<int8_t> kc((size_t) held * 256), vc(kc.size());
    for (auto& c : kc) c = (int8_t) ((int) (rng() % 255) - 127);
    for (auto& c : vc) c = (int8_t) ((int) (rng() % 255) - 127);
    std::vector<uint16_t> ks((size_t) held * 8), vs(ks.size());
    std::uniform_real_distribution<float> u(.002f, .02f);
    for (auto& s : ks) s = __half_as_ushort(__float2half(u(rng)));
    for (auto& s : vs) s = __half_as_ushort(__float2half(u(rng)));
    std::vector<int32_t> sel(held);
    for (int i = 0; i < held; ++i) sel[i] = i;
    if (picked) std::shuffle(sel.begin(), sel.end(), rng), std::sort(sel.begin(), sel.begin() + n_keys);
    const float scale = 1.f / 16.f;
    std::vector<double> want(16 * 256, 0.0);
    for (int h = 0; h < 16; ++h) {
        std::vector<double> d(n_keys);
        double top = -1e300, all = 0;
        for (int i = 0; i < n_keys; ++i) {
            const size_t k = (size_t) sel[i];
            for (int j = 0; j < 256; ++j)
                d[i] += (double) q[h * 256 + j] * kc[k * 256 + j] * __half2float(__ushort_as_half(ks[k * 8 + j / 32]));
            top = std::max(top, d[i] *= scale);
        }
        for (int i = 0; i < n_keys; ++i) {
            const size_t k = (size_t) sel[i];
            const double p = std::exp(d[i] - top);
            all += p;
            for (int j = 0; j < 256; ++j)
                want[h * 256 + j] += p * vc[k * 256 + j] * __half2float(__ushort_as_half(vs[k * 8 + j / 32]));
        }
        for (int j = 0; j < 256; ++j) want[h * 256 + j] /= all;
    }
    const float* dq = dev(q);
    const int8_t *dkc = dev(kc), *dvc = dev(vc);
    const uint16_t *dks = dev(ks), *dvs = dev(vs);
    const int32_t* ds = dev(sel);
    float *out = dev(std::vector<float>(16 * 256)), *part = dev(std::vector<float>(16 * 32 * 258));
    attn1_look(dq, dkc, dks, dvc, dvs, picked ? ds : nullptr, n_keys, scale, out, part, nullptr);
    char name[64];
    std::snprintf(name, sizeof name, "look %d of %d", n_keys, held);
    double e = worst(host(out, 16 * 256), want);
    check(name, e < 1e-4, e);
    timed(name, [&] { attn1_look(dq, dkc, dks, dvc, dvs, picked ? ds : nullptr, n_keys, scale, out, part, nullptr); });
    const auto old = [&] {
        attend(dq, nullptr, nullptr, picked ? ds : nullptr, n_keys, n_keys, picked ? 0 : 1, (picked ? held : n_keys) - 1, 1, 16, 256, scale,
               out, part, nullptr, dkc, dks, dvc, dvs);
    };
    old();
    e = worst(host(out, 16 * 256), want);
    check("  the old one", e < 1e-4, e);
    timed("  the old one", old);
}

// One row's picks, ring and Q8_1 in one launch against the three, and the router from BF16 against F32: the same bits.
void route(bool ties) {
    const int E = 512, N = 3072, L = 768;
    auto w = noise((size_t) E * N, .02f);
    for (auto& v : w) v = unbf(bf(v));
    std::vector<uint16_t> wh;
    for (float v : w) wh.push_back(bf(v));
    struct Q80 { uint16_t d; int8_t q[32]; };
    struct Q81 { uint16_t d, s; int8_t q[32]; };
    std::vector<uint8_t> lat((size_t) L * (N / 32) * 34), xq((size_t) N / 32 * 36);
    for (size_t i = 0; i < lat.size(); ++i) lat[i] = i % 34 == 0 ? 0 : i % 34 == 1 ? 0x10 : (uint8_t) rng();
    for (size_t i = 0; i < xq.size(); ++i) xq[i] = i % 36 == 0 || i % 36 == 2 ? 0 : i % 36 < 4 ? 0x10 : (uint8_t) rng();
    const float* x = dev(noise(N, 1.f));
    const void *dw = dev(w), *dl = dev(lat), *dx = dev(xq);
    uint16_t* half = dev(std::vector<uint16_t>((size_t) E * N));
    uint32_t* lost = dev(std::vector<uint32_t>(1));
    gate_to_bf16((const float*) dw, half, E * N, lost, nullptr);
    check("router held in BF16", host(half, wh.size()) == wh && host(lost, 1)[0] == 0, host(lost, 1)[0]);
    float *a = dev(std::vector<float>(E + L)), *b = dev(std::vector<float>(E + L));
    decode_router_latent(dw, dl, x, dx, a, N, E, L, nullptr);
    decode_router_latent(half, dl, x, dx, b, N, E, L, nullptr, true);
    const auto ha = host(a, E + L), hb = host(b, E + L);
    check("router, same bits", std::memcmp(ha.data(), hb.data(), ha.size() * 4) == 0, worst(hb, {ha.begin(), ha.end()}));
    timed("router F32", [&] { decode_router_latent(dw, dl, x, dx, a, N, E, L, nullptr); });
    timed("router BF16", [&] { decode_router_latent(half, dl, x, dx, b, N, E, L, nullptr, true); });
    auto lg = noise(E, 2.f);
    if (ties) for (auto& v : lg) v = std::round(v);
    std::vector<float> in = lg;
    for (float v : noise(L, 1.f)) in.push_back(v);
    const float *logits = dev(in), *bias = dev(ties ? std::vector<float>(E, 0.f) : noise(E, .1f));
    std::vector<const void*> places(E, half);
    for (int i = 0; i < E; i += 5) places[i] = nullptr;
    const void* const* slots = dev(places);
    struct Out { int32_t* ids; float* w; uint32_t* seq; int32_t* hi; float *hw, *hx; DecodeBell* bell; } o[2];
    for (auto& q : o) {
        q.ids = dev(std::vector<int32_t>(10)), q.w = dev(std::vector<float>(10)), q.seq = dev(std::vector<uint32_t>(2));
        cudaMallocHost((void**) &q.hi, 40), cudaMallocHost((void**) &q.hw, 40), cudaMallocHost((void**) &q.hx, L * 4);
        cudaMallocHost((void**) &q.bell, sizeof(DecodeBell));
        std::memset(q.hx, 0, L * 4), std::memset(q.bell, 0, sizeof(DecodeBell));
    }
    uint8_t* lq = dev(std::vector<uint8_t>(L / 32 * 36));
    const auto old = [&] {
        moe_route(logits, bias, o[0].ids, o[0].w, 1, E, 10, 1e-9f, 3.16f, 1, nullptr);
        bell_ring(o[0].ids, o[0].w, slots, 10, logits + E, L, o[0].hi, o[0].hw, o[0].hx, o[0].bell, o[0].seq, nullptr);
    };
    const auto now = [&] {
        bell_route(logits, bias, o[1].ids, o[1].w, E, 10, 1e-9f, 3.16f, 1, slots, logits + E, L, lq, o[1].hi, o[1].hw, o[1].hx,
                   o[1].bell, o[1].seq, nullptr);
    };
    old(), now();
    cudaDeviceSynchronize();
    const bool same = host(o[0].ids, 10) == host(o[1].ids, 10) && host(o[0].w, 10) == host(o[1].w, 10) &&
                      host(o[0].seq, 2) == host(o[1].seq, 2) && !std::memcmp(o[0].hi, o[1].hi, 40) &&
                      !std::memcmp(o[0].hw, o[1].hw, 40) && !std::memcmp(o[0].hx, o[1].hx, L * 4) &&
                      !std::memcmp((void*) o[0].bell, (void*) o[1].bell, sizeof(DecodeBell));
    check(ties ? "picks with ties, same bits" : "picks, same bits", same, host(o[1].seq, 2)[1]);
    double e = 0;
    const auto q = host(lq, L / 32 * 36);
    for (int i = 0; i < L; ++i) {
        uint16_t d;
        std::memcpy(&d, &q[i / 32 * 36], 2);
        e = std::max(e, std::fabs((double) (int8_t) q[i / 32 * 36 + 4 + i % 32] * __half2float(__ushort_as_half(d)) - in[E + i]));
    }
    check("latent's Q8_1", e < .03, e);
    if (ties) return;
    timed("picks and ring, two launches", old);
    timed("picks, ring and Q8_1, one", now);
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return std::puts("SKIP (no GPU)"), 77;
    inputs();
    route(false), route(true);
    for (int k = 0; k < 4; ++k)
        for (int m : {2049, 20000, 40001, 49152, 64000, 117000, 160000}) select(m, k);
    for (int m : {2049, 20001, 117000}) score(m);
    for (int m : {1, 7, 100, 430, 2048}) look(m, m, false);
    look(2048, 20000, true);
    std::printf("%s\n", bad ? "FAILED" : "PASSED");
    return bad != 0;
}
