// src/poly/nemochonk_experts_read_test.cu - experts_read() against the kernels it stands in for: how far apart, and the time.
#include "nemochonk_experts_read.hpp"
#include "nemochonk_kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace strata::poly::nemochonk;
namespace {
size_t block(int t) { return t == 16 ? 66 : t == 17 ? 74 : t == 18 ? 98 : t == 21 ? 110 : t == 22 ? 82 : 56; }
}  // namespace
namespace strata::kernels {   // iq_kernels.cu has it, which takes long to build
size_t iq_row_bytes(int type, int64_t n) noexcept { return (size_t) n / 256 * block(type); }
}  // namespace strata::kernels
namespace {
constexpr int LAT = 768, HID = 4096;
std::mt19937 rng(5);
void ok(cudaError_t e) {
    if (e != cudaSuccess) std::printf("CUDA: %s FAILED\n", cudaGetErrorString(e)), std::exit(1);
}
template <class T> T* dev(const std::vector<T>& x) {
    T* p = nullptr;
    ok(cudaMalloc(&p, x.size() * sizeof(T))), ok(cudaMemcpy(p, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
std::vector<float> host(const float* p, size_t n) {
    std::vector<float> x(n);
    ok(cudaMemcpy(x.data(), p, n * 4, cudaMemcpyDeviceToHost));
    return x;
}
size_t matrix(int t) { return (size_t) LAT * HID / 256 * block(t); }
// Random bytes with a sane scale a block
void fill(uint8_t* p, int t, size_t bytes) {
    for (size_t i = 0; i + 4 <= bytes; i += 4) { const uint32_t r = rng(); std::memcpy(p + i, &r, 4); }
    std::uniform_real_distribution<float> scale(1e-3f, 1e-2f);
    const size_t b = block(t);
    for (size_t at = 0; at < bytes; at += b) {
        const uint16_t d = __half_as_ushort(__float2half(scale(rng)));
        if (t == 29)
            for (int i = 0; i < 4; ++i) {
                uint16_t s;
                std::memcpy(&s, p + at + b - 8 + 2 * i, 2);
                s = (uint16_t) ((s & 0x0fff) | (((d >> (4 * i)) & 0xf) << 12)), std::memcpy(p + at + b - 8 + 2 * i, &s, 2);
            }
        else std::memcpy(p + at, &d, 2);
    }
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
bool run(int up, int down, int rows, int experts) {
    rng.seed(5);
    const size_t step = matrix(up) + matrix(down);
    std::vector<uint8_t> w(step * experts);
    for (int e = 0; e < experts; ++e) fill(&w[e * step], up, matrix(up)), fill(&w[e * step + matrix(up)], down, matrix(down));
    std::vector<int64_t> at_up, at_down;
    for (int e = 0; e < experts; ++e) at_up.push_back((int64_t) (((size_t) e * 7 + 3) % experts * step)), at_down.push_back(at_up.back() + (int64_t) matrix(up));
    // some experts get most of the rows, each gets one
    std::vector<int32_t> count(experts, 1), bounds{0}, tokens;
    for (int i = experts; i < rows; ++i) ++count[std::min<size_t>(experts - 1, (size_t) (std::pow((rng() % 65536) / 65536.0, 2) * experts))];
    for (const int c : count) bounds.push_back(bounds.back() + c);
    for (int i = 0; i < rows; ++i) tokens.push_back((int32_t) (rng() % 2048));
    const int most = *std::max_element(count.begin(), count.end());
    std::normal_distribution<float> g;
    std::vector<float> z((size_t) 2048 * LAT);
    for (float& f : z) f = g(rng);
    const uint8_t* dw = dev(w);
    const int64_t *du = dev(at_up), *dd = dev(at_down);
    const int32_t *db = dev(bounds), *dt = dev(tokens);
    const size_t n = (size_t) rows, bytes = n * HID * 4;
    float *dz = dev(z), *hid = dev(std::vector<float>(n * HID)), *ya = dev(std::vector<float>(n * LAT)), *yb = dev(std::vector<float>(n * LAT));
    void *xa = dev(std::vector<float>(n * LAT)), *xb = dev(std::vector<float>(n * HID));
    bool took = true;
    const auto today = [&] {
        i8_quantize_q8(dz, dt, LAT, rows, LAT, xa, nullptr);
        took &= strata::kernels::gemm_iq_i8_grouped(up, dw, matrix(up), HID, LAT, xa, rows, db, experts, most, nullptr, hid, HID, nullptr, nullptr, du);
        sqrelu_i8_quantize_q8(hid, rows, HID, xb, 16.0f, nullptr);
        took &= strata::kernels::gemm_iq_i8_grouped(down, dw, matrix(down), LAT, HID, xb, rows, db, experts, most, nullptr, ya, LAT, nullptr, nullptr, dd);
    };
    const auto read = [&] { took &= experts_read({up, down, dw, du, dd, db, dt, rows, experts}, dz, yb, 16.0f, hid, bytes, nullptr); };
    today(), read();
    const auto a = host(ya, n * LAT), b = host(yb, n * LAT);
    double d = 0, s = 0;
    size_t other = 0;
    for (size_t i = 0; i < a.size(); ++i) d += std::pow((double) a[i] - b[i], 2), s += std::pow((double) a[i], 2), other += a[i] != b[i];
    const double apart = std::sqrt(d / std::max(s, 1e-30)), t0 = timed(today), t1 = timed(read);
    const bool fine = took && apart < 1e-3 && s > 0;
    std::printf("experts %d/%d %4d rows %3d experts: %5.2f ms, now %5.2f | apart %.1e, %.1f%% not the same%s\n", up, down, rows, experts, t0, t1, apart,
                100. * other / a.size(), fine ? "" : " FAIL");
    std::fflush(stdout);
    for (const void* p : {(const void*) dw, (const void*) du, (const void*) dd, (const void*) db, (const void*) dt, (const void*) dz, (const void*) hid,
                          (const void*) ya, (const void*) yb, (const void*) xa, (const void*) xb})
        cudaFree((void*) p);
    return fine;
}
}  // namespace

int main() {
    int bad = 0;
    for (const int t : {16, 17, 18, 21, 22, 29}) bad += !run(t, t, 2048, 50);
    for (const auto& [up, down] : {std::pair{22, 17}, {18, 22}, {21, 29}, {18, 21}}) bad += !run(up, down, 2048, 50);
    for (const auto& [rows, experts] : {std::pair{2048, 12}, {2048, 200}, {1024, 50}, {300, 50}, {40, 13}, {1, 1}}) bad += !run(21, 22, rows, experts);
    std::puts(bad ? "FAILED" : "PASSED");
    return bad != 0;
}
