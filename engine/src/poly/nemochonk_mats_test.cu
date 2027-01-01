// poly_nemochonk_mats_test - nemochonk_mats.cu against one launch a matrix, to the bit, and the time of both.
#define STRATA_IQ_FORMATS_ONLY
#include "../kernels/cuda/iq_kernels.cu"

#include "nemochonk_mats.hpp"

#include <array>
#include <chrono>
#include <functional>
#include <random>
#include <string>
#include <vector>

using namespace strata::poly::nemochonk;

namespace strata::kernels {
namespace {
// what the engine launches today: mmvq_kernel a matrix, and for the card's picks the same a pick
template <int TY>
__global__ void __launch_bounds__(128) picks_kernel(const void* const* table, const int32_t* ids, size_t off, const uint8_t* x,
                                                    size_t xs, int every, float* y, size_t ys, size_t rb, int n_in, int n_out) {
    const int row = blockIdx.x * 4 + threadIdx.y, j = blockIdx.y;
    if (row >= n_out) return;
    const uint8_t* w = (const uint8_t*) table[ids[j]];
    if (!w) return;
    const float s = row_dot<TY>(w + off + (size_t) row * rb, (const block_q8_1*) (x + j / every * xs), n_in / Fmt<TY>::qk, threadIdx.x);
    if (threadIdx.x == 0) y[j * ys + row] = s;
}
size_t row_bytes(int t) {
    return t == 12 ? sizeof(block_q4_K) : t == 16 ? sizeof(block_iq2_xxs) : t == 17 ? sizeof(block_iq2_xs) : t == 18 ? sizeof(block_iq3_xxs)
         : t == 21 ? sizeof(block_iq3_s) : t == 22 ? sizeof(block_iq2_s) : t == 23 ? sizeof(block_iq4_xs) : sizeof(block_iq1_m);
}
void one(const MatsJob& j) {
    const size_t rb = row_bytes(j.type) * (j.n_in / 256);
    const dim3 grid((j.n_out + 3) / 4, j.count), block(32, 4);
    switch (j.type) {
#define ONE(T) case T: if (j.table) picks_kernel<T><<<grid, block>>>(j.table, j.ids, j.offset, (const uint8_t*) j.x, j.x_stride, j.x_every, j.y, j.y_stride, rb, j.n_in, j.n_out); \
                       else mmvq_kernel<T><<<grid, block>>>((const uint8_t*) j.w, rb, (const block_q8_1*) j.x, j.y, j.n_in, j.n_out, 1); break;
        ONE(12) ONE(16) ONE(17) ONE(18) ONE(21) ONE(22) ONE(23) ONE(29)
#undef ONE
        default: mats(&j, 1, 1, false, nullptr);
    }
}
}  // namespace
}  // namespace strata::kernels
using namespace strata::kernels;

namespace {
int bad = 0;
std::mt19937 rng(11);

template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    if (cudaMalloc((void**) &p, h.size() * sizeof(T)) != cudaSuccess) std::printf("out of memory\n"), std::exit(2);
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
std::vector<float> host(const float* p, size_t n) {
    std::vector<float> h(n);
    cudaDeviceSynchronize();
    cudaMemcpy(h.data(), p, n * 4, cudaMemcpyDeviceToHost);
    return h;
}
// random bytes with a sane fp16 scale a block
uint8_t* weights(int t, int n_in, int n_out, size_t lead = 0) {
    if (t == 30) {
        std::vector<uint8_t> h((size_t) n_in * n_out * 2);
        std::normal_distribution<float> d(0.f, 1.f);
        for (size_t i = 0; i < h.size() / 2; ++i) {
            const float f = d(rng);
            std::memcpy(&h[2 * i], (const uint8_t*) &f + 2, 2);
        }
        return dev(h);
    }
    const size_t b = row_bytes(t);
    std::vector<uint8_t> h(lead + (size_t) n_in / 256 * n_out * b);
    for (size_t i = 0; i + 4 <= h.size(); i += 4) { const uint32_t r = rng(); std::memcpy(&h[i], &r, 4); }
    std::uniform_real_distribution<float> scale(1e-3f, 1e-2f);
    for (size_t at = lead; at < h.size(); at += b) {
        const uint16_t d = __half_as_ushort(__float2half(scale(rng)));
        uint8_t* p = h.data() + at;
        if (t == 29) {
            uint16_t sc[4];
            std::memcpy(sc, p + b - 8, 8);
            for (int i = 0; i < 4; ++i) sc[i] = (uint16_t) ((sc[i] & 0x0fff) | (((d >> (4 * i)) & 0xf) << 12));
            std::memcpy(p + b - 8, sc, 8);
        } else if (t == 12) {
            std::memcpy(p, &d, 2), std::memcpy(p + 2, &d, 2);   // d, dmin
        } else {
            std::memcpy(p, &d, 2);
        }
    }
    return dev(h);
}
// mostly0: as behind the squared ReLU, 86 of 100 values are 0, and one block of 32 all 0
const void* column(int n, bool floats, bool mostly0) {
    std::normal_distribution<float> d(0.f, 1.f);
    std::vector<float> x(n);
    for (auto& v : x) v = d(rng);
    if (mostly0) {
        for (auto& v : x) v = v > 1.08f ? v * v : 0.f;
        std::fill_n(x.begin() + 64, 32, 0.f);
    }
    if (floats) return dev(x);
    std::vector<block_q8_1> q(n / 32);
    for (int b = 0; b < n / 32; ++b) {
        float m = 0;
        for (int i = 0; i < 32; ++i) m = std::max(m, std::fabs(x[b * 32 + i]));
        const float s = m > 0 ? m / 127 : 1.f;
        int sum = 0;
        for (int i = 0; i < 32; ++i) sum += q[b].qs[i] = (int8_t) std::lround(x[b * 32 + i] / s);
        q[b].ds.x = __float2half(s), q[b].ds.y = __float2half(s * sum);
    }
    return dev(q);
}
struct Case { int type, n_in, n_out, count; };
std::vector<MatsJob> jobs(const std::vector<Case>& cs, bool mostly0 = false) {
    std::vector<MatsJob> r;
    for (const auto& c : cs) {
        MatsJob j{c.type, c.n_in, c.n_out, c.count};
        j.x = column(c.n_in, c.type == 30, mostly0), j.x_every = c.count;
        j.y = dev(std::vector<float>((size_t) c.n_out * c.count, -7.f)), j.y_stride = c.n_out;
        if (c.count == 1) j.w = weights(c.type, c.n_in, c.n_out);
        else {
            std::vector<const void*> t(c.count + 2, nullptr);
            std::vector<int32_t> ids;
            for (int i = 0; i < c.count; ++i) {
                ids.push_back((i * 3 + 1) % (c.count + 2));
                if (i != 4) t[ids[i]] = weights(c.type, c.n_in, c.n_out, 128);
            }
            j.table = dev(t), j.ids = dev(ids), j.offset = 128;
        }
        r.push_back(j);
    }
    return r;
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
void run(const char* name, const std::vector<Case>& cs) {
    auto js = jobs(cs);
    std::vector<std::vector<float>> want;
    double mb = 0;
    for (const auto& j : js) {
        one(j), want.push_back(host(j.y, (size_t) j.n_out * j.count));
        mb += (double) j.n_out * (j.count > 4 ? j.count - 1 : j.count) * (j.type == 30 ? j.n_in * 2. : row_bytes(j.type) * (j.n_in / 256.)) / 1e6;
    }
    std::printf("%-18s %4.1f us to read | now %4.1f", name, mb / .912, timed([&] { for (auto& j : js) one(j); }));
    const struct { int rows; bool staged; const char* name; } ways[] = {{1, false, "1"}, {2, false, "2"}, {4, false, "4"}, {2, true, "2s"}, {4, true, "4s"}, {8, true, "8s"}};
    for (const auto& way : ways) {
        for (auto& j : js) cudaMemset(j.y, 0, (size_t) j.n_out * j.count * 4);
        for (size_t i = 0; i < js.size(); ++i)
            if (js[i].count > 4) {   // the expert that is not there keeps what was in its place
                std::vector<float> keep(js[i].n_out, -7.f);
                cudaMemcpy(js[i].y + 4 * js[i].y_stride, keep.data(), keep.size() * 4, cudaMemcpyHostToDevice);
            }
        const auto go = [&] { mats(js.data(), (int) js.size(), way.rows, way.staged, nullptr); };
        go();
        size_t diff = 0, odd = 0;
        for (size_t i = 0; i < js.size(); ++i) {
            const auto got = host(js[i].y, want[i].size());
            for (size_t k = 0; k < got.size(); ++k) diff += std::memcmp(&got[k], &want[i][k], 4) != 0, odd += !std::isfinite(want[i][k]);
        }
        bad += diff || odd;
        std::printf(" | %s %4.1f%s", way.name, timed(go), diff || odd ? " FAIL" : "");
    }
    std::printf("\n");
}
// The quantized matrices of `a` and then `b` rows a warp, by the first and the other quantized jobs; BF16 ones of `f`.
void run_lean(const char* name, const std::vector<Case>& cs, std::vector<std::array<int, 3>> ways, bool mostly0 = false, bool zeros = false) {
    rng.seed(11);
    auto js = jobs(cs, mostly0);
    std::vector<std::vector<float>> want;
    for (const auto& j : js) one(j), want.push_back(host(j.y, (size_t) j.n_out * j.count));
    float today = 1e9f;
    for (const auto& [rows, staged] : {std::pair{1, false}, {2, true}, {4, true}})
        today = std::min(today, timed([&, rows = rows, staged = staged] { mats(js.data(), (int) js.size(), rows, staged, nullptr); }));
    std::printf("%-14s today %4.1f", name, today);
    for (const auto& [a, b, f] : ways) {
        int rows[kMatsJobs], seen = 0;
        for (size_t i = 0; i < js.size(); ++i) rows[i] = js[i].type == 30 ? f : seen++ ? b : a;
        for (auto& j : js) cudaMemset(j.y, 0, (size_t) j.n_out * j.count * 4);
        for (auto& j : js)
            if (j.count > 4) {
                std::vector<float> keep(j.n_out, -7.f);
                cudaMemcpy(j.y + 4 * j.y_stride, keep.data(), keep.size() * 4, cudaMemcpyHostToDevice);
            }
        const auto go = [&] { return lean(js.data(), (int) js.size(), rows, zeros, nullptr); };
        size_t diff = !go();
        for (size_t i = 0; i < js.size(); ++i) {
            const auto got = host(js[i].y, want[i].size());
            for (size_t k = 0; k < got.size(); ++k) diff += std::memcmp(&got[k], &want[i][k], 4) != 0;
        }
        bad += diff != 0;
        std::printf(" | %d/%d/%d %4.1f%s", a, b, f, timed([&] { go(); }), diff ? " FAIL" : "");
    }
    std::printf("\n");
}
// tabled() against the quickest of mats(), with the inputs as the engine has them: one for all matrices, and one an
// expert for the way down.
void run_tab(const char* name, const std::vector<Case>& cs, bool down = false) {
    rng.seed(11);
    auto js = jobs(cs, down);
    for (size_t i = 0; i < js.size(); ++i) {
        for (size_t k = 0; k < i; ++k)
            if (js[k].count == 1 && js[i].count == 1 && js[k].n_in == js[i].n_in && (js[k].type == 30) == (js[i].type == 30)) js[i].x = js[k].x;
        if (down && js[i].count > 1) {
            const size_t one_x = (size_t) js[i].n_in / 32 * sizeof(block_q8_1);
            uint8_t* x = dev(std::vector<uint8_t>(one_x * js[i].count));
            for (int e = 0; e < js[i].count; ++e) cudaMemcpy(x + e * one_x, column(js[i].n_in, false, true), one_x, cudaMemcpyDeviceToDevice);
            js[i].x = x, js[i].x_stride = one_x, js[i].x_every = 1;
        }
    }
    std::vector<std::vector<float>> want;
    double mb = 0;
    for (const auto& j : js) {
        one(j), want.push_back(host(j.y, (size_t) j.n_out * j.count));
        mb += (double) j.n_out * (j.count > 4 ? j.count - 1 : j.count) * (j.type == 30 ? j.n_in * 2. : row_bytes(j.type) * (j.n_in / 256.)) / 1e6;
    }
    float today = 1e9f;
    for (const auto& [rows, staged] : {std::pair{1, false}, {2, true}, {4, true}})
        today = std::min(today, timed([&, rows = rows, staged = staged] { mats(js.data(), (int) js.size(), rows, staged, nullptr); }));
    std::printf("tab %-16s %4.1f to read | today %4.1f", name, mb / .912, today);
    for (const int warps : {16, 32}) {
        for (auto& j : js) cudaMemset(j.y, 0, (size_t) j.n_out * j.count * 4);
        for (auto& j : js)
            if (j.count > 4) {
                std::vector<float> keep(j.n_out, -7.f);
                cudaMemcpy(j.y + 4 * j.y_stride, keep.data(), keep.size() * 4, cudaMemcpyHostToDevice);
            }
        const auto go = [&] { return tabled(js.data(), (int) js.size(), warps, nullptr); };
        size_t diff = !go();
        for (size_t i = 0; i < js.size(); ++i) {
            const auto got = host(js[i].y, want[i].size());
            for (size_t k = 0; k < got.size(); ++k) diff += std::memcmp(&got[k], &want[i][k], 4) != 0;
        }
        bad += diff != 0;
        std::printf(" | %d warps %4.1f", warps, timed([&] { go(); }));
        if (diff) std::printf(" FAIL %zu", diff);
    }
    std::printf("\n"), std::fflush(stdout);
}
void tab() {
    if (!tabled_ready()) {
        int most = 0;
        cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0);
        std::printf("tab: not on this card, a block may have %d bytes of shared memory FAILED\n", most), ++bad;
        return;
    }
    const std::vector<Case> two{{30, 3072, 24, 1}, {30, 3072, 72, 1}};
    const auto mixer = [&](const char* name, int k, int v, int q, int g) {
        auto c = two;
        c.push_back({k, 3072, 9216, 1}), c.push_back({v, 3072, 4608, 1}), c.push_back({q, 3072, 3072, 1}), c.push_back({g, 3072, 1536, 1});
        run_tab(name, c);
    };
    mixer("mixer 37", 21, 21, 21, 21), mixer("mixer 18", 21, 21, 23, 21), mixer("mixer 4", 22, 18, 18, 16), mixer("mixer all", 18, 21, 17, 22);
    run_tab("ups 19", {{18, 768, 4096, 10}, {23, 3072, 4096, 1}}), run_tab("ups 29", {{22, 768, 4096, 10}, {21, 3072, 4096, 1}});
    run_tab("ups 3S", {{21, 768, 4096, 10}, {18, 3072, 4096, 1}}), run_tab("ups 2XS", {{17, 768, 4096, 10}, {12, 3072, 4096, 1}});
    run_tab("ups 1M", {{29, 768, 4096, 10}, {21, 3072, 4096, 1}}), run_tab("ups 2XXS", {{16, 768, 4096, 10}, {22, 3072, 4096, 1}});
    run_tab("downs 19", {{22, 4096, 768, 10}, {23, 4096, 3072, 1}}, true), run_tab("downs 33", {{16, 4096, 768, 10}, {21, 4096, 3072, 1}}, true);
    run_tab("downs 2XS", {{17, 4096, 768, 10}, {21, 4096, 3072, 1}}, true), run_tab("downs most", {{18, 4096, 768, 10}, {21, 4096, 3072, 1}}, true);
    for (const int t : {21, 23, 18, 22}) run_tab(("mixer out " + std::to_string(t)).c_str(), {{t, 1536, 3072, 1}});
    run_tab("odd rows", {{21, 3072, 13, 1}, {18, 768, 7, 10}, {22, 1536, 5, 1}, {30, 3072, 5, 1}, {16, 4096, 3, 1}});
}
}  // namespace

int main(int argc, char** argv) {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return std::puts("SKIP (no GPU)"), 77;
    std::puts("tab: us, best of mats() and tabled()"), tab();
    if (argc > 1 && std::string(argv[1]) == "tab") return std::puts(bad ? "FAILED" : "PASSED"), bad != 0;
    std::puts("lean: us by rows a warp: first matrix/others/BF16");
    const std::vector<std::array<int, 3>> up{{16, 4, 4}, {16, 8, 4}, {16, 16, 4}, {32, 8, 4}}, down{{4, 4, 4}, {8, 4, 4}, {8, 8, 4}, {12, 4, 4}},
        mix{{4, 4, 4}, {8, 8, 4}, {12, 12, 4}, {8, 8, 8}};
    for (const int t : {16, 17, 22, 18, 21, 23, 29, 12}) {
        run_lean(("lean up " + std::to_string(t)).c_str(), {{t, 768, 4096, 10}}, up);
        run_lean(("lean down " + std::to_string(t)).c_str(), {{t, 4096, 768, 10}}, down);
    }
    run_lean("lean ups 19", {{18, 768, 4096, 10}, {23, 3072, 4096, 1}}, up), run_lean("lean ups 29", {{22, 768, 4096, 10}, {21, 3072, 4096, 1}}, up);
    run_lean("lean downs 19", {{22, 4096, 768, 10}, {23, 4096, 3072, 1}}, down), run_lean("lean downs 33", {{16, 4096, 768, 10}, {21, 4096, 3072, 1}}, down);
    for (const bool zeros : {false, true}) {   // x as it is behind the squared ReLU
        const auto name = [&](const char* of) { return std::string(zeros ? "zeros " : "lean0 ") + of; };
        for (const int t : {16, 17, 22, 18, 21, 23, 29, 12})
            run_lean(name(("down " + std::to_string(t)).c_str()).c_str(), {{t, 4096, 768, 10}}, down, true, zeros);
        run_lean(name("downs 19").c_str(), {{22, 4096, 768, 10}, {23, 4096, 3072, 1}}, down, true, zeros);
        run_lean(name("downs 33").c_str(), {{16, 4096, 768, 10}, {21, 4096, 3072, 1}}, down, true, zeros);
        run_lean(name("dense x").c_str(), {{22, 4096, 768, 10}, {21, 4096, 3072, 1}}, down, false, zeros);
    }
    run_lean("lean odd rows", {{21, 3072, 13, 1}, {18, 768, 7, 10}, {30, 3072, 5, 1}}, mix);
    run_lean("lean mixer 37", {{30, 3072, 24, 1}, {30, 3072, 72, 1}, {21, 3072, 3072, 1}, {21, 3072, 9216, 1}, {21, 3072, 4608, 1}, {21, 3072, 1536, 1}}, mix);
    run_lean("lean mixer 18", {{30, 3072, 24, 1}, {30, 3072, 72, 1}, {23, 3072, 3072, 1}, {21, 3072, 9216, 1}, {21, 3072, 4608, 1}, {21, 3072, 1536, 1}}, mix);
    run_lean("lean mixer 4", {{30, 3072, 24, 1}, {30, 3072, 72, 1}, {18, 3072, 3072, 1}, {22, 3072, 9216, 1}, {18, 3072, 4608, 1}, {16, 3072, 1536, 1}}, mix);
    const std::pair<int, const char*> types[] = {{16, "IQ2_XXS"}, {17, "IQ2_XS"}, {22, "IQ2_S"}, {18, "IQ3_XXS"}, {21, "IQ3_S"}, {23, "IQ4_XS"}, {29, "IQ1_M"}, {12, "Q4_K"}};
    for (auto& [t, s] : types) run((std::string(s) + " 3072x9216").c_str(), {{t, 3072, 9216, 1}});
    for (auto& [t, s] : types) run((std::string(s) + " up x10").c_str(), {{t, 768, 4096, 10}});
    for (auto& [t, s] : types) run((std::string(s) + " down x10").c_str(), {{t, 4096, 768, 10}});
    run("short rows", {{21, 3072, 13, 1}, {18, 768, 7, 10}, {30, 3072, 5, 1}});
    run("BF16 alpha, beta", {{30, 3072, 24, 1}, {30, 3072, 72, 1}});
    run("mixer 37", {{21, 3072, 3072, 1}, {21, 3072, 9216, 1}, {21, 3072, 4608, 1}, {21, 3072, 1536, 1}, {30, 3072, 24, 1}, {30, 3072, 72, 1}});
    run("BF16 first 37"  , {{30, 3072, 24, 1}, {30, 3072, 72, 1}, {21, 3072, 3072, 1}, {21, 3072, 9216, 1}, {21, 3072, 4608, 1}, {21, 3072, 1536, 1}});
    run("mixer 18", {{23, 3072, 3072, 1}, {21, 3072, 9216, 1}, {21, 3072, 4608, 1}, {21, 3072, 1536, 1}, {30, 3072, 24, 1}, {30, 3072, 72, 1}});
    run("BF16 first 18"  , {{30, 3072, 24, 1}, {30, 3072, 72, 1}, {23, 3072, 3072, 1}, {21, 3072, 9216, 1}, {21, 3072, 4608, 1}, {21, 3072, 1536, 1}});
    run("mixer 4", {{18, 3072, 3072, 1}, {22, 3072, 9216, 1}, {18, 3072, 4608, 1}, {16, 3072, 1536, 1}, {30, 3072, 24, 1}, {30, 3072, 72, 1}});
    run("BF16 first 4"  , {{30, 3072, 24, 1}, {30, 3072, 72, 1}, {18, 3072, 3072, 1}, {22, 3072, 9216, 1}, {18, 3072, 4608, 1}, {16, 3072, 1536, 1}});
    run("ups 19", {{23, 3072, 4096, 1}, {18, 768, 4096, 10}});
    run("ups 29", {{21, 3072, 4096, 1}, {22, 768, 4096, 10}});
    run("downs 19", {{23, 4096, 3072, 1}, {22, 4096, 768, 10}});
    run("mixer out IQ3_S", {{21, 1536, 3072, 1}});
    run("mixer out IQ4_XS", {{23, 1536, 3072, 1}});
    for (const int t : {21, 23, 18}) run("dense up", {{t, 3072, 12288, 1}}), run("dense down", {{t, 12288, 3072, 1}});
    run("downs 33", {{21, 4096, 3072, 1}, {16, 4096, 768, 10}});
    std::printf("%s\n", bad ? "FAILED" : "PASSED");
    return bad != 0;
}
