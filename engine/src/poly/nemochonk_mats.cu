// src/poly/nemochonk_mats.cu - NemoChonk's matrices of one decode step in one launch, whatever their formats.
#define STRATA_IQ_FORMATS_ONLY
#include "../kernels/cuda/iq_kernels.cu"

#include "nemochonk_mats.hpp"

#include <stdexcept>
#include <string>

namespace strata::poly::nemochonk {
namespace {
using namespace strata::kernels;

struct Mats {
    int n;
    int first[kMatsJobs + 1];
    int per[kMatsJobs];   // blocks a matrix
    int rows[kMatsJobs];  // a warp, where they are not the same for all
    MatsJob job[kMatsJobs];
};

template <int TY> __device__ __forceinline__ size_t iq_row_bytes_dev(int n) {
    constexpr size_t b = TY == 12 ? sizeof(block_q4_K) : TY == 16 ? sizeof(block_iq2_xxs) : TY == 17 ? sizeof(block_iq2_xs)
                       : TY == 18 ? sizeof(block_iq3_xxs) : TY == 21 ? sizeof(block_iq3_s) : TY == 22 ? sizeof(block_iq2_s)
                       : TY == 23 ? sizeof(block_iq4_xs) : sizeof(block_iq1_m);
    return (size_t) (n / 256) * b;
}

template <int TY, bool STAGE>
__device__ __forceinline__ float mats_call(const uint8_t* row, const block_q8_1* x, int k, const uint32_t* grid) {
    using F = Fmt<TY>;
    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
    if constexpr (STAGE) return Split<TY>::apply(Split<TY>::template load<true>(row, kbx, iqs, grid), x + kbx * (F::qk / 32), iqs);
    else return F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
}

// A warp's rows from row0 on.  24 calls a row leave a quarter of the lanes idle, so there four rows share three
// passes: call c of row r is on lane (c + 24 r) % 32, and goes back to lane c for the sum.
template <int TY, bool WANT>
__device__ __forceinline__ void mats_rows(const uint8_t* w, const block_q8_1* x, float* y, int n_in, int n_out, int row0,
                                          int rows, uint32_t* buf) {
    constexpr bool STAGE = WANT && kStageIqGrid<TY>;
    const uint32_t* grid = stage_iq_grid<TY, STAGE>(buf, (int) threadIdx.x, 128);
    const int lane = (int) threadIdx.x & 31, calls = n_in / Fmt<TY>::qk * Fmt<TY>::ipb;
    const size_t rb = iq_row_bytes_dev<TY>(n_in);
    if (calls == 24 && rows % 4 == 0) {
        for (int r0 = row0; r0 < row0 + rows && r0 < n_out; r0 += 4) {
            float a[4] = {};
#pragma unroll
            for (int f = lane; f < 96; f += 32) {
                const int r = f / 24, c = f - r * 24;
                if (r0 + r < n_out) a[r] += mats_call<TY, STAGE>(w + (size_t) (r0 + r) * rb, x, c, grid);
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float v = __shfl_sync(0xffffffffu, a[r], (lane + 24 * r) & 31);
                const float s = warp_sum(lane < 24 ? v : 0.0f);
                if (lane == 0 && r0 + r < n_out) y[r0 + r] = s;
            }
        }
        return;
    }
    for (int r = row0; r < row0 + rows && r < n_out; ++r) {
        float s = 0.0f;
        for (int k = lane; k < calls; k += 32) s += mats_call<TY, STAGE>(w + (size_t) r * rb, x, k, grid);
        s = warp_sum(s);
        if (lane == 0) y[r] = s;
    }
}

__device__ __forceinline__ void mats_bf16(const uint16_t* w, const float* x, float* y, int n_in, int n_out, int row0, int rows) {
    const int lane = (int) threadIdx.x & 31;
    for (int r = row0; r < row0 + rows && r < n_out; ++r) {
        float s = 0.0f;
        for (int i = lane; i < n_in; i += 32) s += x[i] * __uint_as_float((unsigned) w[(size_t) r * n_in + i] << 16);
        s = warp_sum(s);
        if (lane == 0) y[r] = s;
    }
}

// Less work a weight, to the same bits: the signs by plain integer operations, a thread keeps its part of x for all its
// rows, and four rows share the steps of their sums.
struct Held {
    int u[8];
    float d8;
    uint32_t some;   // bit j: u[j] is not 0
};

// ZEROS: where x is 0 a codebook entry does not matter, so those lanes all read entry 0 and share one line of the cache.
template <bool ZEROS> __device__ __forceinline__ uint32_t entry(uint32_t at, uint32_t some, int j, uint32_t wide) {
    if constexpr (ZEROS) return (some >> j) & wide ? at : 0u;
    else return at;
}

// g with the bytes negated whose bit of the nibble is set.  No byte of g is 0, so nothing carries.
__device__ __forceinline__ int signed4(uint32_t g, uint32_t nibble) {
    const uint32_t ones = (nibble * 0x00204081u) & 0x01010101u;
    return (int) ((g ^ (ones * 255u)) + ones);
}

__device__ __forceinline__ uint32_t ksigns(uint32_t v) { return v ^ ((__popc(v) & 1u) << 7); }

template <int TY> inline constexpr bool kLean = TY == 16 || TY == 17 || TY == 18 || TY == 21 || TY == 22;

template <int TY, bool ZEROS>
__device__ __forceinline__ typename Split<TY>::W lean_load(const uint8_t* row, int kbx, int iqs, uint32_t some) {
    typename Split<TY>::W r;
    if constexpr (TY == 16) {
        const auto* b = (const block_iq2_xxs*) row + kbx;
        const uint32_t q = (uint32_t) get_int_b2(b->qs, iqs), aux = (uint32_t) get_int_b2(b->qs, iqs + 1);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint2 g = ((const uint2*) iq2xxs_grid)[entry<ZEROS>((q >> (8 * k)) & 255u, some, 2 * k, 3u)];
            const uint32_t s = ksigns((aux >> (7 * k)) & 255u);
            r.g[2 * k] = signed4(g.x, s & 15u), r.g[2 * k + 1] = signed4(g.y, s >> 4);
        }
        r.ls = aux >> 27 | 1, r.dw = __half2float(b->d);
    } else if constexpr (TY == 17) {
        const auto* b = (const block_iq2_xs*) row + kbx;
        const uint32_t q[2] = {(uint32_t) get_int_b2(b->qs, iqs), (uint32_t) get_int_b2(b->qs, iqs + 1)};
        const uint32_t sc = b->scales[iqs / 2];
        r.ls0 = sc & 15u, r.ls1 = sc >> 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = (q[k / 2] >> (16 * (k % 2))) & 0xffffu, s = ksigns(v >> 9);
            const uint2 g = ((const uint2*) iq2xs_grid)[entry<ZEROS>(v & 511u, some, 2 * k, 3u)];
            r.g[2 * k] = signed4(g.x, s & 15u), r.g[2 * k + 1] = signed4(g.y, s >> 4);
        }
        r.dw = __half2float(b->d);
    } else if constexpr (TY == 22) {
        const auto* b = (const block_iq2_s*) row + kbx;
        const uint32_t q = (uint32_t) get_int_b2(b->qs, iqs / 2), s = (uint32_t) get_int_b2(b->qs, QK_K / 32 + iqs / 2);
        const uint32_t qh = b->qh[iqs / 2], sc = b->scales[iqs / 2];
        r.ls0 = sc & 15u, r.ls1 = sc >> 4;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t at = ((q >> (8 * k)) & 255u) | ((qh << (8 - 2 * k)) & 0x300u);
            const uint2 g = ((const uint2*) iq2s_grid)[entry<ZEROS>(at, some, 2 * k, 3u)];
            r.g[2 * k] = signed4(g.x, (s >> (8 * k)) & 15u), r.g[2 * k + 1] = signed4(g.y, (s >> (8 * k + 4)) & 15u);
        }
        r.dw = __half2float(b->d);
    } else if constexpr (TY == 18) {
        const auto* b = (const block_iq3_xxs*) row + kbx;
        const uint32_t q[2] = {(uint32_t) get_int_b2(b->qs, iqs), (uint32_t) get_int_b2(b->qs, iqs + 1)};
        const uint32_t aux = (uint32_t) get_int_b2(b->qs, QK_K / 16 + iqs / 2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = q[k / 2] >> (16 * (k % 2)), s = ksigns((aux >> (7 * k)) & 255u);
            r.g[2 * k] = signed4(iq3xxs_grid[entry<ZEROS>(v & 255u, some, 2 * k, 1u)], s & 15u);
            r.g[2 * k + 1] = signed4(iq3xxs_grid[entry<ZEROS>((v >> 8) & 255u, some, 2 * k + 1, 1u)], s >> 4);
        }
        r.ls = aux >> 28, r.dw = __half2float(b->d);
    } else {
        const auto* b = (const block_iq3_s*) row + kbx;
        const uint32_t q[2] = {(uint32_t) get_int_b2(b->qs, iqs), (uint32_t) get_int_b2(b->qs, iqs + 1)};
        const uint32_t qh = b->qh[iqs / 2], s = (uint32_t) get_int_b2(b->signs, iqs / 2);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t v = q[k / 2] >> (16 * (k % 2));
            const uint32_t a = (v & 255u) | ((qh << (8 - 2 * k)) & 0x100u), b1 = ((v >> 8) & 255u) | ((qh << (7 - 2 * k)) & 0x100u);
            r.g[2 * k] = signed4(iq3s_grid[entry<ZEROS>(a, some, 2 * k, 1u)], (s >> (8 * k)) & 15u);
            r.g[2 * k + 1] = signed4(iq3s_grid[entry<ZEROS>(b1, some, 2 * k + 1, 1u)], (s >> (8 * k + 4)) & 15u);
        }
        r.ls = 1 + 2 * ((b->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F), r.dw = __half2float(b->d);
    }
    return r;
}

template <int TY, bool ZEROS>
__device__ __forceinline__ float lean_call(const uint8_t* row, const block_q8_1* x, int k, const Held& h) {
    using F = Fmt<TY>;
    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
    if constexpr (kLean<TY>) {
        return Split<TY>::apply_u(lean_load<TY, ZEROS>(row, kbx, iqs, h.some), h.u, h.d8);
    } else return F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
}

// warp_sum() of four values at once, its tree for each: value r ends on lane 16 * (r & 1) + 8 * (r >> 1).  Values whose
// lanes are turned by 8, 16 or 24 have the same pairs.
__device__ __forceinline__ float sum4(const float (&a)[4], int lane) {
    const bool b4 = lane & 16, b3 = lane & 8;
    float p = (b4 ? a[1] : a[0]) + __shfl_xor_sync(0xffffffffu, b4 ? a[0] : a[1], 16);
    float q = (b4 ? a[3] : a[2]) + __shfl_xor_sync(0xffffffffu, b4 ? a[2] : a[3], 16);
    float s = (b3 ? q : p) + __shfl_xor_sync(0xffffffffu, b3 ? p : q, 8);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

template <int TY, int H, bool SHORT, bool ZEROS>
__device__ __forceinline__ void lean_rows(const uint8_t* w, const block_q8_1* x, float* y, int n_in, int n_out, int row0,
                                          int rows) {
    const int lane = (int) threadIdx.x & 31;
    const size_t rb = iq_row_bytes_dev<TY>(n_in);
    Held h[H];
    if constexpr (kLean<TY>) {
#pragma unroll
        for (int i = 0; i < H; ++i) {
            const block_q8_1& b = x[SHORT ? (lane + 32 * i) % 24 : lane + 32 * i];
#pragma unroll
            for (int j = 0; j < 8; ++j) h[i].u[j] = get_int_b4(b.qs, j);
            h[i].some = 0;
            if constexpr (ZEROS) {
#pragma unroll
                for (int j = 0; j < 8; ++j) h[i].some |= (h[i].u[j] != 0) << j;
            }
            h[i].d8 = __low2float(b.ds);
        }
    }
    for (int r0 = row0; r0 < row0 + rows && r0 < n_out; r0 += 4) {
        float a[4] = {};
        if constexpr (SHORT) {
#pragma unroll
            for (int i = 0; i < H; ++i) {
                const int f = lane + 32 * i, r = f / 24;
                if (r0 + r >= n_out) continue;
                const float v = lean_call<TY, ZEROS>(w + (size_t) (r0 + r) * rb, x, f - r * 24, h[i]);
#pragma unroll
                for (int k = 0; k < 4; ++k) a[k] += k == r ? v : 0.0f;
            }
        } else {
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (r0 + r < n_out)
#pragma unroll
                    for (int i = 0; i < H; ++i) a[r] += lean_call<TY, ZEROS>(w + (size_t) (r0 + r) * rb, x, lane + 32 * i, h[i]);
        }
        const float s = sum4(a, lane);
        const int r = (lane >> 4) | ((lane >> 2) & 2);
        if ((lane & 7) == 0 && r0 + r < n_out) y[r0 + r] = s;
    }
}

template <bool ZEROS>
__global__ void __launch_bounds__(128) lean_kernel(Mats m) {
    int j = 0;
    while ((int) blockIdx.x >= m.first[j + 1]) ++j;
    const MatsJob& J = m.job[j];
    const int at = (int) blockIdx.x - m.first[j], e = at / m.per[j];
    const uint8_t* w = (const uint8_t*) (J.table ? J.table[J.ids[e]] : J.w);
    if (!w) return;
    w += J.offset;
    const auto* x = (const block_q8_1*) ((const uint8_t*) J.x + (size_t) (e / J.x_every) * J.x_stride);
    float* y = J.y + (size_t) e * J.y_stride;
    const int rows = m.rows[j], row0 = ((at - e * m.per[j]) * 4 + ((int) threadIdx.x >> 5)) * rows;
    switch (J.type) {
#define STRATA_LEAN(T) case T: \
            if (J.n_in == 768) lean_rows<T, 3, true, ZEROS>(w, x, y, J.n_in, J.n_out, row0, rows); \
            else if (J.n_in == 3072) lean_rows<T, 3, false, ZEROS>(w, x, y, J.n_in, J.n_out, row0, rows); \
            else lean_rows<T, 4, false, ZEROS>(w, x, y, J.n_in, J.n_out, row0, rows); \
            break;
        STRATA_LEAN(16) STRATA_LEAN(17) STRATA_LEAN(18) STRATA_LEAN(21) STRATA_LEAN(22) STRATA_LEAN(23)
        STRATA_LEAN(29)
#undef STRATA_LEAN
        case 12: mats_rows<12, false>(w, x, y, J.n_in, J.n_out, row0, rows, nullptr); break;
        default: mats_bf16((const uint16_t*) w, (const float*) x, y, J.n_in, J.n_out, row0, rows); break;
    }
}

template <bool STAGE>
__global__ void __launch_bounds__(128) mats_kernel(Mats m, int rows) {
    __shared__ alignas(16) uint32_t buf[STAGE ? 2048 : 4];
    int j = 0;
    while ((int) blockIdx.x >= m.first[j + 1]) ++j;
    const MatsJob& J = m.job[j];
    const int at = (int) blockIdx.x - m.first[j], e = at / m.per[j];
    const uint8_t* w = (const uint8_t*) (J.table ? J.table[J.ids[e]] : J.w);
    if (!w) return;
    w += J.offset;
    const void* x = (const uint8_t*) J.x + (size_t) (e / J.x_every) * J.x_stride;
    float* y = J.y + (size_t) e * J.y_stride;
    const int row0 = ((at - e * m.per[j]) * 4 + ((int) threadIdx.x >> 5)) * rows;
    switch (J.type) {   // the same for the whole block
#define STRATA_MATS(T) case T: mats_rows<T, STAGE>(w, (const block_q8_1*) x, y, J.n_in, J.n_out, row0, rows, buf); break;
        STRATA_MATS(12) STRATA_MATS(16) STRATA_MATS(17) STRATA_MATS(18) STRATA_MATS(21) STRATA_MATS(22) STRATA_MATS(23)
        STRATA_MATS(29)
#undef STRATA_MATS
        default: mats_bf16((const uint16_t*) w, (const float*) x, y, J.n_in, J.n_out, row0, rows); break;
    }
}

// ---- signed codebooks in shared memory --------------------------------------
// One block a processor.  It keeps the codebooks of its formats with the signs already in them, and the inputs, in shared
// memory: lookups there cost far less than through the cache that the weights go through as well.  The tables and the
// decoding follow antchonk's ncx_c2_trunk.cu (github.com/Makdok/antchonk, MIT, Copyright (c) 2026 Niko1221 and the Strata
// contributors); the sums are mats()'s, to the same bits.

// tab-decode-begin
// kTab3S: four signed weights by code | signs << 8 | bit 8 of the code << 12.  kTab3X: the same without that bit.
// kTab2*: eight nibbles that pick a byte of the signed values each; kTabSign*: the sign bits of such nibbles.
enum : int { kTab3S = 0, kTab3X = 8192, kTab2S = kTab3X + 4096, kTabSign8 = kTab2S + 1024, kTab2XS = kTabSign8 + 256,
             kTabSign7 = kTab2XS + 512, kTab2XXS = kTabSign7 + 128, kTabWords = kTab2XXS + 256 };
template <int TY> inline constexpr int kTabFirst = TY == 21 ? kTab3S : TY == 18 ? kTab3X : TY == 22 ? kTab2S : TY == 17 ? kTab2XS : kTabSign7;
template <int TY> inline constexpr int kTabSize = TY == 21 ? 8192 : TY == 18 ? 4096 : TY == 22 ? 1280 : TY == 17 ? 640 : 384;

__device__ __forceinline__ uint32_t tab_at(const uint32_t* t, uint32_t bytes) {
    return *(const uint32_t*) ((const uint8_t*) t + bytes);
}

// The word at p, an even address, and the one behind it, from aligned words that hold a byte of them.
__device__ __forceinline__ uint32_t word_at(const uint8_t* p) {
    const uint32_t s = (uint32_t) (uintptr_t) p & 3u;
    return __funnelshift_rc(*(const uint32_t*) (p - s), *(const uint32_t*) (p + s), 8 * s);
}
__device__ __forceinline__ uint2 words_at(const uint8_t* p) {
    const uint32_t s = (uint32_t) (uintptr_t) p & 3u;
    const uint32_t a = *(const uint32_t*) (p - s), b = *(const uint32_t*) (p - s + 4), c = *(const uint32_t*) (p + 4 + s);
    return make_uint2(__funnelshift_rc(a, b, 8 * s), __funnelshift_rc(b, c, 8 * s));
}

// Four times seven signs, the low 28 bits of v, to a byte each; bit 7 makes the count of a byte even.
__device__ __forceinline__ uint32_t signs_of_28(uint32_t v) {
    v += v & 0xFFFFFF80u;
    v += v & 0xFFFF8000u;
    v += v & 0xFF800000u;
    uint32_t p = v ^ (v << 4);
    p ^= p << 2;
    return v ^ ((p ^ (p << 1)) & 0x80808080u);
}

// What lean_load() gives for the 32 weights ib of the block at b.
template <int TY> __device__ __forceinline__ typename Split<TY>::W tab_load(const uint8_t* b, uint32_t ib, const uint32_t* t) {
    typename Split<TY>::W r;
    if constexpr (TY == 21 || TY == 18) {
        const uint2 q = words_at(b + 2 + 8 * ib);
        uint32_t s = word_at(b + (TY == 21 ? 74 : 66) + 4 * ib);
        if constexpr (TY == 21) r.ls = 1 + 2 * ((b[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15);
        else r.ls = (int) (s >> 28), s = signs_of_28(s);
        uint32_t even = s & 0x0F0F0F0Fu, odd = (s >> 4) & 0x0F0F0F0Fu;
        if constexpr (TY == 21) {
            const uint32_t h = b[66 + ib];
            even |= ((h & 0x55u) * 0x00410410u) & 0x10101010u;
            odd |= ((h & 0xAAu) * 0x00208208u) & 0x10101010u;
        }
        const uint32_t i0 = __byte_perm(q.x, even, 0x5240u) << 2, i1 = __byte_perm(q.x, odd, 0x5341u) << 2;
        const uint32_t i2 = __byte_perm(q.y, even, 0x7260u) << 2, i3 = __byte_perm(q.y, odd, 0x7361u) << 2;
        r.g[0] = (int) tab_at(t, i0 & 0xffffu), r.g[1] = (int) tab_at(t, i1 & 0xffffu);
        r.g[2] = (int) tab_at(t, i0 >> 16), r.g[3] = (int) tab_at(t, i1 >> 16);
        r.g[4] = (int) tab_at(t, i2 & 0xffffu), r.g[5] = (int) tab_at(t, i3 & 0xffffu);
        r.g[6] = (int) tab_at(t, i2 >> 16), r.g[7] = (int) tab_at(t, i3 >> 16);
    } else {
        uint32_t n[4];
        if constexpr (TY == 22) {
            const uint32_t q = word_at(b + 2 + 4 * ib), s = word_at(b + 34 + 4 * ib), h = b[66 + ib], sc = b[74 + ib];
            r.ls0 = (int) (sc & 15u), r.ls1 = (int) (sc >> 4);
#pragma unroll
            for (int k = 0; k < 4; ++k)
                n[k] = t[((q >> (8 * k)) & 255u) | ((h << (8 - 2 * k)) & 0x300u)] | t[kTabSign8 - kTab2S + ((s >> (8 * k)) & 255u)];
        } else {
            const uint2 q = words_at(b + 2 + 8 * ib);
            if constexpr (TY == 17) {
                const uint32_t sc = b[66 + ib];
                r.ls0 = (int) (sc & 15u), r.ls1 = (int) (sc >> 4);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t v = (k < 2 ? q.x : q.y) >> (16 * (k & 1));
                    n[k] = t[v & 511u] | t[kTabSign7 - kTab2XS + ((v >> 9) & 127u)];
                }
            } else {
                r.ls = (int) (q.y >> 27 | 1u);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    n[k] = t[kTab2XXS - kTabSign7 + ((q.x >> (8 * k)) & 255u)] | t[(q.y >> (7 * k)) & 127u];
            }
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {   // 8, 25, 43 and -8, -25, -43
            r.g[2 * k] = (int) __byte_perm(0x002B1908u, 0x00D5E7F8u, n[k]);
            r.g[2 * k + 1] = (int) __byte_perm(0x002B1908u, 0x00D5E7F8u, n[k] >> 16);
        }
    }
    r.dw = __half2float(*(const half*) b);
    return r;
}

__device__ uint32_t tab_entry(int i) {
    const auto nibbles = [](uint2 g) {
        uint32_t n = 0;
        for (int j = 0; j < 8; ++j) n |= (((j < 4 ? g.x : g.y) >> (8 * (j & 3) + 4)) & 3u) << (4 * j);
        return n;
    };
    const auto signs = [](uint32_t s) {
        uint32_t n = 0;
        for (int j = 0; j < 8; ++j) n |= ((s >> j) & 1u) << (4 * j + 2);
        return n;
    };
    if (i < kTab3X) return (uint32_t) signed4(iq3s_grid[(i & 255) | (i >> 12) << 8], (uint32_t) (i >> 8) & 15u);
    if (i < kTab2S) return (uint32_t) signed4(iq3xxs_grid[(i - kTab3X) & 255], (uint32_t) ((i - kTab3X) >> 8) & 15u);
    if (i < kTabSign8) return nibbles(((const uint2*) iq2s_grid)[i - kTab2S]);
    if (i < kTab2XS) return signs((uint32_t) (i - kTabSign8));
    if (i < kTabSign7) return nibbles(((const uint2*) iq2xs_grid)[i - kTab2XS]);
    if (i < kTab2XXS) return signs(ksigns((uint32_t) (i - kTabSign7)));
    return nibbles(((const uint2*) iq2xxs_grid)[i - kTab2XXS]);
}
// tab-decode-end

__device__ alignas(16) uint32_t tab_all[kTabWords];
__global__ void tab_fill_kernel() {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < kTabWords) tab_all[i] = tab_entry(i);
}

constexpr int kTabTypes = 5, kTabStep = 1024 + 128;   // bytes of 32 input groups: their codes, then their scales
constexpr int kTabShared = 99 * 1024;   // the most a block may have on compute capability 8.6
__host__ __device__ constexpr int tab_slot(int t) { return t == 21 ? 0 : t == 18 ? 1 : t == 22 ? 2 : t == 17 ? 3 : t == 16 ? 4 : -1; }

struct Tabled {
    Mats m;                      // first[], per[] and rows[] are not used
    int tab[kTabTypes];          // word of the format's tables in shared memory, -1: not here
    int step[kMatsJobs];         // the job's first input step
    int words, steps;
};

struct TabHead {
    int next, all;
    int first[kMatsJobs + 1], per[kMatsJobs];
    uint8_t here[kMatsJobs][16];
};

// A unit is as many rows as fill 96 or 128 calls.
__host__ __device__ constexpr int tab_rows(int n_in) { return n_in == 768 ? 4 : n_in == 1536 ? 2 : 1; }

template <int TY> struct TabBlock;
template <> struct TabBlock<16> { using T = block_iq2_xxs; };
template <> struct TabBlock<17> { using T = block_iq2_xs; };
template <> struct TabBlock<18> { using T = block_iq3_xxs; };
template <> struct TabBlock<21> { using T = block_iq3_s; };
template <> struct TabBlock<22> { using T = block_iq2_s; };

template <int TY, int C, int R, int H>
__device__ __forceinline__ void tab_unit(const uint8_t* w, const uint4* xq, const float* xd, const uint32_t* t, float* y, int n_out,
                                         int row0) {
    constexpr size_t rb = (size_t) (C / 8) * sizeof(typename TabBlock<TY>::T);
    const int lane = (int) threadIdx.x & 31;
    float a[4] = {};
#pragma unroll
    for (int i = 0; i < H; ++i) {
        const int f = lane + 32 * i, r = R == 1 ? 0 : f / C, c = f - r * C;
        if (row0 + r >= n_out) continue;
        const int at = (c >> 5) * 64 + (c & 31);
        const uint4 u0 = xq[at], u1 = xq[at + 32];
        const int u[8] = {(int) u0.x, (int) u0.y, (int) u0.z, (int) u0.w, (int) u1.x, (int) u1.y, (int) u1.z, (int) u1.w};
        const float v = Split<TY>::apply_u(
            tab_load<TY>(w + (size_t) (row0 + r) * rb + (size_t) (c >> 3) * sizeof(typename TabBlock<TY>::T), (uint32_t) c & 7u, t), u,
            xd[c]);
        if constexpr (R == 1) a[0] += v;
        else
#pragma unroll
            for (int k = 0; k < R; ++k) a[k] += k == r ? v : 0.0f;
    }
    if constexpr (R == 4) {
        const float s = sum4(a, lane);
        const int r = (lane >> 4) | ((lane >> 2) & 2);
        if ((lane & 7) == 0 && row0 + r < n_out) y[row0 + r] = s;
    } else {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float s = warp_sum(a[r]);
            if (lane == 0 && row0 + r < n_out) y[row0 + r] = s;
        }
    }
}

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 1) tab_kernel(const Tabled g) {
    extern __shared__ uint4 mem[];
    auto* head = (TabHead*) mem;
    uint32_t* tabs = (uint32_t*) (mem + (sizeof(TabHead) + 15) / 16);
    uint4* xq = (uint4*) (tabs + g.words);
    float* xd = (float*) (xq + g.steps * 64);
    const int tid = (int) threadIdx.x, lane = tid & 31, threads = WARPS * 32;
    const auto fill = [&](int first, int size, int slot) {
        if (g.tab[slot] < 0) return;
        for (int i = tid; i < size / 4; i += threads) ((uint4*) (tabs + g.tab[slot]))[i] = ((const uint4*) (tab_all + first))[i];
    };
    fill(kTabFirst<21>, kTabSize<21>, 0), fill(kTabFirst<18>, kTabSize<18>, 1), fill(kTabFirst<22>, kTabSize<22>, 2);
    fill(kTabFirst<17>, kTabSize<17>, 3), fill(kTabFirst<16>, kTabSize<16>, 4);
    for (int j = 0; j < g.m.n; ++j) {
        const MatsJob& J = g.m.job[j];
        bool own = tab_slot(J.type) >= 0;
        for (int k = 0; own && k < j; ++k) own = g.step[k] != g.step[j];   // an earlier job brings the same input
        if (!own) continue;
        const int n = J.n_in / 32, steps = (n + 31) / 32, columns = (J.count + J.x_every - 1) / J.x_every;
        for (int i = tid; i < columns * n * 2; i += threads) {
            const int col = i / (2 * n), at = i - col * 2 * n, b = at >> 1, half_ = at & 1, s = g.step[j] + col * steps;
            const auto& x = ((const block_q8_1*) ((const uint8_t*) J.x + (size_t) col * J.x_stride))[b];
            xq[(s + (b >> 5)) * 64 + half_ * 32 + (b & 31)] =
                make_uint4((unsigned) get_int_b4(x.qs, half_ * 4), (unsigned) get_int_b4(x.qs, half_ * 4 + 1),
                           (unsigned) get_int_b4(x.qs, half_ * 4 + 2), (unsigned) get_int_b4(x.qs, half_ * 4 + 3));
            if (!half_) xd[(s + (b >> 5)) * 32 + (b & 31)] = __low2float(x.ds);
        }
    }
    if (tid == 0) {
        int all = 0;
        for (int j = 0; j < g.m.n; ++j) {
            const MatsJob& J = g.m.job[j];
            int n = 0;
            for (int e = 0; e < J.count; ++e)
                if (!J.table || J.table[J.ids[e]]) head->here[j][n++] = (uint8_t) e;
            const int u = tab_slot(J.type) >= 0 || J.n_in == 768 ? tab_rows(J.n_in) : 1;
            head->first[j] = all, head->per[j] = (J.n_out + u - 1) / u;
            all += n * head->per[j];
        }
        head->first[g.m.n] = all, head->all = all, head->next = 0;
    }
    __syncthreads();
    int j = 0;
    for (;;) {
        int got = lane == 0 ? atomicAdd(&head->next, 1) : 0;
        got = __shfl_sync(0xffffffffu, got, 0, 32);
        const int u = (int) blockIdx.x + got * (int) gridDim.x;
        if (u >= head->all) break;
        while (u >= head->first[j + 1]) ++j;   // got only grows
        const MatsJob& J = g.m.job[j];
        const int per = head->per[j], at = u - head->first[j], e = head->here[j][at / per], unit = at % per;
        const uint8_t* w = (const uint8_t*) (J.table ? J.table[J.ids[e]] : J.w) + J.offset;
        float* y = J.y + (size_t) e * J.y_stride;
        const int col = e / J.x_every, s = g.step[j] + col * ((J.n_in + 1023) / 1024);
        const void* x = (const uint8_t*) J.x + (size_t) col * J.x_stride;
        switch (J.type) {
#define STRATA_TAB(T) case T: { \
                const uint32_t* t = tabs + g.tab[tab_slot(T)]; const uint4* q = xq + s * 64; const float* d = xd + s * 32; \
                if (J.n_in == 768) tab_unit<T, 24, 4, 3>(w, q, d, t, y, J.n_out, unit * 4); \
                else if (J.n_in == 1536) tab_unit<T, 48, 2, 3>(w, q, d, t, y, J.n_out, unit * 2); \
                else if (J.n_in == 3072) tab_unit<T, 96, 1, 3>(w, q, d, t, y, J.n_out, unit); \
                else tab_unit<T, 128, 1, 4>(w, q, d, t, y, J.n_out, unit); \
                break; }
            STRATA_TAB(21) STRATA_TAB(18) STRATA_TAB(22) STRATA_TAB(17) STRATA_TAB(16)
#undef STRATA_TAB
#define STRATA_PLAIN(T) case T: \
                if (J.n_in == 768) mats_rows<T, false>(w, (const block_q8_1*) x, y, J.n_in, J.n_out, unit * 4, 4, nullptr); \
                else mats_rows<T, false>(w, (const block_q8_1*) x, y, J.n_in, J.n_out, unit, 1, nullptr); \
                break;
            STRATA_PLAIN(23) STRATA_PLAIN(29) STRATA_PLAIN(12)
#undef STRATA_PLAIN
            default: mats_bf16((const uint16_t*) w, (const float*) x, y, J.n_in, J.n_out, unit, 1); break;
        }
    }
}

int tab_processors = 0;
}  // namespace

bool mats_type(int t) { return t == 12 || t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 23 || t == 29 || t == 30; }

bool lean(const MatsJob* jobs, int n, const int* rows, bool zeros, void* stream) {
    if (n < 1 || n > kMatsJobs) return false;
    Mats m{};
    m.n = n;
    for (int j = 0; j < n; ++j) {
        const MatsJob& J = jobs[j];
        if (!mats_type(J.type) || (J.n_in != 768 && J.n_in != 3072 && J.n_in != 4096) || J.n_out < 1 || J.count < 1 ||
            rows[j] < 4 || rows[j] % 4)
            return false;
        m.job[j] = J;
        m.rows[j] = rows[j];
        m.per[j] = (J.n_out + 4 * rows[j] - 1) / (4 * rows[j]);
        m.first[j + 1] = m.first[j] + m.per[j] * J.count;
    }
    if (zeros) lean_kernel<true><<<(unsigned) m.first[n], 128, 0, (cudaStream_t) stream>>>(m);
    else lean_kernel<false><<<(unsigned) m.first[n], 128, 0, (cudaStream_t) stream>>>(m);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk lean: ") + cudaGetErrorString(e));
    return true;
}

void mats(const MatsJob* jobs, int n, int rows, bool staged, void* stream) {
    if (n < 1 || n > kMatsJobs || (rows != 1 && rows != 2 && rows != 4 && rows != 8))
        throw std::invalid_argument("nemochonk mats: not these jobs");
    Mats m{};
    m.n = n;
    for (int j = 0; j < n; ++j) {
        if (!mats_type(jobs[j].type) || jobs[j].n_in % 256 || jobs[j].n_out < 1 || jobs[j].count < 1)
            throw std::invalid_argument("nemochonk mats: not this matrix");
        m.job[j] = jobs[j];
        m.per[j] = (jobs[j].n_out + 4 * rows - 1) / (4 * rows);
        m.first[j + 1] = m.first[j] + m.per[j] * jobs[j].count;
    }
    const auto s = (cudaStream_t) stream;
    if (staged) mats_kernel<true><<<(unsigned) m.first[n], 128, 0, s>>>(m, rows);
    else mats_kernel<false><<<(unsigned) m.first[n], 128, 0, s>>>(m, rows);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk mats: ") + cudaGetErrorString(e));
}

bool tabled_ready() {
    if (tab_processors) return tab_processors > 0;
    tab_processors = -1;
    int d = 0, sms = 0, most = 0;
    if (cudaGetDevice(&d) != cudaSuccess || cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, d) != cudaSuccess ||
        cudaDeviceGetAttribute(&most, cudaDevAttrMaxSharedMemoryPerBlockOptin, d) != cudaSuccess || most < kTabShared ||
        cudaFuncSetAttribute(tab_kernel<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, kTabShared) != cudaSuccess ||
        cudaFuncSetAttribute(tab_kernel<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, kTabShared) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    tab_fill_kernel<<<(kTabWords + 255) / 256, 256>>>();
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return false;
    tab_processors = sms;
    return true;
}

bool tabled(const MatsJob* jobs, int n, int warps, void* stream) {
    if (tab_processors < 1 || n < 1 || n > kMatsJobs || (warps != 16 && warps != 32)) return false;
    Tabled g{};
    g.m.n = n;
    for (int& t : g.tab) t = -1;
    for (int j = 0; j < n; ++j) {
        const MatsJob& J = jobs[j];
        const int slot = tab_slot(J.type);
        if (!mats_type(J.type) || J.n_out < 1 || J.count < 1 || J.count > 16 || J.x_every < 1 || J.n_in % 256) return false;
        g.m.job[j] = J;
        g.step[j] = -1 - j;
        if (slot < 0) continue;
        if (J.n_in != 768 && J.n_in != 1536 && J.n_in != 3072 && J.n_in != 4096) return false;
        if (g.tab[slot] < 0) {
            constexpr int size[kTabTypes] = {kTabSize<21>, kTabSize<18>, kTabSize<22>, kTabSize<17>, kTabSize<16>};
            g.tab[slot] = g.words, g.words += size[slot];
        }
        const int columns = (J.count + J.x_every - 1) / J.x_every;
        for (int k = 0; k < j; ++k)
            if (g.step[k] >= 0 && jobs[k].x == J.x && jobs[k].n_in == J.n_in && columns == 1 && jobs[k].count <= jobs[k].x_every)
                g.step[j] = g.step[k];
        if (g.step[j] < 0) g.step[j] = g.steps, g.steps += columns * ((J.n_in + 1023) / 1024);
    }
    const size_t bytes = (sizeof(TabHead) + 15) / 16 * 16 + (size_t) g.words * 4 + (size_t) g.steps * kTabStep;
    if (bytes > kTabShared) return false;
    if (warps == 16) tab_kernel<16><<<(unsigned) tab_processors, 512, bytes, (cudaStream_t) stream>>>(g);
    else tab_kernel<32><<<(unsigned) tab_processors, 1024, bytes, (cudaStream_t) stream>>>(g);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk tabled: ") + cudaGetErrorString(e));
    return true;
}

}  // namespace strata::poly::nemochonk
