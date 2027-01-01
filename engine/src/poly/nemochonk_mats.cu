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

}  // namespace strata::poly::nemochonk
