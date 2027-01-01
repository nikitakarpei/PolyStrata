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
