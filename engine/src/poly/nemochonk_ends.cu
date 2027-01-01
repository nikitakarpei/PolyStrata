// src/poly/nemochonk_ends.cu - the ends of a NemoChonk layer for one written token.
// Every sum is taken in the order of the kernels these stand in for, so the bits are theirs.
#include "bell.cuh"
#include "nemochonk_ends.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace strata::poly::nemochonk {
namespace {

constexpr int kE = kEndsEmbd, kL = kEndsLatent, kT = 1024, kPer = kE / kT;
static_assert(kPer == 3 && kE % kT == 0 && kL % 256 == 0);

struct Q80 {
    __half d;
    int8_t qs[32];
};
struct Q81 {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q80) == 34 && sizeof(Q81) == 36);

void launched(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float sum32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, 32);
    return x;
}

__device__ __forceinline__ float max32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, 32));
    return x;
}

template <int WARPS>
__device__ __forceinline__ float block_sum(float x, float* part) {
    x = sum32(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < WARPS; ++k) s += part[k];
    return s;
}

// Three blocks of 32 values a warp, at i, i + step and i + 2 * step.
__device__ __forceinline__ void store3(const float* x, int i, int step, void* q8) {
    Q81* y = (Q81*) q8;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int at = i + k * step;
        const float amax = max32(fabsf(x[k])), sum = sum32(x[k]);
        const float d = strata::kernels::q8_1_finite(amax / 127.0f);
        y[at / 32].qs[at % 32] = strata::kernels::q8_1_quant(x[k], d, amax);
        if (at % 32 == 0) y[at / 32].ds = strata::kernels::q8_1_ds(d, sum);
    }
}

template <bool DUAL>
__global__ void __launch_bounds__(kT) pre_norm1_kernel(const float* __restrict__ r, const float* __restrict__ wa,
                                                       const float* __restrict__ na, const float* __restrict__ wm,
                                                       const float* __restrict__ nm, float* __restrict__ xn,
                                                       float* __restrict__ shortcut, void* __restrict__ xq,
                                                       void* __restrict__ xq_short, float eps) {
    __shared__ float pa[32], pb[32];
    const int tid = (int) threadIdx.x;
    float a[kPer], b[kPer], ua[kPer], ub[kPer];
    float sa = 0.0f, sb = 0.0f;
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int d = tid + k * kT;
        const float p0 = r[d], p1 = r[kE + d], p2 = r[2 * kE + d];
        ua[k] = na[d];
        a[k] = wa[0] * p0 + wa[1] * p1 + wa[2] * p2;
        if (DUAL) ub[k] = nm[d], b[k] = wm[0] * p0 + wm[1] * p1 + wm[2] * p2;
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        sa += a[k] * a[k];
        if (DUAL) sb += b[k] * b[k];
    }
    if (DUAL) {
        sb = sum32(sb);
        if ((tid & 31) == 0) pb[tid >> 5] = sb;
    }
    sa = block_sum<32>(sa, pa);
    const float sca = 1.0f / sqrtf(sa / (float) kE + eps);
#pragma unroll
    for (int k = 0; k < kPer; ++k) xn[tid + k * kT] = a[k] = a[k] * sca * ua[k];
    store3(a, tid, kT, xq);
    if (!DUAL) return;
    sb = 0.0f;
#pragma unroll
    for (int k = 0; k < 32; ++k) sb += pb[k];
    const float scb = 1.0f / sqrtf(sb / (float) kE + eps);
#pragma unroll
    for (int k = 0; k < kPer; ++k) shortcut[tid + k * kT] = b[k] = b[k] * scb * ub[k];
    store3(b, tid, kT, xq_short);
}

__global__ void __launch_bounds__(kT) write_norm1_kernel(float* __restrict__ r, const float* __restrict__ mix,
                                                         const float* __restrict__ w, const float* __restrict__ update,
                                                         const float* __restrict__ wf, const float* __restrict__ nf,
                                                         float* __restrict__ xn, void* __restrict__ xq, float eps) {
    __shared__ float part[32];
    const int tid = (int) threadIdx.x;
    float v[kPer], u[kPer], n0[kPer], n1[kPer], n2[kPer];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int d = tid + k * kT;
        const float r0 = r[d], r1 = r[kE + d], r2 = r[2 * kE + d], x = update[d];
        u[k] = nf[d];
        n0[k] = mix[0] * r0 + mix[1] * r1 + mix[2] * r2 + w[0] * x;
        n1[k] = mix[3] * r0 + mix[4] * r1 + mix[5] * r2 + w[1] * x;
        n2[k] = mix[6] * r0 + mix[7] * r1 + mix[8] * r2 + w[2] * x;
        v[k] = wf[0] * n0[k] + wf[1] * n1[k] + wf[2] * n2[k];
    }
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
        const int d = tid + k * kT;
        r[d] = n0[k], r[kE + d] = n1[k], r[2 * kE + d] = n2[k];
        ss += v[k] * v[k];
    }
    ss = block_sum<32>(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) kE + eps);
#pragma unroll
    for (int k = 0; k < kPer; ++k) xn[tid + k * kT] = v[k] = v[k] * scale * u[k];
    store3(v, tid, kT, xq);
}

// A thread a value.  The sum of squares is the old kernel's: 256 threads, each with its values 256 apart.
__global__ void __launch_bounds__(kL) take_norm_kernel(const float* __restrict__ gpu_out, const int32_t* __restrict__ ids,
                                                       const float* __restrict__ w, const void* const* __restrict__ slots,
                                                       int n_used, const float* hy, const DecodeBell* bell,
                                                       const uint32_t* __restrict__ seq, const float* __restrict__ norm_w,
                                                       Q81* __restrict__ q8, float eps) {
    __shared__ float sx[kL];
    __shared__ float part[8];
    const int d = (int) threadIdx.x;
    float wk[16], x = 0.0f;
    for (int k = 0; k < n_used; ++k) wk[k] = slots[ids[k]] ? w[k] : 0.0f;
    for (int k = 0; k < n_used; ++k)
        if (wk[k] != 0.0f) x += wk[k] * gpu_out[(size_t) k * kL + (size_t) d];
    const float nd = norm_w[d];
    if (seq[1]) {
        if (d == 0)
            while ((int32_t) (bell_peek(&bell->ack) - seq[0]) < 0 && !bell_peek(&bell->abort)) bell_pause();
        __syncthreads();
        __threadfence_system();
        x = x + *(const volatile float*) (hy + d);
    }
    x = 0.0f + x;   // as the old kernel, which adds it to a sum of none
    sx[d] = x;
    __syncthreads();
    if (d < 256) {
        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < kL / 256; ++k) ss += sx[d + 256 * k] * sx[d + 256 * k];
        ss = sum32(ss);
        if ((d & 31) == 0) part[d >> 5] = ss;
    }
    __syncthreads();
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += part[k];
    const float sc = 1.0f / sqrtf(ss / (float) kL + eps);
    const float xi = x * sc * nd;
    const float amax = max32(fabsf(xi)), sum = sum32(xi);
    const float dq = strata::kernels::q8_1_finite(amax / 127.0f);
    q8[d / 32].qs[d % 32] = strata::kernels::q8_1_quant(xi, dq, amax);
    if (d % 32 == 0) q8[d / 32].ds = strata::kernels::q8_1_ds(dq, sum);
}

__device__ __forceinline__ int load2(const int8_t* p, int i32) {
    const uint16_t* s = reinterpret_cast<const uint16_t*>(p) + 2 * i32;
    return (int) ((uint32_t) s[0] | (uint32_t) s[1] << 16);
}

__global__ void __launch_bounds__(128) up_write_kernel(const Q80* __restrict__ w, const Q81* __restrict__ x,
                                                       float* __restrict__ r, const float* __restrict__ fo,
                                                       const float* __restrict__ mix, const float* __restrict__ wmix) {
    constexpr int kB = kL / 32;
    const int lane = (int) threadIdx.x & 31, row = (int) (blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5));
    if (row >= kE) return;
    const Q80* wr = w + (size_t) row * kB;
    const int q = 2 * (lane & 3);
    float acc = 0.0f;
#pragma unroll
    for (int b = lane >> 2; b < kB; b += 8) {
        const int* xq = reinterpret_cast<const int*>(x[b].qs);
        int s = STRATA_DP4A(load2(wr[b].qs, q), xq[q], 0);
        s = STRATA_DP4A(load2(wr[b].qs, q + 1), xq[q + 1], s);
        acc += __half2float(wr[b].d) * __low2float(x[b].ds) * (float) s;
    }
    acc = sum32(acc);
    if (lane) return;
    const float u = fo[row] + acc * 1.0f;
    float* p = r + row;
    const float r0 = p[0], r1 = p[kE], r2 = p[2 * kE];
    p[0] = mix[0] * r0 + mix[1] * r1 + mix[2] * r2 + wmix[0] * u;
    p[kE] = mix[3] * r0 + mix[4] * r1 + mix[5] * r2 + wmix[1] * u;
    p[2 * kE] = mix[6] * r0 + mix[7] * r1 + mix[8] * r2 + wmix[2] * u;
}

}  // namespace

void pre_norm1(const float* r, const float* wa, const float* attn_norm, const float* wm, const float* moe_norm, float* xn,
               float* shortcut, void* xq, void* xq_short, float eps, void* stream) {
    const auto s = (cudaStream_t) stream;
    if (shortcut) pre_norm1_kernel<true><<<1, kT, 0, s>>>(r, wa, attn_norm, wm, moe_norm, xn, shortcut, xq, xq_short, eps);
    else pre_norm1_kernel<false><<<1, kT, 0, s>>>(r, wa, attn_norm, nullptr, nullptr, xn, nullptr, xq, nullptr, eps);
    launched("pre_norm1");
}

void write_norm1(float* r, const float* mix, const float* w, const float* update, const float* w_ffn_read,
                 const float* ffn_norm, float* xn, void* xq, float eps, void* stream) {
    write_norm1_kernel<<<1, kT, 0, (cudaStream_t) stream>>>(r, mix, w, update, w_ffn_read, ffn_norm, xn, xq, eps);
    launched("write_norm1");
}

void take_norm(const float* gpu_out, const int32_t* ids, const float* w, const void* const* slots, int n_used,
               const float* hy, const DecodeBell* bell, const uint32_t* seq, const float* norm_w, void* q8, float eps,
               void* stream) {
    if (n_used < 1 || n_used > 16) throw std::runtime_error("nemochonk take_norm: not this many experts");
    take_norm_kernel<<<1, kL, 0, (cudaStream_t) stream>>>(gpu_out, ids, w, slots, n_used, hy, bell, seq, norm_w, (Q81*) q8, eps);
    launched("take_norm");
}

void up_write(const void* latent_up_q8, const void* q8, float* r, const float* fo, const float* mix, const float* wmix,
              void* stream) {
    up_write_kernel<<<kE / 4, 128, 0, (cudaStream_t) stream>>>((const Q80*) latent_up_q8, (const Q81*) q8, r, fo, mix, wmix);
    launched("up_write");
}

}  // namespace strata::poly::nemochonk
