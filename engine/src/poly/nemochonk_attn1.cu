// src/poly/nemochonk_attn1.cu - NemoChonk's attention for one written token, spread over the whole card.
#include "nemochonk_attn1.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace strata::poly::nemochonk {
namespace {

constexpr int kW = 32;
constexpr int kHeads = 16, kDim = 256, kSplits = 32, kSplitWarps = 8;
constexpr int kSelect = 1024;
constexpr int kInThreads = 1024;

void launched(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float sum32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, kW);
    return x;
}

__device__ __forceinline__ float max32(float x) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, kW));
    return x;
}

__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// ---- projections -----------------------------------------------------------

__device__ __forceinline__ float bf16_row(const uint4* __restrict__ w, const float4* __restrict__ x, int n_in, int lane) {
    float a = 0.0f;
    for (int i = lane; i < n_in / 8; i += kW) {
        const uint4 v = w[i];
        const float4 x0 = x[2 * i], x1 = x[2 * i + 1];
        a += __uint_as_float(v.x << 16) * x0.x;
        a += __uint_as_float(v.x & 0xffff0000u) * x0.y;
        a += __uint_as_float(v.y << 16) * x0.z;
        a += __uint_as_float(v.y & 0xffff0000u) * x0.w;
        a += __uint_as_float(v.z << 16) * x1.x;
        a += __uint_as_float(v.z & 0xffff0000u) * x1.y;
        a += __uint_as_float(v.w << 16) * x1.z;
        a += __uint_as_float(v.w & 0xffff0000u) * x1.w;
    }
    return sum32(a);
}

// Blocks 0-7: K; 8-15: V; 16: the indexer's key; 17: its weights; 18-33: its query.  A warp a row, 32 rows a block: a
// block of K or V is one Q8_0 group.
__global__ void __launch_bounds__(kInThreads) inputs_kernel(const Attn1Inputs in, int n_in, float eps) {
    __shared__ float4 xs[kAttn1MaxIn / 4];
    __shared__ float y[128];
    const int b = (int) blockIdx.x, tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float4* x = reinterpret_cast<const float4*>(b >= 18 ? in.x_query : in.x);
    for (int i = tid; i < n_in / 4; i += kInThreads) xs[i] = x[i];
    __syncthreads();
    const size_t row4 = (size_t) n_in / 8;
    if (b == 17) {
        if (warp >= 4) return;
        const float4* w = reinterpret_cast<const float4*>(in.ip) + (size_t) warp * (size_t) (n_in / 4);
        float a = 0.0f;
        for (int i = lane; i < n_in / 4; i += kW)
            a += w[i].x * xs[i].x + w[i].y * xs[i].y + w[i].z * xs[i].z + w[i].w * xs[i].w;
        a = sum32(a);
        if (lane == 0) in.idx_w[warp] = a;
        return;
    }
    if (b >= 18) {
        const int row = (b - 18) * 32 + warp;
        const float a = bf16_row(reinterpret_cast<const uint4*>(in.iq) + (size_t) row * row4, xs, n_in, lane);
        if (lane == 0) in.idx_q[row] = a;
        return;
    }
    if (b == 16) {
        for (int r = 0; r < 4; ++r) {
            const int row = r * 32 + warp;
            const float a = bf16_row(reinterpret_cast<const uint4*>(in.ik) + (size_t) row * row4, xs, n_in, lane);
            if (lane == 0) y[row] = a;
        }
        __syncthreads();
        if (warp != 0) return;
        const float mean = sum32(y[lane] + y[lane + 32] + y[lane + 64] + y[lane + 96]) / 128.0f;
        float v = 0.0f;
        for (int i = lane; i < 128; i += 32) v += (y[i] - mean) * (y[i] - mean);
        const float s = 1.0f / sqrtf(sum32(v) / 128.0f + eps);
        for (int i = lane; i < 128; i += 32)
            in.idx_keys[i] = __half_as_ushort(__float2half((y[i] - mean) * s * in.ik_norm[i] + in.ik_bias[i]));
        return;
    }
    const bool is_k = b < 8;
    const int g = b & 7;
    const float a = bf16_row(reinterpret_cast<const uint4*>(is_k ? in.wk : in.wv) + (size_t) (g * 32 + warp) * row4, xs,
                             n_in, lane);
    if (lane == 0) y[warp] = a;
    __syncthreads();
    if (warp != 0) return;
    // store_q8()'s code
    const float v = y[lane];
    const float amax = max32(fabsf(v));
    const float d = amax > 0.0f ? fminf(amax / 127.0f, 515.5f) : 0.0f;
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    if (lane == 0) (is_k ? in.k_scales : in.v_scales)[g] = __half_as_ushort(__float2half(d));
    (is_k ? in.k_codes : in.v_codes)[g * 32 + lane] =
        isnan(v) ? (int8_t) 0 : (int8_t) fminf(fmaxf(rintf(v * id), -127.0f), 127.0f);
}

// ---- the indexer's picks ---------------------------------------------------

__device__ __forceinline__ uint32_t key_of(float s) {
    const uint32_t b = __float_as_uint(s + 0.0f);
    return b & 0x80000000u ? ~b : b | 0x80000000u;
}

// x over the threads before this one, and over all of them in *all
__device__ __forceinline__ int before(int x, int* part, int* all) {
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5, warps = (int) blockDim.x >> 5;
    int in = x;
#pragma unroll
    for (int o = 1; o < kW; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, in, o, kW);
        if (lane >= o) in += y;
    }
    if (lane == kW - 1) part[warp] = in;
    __syncthreads();
    if (warp == 0) {
        int v = lane < warps ? part[lane] : 0;
#pragma unroll
        for (int o = 1; o < kW; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, v, o, kW);
            if (lane >= o) v += y;
        }
        if (lane < warps) part[lane] = v;
    }
    __syncthreads();
    const int r = (warp ? part[warp - 1] : 0) + in - x;
    *all = part[warps - 1];
    __syncthreads();
    return r;
}

__global__ void __launch_bounds__(kSelect) select_kernel(const float* __restrict__ s, int n, int32_t* __restrict__ sel,
                                                         int n_top) {
    __shared__ int hist[2048];
    __shared__ int part[kSelect / kW];
    __shared__ int pick[3];
    const int tid = (int) threadIdx.x;
    uint32_t cut = 0, mask = 0;
    int want = n_top;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = pass == 0 ? 21 : pass == 1 ? 10 : 0;
        const int bins = pass == 2 ? 1024 : 2048;
        for (int i = tid; i < 2048; i += kSelect) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += kSelect) {
            const uint32_t k = key_of(s[i]);
            if ((k & mask) == cut) atomicAdd(&hist[(k >> shift) & (uint32_t) (bins - 1)], 1);
        }
        __syncthreads();
        const int per = bins / kSelect;   // from the highest bin down
        const int top = bins - 1 - tid * per;
        const int c0 = hist[top], c1 = per == 2 ? hist[top - 1] : 0;
        int all = 0;
        const int b = before(c0 + c1, part, &all);
        if (b < want && b + c0 >= want) {
            pick[0] = top, pick[1] = b, pick[2] = c0;
        } else if (b + c0 < want && b + c0 + c1 >= want) {
            pick[0] = top - 1, pick[1] = b + c0, pick[2] = c1;
        }
        __syncthreads();
        cut |= (uint32_t) pick[0] << shift;
        mask |= (uint32_t) (bins - 1) << shift;
        want -= pick[1];
        const bool whole = pick[2] == want;
        __syncthreads();
        if (whole) break;
    }
    const int per = (n + kSelect - 1) / kSelect;
    const int lo = tid * per, hi = min(lo + per, n);
    int g = 0, e = 0;
    for (int i = lo; i < hi; ++i) {
        const uint32_t k = key_of(s[i]) & mask;
        g += k > cut;
        e += k == cut;
    }
    int g_all = 0, e_all = 0;
    const int g0 = before(g, part, &g_all);
    int e0 = before(e, part, &e_all);
    const int need = n_top - g_all;
    int at = g0 + min(e0, need);
    for (int i = lo; i < hi; ++i) {
        const uint32_t k = key_of(s[i]) & mask;
        if (k > cut || (k == cut && e0++ < need)) sel[at++] = i;
    }
}

// ---- the look at the picked rows -------------------------------------------

__device__ __forceinline__ void row8(const int8_t* __restrict__ c, const uint16_t* __restrict__ s, int key, int lane,
                                     float* out) {
    const int2 v = reinterpret_cast<const int2*>(c)[(size_t) key * (kDim / 8) + lane];
    const float d = h2f(s[(size_t) key * (kDim / 32) + lane / 4]);
    out[0] = (float) (int8_t) v.x * d;
    out[1] = (float) (int8_t) (v.x >> 8) * d;
    out[2] = (float) (int8_t) (v.x >> 16) * d;
    out[3] = (float) (v.x >> 24) * d;
    out[4] = (float) (int8_t) v.y * d;
    out[5] = (float) (int8_t) (v.y >> 8) * d;
    out[6] = (float) (int8_t) (v.y >> 16) * d;
    out[7] = (float) (v.y >> 24) * d;
}

// blockIdx.x the head, .y one of 32 splits; a warp takes every 256th key, and the block joins its eight warps.
__global__ void __launch_bounds__(kSplitWarps * kW)
look_kernel(const float* __restrict__ q, const int8_t* __restrict__ kc, const uint16_t* __restrict__ ks,
            const int8_t* __restrict__ vc, const uint16_t* __restrict__ vs, const int32_t* __restrict__ sel, int n_keys,
            float scale, float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    __shared__ float sm[kSplitWarps], sl[kSplitWarps];
    __shared__ float sa[kSplitWarps][kDim];
    const int h = (int) blockIdx.x, split = (int) blockIdx.y, tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int step = kSplits * kSplitWarps;
    float qv[8];
    const float4* q4 = reinterpret_cast<const float4*>(q + (size_t) h * kDim + lane * 8);
    *reinterpret_cast<float4*>(qv) = q4[0];
    *reinterpret_cast<float4*>(qv + 4) = q4[1];
    float m = -INFINITY, l = 0.0f, acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int kk = split * kSplitWarps + warp; kk < n_keys; kk += 2 * step) {
        const bool two = kk + step < n_keys;
        const int k0 = sel ? sel[kk] : kk;
        const int k1 = two ? (sel ? sel[kk + step] : kk + step) : k0;
        float x0[8], x1[8];
        row8(kc, ks, k0, lane, x0);
        row8(kc, ks, k1, lane, x1);
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0 += qv[j] * x0[j];
            d1 += qv[j] * x1[j];
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o, kW);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o, kW);
        }
        d0 *= scale;
        d1 = two ? d1 * scale : -INFINITY;
        const float mn = fmaxf(m, fmaxf(d0, d1));
        const float keep = m == -INFINITY ? 0.0f : __expf(m - mn);
        const float p0 = __expf(d0 - mn), p1 = two ? __expf(d1 - mn) : 0.0f;
        l = l * keep + p0 + p1;
        m = mn;
        float v0[8], v1[8];
        row8(vc, vs, k0, lane, v0);
        row8(vc, vs, k1, lane, v1);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * keep + p0 * v0[j] + p1 * v1[j];
    }
    if (lane == 0) sm[warp] = m, sl[warp] = l;
#pragma unroll
    for (int j = 0; j < 8; ++j) sa[warp][lane * 8 + j] = acc[j];
    __syncthreads();
    float mx = -INFINITY;
#pragma unroll
    for (int w = 0; w < kSplitWarps; ++w) mx = fmaxf(mx, sm[w]);
    float sum = 0.0f, all = 0.0f;
#pragma unroll
    for (int w = 0; w < kSplitWarps; ++w) {
        const float p = sm[w] == -INFINITY ? 0.0f : __expf(sm[w] - mx);
        all += p * sl[w];
        sum += p * sa[w][tid];
    }
    const int at = h * kSplits + split;
    if (tid == 0) pm[at] = mx, pl[at] = all;
    pacc[(size_t) at * kDim + tid] = sum;
}

__global__ void look_join_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                 const float* __restrict__ pacc, int splits, float* __restrict__ out) {
    __shared__ float w[kSplits];
    __shared__ float inv;
    const int h = (int) blockIdx.x, d = (int) threadIdx.x;
    if (d < kW) {
        const float m = d < splits ? pm[h * kSplits + d] : -INFINITY;
        const float mx = max32(m);
        const float p = m == -INFINITY ? 0.0f : __expf(m - mx);
        const float l = sum32(d < splits ? p * pl[h * kSplits + d] : 0.0f);
        w[d] = p;
        if (d == 0) inv = l > 0.0f ? 1.0f / l : 0.0f;
    }
    __syncthreads();
    float sum = 0.0f;
    for (int s = 0; s < splits; ++s) sum += w[s] * pacc[(size_t) (h * kSplits + s) * kDim + d];
    out[(size_t) h * kDim + d] = sum * inv;
}

}  // namespace

void attn1_inputs(const Attn1Inputs& in, int n_in, float eps, void* stream) {
    if (n_in <= 0 || n_in > kAttn1MaxIn || n_in % 256 != 0) throw std::runtime_error("attn1_inputs: n_in");
    inputs_kernel<<<in.iq ? 34 : 17, kInThreads, 0, (cudaStream_t) stream>>>(in, n_in, eps);
    launched("attn1_inputs");
}

void attn1_select(const float* score, int n, int32_t* sel, int n_top, void* stream) {
    if (n <= n_top || n_top < 1) throw std::runtime_error("attn1_select: nothing to leave out");
    select_kernel<<<1, kSelect, 0, (cudaStream_t) stream>>>(score, n, sel, n_top);
    launched("attn1_select");
}

void attn1_look(const float* q, const int8_t* k_codes, const uint16_t* k_scales, const int8_t* v_codes,
                const uint16_t* v_scales, const int32_t* sel, int n_keys, float scale, float* out, float* partial,
                void* stream) {
    if (n_keys <= 0) throw std::runtime_error("attn1_look: no keys");
    const int splits = std::min(kSplits, (n_keys + kSplitWarps - 1) / kSplitWarps);
    float* const pl = partial + kHeads * kSplits;
    float* const pacc = pl + kHeads * kSplits;
    const dim3 grid(kHeads, (unsigned) splits);
    look_kernel<<<grid, kSplitWarps * kW, 0, (cudaStream_t) stream>>>(q, k_codes, k_scales, v_codes, v_scales, sel, n_keys,
                                                                      scale, partial, pl, pacc);
    launched("attn1_look");
    look_join_kernel<<<kHeads, kDim, 0, (cudaStream_t) stream>>>(partial, pl, pacc, splits, out);
    launched("attn1_look join");
}

}  // namespace strata::poly::nemochonk
