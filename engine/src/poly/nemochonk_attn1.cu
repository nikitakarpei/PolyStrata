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
constexpr int kInThreads = 256, kStoreThreads = 17 * 32;
constexpr int kScoreKeys = 8;   // keys a warp
constexpr int kPart = 1024, kTopBins = 2048;   // select's long way: a block's scores, and the bins of its first look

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

// Eight rows a block, a warp a row: blocks 0-31 K, 32-63 V, 64-79 the indexer's key, 80 its weights, 81-144 its query.
// K, V and the key go to y: 640 floats.
__global__ void __launch_bounds__(kInThreads) inputs_kernel(const Attn1Inputs in, int n_in, float* __restrict__ y) {
    __shared__ float4 xs[kAttn1MaxIn / 4];
    const int b = (int) blockIdx.x, tid = (int) threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float4* x = reinterpret_cast<const float4*>(b > 80 ? in.x_query : in.x);
    for (int i = tid; i < n_in / 4; i += kInThreads) xs[i] = x[i];
    __syncthreads();
    if (b == 80) {
        if (warp >= 4) return;
        const float4* w = reinterpret_cast<const float4*>(in.ip) + (size_t) warp * (size_t) (n_in / 4);
        float a = 0.0f;
        for (int i = lane; i < n_in / 4; i += kW)
            a += w[i].x * xs[i].x + w[i].y * xs[i].y + w[i].z * xs[i].z + w[i].w * xs[i].w;
        a = sum32(a);
        if (lane == 0) in.idx_w[warp] = a;
        return;
    }
    const int first = b < 32 ? 0 : b < 64 ? 32 : b < 80 ? 64 : 81;
    const void* m = b < 32 ? in.wk : b < 64 ? in.wv : b < 80 ? in.ik : in.iq;
    const int row = (b - first) * 8 + warp;
    const float a = bf16_row(reinterpret_cast<const uint4*>(m) + (size_t) row * (size_t) (n_in / 8), xs, n_in, lane);
    if (lane == 0) (b > 80 ? in.idx_q : y + first * 8)[row] = a;
}

// Warps 0-7: a Q8_0 group of K each, as store_q8() makes it; 8-15: of V; 16: the key's LayerNorm.
__global__ void inputs_store_kernel(const Attn1Inputs in, const float* __restrict__ y, float eps) {
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    if (warp < 16) {
        const float v = y[warp * 32 + lane];
        const float amax = max32(fabsf(v));
        const float d = amax > 0.0f ? fminf(amax / 127.0f, 515.5f) : 0.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        const int g = warp & 7;
        if (lane == 0) (warp < 8 ? in.k_scales : in.v_scales)[g] = __half_as_ushort(__float2half(d));
        (warp < 8 ? in.k_codes : in.v_codes)[g * 32 + lane] =
            isnan(v) ? (int8_t) 0 : (int8_t) fminf(fmaxf(rintf(v * id), -127.0f), 127.0f);
        return;
    }
    const float* k = y + 512 + lane;
    const float a[4] = {k[0], k[32], k[64], k[96]};
    const float mean = sum32(a[0] + a[1] + a[2] + a[3]) / 128.0f;
    float v = 0.0f;
    for (int i = 0; i < 4; ++i) v += (a[i] - mean) * (a[i] - mean);
    const float s = 1.0f / sqrtf(sum32(v) / 128.0f + eps);
    for (int i = 0; i < 4; ++i) {
        const int at = lane + 32 * i;
        in.idx_keys[at] = __half_as_ushort(__float2half((a[i] - mean) * s * in.ik_norm[at] + in.ik_bias[at]));
    }
}

// ---- the indexer's scores and picks ----------------------------------------

// score[k] = sum over four heads of relu(q_h . key_k) * w_h * wscale.  A warp takes eight keys, two at a time.
__global__ void __launch_bounds__(256) score_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                                    const uint16_t* __restrict__ keys, float* __restrict__ score, int n,
                                                    float wscale) {
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int first = ((int) blockIdx.x * 8 + warp) * kScoreKeys;
    float4 qh[4];
    float wh[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) qh[h] = reinterpret_cast<const float4*>(q)[h * 32 + lane], wh[h] = w[h] * wscale;
    const uint2* k2 = reinterpret_cast<const uint2*>(keys);
    for (int k = first; k < first + kScoreKeys && k < n; k += 2) {
        const bool two = k + 1 < n;
        const uint2 a = k2[(size_t) k * 32 + lane], b = k2[(size_t) (two ? k + 1 : k) * 32 + lane];
        const float a0 = h2f((uint16_t) a.x), a1 = h2f((uint16_t) (a.x >> 16)), a2 = h2f((uint16_t) a.y), a3 = h2f((uint16_t) (a.y >> 16));
        const float b0 = h2f((uint16_t) b.x), b1 = h2f((uint16_t) (b.x >> 16)), b2 = h2f((uint16_t) b.y), b3 = h2f((uint16_t) (b.y >> 16));
        float da[4], db[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            da[h] = qh[h].x * a0 + qh[h].y * a1 + qh[h].z * a2 + qh[h].w * a3;
            db[h] = qh[h].x * b0 + qh[h].y * b1 + qh[h].z * b2 + qh[h].w * b3;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                da[h] += __shfl_xor_sync(0xffffffffu, da[h], o, kW);
                db[h] += __shfl_xor_sync(0xffffffffu, db[h], o, kW);
            }
        if (lane == 0) {
            float sa = 0.0f, sb = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) sa += fmaxf(da[h], 0.0f) * wh[h], sb += fmaxf(db[h], 0.0f) * wh[h];
            score[k] = sa;
            if (two) score[k + 1] = sb;
        }
    }
}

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

// The long way, for more scores than a block reads quickly.  Work: the bins, a count a block, then the scores and the
// places that may be picked, in order of place.
struct Long {
    int *bins, *count;
    float *some, *score;
    int32_t *some_at, *place;
};

__global__ void __launch_bounds__(kPart) long_count_kernel(const float* __restrict__ s, int n, const Long w) {
    __shared__ int hist[kTopBins];
    const int tid = (int) threadIdx.x, i = (int) blockIdx.x * kPart + tid;
    hist[tid] = hist[tid + kPart] = 0;
    __syncthreads();
    if (i < n) atomicAdd(&hist[key_of(s[i]) >> 21], 1);
    __syncthreads();
    for (int b = tid; b < kTopBins; b += kPart)
        if (hist[b]) atomicAdd(&w.bins[b], hist[b]);
}

// A block's scores in the cut's bin or above it, packed at the block's own place.
__global__ void __launch_bounds__(kPart) long_keep_kernel(const float* __restrict__ s, int n, int n_top, const Long w) {
    __shared__ int part[kPart / kW];
    __shared__ int cut;
    const int tid = (int) threadIdx.x, first = (int) blockIdx.x * kPart, i = first + tid;
    const int hi = kTopBins - 1 - 2 * tid;
    const int c0 = w.bins[hi], c1 = w.bins[hi - 1];
    int all = 0;
    const int b = before(c0 + c1, part, &all);
    if (b < n_top && b + c0 >= n_top) cut = hi;
    else if (b + c0 < n_top && b + c0 + c1 >= n_top) cut = hi - 1;
    __syncthreads();
    const float v = i < n ? s[i] : 0.0f;
    const int keep = i < n && (int) (key_of(v) >> 21) >= cut;
    const int at = before(keep, part, &all);
    if (keep) w.some[first + at] = v, w.some_at[first + at] = i;
    if (tid == 0) w.count[blockIdx.x] = all;
}

// Those of all blocks together; the whole count behind the last block's.
__global__ void __launch_bounds__(kPart) long_join_kernel(int blocks, const Long w) {
    const int tid = (int) threadIdx.x, b = (int) blockIdx.x;
    int at = 0;
    for (int i = tid & 31; i < b; i += kW) at += w.count[i];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) at += __shfl_xor_sync(0xffffffffu, at, o, kW);
    const int n = w.count[b];
    if (tid < n) {
        w.score[at + tid] = w.some[b * kPart + tid];
        w.place[at + tid] = w.some_at[b * kPart + tid];
    }
    if (tid == 0 && b == blocks - 1) w.count[blocks] = at + n;
}

__global__ void __launch_bounds__(kSelect) select_kernel(const float* __restrict__ s, int n, int32_t* __restrict__ sel,
                                                         int n_top, const int* __restrict__ n_at,
                                                         const int32_t* __restrict__ place) {
    if (n_at) n = *n_at;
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
        if (k > cut || (k == cut && e0++ < need)) sel[at++] = place ? place[i] : i;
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

void attn1_inputs(const Attn1Inputs& in, int n_in, float eps, float* work, void* stream) {
    if (n_in <= 0 || n_in > kAttn1MaxIn || n_in % 256 != 0) throw std::runtime_error("attn1_inputs: n_in");
    inputs_kernel<<<in.iq ? 145 : 80, kInThreads, 0, (cudaStream_t) stream>>>(in, n_in, work);
    launched("attn1_inputs");
    inputs_store_kernel<<<1, kStoreThreads, 0, (cudaStream_t) stream>>>(in, work, eps);
    launched("attn1_inputs store");
}

void attn1_score(const float* q, const float* w, const uint16_t* keys, float* score, int n, float wscale, void* stream) {
    if (n <= 0) return;
    score_kernel<<<(unsigned) ((n + 8 * kScoreKeys - 1) / (8 * kScoreKeys)), 256, 0, (cudaStream_t) stream>>>(
        q, w, keys, score, n, wscale);
    launched("attn1_score");
}

void attn1_select(const float* score, int n, int32_t* sel, int n_top, float* work, size_t work_floats, void* stream) {
    if (n <= n_top || n_top < 1) throw std::runtime_error("attn1_select: nothing to leave out");
    const cudaStream_t st = (cudaStream_t) stream;
    const int blocks = (n + kPart - 1) / kPart;
    const size_t room = (size_t) blocks * kPart;
    if (n < kAttn1Long || !work || work_floats < kTopBins + (size_t) blocks + 1 + 4 * room) {
        select_kernel<<<1, kSelect, 0, st>>>(score, n, sel, n_top, nullptr, nullptr);
        launched("attn1_select");
        return;
    }
    Long w;
    w.bins = (int*) work;
    w.some = work + kTopBins;
    w.some_at = (int32_t*) w.some + room;
    w.score = w.some + 2 * room;
    w.place = (int32_t*) w.some + 3 * room;
    w.count = (int*) w.some + 4 * room;
    if (cudaMemsetAsync(w.bins, 0, kTopBins * sizeof(int), st) != cudaSuccess) launched("attn1_select bins");
    long_count_kernel<<<blocks, kPart, 0, st>>>(score, n, w);
    launched("attn1_select count");
    long_keep_kernel<<<blocks, kPart, 0, st>>>(score, n, n_top, w);
    launched("attn1_select keep");
    long_join_kernel<<<blocks, kPart, 0, st>>>(blocks, w);
    launched("attn1_select join");
    select_kernel<<<1, kSelect, 0, st>>>(w.score, n, sel, n_top, w.count + blocks, w.place);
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
