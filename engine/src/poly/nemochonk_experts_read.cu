// src/poly/nemochonk_experts_read.cu - NemoChonk's experts for the rows of a prompt (see nemochonk_experts_read.hpp).
// From antchonk (github.com/Makdok/antchonk, ncx_c2_experts_pp.cu at c9923d96a), SPDX-License-Identifier: MIT, without its sort: the
// rows come by expert already.
//
// One launch = one block per SM that stays until the work list is empty.  A task is one expert and up to 64 of its tokens; the block takes
// parts of tasks from a counter on the card, its warps take groups of 32 rows from a counter in shared memory and never wait for one another.
//  - Weights: neighbouring lanes read the pieces of one row, past the L1 (a lane per row makes 32 requests of each load).
//  - Decoding: a superblock of 32 rows is put in order once in shared memory, then a lane decodes 8 weights of 4 rows by table and PRMT, for
//    the 64 tokens at once.
//  - Products: m16n8k32, the sums stay in registers.  Twice where a weight times its scale passes the int8 (IQ1_M, IQ2_XS, IQ2_S).
//  - One kernel per format: all the experts of a layer have the same, and a block holds the tables of that one only.
//  - Activations are read through the L1, in the order the products use them: the block keeps to 64 KB of shared memory to leave it the rest.
#if !defined(__HIPCC__)
#include <algorithm>

#include "nemochonk_experts_read.hpp"
#include "nemochonk_iq_codec.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace ncx::c2 {
namespace {

constexpr int LAT = 768, HID = 4096, NEXP = 512;
constexpr int NW = 12;                 // warps of a block (12: 168 registers each, which is what 64 sums and the loads under way need)
constexpr int NT = 8, TOK = 8 * NT;    // tokens of a task
constexpr int S1 = 1024, S2 = 5120;    // bytes per token of the activations laid out for the first and the second matrix
constexpr int PART1 = 32, UNIT1 = 4;   // first matrix: 128 groups of 32 rows, 4 units per task
constexpr int PART2 = 12, UNIT2 = 2;   // second matrix: 24 groups, 2 units
constexpr uint32_t DOT0 = 0x4B400000u; // an accumulator that starts here is, read as a float, 12582912 + the sum

template <class T> __device__ __forceinline__ T& ref(uint8_t* p) { return *reinterpret_cast<T*>(p); }
template <class T> __device__ __forceinline__ const T& ref(const uint8_t* p) { return *reinterpret_cast<const T*>(p); }
__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) { return __funnelshift_r(x, x, n); }

// ---- arithmetic: the operations of the former kernels without those that cannot change the result ----

// relu(clamp * tanh(x / clamp))^2
__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);
}
// The same for a clamp that is a power of two (inv = 1 / clamp): tanhf as the CUDA library has it, for a positive argument
__device__ __forceinline__ float act_fast(float x, float clamp_scale, float inv) {
    const float v = fmaxf(x, 0.f) * inv, p = v * v;
    float r = fmaf(p, __uint_as_float(0x3C80F082u), __uint_as_float(0xBD563CAEu));
    r = fmaf(r, p, __uint_as_float(0x3E085941u));
    r = fmaf(r, p, __uint_as_float(0xBEAAA9EDu)) * p;
    r = fmaf(r, v, v);
    float e, q;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(v * __uint_as_float(0x4038AA3Bu)));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(q) : "f"(e + 1.0f));
    if (v >= 0.6f) r = fmaf(q, -2.0f, 1.0f);
    const float c = clamp_scale * r;
    return __fmul_rn(c, c);
}
// 127 / x, correctly rounded for x between TINY and 1e6
constexpr float TINY = 1e-30f;
__device__ __forceinline__ float div127(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    const float q = 127.0f * r;
    return fmaf(fmaf(-q, x, 127.0f), r, q);
}

// ---- tables of a block: those of its format ----
__host__ __device__ constexpr bool two_planes(int code) { return code == DC_IQ1_M || code == DC_IQ2_XS || code == DC_IQ2_S; }  // a scale per 16 weights, taken into the weights: 128 * high + low
template <int CODE>
struct Tables {
    static constexpr bool ONE = CODE == DC_IQ1_S || CODE == DC_IQ1_M, BYTE = CODE == DC_IQ2_S || CODE == DC_IQ3_S;  // weights -1, 0, 1; a whole byte of signs per 8 weights
    static constexpr int NGRID = ONE ? 2048 : CODE == DC_IQ2_S ? 1024 : CODE == DC_IQ2_XS || CODE == DC_IQ3_S ? 512 : CODE == DC_Q2_K ? 1 : 256;
    static constexpr int NSIGN = BYTE ? 256 : ONE || CODE == DC_Q2_K ? 1 : 128;
    uint32_t grid[NGRID];  // IQ1, IQ2: the 8 values of a code as 4-bit indices (0, 1, 2 = 8, 25, 43 for IQ2); bit 2 is left for the sign.  IQ3: 4 magnitudes
    uint32_t sg[NSIGN];    // signs as bit 2 of 8 indices
    uint2 pl[16];          // two planes: the 3 values times the scale, low bytes, high bytes
};

template <int CODE>
__device__ __forceinline__ void fill_tables(Tables<CODE>& t) {
    using T = Tables<CODE>;
    if constexpr (T::NGRID > 1) {
        for (int i = threadIdx.x; i < T::NGRID; i += blockDim.x) {
            uint32_t v = 0;
            if constexpr (T::ONE) {
                // the grid holds weight j in the low half of byte j, weight j + 4 in the high half
                const uint32_t g = iqtab::iq1s_grid_gpu[i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) v |= (((g >> (8 * j)) & 3u) | (((g >> (8 * j + 4)) & 3u) << 16)) << (4 * j);
            } else if constexpr (CODE == DC_IQ3_XXS) {
                v = iqtab::iq3xxs_grid[i];
            } else if constexpr (CODE == DC_IQ3_S) {
                v = iqtab::iq3s_grid[i];
            } else {
                uint64_t g;
                if constexpr (CODE == DC_IQ2_XXS) g = iqtab::iq2xxs_grid[i];
                else if constexpr (CODE == DC_IQ2_XS) g = iqtab::iq2xs_grid[i];
                else g = iqtab::iq2s_grid[i];
                #pragma unroll
                for (int j = 0; j < 8; ++j) v |= static_cast<uint32_t>((g >> (8 * j + 4)) & 3u) << (4 * j);
            }
            t.grid[i] = v;
        }
    }
    if constexpr (T::NSIGN > 1) {
        for (int i = threadIdx.x; i < T::NSIGN; i += blockDim.x) {
            uint32_t v = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) v |= (T::BYTE ? (static_cast<uint32_t>(i) >> j) & 1u : static_cast<uint32_t>((iqtab::ksigns64[i & 127] >> (8 * j)) & 1u)) << (4 * j + 2);
            t.sg[i] = v;
        }
    }
    if constexpr (two_planes(CODE)) {
        if (threadIdx.x < 16) {
            // IQ2: times 2 i + 1.  IQ1_M: 8 v - 7, or 8 v - 9 for an odd i, times 2 (i / 2) + 1
            const int i = static_cast<int>(threadIdx.x), sc = T::ONE ? i | 1 : 2 * i + 1, m0 = T::ONE ? -7 - 2 * (i & 1) : 8, m[3] = {m0, T::ONE ? m0 + 8 : 25, T::ONE ? m0 + 16 : 43};
            uint32_t lo = 0, hi = 0;
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                const int v = m[j] * sc, l = ((v + 64) & 127) - 64;  // -64..63 and never 0, the scale being odd
                lo |= static_cast<uint32_t>(l & 255) << (8 * j);
                hi |= static_cast<uint32_t>(((v - l) >> 7) & 255) << (8 * j);
            }
            t.pl[i] = make_uint2(lo, hi);
        }
    }
}

// ---- shared memory of a block ----
constexpr int SLOTS = 64;
struct Unit {
    const uint8_t* rows;   // first row; null: the list is at its end
    int s0, cnt, grp;      // pairs, first group of 32 rows
    int rank;              // written last
    int pad;
};
template <int CODE>
struct Block {
    Tables<CODE> t;
    uint4 dot0;
    int seq, pad[3];
    Unit unit[SLOTS];
    uint8_t st[NW][4096];    // of a warp: a superblock of 32 rows
};
template <int CODE>
constexpr int block_bytes() {
    static_assert(sizeof(Block<CODE>) <= 64512, "more than 64 KB of shared memory takes the L1 away from the activations");
    return static_cast<int>(sizeof(Block<CODE>));
}

// 16-byte pieces that hold a superblock wherever it starts: at any multiple of 2, 4 or 8, as its size is
__host__ __device__ constexpr int raw_chunks(int code) { return (iq_sbb(code) + (iq_sbb(code) % 4 ? 14 : iq_sbb(code) % 8 ? 12 : 8) + 15) / 16; }

// volatile: without it the compiler takes a load for plain arithmetic and may move it above the test that says whether there is something to read
__device__ __forceinline__ uint4 load_l2(const uint8_t* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
// Superblock s of the 32 rows that start at rows (16-byte aligned), as it is in the file: raw_chunks pieces per row, read row after row
template <int CODE, int NSB>
__device__ __forceinline__ void fetch_sb(const uint8_t* __restrict__ rows, int s, int lane, uint8_t* st) {
    constexpr int SBB = iq_sbb(CODE), NC = raw_chunks(CODE);
    #pragma unroll
    for (int k = 0; k < NC; ++k) {
        const int q = k * 32 + lane, r = q / NC, c = q % NC, o = r * (NSB * SBB) + s * SBB;
        // the last piece may lie past the end of the matrix, which is at a multiple of 16
        const int cc = NC > (SBB + 15) / 16 ? min(c, ((o & 15) + SBB - 1) >> 4) : c;
        ref<uint4>(st + q * 16) = load_l2(rows + ((o & ~15) + cc * 16));
    }
}
// The superblock of row lane out of those pieces: 32-bit words, the first one SKIP bytes (0 or 2) behind its start.  Returns the bytes skipped.
template <int CODE, int NSB, int SKIP, int N>
__device__ __forceinline__ uint32_t row_words(const uint8_t* st, int s, int lane, uint32_t (&d)[N]) {
    constexpr int SBB = iq_sbb(CODE), NC = raw_chunks(CODE), NA = N + (SKIP ? 1 : 0);
    const int m = lane * (NSB * SBB) + s * SBB;
    uint32_t a[4 * NC];
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        const uint4 v = ref<uint4>(st + (lane * NC + c) * 16);
        a[4 * c] = v.x;
        a[4 * c + 1] = v.y;
        a[4 * c + 2] = v.z;
        a[4 * c + 3] = v.w;
    }
    const bool m8 = m & 8, m4 = m & 4;
    #pragma unroll
    for (int i = 0; i < NA + 1; ++i) if (i + 2 < 4 * NC) a[i] = m8 ? a[i + 2] : a[i];
    #pragma unroll
    for (int i = 0; i < NA; ++i) a[i] = m4 ? a[i + 1] : a[i];
    if constexpr (SKIP) {
        const uint32_t sh = (m & 2) ? 32u : 16u;
        #pragma unroll
        for (int i = 0; i < N; ++i) d[i] = __funnelshift_rc(a[i], a[i + 1], sh);
        return (m & 2) ? a[0] >> 16 : a[0] & 0xFFFFu;
    } else {
        #pragma unroll
        for (int i = 0; i < N; ++i) d[i] = a[i];
        return 0u;
    }
}
__device__ __forceinline__ float half_plus(uint32_t k) { return __uint_as_float(0x4B000000u | k) - 8388607.5f; }  // k + 0.5 for a small k

__host__ __device__ constexpr int scale_at(int code) { return code == DC_IQ1_M ? 2048 : code == DC_IQ2_XS ? 2304 : 2560; }  // two planes: where st holds the scale of each row

// Superblock s of the 32 rows into st, in the order decode reads it.  [ib][row] everywhere: a lane takes 4 consecutive rows at once.
template <int CODE, int NSB>
__device__ __forceinline__ void stage_sb(const uint8_t* __restrict__ rows, int s, int lane, uint8_t* st) {
    fetch_sb<CODE, NSB>(rows, s, lane, st);
    __syncwarp();
    if constexpr (CODE == DC_IQ2_XXS) {
        uint32_t d[16];  // 8 times {4 codes, signs and scale}
        const float q = iq_fp16(static_cast<uint16_t>(row_words<CODE, NSB, 2>(st, s, lane, d))) * 0.25f;
        __syncwarp();
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            ref<uint2>(st + ib * 256 + lane * 8) = make_uint2(d[2 * ib], d[2 * ib + 1]);
            ref<float>(st + 2048 + ib * 128 + lane * 4) = q * half_plus(d[2 * ib + 1] >> 28);
        }
    } else if constexpr (CODE == DC_IQ3_XXS) {
        uint32_t d[24];  // 8 times 8 codes, then 8 times signs and scale
        const float q = iq_fp16(static_cast<uint16_t>(row_words<CODE, NSB, 2>(st, s, lane, d))) * 0.5f;
        __syncwarp();
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            ref<uint2>(st + ib * 256 + lane * 8) = make_uint2(d[2 * ib], d[2 * ib + 1]);
            ref<uint32_t>(st + 2048 + ib * 128 + lane * 4) = d[16 + ib];
            ref<float>(st + 3072 + ib * 128 + lane * 4) = q * half_plus(d[16 + ib] >> 28);
        }
    } else if constexpr (CODE == DC_IQ1_S) {
        uint32_t d[12];  // 8 times 4 codes, then 8 times 16 bits: 4 x 3 high bits of the codes, scale, offset
        const float q = iq_fp16(static_cast<uint16_t>(row_words<CODE, NSB, 2>(st, s, lane, d))) * 0.25f;
        __syncwarp();
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t h = __byte_perm(d[8 + ib / 2], 0u, (ib & 1) ? 0x3232u : 0x1010u);  // twice: bit 31 is the offset too
            ref<uint2>(st + ib * 256 + lane * 8) = make_uint2(d[ib], h);
            ref<float>(st + 2048 + ib * 128 + lane * 4) = q * half_plus((h >> 12) & 7u);
        }
    } else if constexpr (CODE == DC_IQ2_XS) {
        uint32_t d[18];  // 8 times 4 x 16 bits: code, signs; then 8 bytes: 2 scales each
        const float q = iq_fp16(static_cast<uint16_t>(row_words<CODE, NSB, 2>(st, s, lane, d))) * 0.125f;
        __syncwarp();
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            ref<uint2>(st + ib * 256 + lane * 8) = make_uint2(d[2 * ib], d[2 * ib + 1]);
            st[2048 + ib * 32 + lane] = static_cast<uint8_t>(d[16 + ib / 4] >> (8 * (ib & 3)));
        }
        ref<float>(st + scale_at(CODE) + lane * 4) = q;
    } else if constexpr (CODE == DC_IQ1_M) {
        uint32_t d[14];  // 8 times 4 codes; 8 times 4 x (3 high bits of a code, offset); 8 times 2 scales of 3 bits, and above them the scale of the superblock in four parts
        row_words<CODE, NSB, 0>(st, s, lane, d);
        const uint32_t x = d[12], y = d[13];
        const float q = iq_fp16(static_cast<uint16_t>(((x >> 12) & 0xFu) | ((x >> 24) & 0xF0u) | ((y >> 4) & 0xF00u) | ((y >> 16) & 0xF000u))) * 0.125f;
        __syncwarp();
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t h = d[8 + ib / 2] >> (16 * (ib & 1)), k = ((ib & 4) ? y : x) >> (8 * (ib & 2) + 6 * (ib & 1));
            // 7 bits per 8 weights: high bits of the code, offset, scale
            const uint32_t v = (h & 0xFu) | ((h & 0xF0u) << 3) | ((h & 0xF00u) << 6) | ((h & 0xF000u) << 9) | ((k & 7u) * 0x810u) | (((k >> 3) & 7u) * 0x2040000u);
            ref<uint2>(st + ib * 256 + lane * 8) = make_uint2(d[ib], v);
        }
        ref<float>(st + scale_at(CODE) + lane * 4) = q;
    } else if constexpr (CODE == DC_IQ2_S) {
        uint32_t d[20];  // 8 times 4 codes; 8 times 4 x 8 signs; 8 bytes: 4 x 2 high bits of the codes; 8 bytes: 2 scales each
        const float q = iq_fp16(static_cast<uint16_t>(row_words<CODE, NSB, 2>(st, s, lane, d))) * 0.125f;
        __syncwarp();
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            const int b = 8 * (ib & 3);
            ref<uint2>(st + ib * 256 + lane * 8) = make_uint2(d[ib], d[8 + ib]);
            ref<uint16_t>(st + 2048 + ib * 64 + lane * 2) = static_cast<uint16_t>(((d[16 + ib / 4] >> b) & 255u) | (((d[18 + ib / 4] >> b) & 255u) << 8));
        }
        ref<float>(st + scale_at(CODE) + lane * 4) = q;
    } else if constexpr (CODE == DC_IQ3_S) {
        uint32_t d[27];  // 8 times 8 codes; 8 bytes: their high bits; 8 times 4 x 8 signs; 8 scales of 4 bits
        const float q = iq_fp16(static_cast<uint16_t>(row_words<CODE, NSB, 2>(st, s, lane, d)));
        __syncwarp();
        #pragma unroll
        for (int ib = 0; ib < 8; ++ib) {
            ref<uint2>(st + ib * 256 + lane * 8) = make_uint2(d[2 * ib], d[2 * ib + 1]);
            ref<uint32_t>(st + 2048 + ib * 128 + lane * 4) = d[18 + ib];
            // 11 bits times 5 bits: the last 8 bits of the scale are zero and carry the high bits of the codes
            const float v = q * static_cast<float>(2 * static_cast<int>((d[26] >> (4 * ib)) & 15u) + 1);
            ref<uint32_t>(st + 3072 + ib * 128 + lane * 4) = __float_as_uint(v) | ((d[16 + ib / 4] >> (8 * (ib & 3))) & 255u);
        }
    } else {
        uint32_t d[21];  // Q2_K: 16 bytes: scale and minimum of 16 weights; 2 times 32 bytes: 4 x 32 codes of 2 bits; the two scales
        row_words<CODE, NSB, 0>(st, s, lane, d);
        __syncwarp();
        #pragma unroll
        for (int k = 0; k < 4; ++k) ref<uint4>(st + (k >> 1) * 1024 + lane * 32 + (k & 1) * 16) = make_uint4(d[4 + 4 * k], d[5 + 4 * k], d[6 + 4 * k], d[7 + 4 * k]);
        #pragma unroll
        for (int k = 0; k < 16; ++k) st[2048 + k * 32 + lane] = static_cast<uint8_t>(d[k / 4] >> (8 * (k & 3)));
        ref<float2>(st + 2560 + lane * 8) = make_float2(iq_fp16(static_cast<uint16_t>(d[20])), -iq_fp16(static_cast<uint16_t>(d[20] >> 16)));
    }
    __syncwarp();
}

// Of a lane: rows 4 g to 4 g + 3 of the group, weights 8 tig to 8 tig + 7 of each 32
struct Lane {
    int g, tig;
    uint32_t r8, r7, r3;   // rotations that bring its byte, its 7 bits, its 3 bits to where a table index in bytes has them
    uint32_t h2, h7;       // the same for the high bits of a code (from bit 10 on): IQ2_S and IQ3_S, IQ1_M
};
__device__ __forceinline__ Lane lane_of(int lane) {
    const int t = lane & 3;
    return {lane >> 2, t, static_cast<uint32_t>(8 * t - 2) & 31u, static_cast<uint32_t>(7 * t - 2) & 31u, static_cast<uint32_t>(3 * t - 10) & 31u,
            static_cast<uint32_t>(2 * t - 10) & 31u, static_cast<uint32_t>(7 * t - 10) & 31u};
}
template <class T> __device__ __forceinline__ T look(const T* t, uint32_t bytes) { return *reinterpret_cast<const T*>(reinterpret_cast<const uint8_t*>(t) + bytes); }

// The weights of a lane, for one group of 32
struct Dec {
    uint32_t w[4][2];
    uint32_t h[4][2];   // two planes: the high one.  Q2_K: [][0] = 4 times the minimum of the 16 weights
    float s[4];
    float f[4];         // Q2_K: minus the scale of the minimums
};

template <int CODE>
__device__ __forceinline__ void decode(const Tables<CODE>& t, const uint8_t* st, int ib, const Lane& L, Dec& d) {
    if constexpr (CODE == DC_IQ2_XXS || CODE == DC_IQ1_S) {
        const uint8_t* q = st + ib * 256 + L.g * 32;
        const uint4 a = ref<uint4>(q), b = ref<uint4>(q + 16);
        const uint32_t c[4] = {a.x, a.z, b.x, b.z}, x[4] = {a.y, a.w, b.y, b.w};
        const float4 s = ref<float4>(st + 2048 + ib * 128 + L.g * 16);
        d.s[0] = s.x;
        d.s[1] = s.y;
        d.s[2] = s.z;
        d.s[3] = s.w;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (CODE == DC_IQ2_XXS) {
                const uint32_t n = look(t.grid, rotr(c[j], L.r8) & 0x3FCu) | look(t.sg, rotr(x[j], L.r7) & 0x1FCu);
                d.w[j][0] = __byte_perm(0x002B1908u, 0x00D5E7F8u, n);  // 8, 25, 43 and their opposites
                d.w[j][1] = __byte_perm(0x002B1908u, 0x00D5E7F8u, n >> 16);
            } else {
                // 8 * code - 7, or - 9 when the offset is on
                const uint32_t n = look(t.grid, (rotr(c[j], L.r8) & 0x3FCu) | (rotr(x[j], L.r3) & 0x1C00u)) | (static_cast<uint32_t>(static_cast<int>(x[j]) >> 31) & 0x44444444u);
                d.w[j][0] = __byte_perm(0x000901F9u, 0x0007FFF7u, n);
                d.w[j][1] = __byte_perm(0x000901F9u, 0x0007FFF7u, n >> 16);
            }
        }
    } else if constexpr (CODE == DC_IQ3_XXS) {
        const uint4 x = ref<uint4>(st + 2048 + ib * 128 + L.g * 16);
        const uint32_t xs[4] = {x.x, x.y, x.z, x.w};
        const float4 s = ref<float4>(st + 3072 + ib * 128 + L.g * 16);
        d.s[0] = s.x;
        d.s[1] = s.y;
        d.s[2] = s.z;
        d.s[3] = s.w;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t i = ref<uint16_t>(st + ib * 256 + (4 * L.g + j) * 8 + L.tig * 2);
            const uint32_t m0 = look(t.grid, (i << 2) & 0x3FCu), m1 = look(t.grid, (i >> 6) & 0x3FCu);
            const uint32_t n = look(t.sg, rotr(xs[j], L.r7) & 0x1FCu) | 0x32103210u;
            // no byte is zero: the opposite of the four of them is one subtraction
            d.w[j][0] = __byte_perm(m0, 0x01010100u - m0, n);
            d.w[j][1] = __byte_perm(m1, 0x01010100u - m1, n >> 16);
        }
    } else if constexpr (CODE == DC_IQ2_XS) {
        const uint32_t k = ref<uint32_t>(st + 2048 + ib * 32 + L.g * 4);  // 2 scales of the 4 rows
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q = ref<uint16_t>(st + ib * 256 + (4 * L.g + j) * 8 + L.tig * 2);
            const uint32_t n = look(t.grid, (q << 2) & 0x7FCu) | look(t.sg, (q >> 7) & 0x1FCu), n1 = n >> 16;
            const uint2 v = look(t.pl, rotr(k, static_cast<uint32_t>(8 * j + 4 * (L.tig >> 1) - 3) & 31u) & 0x78u);
            const uint32_t lo = 0x01010100u - v.x, hi = (0x80808080u - v.y) ^ 0x80808080u;  // opposites: a low byte is never zero, a high one may be
            d.w[j][0] = __byte_perm(v.x, lo, n);
            d.w[j][1] = __byte_perm(v.x, lo, n1);
            d.h[j][0] = __byte_perm(v.y, hi, n);
            d.h[j][1] = __byte_perm(v.y, hi, n1);
        }
    } else if constexpr (CODE == DC_IQ1_M || CODE == DC_IQ2_S) {
        const uint8_t* q = st + ib * 256 + L.g * 32;
        const uint4 a = ref<uint4>(q), b = ref<uint4>(q + 16);
        const uint32_t c[4] = {a.x, a.z, b.x, b.z}, x[4] = {a.y, a.w, b.y, b.w};
        [[maybe_unused]] const uint2 k = CODE == DC_IQ2_S ? ref<uint2>(st + 2048 + ib * 64 + L.g * 8) : uint2{0u, 0u};  // 16 bits per row: high bits of the codes, 2 scales
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (CODE == DC_IQ1_M) {
                const uint32_t r = rotr(x[j], L.h7);  // high bits of the code from bit 10 on, offset, scale
                const uint32_t n = look(t.grid, (rotr(c[j], L.r8) & 0x3FCu) | (r & 0x1C00u)), n1 = n >> 16;
                const uint2 v = look(t.pl, (r >> 10) & 0x78u);
                d.w[j][0] = __byte_perm(v.x, 0u, n);
                d.w[j][1] = __byte_perm(v.x, 0u, n1);
                d.h[j][0] = __byte_perm(v.y, 0u, n);
                d.h[j][1] = __byte_perm(v.y, 0u, n1);
            } else {
                const uint32_t e = ((j & 2) ? k.y : k.x) >> (16 * (j & 1));
                const uint32_t n = look(t.grid, (rotr(c[j], L.r8) & 0x3FCu) | (rotr(e, L.h2) & 0xC00u)) | look(t.sg, rotr(x[j], L.r8) & 0x3FCu), n1 = n >> 16;
                const uint2 v = look(t.pl, (e >> (5 + 4 * (L.tig >> 1))) & 0x78u);
                const uint32_t lo = 0x01010100u - v.x, hi = (0x80808080u - v.y) ^ 0x80808080u;  // as IQ2_XS
                d.w[j][0] = __byte_perm(v.x, lo, n);
                d.w[j][1] = __byte_perm(v.x, lo, n1);
                d.h[j][0] = __byte_perm(v.y, hi, n);
                d.h[j][1] = __byte_perm(v.y, hi, n1);
            }
        }
    } else if constexpr (CODE == DC_IQ3_S) {
        const uint4 x = ref<uint4>(st + 2048 + ib * 128 + L.g * 16), s = ref<uint4>(st + 3072 + ib * 128 + L.g * 16);
        const uint32_t xs[4] = {x.x, x.y, x.z, x.w}, sh[4] = {s.x, s.y, s.z, s.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t i = ref<uint16_t>(st + ib * 256 + (4 * L.g + j) * 8 + L.tig * 2), r = rotr(sh[j], L.h2);
            const uint32_t m0 = look(t.grid, ((i << 2) & 0x3FCu) | (r & 0x400u)), m1 = look(t.grid, ((i >> 6) & 0x3FCu) | ((r >> 1) & 0x400u));
            const uint32_t n = look(t.sg, rotr(xs[j], L.r8) & 0x3FCu);
            d.s[j] = __uint_as_float(sh[j] & 0xFFFFFF00u);
            d.w[j][0] = m0 ^ __byte_perm(0u, 0xFEFEFEFEu, n);  // every magnitude is odd: -m is m ^ 0xFE
            d.w[j][1] = m1 ^ __byte_perm(0u, 0xFEFEFEFEu, n >> 16);
        }
    } else {
        const uint32_t k = ref<uint32_t>(st + 2048 + (2 * ib + (L.tig >> 1)) * 32 + L.g * 4);
        const int sh = 2 * (ib & 3);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint2 q = ref<uint2>(st + (ib >> 2) * 1024 + (4 * L.g + j) * 32 + L.tig * 8);
            const uint32_t c = k >> (8 * j);
            d.w[j][0] = ((q.x >> sh) & 0x03030303u) * (c & 15u);
            d.w[j][1] = ((q.y >> sh) & 0x03030303u) * (c & 15u);
            d.h[j][0] = ((c >> 4) & 15u) * 0x01010101u;
        }
    }
}

__device__ __forceinline__ void mma(uint32_t (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint2 b, const uint32_t (&k)[4]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
                 : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b.x), "r"(b.y), "r"(k[0]), "r"(k[1]), "r"(k[2]), "r"(k[3]));
}
__device__ __forceinline__ float sum_f32(uint32_t v) { return __uint_as_float(v) - 12582912.0f; }

// Activations of a task as a lane reads them.  Per group of 8 tokens and per 32 columns: 32 bytes of each token side by side, and in a
// second area one float per token.  The last group of a task holds w tokens only.
// Offsets of 32 bits from the start of the buffer: an address in a register takes two.
struct Act {
    uint32_t pf, df;   // the first group: bytes, scales
    uint32_t pl, dl;   // the last one
    uint32_t sp, sd;   // bytes from 32 columns to the next in the last group
};
template <int K, int S>
__device__ __forceinline__ Act act_at(int s0, int cnt, int lane) {
    const int g = lane >> 2, tig = lane & 3, n = (cnt + 7) / 8 - 1, w = cnt - 8 * n, ww = (w + 1) & ~1;
    Act a;
    uint32_t b = static_cast<uint32_t>(s0) * S;
    a.pf = b + lane * 8;
    a.df = b + 8 * K + tig * 8;
    b += static_cast<uint32_t>(n) * (8 * S);
    a.pl = b + min(g, w - 1) * 32 + tig * 8;
    a.dl = b + w * K + min(tig, (ww >> 1) - 1) * 8;
    a.sp = 32 * w;
    a.sd = 4 * ww;
    return a;
}

// The unit of rank k, once it is known. Unit k + 64 takes its place only when the other warps have done about 64 units (700 groups or more): the warps of an SM all go forward, the oldest first
__device__ __forceinline__ Unit unit_at(const Unit* unit, int k) {
    const volatile Unit& u = unit[k & (SLOTS - 1)];
    while (u.rank != k) {}
    __threadfence_block();
    Unit r;
    r.rows = u.rows; r.s0 = u.s0; r.cnt = u.cnt; r.grp = u.grp; r.rank = k;
    return r;
}

// 32 rows x (at most) 64 tokens.  acc[n][2 j + i]: token 8 n + 2 tig + i, row 4 g + j
template <int CODE, int NSB, int S, int NTL>
__device__ __forceinline__ void mul32(const uint8_t* __restrict__ rows, const uint8_t* __restrict__ act, Act a, const Tables<CODE>& t, uint8_t* st, int lane, const uint32_t (&k0)[4], float (&acc)[NT][8]) {
    const Lane L = lane_of(lane);
    #pragma unroll 1
    for (int s = 0; s < NSB; ++s) {
        stage_sb<CODE, NSB>(rows, s, lane, st);
        Dec d;
        if constexpr (two_planes(CODE)) {
            const float4 v = ref<float4>(st + scale_at(CODE) + L.g * 16);
            d.s[0] = v.x;
            d.s[1] = v.y;
            d.s[2] = v.z;
            d.s[3] = v.w;
        } else if constexpr (CODE == DC_Q2_K) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 v = ref<float2>(st + 2560 + (4 * L.g + j) * 8);
                d.s[j] = v.x;
                d.f[j] = v.y;
            }
        }
        #pragma unroll 1
        for (int ib = 0; ib < 8; ++ib) {
            decode<CODE>(t, st, ib, L, d);
            #pragma unroll
            for (int n = 0; n < NTL; ++n) {
                const bool last = n == NTL - 1;
                const uint2 v = ref<uint2>(act + static_cast<size_t>(last ? a.pl : a.pf) + (last ? 0 : n * (8 * S)));
                const float2 x = ref<float2>(act + static_cast<size_t>(last ? a.dl : a.df) + (last ? 0 : n * (8 * S)));
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t c[4];
                    mma(c, d.w[2 * h][0], d.w[2 * h + 1][0], d.w[2 * h][1], d.w[2 * h + 1][1], v, k0);
                    if constexpr (two_planes(CODE)) {
                        uint32_t e[4];
                        mma(e, d.h[2 * h][0], d.h[2 * h + 1][0], d.h[2 * h][1], d.h[2 * h + 1][1], v, k0);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {  // the whole sum may pass the 2^22 that DOT0 holds (32 * 43 * 31 * 127 = 5.4 M); each plane does not, and FP32 holds their sum exactly
                            float& y = acc[n][4 * h + i];
                            y = fmaf(d.s[2 * h + (i >> 1)] * ((i & 1) ? x.y : x.x), fmaf(128.0f, sum_f32(e[i]), sum_f32(c[i])), y);
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float& y = acc[n][4 * h + i];
                            y = fmaf(d.s[2 * h + (i >> 1)] * ((i & 1) ? x.y : x.x), sum_f32(c[i]), y);
                        }
                    }
                    if constexpr (CODE == DC_Q2_K) {
                        uint32_t e[4];
                        mma(e, d.h[2 * h][0], d.h[2 * h + 1][0], d.h[2 * h][0], d.h[2 * h + 1][0], v, k0);
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            float& y = acc[n][4 * h + i];
                            y = fmaf(d.f[2 * h + (i >> 1)] * ((i & 1) ? x.y : x.x), sum_f32(e[i]), y);
                        }
                    }
                }
            }
            a.pf += 256;
            a.df += 32;
            a.pl += a.sp;
            a.dl += a.sd;
        }
    }
}

template <int CODE, int NSB, int S>
__device__ __forceinline__ void mul32_n(int ntl, const uint8_t* __restrict__ rows, const uint8_t* __restrict__ act, const Act& a, const Tables<CODE>& t, uint8_t* st, int lane, const uint32_t (&k0)[4], float (&acc)[NT][8]) {
    switch (ntl) {
        case 1: mul32<CODE, NSB, S, 1>(rows, act, a, t, st, lane, k0, acc); break;
        case 2: mul32<CODE, NSB, S, 2>(rows, act, a, t, st, lane, k0, acc); break;
        case 3: mul32<CODE, NSB, S, 3>(rows, act, a, t, st, lane, k0, acc); break;
        case 4: mul32<CODE, NSB, S, 4>(rows, act, a, t, st, lane, k0, acc); break;
        case 5: mul32<CODE, NSB, S, 5>(rows, act, a, t, st, lane, k0, acc); break;
        case 6: mul32<CODE, NSB, S, 6>(rows, act, a, t, st, lane, k0, acc); break;
        case 7: mul32<CODE, NSB, S, 7>(rows, act, a, t, st, lane, k0, acc); break;
        default: mul32<CODE, NSB, S, 8>(rows, act, a, t, st, lane, k0, acc); break;
    }
}

bool code_ok(int c) {
    return c == DC_IQ1_S || c == DC_IQ1_M || c == DC_IQ2_XXS || c == DC_IQ2_XS || c == DC_IQ2_S || c == DC_IQ3_XXS || c == DC_IQ3_S || c == DC_Q2_K;
}

// ---- rounding of 32 values to int8: the arithmetic of iq_quant32_warp, without the sum ----
__device__ __forceinline__ uint32_t round4(const float (&v)[4], float inv) {
    uint32_t qw = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = max(-127, min(127, __float2int_rn(v[i] * inv)));
        qw |= static_cast<uint32_t>(q & 0xFF) << (8 * i);
    }
    return qw;
}
// the 32 values are in 8 lanes that follow one another, any sign
// A scale as i8_quantize_q8() keeps it: in 16 bits
__device__ __forceinline__ float held(float scale) { return __half2float(__float2half(scale)); }
__device__ __forceinline__ float quant32(const float (&v)[4], uint32_t& qw) {
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 4; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    qw = round4(v, am > 0.f ? 127.0f / am : 0.f);
    return held(am / 127.0f);
}
// the 32 values are in the 8 lanes that have the same tig, none is negative
__device__ __forceinline__ float quant32_pos(const float (&v)[4], uint32_t& qw) {
    float am = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
    #pragma unroll
    for (int o = 16; o > 2; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    if (am >= TINY) {
        // at most 127 without a test; adding 12582912 rounds to the nearest, halves to even, and leaves the integer in the low bits
        const float inv = div127(am);
        uint32_t f[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) f[i] = __float_as_uint(__fadd_rn(__fmul_rn(v[i], inv), 12582912.0f));
        qw = __byte_perm(__byte_perm(f[0], f[1], 0x0040u), __byte_perm(f[2], f[3], 0x0040u), 0x5410u);
    } else qw = round4(v, am > 0.f ? 127.0f / am : 0.f);
    return held(am / 127.0f);
}

struct Task { int e, s0, cnt, pad; };
struct At {   // where the experts are
    const uint8_t* base;
    const int64_t* up;
    const int64_t* down;
};

// First matrix (W1): latents -> activation -> int8 for the second one.  Second matrix: -> y
template <bool W1, int CODE>
__global__ void __launch_bounds__(NW * 32, 1) k_mul(At tab, const Task* __restrict__ tasks, int* __restrict__ cntr,
                                                    const uint8_t* __restrict__ act, float clamp_scale, uint8_t* __restrict__ out, float* __restrict__ y) {
    constexpr int PART = W1 ? PART1 : PART2, UNIT = W1 ? UNIT1 : UNIT2, CTR = W1 ? 1 : 2, AHEAD = PART > NW ? PART - NW : 0, RB = (W1 ? 3 : 16) * iq_sbb(CODE);
    extern __shared__ __align__(256) uint8_t smem[];
    Block<CODE>& b = *reinterpret_cast<Block<CODE>*>(smem);
    fill_tables<CODE>(b.t);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
    if (tid < SLOTS) b.unit[tid].rank = -1;
    if (tid == 0) {
        b.seq = 0;
        b.dot0 = make_uint4(DOT0, DOT0, DOT0, DOT0);
    }
    const int nu = cntr[0] * UNIT;
    auto fetch = [&](int k) {
        const int u = atomicAdd(cntr + CTR, 1);
        Unit& x = b.unit[k & (SLOTS - 1)];
        x.rows = nullptr;
        if (u < nu) {
            const Task tk = tasks[u / UNIT];
            const int grp = (u % UNIT) * PART;
            x.rows = tab.base + (W1 ? tab.up : tab.down)[tk.e] + static_cast<size_t>(grp) * (32 * RB);
            x.s0 = tk.s0;
            x.cnt = tk.cnt;
            x.grp = grp;
        }
        __threadfence_block();
        *const_cast<volatile int*>(&x.rank) = k;
    };
    __syncthreads();
    if (tid == 0) fetch(0);
    uint8_t* st = b.st[warp];
    const uint4 k4 = b.dot0;
    const uint32_t k0[4] = {k4.x, k4.y, k4.z, k4.w};
    [[maybe_unused]] const float inv_clamp = 1.0f / clamp_scale;
    while (true) {
        int q = lane == 0 ? atomicAdd(&b.seq, 1) : 0;
        q = __shfl_sync(0xffffffffu, q, 0);
        const int k = q / PART, rg = q - k * PART;
        const Unit u = unit_at(b.unit, k);
        // after its own unit is known: the units of a block must come in order, the first one past the end stops it
        if (!u.rows) break;
        if (rg == AHEAD && lane == 0) fetch(k + 1);
        const uint8_t* rows = u.rows + static_cast<size_t>(rg) * (32 * RB);
        const int grp = u.grp + rg, ntl = (u.cnt + 7) >> 3;
        float acc[NT][8];
        #pragma unroll
        for (int n = 0; n < NT; ++n)
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[n][j] = 0.f;
        if constexpr (W1) {
            mul32_n<CODE, 3, S1>(ntl, rows, act, act_at<LAT, S1>(u.s0, u.cnt, lane), b.t, st, lane, k0, acc);
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                if (n >= ntl) break;
                const int w = n == ntl - 1 ? u.cnt - 8 * n : 8;
                uint8_t* o = out + static_cast<size_t>(u.s0 + 8 * n) * S2;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float r[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) r[j] = act_fast(acc[n][2 * j + i], clamp_scale, inv_clamp);
                    uint32_t qw;
                    const float d = quant32_pos(r, qw);
                    const int tok = 2 * tig + i;
                    if (tok < w) {
                        ref<uint32_t>(o + grp * 32 * w + tok * 32 + g * 4) = qw;
                        if (g == 0) ref<float>(o + HID * w + grp * 4 * ((w + 1) & ~1) + tok * 4) = d;
                    }
                }
            }
        } else {
            mul32_n<CODE, 16, S2>(ntl, rows, act, act_at<HID, S2>(u.s0, u.cnt, lane), b.t, st, lane, k0, acc);
            #pragma unroll
            for (int n = 0; n < NT; ++n)
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int tok = 8 * n + 2 * tig + i;
                    if (tok < u.cnt)
                        *reinterpret_cast<float4*>(y + static_cast<size_t>(u.s0 + tok) * LAT + grp * 32 + g * 4) = make_float4(acc[n][i], acc[n][2 + i], acc[n][4 + i], acc[n][6 + i]);
                }
        }
        __syncwarp();
    }
}

// one value per thread of the block: sum of those of the threads before
__device__ __forceinline__ int block_scan(int v, int* sh) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int x = v;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int t = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += t;
    }
    if (lane == 31) sh[warp] = x;
    __syncthreads();
    int b = 0;
    for (int w = 0; w < warp; ++w) b += sh[w];
    return b + x - v;
}

// Latents of the pairs, rounded to int8 and laid out for the first matrix
constexpr int LW = 8;
__global__ void __launch_bounds__(LW * 32) k_latents(const int* __restrict__ tok, const float* __restrict__ z, int np, int ne, const int* __restrict__ start, uint8_t* __restrict__ lat) {
    const int lane = threadIdx.x & 31, pos = blockIdx.x * LW + (threadIdx.x >> 5);
    if (pos >= np) return;
    int e = 0;
    for (int to = ne; to - e > 1;) {   // the last expert that starts at pos or before
        const int m = (e + to) / 2;
        if (start[m] <= pos) e = m;
        else to = m;
    }
    const int s = start[e], rel = pos - s, n = rel >> 3, t = rel & 7;
    const int w = min(8, start[e + 1] - s - 8 * n), ww = (w + 1) & ~1;
    const float* zr = z + static_cast<size_t>(tok[pos]) * LAT;
    uint8_t* o = lat + static_cast<size_t>(s + 8 * n) * S1;
    #pragma unroll 1
    for (int r = 0; r < LAT / 128; ++r) {
        const float* x = zr + r * 128 + lane * 4;
        const float v[4] = {x[0], x[1], x[2], x[3]};
        uint32_t qw;
        const float d = quant32(v, qw);
        const int kb = r * 4 + (lane >> 3);
        *reinterpret_cast<uint32_t*>(o + (kb * w + t) * 32 + (lane & 7) * 4) = qw;
        if ((lane & 7) == 0) *reinterpret_cast<float*>(o + LAT * w + (kb * ww + t) * 4) = d;
    }
}

// Work list, 64 tokens per task
__global__ void __launch_bounds__(NEXP) k_tasks(int ne, const int* __restrict__ start, Task* __restrict__ tasks, int* __restrict__ cntr) {
    __shared__ int sh[NEXP / 32];
    const int e = threadIdx.x, s = e < ne ? start[e] : 0, n = e < ne ? start[e + 1] - s : 0;
    const int nt = (n + TOK - 1) / TOK;
    const int at = block_scan(nt, sh);
    for (int i = 0; i < nt; ++i) tasks[at + i] = Task{e, s + i * TOK, min(TOK, n - i * TOK), 0};
    if (e == NEXP - 1) {
        cntr[0] = at + nt;
        cntr[1] = 0;
        cntr[2] = 0;
    }
}

int sm_count() {
    static int n[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    if (!n[dev]) cudaDeviceGetAttribute(&n[dev], cudaDevAttrMultiProcessorCount, dev);
    return n[dev];
}

template <typename... KArgs, typename... Args>
void run(const char* name, void (*kern)(KArgs...), int grid, int block, size_t smem, cudaStream_t st, Args... args) {
    kern<<<grid, block, smem, st>>>(static_cast<KArgs>(args)...);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemochonk experts_read: ") + name + ": " + cudaGetErrorString(e));
}

template <bool W1, int CODE>
void mul(const At& tab, const Task* tasks, int* cnt, const uint8_t* act, uint8_t* out, float* y, float clamp_scale, cudaStream_t st) {
    static bool done[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    if (!done[dev]) cudaFuncSetAttribute(k_mul<W1, CODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, block_bytes<CODE>());
    done[dev] = true;
    run(W1 ? "up" : "down", k_mul<W1, CODE>, sm_count(), NW * 32, block_bytes<CODE>(), st, tab, tasks, cnt, act, clamp_scale, out, y);
}
template <bool W1, typename... Args>
bool mul_type(int type, Args... args) {
    switch (type) {
        case 16: mul<W1, DC_IQ2_XXS>(args...); return true;
        case 17: mul<W1, DC_IQ2_XS>(args...); return true;
        case 18: mul<W1, DC_IQ3_XXS>(args...); return true;
        case 19: mul<W1, DC_IQ1_S>(args...); return true;
        case 21: mul<W1, DC_IQ3_S>(args...); return true;
        case 22: mul<W1, DC_IQ2_S>(args...); return true;
        case 29: mul<W1, DC_IQ1_M>(args...); return true;
        default: return false;
    }
}
bool takes(int type) { return type == 16 || type == 17 || type == 18 || type == 19 || type == 21 || type == 22 || type == 29; }

}  // namespace
}  // namespace ncx::c2

namespace strata::poly::nemochonk {

bool experts_read(const ReadExperts& e, const float* z, float* y, float limit, void* work, size_t bytes, void* stream) {
    using namespace ncx::c2;
    // x / limit is taken as x * (1 / limit): the same for a power of two only
    if (!takes(e.up_type) || !takes(e.down_type) || e.rows < 1 || e.experts < 1 || e.experts > NEXP || ((uintptr_t)e.base & 15) || limit != 16.0f) return false;
    const auto up256 = [](size_t n) { return (n + 255) & ~(size_t)255; };
    const size_t np = (size_t)e.rows, n_act = up256(np * S2), n_lat = up256(np * S1), n_tasks = up256((np / TOK + NEXP) * sizeof(Task));
    uint8_t* at = reinterpret_cast<uint8_t*>(up256((uintptr_t)work));
    if ((size_t)(at - static_cast<uint8_t*>(work)) + n_act + n_lat + n_tasks + 256 > bytes) return false;
    uint8_t *act = at, *lat = act + n_act;
    Task* tasks = reinterpret_cast<Task*>(lat + n_lat);
    int* cnt = reinterpret_cast<int*>(lat + n_lat + n_tasks);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const At tab{static_cast<const uint8_t*>(e.base), e.up, e.down};
    run("latents", k_latents, (e.rows + LW - 1) / LW, LW * 32, 0, st, e.tokens, z, e.rows, e.experts, e.bounds, lat);
    run("tasks", k_tasks, 1, NEXP, 0, st, e.experts, e.bounds, tasks, cnt);
    return mul_type<true>(e.up_type, tab, tasks, cnt, lat, act, static_cast<float*>(nullptr), limit, st) &&
           mul_type<false>(e.down_type, tab, tasks, cnt, act, static_cast<uint8_t*>(nullptr), y, limit, st);
}

}  // namespace strata::poly::nemochonk
#else
#include "nemochonk_experts_read.hpp"
namespace strata::poly::nemochonk {
bool experts_read(const ReadExperts&, const float*, float*, float, void*, size_t, void*) { return false; }
}  // namespace strata::poly::nemochonk
#endif
