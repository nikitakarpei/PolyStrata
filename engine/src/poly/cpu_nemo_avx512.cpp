// src/poly/cpu_nemo_avx512.cpp - AVX-512 VNNI+VBMI four-row, one-activation kernels for IQ2_XXS, IQ2_XS and IQ2_S.
//
// The three codebooks hold only the levels 8, 25 and 43, so an entry of eight weights fits in 16 bits as 2-bit codes.
// All 32 lookups of a 256-weight block are then word permutes on tables held in registers, and signs are applied as
// 64-bit masks. The integer sums are those of the AVX2 kernels and are folded to eight lanes before the float step, so
// each output has the bits of cpu_nemo_dot_x4_avx2 (poly_cpu_nemo_test).
//
// Called only after cpu_iq8_has_avx512vnni(). No static constructors: the code tables are built on first use.

#if !defined(__AVX512F__) || !defined(__AVX512DQ__) || !defined(__AVX512BW__) || !defined(__AVX512VL__)
#error "cpu_nemo_avx512.cpp needs AVX-512 F, DQ, BW and VL"
#endif

#include "cpu_nemo_avx2.hpp"

#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "strata/quant/strata-quant-common.h"

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly::detail {
namespace {

struct CodeTables {
    alignas(64) uint16_t xxs[256];
    alignas(64) uint16_t xs[512];
    alignas(64) uint16_t s[1024];

    static void fill(const uint64_t* grid, uint16_t* out, int n) noexcept {
        for (int i = 0; i < n; ++i) {
            uint32_t code = 0;
            for (int j = 0; j < 8; ++j) {
                const uint32_t level = static_cast<uint32_t>((grid[i] >> (8 * j)) & 255u);
                code |= (level == 8u ? 0u : level == 25u ? 1u : 2u) << (2 * j);
            }
            out[i] = static_cast<uint16_t>(code);
        }
    }

    CodeTables() noexcept {
        fill(iq2xxs_grid, xxs, 256);
        fill(iq2xs_grid, xs, 512);
        fill(iq2s_grid, s, 1024);
    }
};

const CodeTables& code_tables() noexcept {
    static const CodeTables t;
    return t;
}

// _mm512_shuffle_epi8 indices that put scale k (a byte) into the 16-bit words of 128-bit lane k, for lanes 4q..4q+3.
struct ScaleShuffles {
    alignas(64) uint8_t v[4][64];
    constexpr ScaleShuffles() : v() {
        for (int q = 0; q < 4; ++q)
            for (int i = 0; i < 64; ++i) v[q][i] = (i & 1) ? 0x80 : static_cast<uint8_t>(4 * q + i / 16);
    }
};
constexpr ScaleShuffles kScaleShuffles{};

// _mm512_permutexvar_epi16 indices that put code 8q+i into the low word of 64-bit lane i.
struct CodeSpread {
    alignas(64) uint16_t v[4][32];
    constexpr CodeSpread() : v() {
        for (int q = 0; q < 4; ++q)
            for (int i = 0; i < 32; ++i) v[q][i] = (i & 3) ? 0 : static_cast<uint16_t>(8 * q + i / 4);
    }
};
constexpr CodeSpread kCodeSpread{};

// The four codebook bytes of each 8-byte IQ2_XXS group, one to a 16-bit word.
struct XxsBytes {
    alignas(64) uint8_t v[64];
    constexpr XxsBytes() : v() {
        for (int i = 0; i < 32; ++i) v[2 * i] = static_cast<uint8_t>(8 * (i / 4) + i % 4);
    }
};
constexpr XxsBytes kXxsBytes{};

inline uint64_t load_u64(const uint8_t* p) noexcept {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

inline float load_half(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(v))));
}

inline float sum8(__m256 v) noexcept {   // hsum8() of cpu_nemo_avx2.inc: the order of the additions is part of the result
    __m128 s = _mm256_extractf128_ps(v, 1);
    s = _mm_add_ps(s, _mm256_castps256_ps128(v));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}

inline __m512i table64(const uint16_t* t, __m512i ix) noexcept {
    return _mm512_permutex2var_epi16(_mm512_load_si512(t), ix, _mm512_load_si512(t + 32));
}

inline __m512i table256(const uint16_t* t, __m512i ix, __mmask32 bit6, __mmask32 bit7) noexcept {
    const __m512i lo = _mm512_mask_blend_epi16(bit6, table64(t, ix), table64(t + 64, ix));
    const __m512i hi = _mm512_mask_blend_epi16(bit6, table64(t + 128, ix), table64(t + 192, ix));
    return _mm512_mask_blend_epi16(bit7, lo, hi);
}

inline __mmask32 has_bit(__m512i v, int bit) noexcept {
    return _mm512_test_epi16_mask(v, _mm512_set1_epi16(static_cast<short>(1 << bit)));
}

// Seven sign bits a byte; the eighth makes their count even.
inline __m256i even_signs(__m256i x) noexcept {
    const char o = static_cast<char>(0x80);
    const __m256i odd = _mm256_setr_epi8(0, o, o, 0, o, 0, 0, o, o, 0, 0, o, 0, o, o, 0,
                                         0, o, o, 0, o, 0, 0, o, o, 0, 0, o, 0, o, o, 0);
    const __m256i m = _mm256_set1_epi8(15);
    const __m256i lo = _mm256_shuffle_epi8(odd, _mm256_and_si256(x, m));
    const __m256i hi = _mm256_shuffle_epi8(odd, _mm256_and_si256(_mm256_srli_epi16(x, 4), m));
    return _mm256_or_si256(x, _mm256_xor_si256(lo, hi));
}

// 2s+1 for the sixteen 4-bit scales of a block, a byte each.
inline __m128i scales16(const uint8_t* p) noexcept {
    const __m128i b = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m128i m = _mm_set1_epi8(15);
    const __m128i s = _mm_unpacklo_epi8(_mm_and_si128(b, m), _mm_and_si128(_mm_srli_epi16(b, 4), m));
    return _mm_add_epi8(_mm_add_epi8(s, s), _mm_set1_epi8(1));
}

// Adds weights 64q..64q+63 times their activations to acc.
inline __m512i add_quarter(__m512i acc, __m512i codes, int q, __m512i act, uint64_t negative, __m128i scales) noexcept {
    const __m512i word = _mm512_permutexvar_epi16(_mm512_load_si512(kCodeSpread.v[q]), codes);
    const __m512i bits = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x0e0c0a0806040200ll), word);
    const __m512i level = _mm512_shuffle_epi8(_mm512_set1_epi32(0x002b1908), _mm512_and_si512(bits, _mm512_set1_epi8(3)));
    const __m512i x = _mm512_mask_sub_epi8(act, static_cast<__mmask64>(negative), _mm512_setzero_si512(), act);
    const __m512i scale = _mm512_shuffle_epi8(_mm512_broadcast_i32x4(scales), _mm512_load_si512(kScaleShuffles.v[q]));
    return _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(level, x), scale);
}

template <int TYPE>
constexpr size_t kBlockBytes = TYPE == 16 ? 66 : TYPE == 17 ? 74 : 82;

template <int TYPE>
inline __m512i block_sum(const CodeTables& t, const uint8_t* b, const __m512i* act) noexcept {
    __m512i codes;
    __m128i scales;
    alignas(32) uint64_t neg[4];
    if constexpr (TYPE == 22) {   // IQ2_S: 32 low index bytes, 32 sign bytes, 2 high index bits an entry, scales
        const __m512i ix = _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 2)));
        const uint64_t high = load_u64(b + 66);
        const __mmask32 b6 = has_bit(ix, 6), b7 = has_bit(ix, 7);
        const __mmask32 b8 = static_cast<__mmask32>(_pext_u64(high, 0x5555555555555555ull));
        const __mmask32 b9 = static_cast<__mmask32>(_pext_u64(high, 0xaaaaaaaaaaaaaaaaull));
        const __m512i lo = _mm512_mask_blend_epi16(b8, table256(t.s, ix, b6, b7), table256(t.s + 256, ix, b6, b7));
        const __m512i hi = _mm512_mask_blend_epi16(b8, table256(t.s + 512, ix, b6, b7), table256(t.s + 768, ix, b6, b7));
        codes = _mm512_mask_blend_epi16(b9, lo, hi);
        scales = scales16(b + 74);
        std::memcpy(neg, b + 34, 32);
    } else if constexpr (TYPE == 17) {   // IQ2_XS: a 16-bit word an entry: 9 index bits, 7 sign bits
        const __m512i v = _mm512_loadu_si512(b + 2);
        const __mmask32 b6 = has_bit(v, 6), b7 = has_bit(v, 7);
        codes = _mm512_mask_blend_epi16(has_bit(v, 8), table256(t.xs, v, b6, b7), table256(t.xs + 256, v, b6, b7));
        scales = scales16(b + 66);
        _mm256_store_si256(reinterpret_cast<__m256i*>(neg), even_signs(_mm512_cvtepi16_epi8(_mm512_srli_epi16(v, 9))));
    } else {   // IQ2_XXS: 8 bytes a group: 4 index bytes, 4 x 7 sign bits, a 4-bit scale
        const __m512i v = _mm512_loadu_si512(b + 2);
        const __m512i ix = _mm512_maskz_permutexvar_epi8(0x5555555555555555ull, _mm512_load_si512(kXxsBytes.v), v);
        codes = table256(t.xxs, ix, has_bit(ix, 6), has_bit(ix, 7));
        const __m512i sign = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x352e2720ll), v);
        _mm256_store_si256(reinterpret_cast<__m256i*>(neg),
                           even_signs(_mm256_and_si256(_mm512_cvtepi64_epi32(sign), _mm256_set1_epi8(127))));
        const __m128i s8 = _mm512_cvtepi64_epi8(_mm512_srli_epi64(v, 60));
        const __m128i s = _mm_unpacklo_epi8(s8, s8);
        scales = _mm_add_epi8(_mm_add_epi8(s, s), _mm_set1_epi8(1));
    }
    __m512i acc = _mm512_setzero_si512();
    acc = add_quarter(acc, codes, 0, act[0], neg[0], scales);
    acc = add_quarter(acc, codes, 1, act[1], neg[1], scales);
    acc = add_quarter(acc, codes, 2, act[2], neg[2], scales);
    return add_quarter(acc, codes, 3, act[3], neg[3], scales);
}

template <int TYPE>
void dot_x4(int n, float* out, const uint8_t* w, size_t row_bytes, const block_q8_K* y,
            const ActSparseMask* mask) noexcept {
    const CodeTables& t = code_tables();
    const bool sparse = mask != nullptr && mask->valid;
    const int n_iter = sparse ? mask->nb_nz : n / QK_K;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int bi = 0; bi < n_iter; ++bi) {
        const int i = sparse ? static_cast<int>(mask->nz_blk[bi]) : bi;
        __m512i act[4];
        for (int q = 0; q < 4; ++q) act[q] = _mm512_loadu_si512(y[i].qs + 64 * q);
        for (int r = 0; r < 4; ++r) {
            const uint8_t* b = w + static_cast<size_t>(r) * row_bytes + static_cast<size_t>(i) * kBlockBytes<TYPE>;
            _mm_prefetch(reinterpret_cast<const char*>(b + 2 * kBlockBytes<TYPE>), _MM_HINT_T0);
            const __m512i s = block_sum<TYPE>(t, b, act);
            const __m256i s8 = _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64(s, 1));
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(load_half(b) * y[i].d), _mm256_cvtepi32_ps(s8), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = 0.125f * sum8(acc[r]);
}

}  // namespace

bool cpu_nemo_dot_x4_avx512(int type, int n, float* out4, const void* w_base, size_t row_bytes, const void* act,
                            const ActSparseMask* mask) noexcept {
    const auto* w = static_cast<const uint8_t*>(w_base);
    const auto* y = static_cast<const block_q8_K*>(act);
    switch (type) {
        case 16: dot_x4<16>(n, out4, w, row_bytes, y, mask); return true;
        case 17: dot_x4<17>(n, out4, w, row_bytes, y, mask); return true;
        case 22: dot_x4<22>(n, out4, w, row_bytes, y, mask); return true;
        default: return false;
    }
}

}  // namespace strata::poly::detail
