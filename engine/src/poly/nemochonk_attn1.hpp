// src/poly/nemochonk_attn1.hpp - NemoChonk's attention for one written token, spread over the whole card.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::nemochonk {

/// The projections of one row that read the same input, in one launch: K and V (256 values each) into the Q8_0 cache's
/// row, the indexer's key (128 values, LayerNorm) into its fp16 row, and when iq is not null its query (512) and weights
/// (4).  wk, wv, ik and iq are BF16 [n_out x n_in], ip is F32.
struct Attn1Inputs {
    const void *wk, *wv, *ik, *iq, *ip;
    const float *x, *x_query, *ik_norm, *ik_bias;
    int8_t *k_codes, *v_codes;
    uint16_t *k_scales, *v_scales, *idx_keys;
    float *idx_q, *idx_w;
};
constexpr int kAttn1MaxIn = 4096;
/// work: 640 floats.
void attn1_inputs(const Attn1Inputs& in, int n_in, float eps, float* work, void* stream);

/// idx_score4() for one row: the scores of keys 0 to n.
void attn1_score(const float* q, const float* w, const uint16_t* keys, float* score, int n, float wscale, void* stream);

/// The n_top highest of n scores (the lower place first among equals), as ascending places.  n > n_top.
/// From kAttn1Long scores on in more launches, when work holds 4 n + 7000 floats and n / 1024 more.
constexpr int kAttn1Long = 49152;
void attn1_select(const float* score, int n, int32_t* sel, int n_top, float* work, size_t work_floats, void* stream);

/// attend() for one row of 16 heads x 256 values over a Q8_0 cache with one KV head.  sel null: the places below n_keys.
/// partial: 16 * 32 * 258 floats.
void attn1_look(const float* q, const int8_t* k_codes, const uint16_t* k_scales, const int8_t* v_codes,
                const uint16_t* v_scales, const int32_t* sel, int n_keys, float scale, float* out, float* partial,
                void* stream);

}  // namespace strata::poly::nemochonk
