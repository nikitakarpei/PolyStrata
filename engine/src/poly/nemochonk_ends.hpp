// src/poly/nemochonk_ends.hpp - the ends of a NemoChonk layer for one written token: its norms and its experts' sum.
#pragma once

#include "nemochonk_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly::nemochonk {

constexpr int kEndsEmbd = 3072, kEndsLatent = 768;   ///< the only shape these take

/// hc3_pre_norm() and hc3_write_ffn_norm() for one row: a thread holds its values instead of reading them twice.
void pre_norm1(const float* r, const float* wa, const float* attn_norm, const float* wm, const float* moe_norm, float* xn,
               float* shortcut, void* xq, void* xq_short, float eps, void* stream);
void write_norm1(float* r, const float* mix, const float* w, const float* update, const float* w_ffn_read,
                 const float* ffn_norm, float* xn, void* xq, float eps, void* stream);

/// bell_take() and the first half of decode_moe_combine_latent_hc3(): the experts' sum, normed, as Q8_1.
void take_norm(const float* gpu_out, const int32_t* ids, const float* w, const void* const* slots, int n_used,
               const float* hy, const DecodeBell* bell, const uint32_t* seq, const float* norm_w, void* q8, float eps,
               void* stream);
/// Its second half: the latent's way up and the streams' update, a warp a row.
void up_write(const void* latent_up_q8, const void* q8, float* r, const float* fo, const float* mix, const float* wmix,
              void* stream);

}  // namespace strata::poly::nemochonk
