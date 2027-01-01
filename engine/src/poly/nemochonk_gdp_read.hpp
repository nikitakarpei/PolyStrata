// src/poly/nemochonk_gdp_read.hpp - a NemoChonk mixer's conv, recurrence and gated norm for a prompt, in one launch.
#pragma once

namespace strata::poly::nemochonk {

/// gdp_conv3_silu_rows(), l2_norm_qk_decode(), gdp_recurrence() and gdp_gate_norm() for 16 rows or more, 16 at a time.
/// Inputs are rounded to BF16, so the bits are not theirs.  Layouts are theirs.
struct GdpRead {
    const float *q, *k, *v, *gate, *alpha, *beta;   ///< the projections
    float *q_state, *k_state, *v_state;             ///< a channel's last three inputs, oldest first
    const float *q_w, *k_w, *v_w;
    const float *dt, *a, *norm_w;
    float* state;
    float* out;
    int rows, heads, dim, v_dim;
    float eps;
};
/// False when it did nothing: not this shape, or a card without the shared memory it needs.
bool gdp_read(const GdpRead& g, void* stream);

}  // namespace strata::poly::nemochonk
