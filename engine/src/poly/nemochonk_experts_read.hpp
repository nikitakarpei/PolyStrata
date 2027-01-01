// src/poly/nemochonk_experts_read.hpp - NemoChonk's experts for the rows of a prompt: up, squared ReLU and down.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::nemochonk {

/// The formats are GGML's, IQ1_S to IQ3_S.  All pointers are to the card's memory; base and the offsets are multiples of 16.
struct ReadExperts {
    int up_type, down_type;
    const void* base;
    const int64_t* up;       ///< bytes from base to an expert's matrix
    const int64_t* down;
    const int32_t* bounds;   ///< [experts + 1] rows of each expert
    const int32_t* tokens;   ///< [rows] the row of z of each
    int rows, experts;
};
/// y [rows][768] of the latents z [token][768].  work: 6,144 bytes a row and 17 KB more, nothing in it stays.
/// False when it did nothing.
bool experts_read(const ReadExperts& e, const float* z, float* y, float limit, void* work, size_t bytes, void* stream);

}  // namespace strata::poly::nemochonk
