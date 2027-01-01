// src/poly/nemochonk_mats_read.hpp - NemoChonk's matrices for the rows of a prompt: a slice is unpacked, then all rows use it.
#pragma once

#include <cstddef>

namespace strata::poly::nemochonk {

struct ReadMat {
    int type;        ///< GGML type: Q8_0, Q4_K, Q5_K, IQ1_S to IQ4_XS or BF16
    const void* w;
    int n_out;
    float* y;        ///< [rows][n_out]
};
/// Up to six matrices of one input x [rows][n_in].  fp16: weights and x in 16 bits, closer to the exact sums; else in int8, as the
/// other kernels have it, but for the formats with a scale per 16 weights.  work: free memory on the card, nothing in it stays.
/// slice: tiles of 64 rows unpacked at once, 0 for the routine's own choice.  False when it did nothing.
bool mats_read(const ReadMat* mats, int n, int n_in, const float* x, int rows, bool fp16, void* work, size_t bytes, int slice, void* stream);

}  // namespace strata::poly::nemochonk
