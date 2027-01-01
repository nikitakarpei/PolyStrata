// src/poly/nemochonk_mats.hpp - NemoChonk's matrices of one decode step in one launch, whatever their formats.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::nemochonk {

/// y = W x for `count` matrices of one type and shape.  One matrix: w.  Experts: table[ids[j]] + offset (null: left
/// out), each with the column x + j / x_every * x_stride and the output y + j * y_stride.
struct MatsJob {
    int type, n_in, n_out, count;
    const void* w;
    const void* const* table;
    const int32_t* ids;
    size_t offset;
    const void* x;   ///< q8_1 blocks; for BF16, floats
    size_t x_stride;
    int x_every;
    float* y;
    size_t y_stride;
};
constexpr int kMatsJobs = 8;

bool mats_type(int type);
/// The jobs in one launch, `rows` (1, 2, 4 or 8) rows a warp.  staged: the codebooks are read from shared memory.
/// The bits of iq_mmvq() for the quantized types.  A matrix of few long rows goes first: last, its rows end the launch alone.
void mats(const MatsJob* jobs, int n, int rows, bool staged, void* stream);

/// mats() with less work a weight, for inputs of 768, 3072 and 4096 values; rows[j], a multiple of 4: job j's rows a
/// warp.  zeros: for an x that is mostly 0, to the same bits.  false: not these jobs, nothing is launched.
bool lean(const MatsJob* jobs, int n, const int* rows, bool zeros, void* stream);

/// Readies tabled(): its tables are made and waited for.  false: the card has too little shared memory for it.
bool tabled_ready();
/// mats() with signed codebooks in shared memory, a block of `warps` (16 or 32) warps a processor; the quantized inputs
/// have 768, 1536, 3072 or 4096 values.  The same bits.  false: not these jobs, nothing is launched.
bool tabled(const MatsJob* jobs, int n, int warps, void* stream);
}  // namespace strata::poly::nemochonk
