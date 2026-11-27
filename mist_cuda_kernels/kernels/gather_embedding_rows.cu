#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

extern "C" __global__ void gather_embedding_rows(
    const std::uint16_t* const embedding_rows,
    const std::uint32_t embedding_row_count,
    const std::uint32_t column_count,
    const std::uint32_t* const token_ids,
    std::uint16_t* const gathered_rows)
{
    const std::uint32_t token_id = token_ids[blockIdx.x];

    if (token_id >= embedding_row_count) {
        __trap();
    }

    for (std::uint32_t column = threadIdx.x; column < column_count; column += blockDim.x) {
        gathered_rows[static_cast<std::uint64_t>(blockIdx.x) * column_count + column] =
            embedding_rows[static_cast<std::uint64_t>(token_id) * column_count + column];
    }
}
