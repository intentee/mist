#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

#include <cuda_bf16.h>

extern "C" __global__ void gather_f32_embedding_rows(
    const float* const embedding_rows,
    const std::uint32_t embedding_row_count,
    const std::uint32_t column_count,
    const std::uint32_t* const token_ids,
    __nv_bfloat16* const gathered_rows)
{
    const std::uint32_t token_id = token_ids[blockIdx.x];

    if (token_id >= embedding_row_count) {
        __trap();
    }

    for (std::uint32_t column = threadIdx.x; column < column_count; column += blockDim.x) {
        gathered_rows[static_cast<std::uint64_t>(blockIdx.x) * column_count + column] =
            __float2bfloat16_rn(embedding_rows[static_cast<std::uint64_t>(token_id) * column_count + column]);
    }
}
