#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"

extern "C" __global__ void gather_f32_embedding_rows(
    const float* const embedding_rows,
    const mist::EmbeddingRowCount embedding_row_count,
    const mist::ColumnCount column_count,
    const std::uint32_t* const token_ids,
    __nv_bfloat16* const gathered_rows)
{
    cudaGridDependencySynchronize();

    const std::uint32_t token_id = token_ids[blockIdx.x];

    if (token_id >= embedding_row_count.value) {
        __trap();
    }

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        gathered_rows[(static_cast<std::uint64_t>(blockIdx.x) * column_count.value) + column] =
            __float2bfloat16_rn(embedding_rows[(static_cast<std::uint64_t>(token_id) * column_count.value) + column]);
    }
}
