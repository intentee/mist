#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "kv_cell.cuh"

extern "C" __global__ void write_kv_cells(
    const mist::NewKeys<const __nv_bfloat16> new_keys,
    const mist::NewValues<const __nv_bfloat16> new_values,
    const std::uint32_t* const page_table,
    const mist::PageTableEntryCount page_table_entry_count,
    const mist::TokenPageTableOffsets<const std::uint32_t> token_page_table_offsets,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::TokensPerPage tokens_per_page,
    const mist::KvPageCount kv_page_count,
    const mist::ElementsPerKvPage elements_per_kv_page,
    const mist::KeyCells<__nv_bfloat16> key_cells,
    const mist::ValueCells<__nv_bfloat16> value_cells)
{
    cudaGridDependencySynchronize();

    const std::uint32_t key_value_head_count = gridDim.y;
    const std::uint32_t head_dimension = blockDim.x;
    const std::uint64_t cell_first_element = mist::kv_cell_first_element(
        page_table,
        page_table_entry_count,
        mist::PageTableOffset {token_page_table_offsets.elements[blockIdx.x]},
        token_positions.elements[blockIdx.x],
        tokens_per_page,
        kv_page_count,
        elements_per_kv_page,
        mist::CellElementCount {key_value_head_count * head_dimension});
    const std::uint64_t token_element =
        (((static_cast<std::uint64_t>(blockIdx.x) * key_value_head_count) + blockIdx.y) * head_dimension) +
        threadIdx.x;
    const std::uint64_t cell_element =
        cell_first_element + (static_cast<std::uint64_t>(blockIdx.y) * head_dimension) + threadIdx.x;

    key_cells.elements[cell_element] = new_keys.elements[token_element];
    value_cells.elements[cell_element] = new_values.elements[token_element];
}
