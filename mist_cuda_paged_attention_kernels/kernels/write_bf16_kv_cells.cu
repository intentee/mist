#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "kernel_arguments.cuh"
#include "kv_cache_element.cuh"
#include "write_kv_cells.cuh"

extern "C" __global__ void write_bf16_kv_cells(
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

    mist::write_kv_cells_of(
        new_keys,
        new_values,
        page_table,
        page_table_entry_count,
        token_page_table_offsets,
        token_positions,
        tokens_per_page,
        kv_page_count,
        elements_per_kv_page,
        key_cells,
        value_cells,
        mist::UnscaledBf16KvCache {});
}
