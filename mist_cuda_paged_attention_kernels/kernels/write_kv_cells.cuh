#ifndef MIST_WRITE_KV_CELLS_CUH
#define MIST_WRITE_KV_CELLS_CUH

#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "kv_cache_element.cuh"
#include "kv_cell.cuh"

namespace mist {

template <typename KvCache>
__device__ inline void write_kv_cells_of(
    const NewKeys<const __nv_bfloat16> new_keys,
    const NewValues<const __nv_bfloat16> new_values,
    const std::uint32_t* const page_table,
    const PageTableEntryCount page_table_entry_count,
    const TokenPageTableOffsets<const std::uint32_t> token_page_table_offsets,
    const TokenPositions<const std::uint32_t> token_positions,
    const TokensPerPage tokens_per_page,
    const KvPageCount kv_page_count,
    const ElementsPerKvPage elements_per_kv_page,
    const KeyCells<typename KvCache::Element> key_cells,
    const ValueCells<typename KvCache::Element> value_cells,
    const KvCache cache)
{
    const std::uint32_t key_value_head_count = gridDim.y;
    const std::uint32_t head_dimension = blockDim.x;
    const std::uint64_t cell_first_element = kv_cell_first_element(
        page_table,
        page_table_entry_count,
        PageTableOffset {token_page_table_offsets.elements[blockIdx.x]},
        token_positions.elements[blockIdx.x],
        tokens_per_page,
        kv_page_count,
        elements_per_kv_page,
        CellElementCount {key_value_head_count * head_dimension});
    const std::uint64_t token_element =
        (((static_cast<std::uint64_t>(blockIdx.x) * key_value_head_count) + blockIdx.y) * head_dimension) +
        threadIdx.x;
    const std::uint64_t cell_element =
        cell_first_element + (static_cast<std::uint64_t>(blockIdx.y) * head_dimension) + threadIdx.x;

    key_cells.elements[cell_element] = encoded_key(cache, new_keys.elements[token_element]);
    value_cells.elements[cell_element] = encoded_value(cache, new_values.elements[token_element]);
}

}

#endif
