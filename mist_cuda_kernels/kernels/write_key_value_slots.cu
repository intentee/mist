#include "pinned_cuda_toolkit.cuh"

#include <cstdint>

#include <cuda_bf16.h>

#include "key_value_slot.cuh"

extern "C" __global__ void write_key_value_slots(
    const __nv_bfloat16* const new_keys,
    const __nv_bfloat16* const new_values,
    const std::uint32_t* const page_table,
    const std::uint32_t page_table_entry_count,
    const std::uint32_t* const token_page_table_offsets,
    const std::uint32_t* const token_positions,
    const std::uint32_t tokens_per_page,
    const std::uint32_t slot_count,
    __nv_bfloat16* const key_slots,
    __nv_bfloat16* const value_slots)
{
    const std::uint32_t key_value_head_count = gridDim.y;
    const std::uint32_t head_dimension = blockDim.x;
    const std::uint64_t slot = mist::key_value_slot(
        page_table,
        page_table_entry_count,
        token_page_table_offsets[blockIdx.x],
        token_positions[blockIdx.x],
        tokens_per_page,
        slot_count);
    const std::uint64_t token_element =
        (static_cast<std::uint64_t>(blockIdx.x) * key_value_head_count + blockIdx.y) * head_dimension +
        threadIdx.x;
    const std::uint64_t slot_element =
        (slot * key_value_head_count + blockIdx.y) * head_dimension + threadIdx.x;

    key_slots[slot_element] = new_keys[token_element];
    value_slots[slot_element] = new_values[token_element];
}
