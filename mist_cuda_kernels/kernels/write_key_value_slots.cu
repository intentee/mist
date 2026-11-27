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
    const std::uint32_t slot_element_count,
    __nv_bfloat16* const key_slots,
    __nv_bfloat16* const value_slots)
{
    const std::uint64_t slot = mist::key_value_slot(
        page_table,
        page_table_entry_count,
        token_page_table_offsets[blockIdx.x],
        token_positions[blockIdx.x],
        tokens_per_page,
        slot_count);
    const std::uint64_t token_offset = static_cast<std::uint64_t>(blockIdx.x) * slot_element_count;
    const std::uint64_t slot_offset = slot * slot_element_count;

    for (std::uint32_t element = threadIdx.x; element < slot_element_count; element += blockDim.x) {
        key_slots[slot_offset + element] = new_keys[token_offset + element];
        value_slots[slot_offset + element] = new_values[token_offset + element];
    }
}
