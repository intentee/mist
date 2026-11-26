#include <cstdint>

#include <cuda_bf16.h>

extern "C" __global__ void write_key_value_slots(
    const __nv_bfloat16* const new_keys,
    const __nv_bfloat16* const new_values,
    const std::uint32_t* const token_slots,
    const std::uint32_t slot_count,
    const std::uint32_t slot_element_count,
    __nv_bfloat16* const key_slots,
    __nv_bfloat16* const value_slots)
{
    const std::uint32_t slot = token_slots[blockIdx.x];

    if (slot >= slot_count) {
        __trap();
    }

    const std::uint64_t token_offset = static_cast<std::uint64_t>(blockIdx.x) * slot_element_count;
    const std::uint64_t slot_offset = static_cast<std::uint64_t>(slot) * slot_element_count;

    for (std::uint32_t element = threadIdx.x; element < slot_element_count; element += blockDim.x) {
        key_slots[slot_offset + element] = new_keys[token_offset + element];
        value_slots[slot_offset + element] = new_values[token_offset + element];
    }
}
