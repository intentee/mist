#include <cstdint>

#include <cuda_bf16.h>

#include "reductions.cuh"

extern "C" __global__ void attend_heads(
    const __nv_bfloat16* const queries,
    const __nv_bfloat16* const key_slots,
    const __nv_bfloat16* const value_slots,
    const std::uint32_t* const page_table,
    const std::uint32_t page_table_entry_count,
    const std::uint32_t* const token_page_table_offsets,
    const std::uint32_t* const token_positions,
    const std::uint32_t tokens_per_page,
    const std::uint32_t slot_count,
    const std::uint32_t key_value_head_count,
    const double scale,
    __nv_bfloat16* const output)
{
    __shared__ double warp_sums[mist::threads_per_warp + 1];

    const std::uint32_t query_head_count = gridDim.y;
    const std::uint32_t head_dimension = blockDim.x;
    const std::uint32_t key_value_head =
        blockIdx.y / (query_head_count / key_value_head_count);
    const std::uint64_t query_element =
        (static_cast<std::uint64_t>(blockIdx.x) * query_head_count + blockIdx.y) * head_dimension +
        threadIdx.x;
    const double query = static_cast<double>(__bfloat162float(queries[query_element]));
    const std::uint32_t position = token_positions[blockIdx.x];
    const std::uint32_t page_table_offset = token_page_table_offsets[blockIdx.x];
    double running_maximum = 0.0;
    double weight_sum = 0.0;
    double accumulated = 0.0;

    for (std::uint32_t key_position = 0; key_position <= position; ++key_position) {
        const std::uint64_t page_table_entry =
            static_cast<std::uint64_t>(page_table_offset) + key_position / tokens_per_page;

        if (page_table_entry >= page_table_entry_count) {
            __trap();
        }

        const std::uint64_t slot =
            static_cast<std::uint64_t>(page_table[page_table_entry]) * tokens_per_page +
            key_position % tokens_per_page;

        if (slot >= slot_count) {
            __trap();
        }

        const std::uint64_t key_value_element =
            (slot * key_value_head_count + key_value_head) * head_dimension + threadIdx.x;
        const double score = __dmul_rn(
            mist::block_sum(
                __dmul_rn(query, static_cast<double>(__bfloat162float(key_slots[key_value_element]))),
                warp_sums),
            scale);
        const double value = static_cast<double>(__bfloat162float(value_slots[key_value_element]));

        if (key_position == 0) {
            running_maximum = score;
            weight_sum = 1.0;
            accumulated = value;
        } else {
            const double new_maximum = fmax(running_maximum, score);
            const double correction = exp(__dsub_rn(running_maximum, new_maximum));
            const double weight = exp(__dsub_rn(score, new_maximum));

            weight_sum = __dadd_rn(__dmul_rn(weight_sum, correction), weight);
            accumulated = __dadd_rn(__dmul_rn(accumulated, correction), __dmul_rn(weight, value));
            running_maximum = new_maximum;
        }
    }

    output[query_element] = __double2bfloat16(__ddiv_rn(accumulated, weight_sum));
}
