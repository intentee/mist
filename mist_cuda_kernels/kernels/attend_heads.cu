#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "kv_cell.cuh"
#include "reductions.cuh"

extern "C" __global__ void attend_heads(
    const mist::Queries<const __nv_bfloat16> queries,
    const mist::KeyCells<const __nv_bfloat16> key_cells,
    const mist::ValueCells<const __nv_bfloat16> value_cells,
    const std::uint32_t* const page_table,
    const mist::PageTableEntryCount page_table_entry_count,
    const mist::TokenPageTableOffsets<const std::uint32_t> token_page_table_offsets,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::TokensPerPage tokens_per_page,
    const mist::CellCount cell_count,
    const mist::KeyValueHeadCount key_value_head_count,
    const mist::AttentionScale scale,
    __nv_bfloat16* const output)
{
    __shared__ mist::BlockSumScratch<double> warp_sums;

    const std::uint32_t query_head_count = gridDim.y;
    const std::uint32_t head_dimension = blockDim.x;
    const std::uint32_t key_value_head =
        blockIdx.y / (query_head_count / key_value_head_count.value);
    const std::uint64_t query_element =
        (((static_cast<std::uint64_t>(blockIdx.x) * query_head_count) + blockIdx.y) * head_dimension) +
        threadIdx.x;
    const auto query = static_cast<double>(__bfloat162float(queries.elements[query_element]));
    const std::uint32_t position = token_positions.elements[blockIdx.x];
    const std::uint32_t page_table_offset = token_page_table_offsets.elements[blockIdx.x];
    double running_maximum = 0.0;
    double weight_sum = 0.0;
    double accumulated = 0.0;

    for (std::uint32_t key_position = 0; key_position <= position; ++key_position) {
        const std::uint64_t cell = mist::kv_cell(
            page_table,
            page_table_entry_count,
            mist::PageTableOffset {page_table_offset},
            key_position,
            tokens_per_page,
            cell_count);
        const std::uint64_t key_value_element =
            (((cell * key_value_head_count.value) + key_value_head) * head_dimension) + threadIdx.x;
        const double score = __dmul_rn(
            mist::block_sum(
                __dmul_rn(query, static_cast<double>(__bfloat162float(key_cells.elements[key_value_element]))),
                warp_sums),
            scale.value);
        const auto value = static_cast<double>(__bfloat162float(value_cells.elements[key_value_element]));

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
