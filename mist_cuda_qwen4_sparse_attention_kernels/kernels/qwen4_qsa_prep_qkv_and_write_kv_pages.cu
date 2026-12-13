#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "inverse_root_mean_square.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_qsa_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

extern "C" __global__ void qwen4_qsa_prep_qkv_and_write_kv_pages(
    const mist::QsaQueryGateRows<const __nv_bfloat16> q_gate_rows,
    const mist::QsaRawKeys<const __nv_bfloat16> raw_keys,
    const mist::QsaRawValues<const __nv_bfloat16> raw_values,
    const mist::QueryNormScale<const __nv_bfloat16> q_norm_weight,
    const mist::KeyNormScale<const __nv_bfloat16> k_norm_weight,
    const mist::RotaryInverseFrequencies<const float> rotary_inv_freq,
    const mist::QsaPageTables<const std::uint32_t> page_tables,
    const mist::TokenPageTableOffsets<const std::uint32_t> token_page_table_offsets,
    const mist::TokenPositions<const std::uint32_t> token_positions,
    const mist::Epsilon epsilon,
    const mist::QueryHeadCount query_head_count,
    const mist::KeyValueHeadCount kv_head_count,
    const mist::QsaHeadDim head_dim,
    const mist::QsaRotaryDim rotary_dim,
    const mist::TokensPerPage tokens_per_page,
    const mist::QsaPageStrideElements kv_page_stride_elements,
    const mist::TokenCount token_count,
    const mist::QsaPreparedQueries<__nv_bfloat16> prepared_queries,
    const mist::QsaGateOutput<__nv_bfloat16> gate_output,
    const mist::QsaKeyPages<__nv_bfloat16> key_pages,
    const mist::QsaValuePages<__nv_bfloat16> value_pages,
    const mist::QsaKvPositionOffset kv_position_offset,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ mist::BlockReductionScratch<float> warp_sums;
    __shared__ float head_values[mist::qsa_max_head_dim];

    if (head_dim.value == 0U || head_dim.value > mist::qsa_max_head_dim ||
        rotary_dim.value > head_dim.value || tokens_per_page.value == 0U) {
        return;
    }

    const std::uint32_t heads_per_token = query_head_count.value + kv_head_count.value;
    const std::uint64_t total_blocks = static_cast<std::uint64_t>(token_count.value) * heads_per_token;
    const std::uint64_t linear_block = blockIdx.x;

    if (linear_block >= total_blocks) {
        return;
    }

    const std::uint64_t token = linear_block / heads_per_token;
    const auto local_head = static_cast<std::uint32_t>(linear_block % heads_per_token);
    const std::uint32_t col = threadIdx.x;
    const std::uint32_t position = token_positions.elements[token];

    if (local_head < query_head_count.value) {
        const std::uint64_t q_gate_head_stride = static_cast<std::uint64_t>(head_dim.value) * 2U;
        const std::uint64_t q_gate_base =
            ((token * query_head_count.value) + local_head) * q_gate_head_stride;
        const std::uint64_t out_base =
            ((token * query_head_count.value) + local_head) * head_dim.value;

        float sum_of_squares = 0.0F;
        if (col < head_dim.value) {
            const float q_value = mist::widened(q_gate_rows.elements[q_gate_base + col]);
            head_values[col] = q_value;
            sum_of_squares = __fmul_rn(q_value, q_value);
            gate_output.elements[out_base + col] = q_gate_rows.elements[q_gate_base + head_dim.value + col];
        }

        const float inverse_rms = mist::inverse_root_mean_square(
            mist::block_sum(sum_of_squares, warp_sums), head_dim.value, epsilon.value);

        if (col < head_dim.value) {
            const float weight =
                __fadd_rn(mist::qsa_unit_weight_offset, mist::widened(q_norm_weight.elements[col]));
            head_values[col] =
                mist::widened(__float2bfloat16_rn(__fmul_rn(__fmul_rn(head_values[col], inverse_rms), weight)));
        }
        __syncthreads();

        mist::apply_partial_rope_in_shared(
            head_values,
            rotary_inv_freq.elements,
            mist::PartialRopePosition {position, rotary_dim.value, col});
        __syncthreads();

        if (col < head_dim.value) {
            prepared_queries.elements[out_base + col] = __float2bfloat16_rn(head_values[col]);
        }
        return;
    }

    const std::uint32_t kv_head = local_head - query_head_count.value;
    const std::uint64_t kv_input_base = ((token * kv_head_count.value) + kv_head) * head_dim.value;
    float sum_of_squares = 0.0F;

    if (col < head_dim.value) {
        const float k_value = mist::widened(raw_keys.elements[kv_input_base + col]);
        head_values[col] = k_value;
        sum_of_squares = __fmul_rn(k_value, k_value);
    }

    const float inverse_rms = mist::inverse_root_mean_square(
        mist::block_sum(sum_of_squares, warp_sums), head_dim.value, epsilon.value);

    if (col < head_dim.value) {
        const float weight =
            __fadd_rn(mist::qsa_unit_weight_offset, mist::widened(k_norm_weight.elements[col]));
        head_values[col] =
            mist::widened(__float2bfloat16_rn(__fmul_rn(__fmul_rn(head_values[col], inverse_rms), weight)));
    }
    __syncthreads();

    mist::apply_partial_rope_in_shared(
        head_values,
        rotary_inv_freq.elements,
        mist::PartialRopePosition {position, rotary_dim.value, col});
    __syncthreads();

    if (col < head_dim.value) {
        const std::uint32_t kv_position = position + kv_position_offset.value;
        const std::uint32_t page_table_offset = token_page_table_offsets.elements[token];
        const std::uint32_t physical_page =
            page_tables.elements[page_table_offset + (kv_position / tokens_per_page.value)];
        const std::uint32_t slot_in_page = kv_position % tokens_per_page.value;
        const std::uint64_t page_cell_base =
            (static_cast<std::uint64_t>(physical_page) * kv_page_stride_elements.value) +
            (((static_cast<std::uint64_t>(kv_head) * tokens_per_page.value) + slot_in_page) * head_dim.value);

        key_pages.elements[page_cell_base + col] = __float2bfloat16_rn(head_values[col]);
        value_pages.elements[page_cell_base + col] = raw_values.elements[kv_input_base + col];
    }
}
