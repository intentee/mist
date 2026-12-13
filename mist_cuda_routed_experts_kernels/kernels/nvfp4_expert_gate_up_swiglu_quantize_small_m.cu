#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>
#include <cuda_fp8.h>

#include "activations.cuh"
#include "kernel_arguments.cuh"
#include "lesser.cuh"
#include "mma_projection_tile.cuh"
#include "nvfp4.cuh"
#include "nvfp4_block_quantization.cuh"
#include "nvfp4_expert_mma_projection_tile.cuh"
#include "nvfp4_mma_projection_tile.cuh"
#include "reductions.cuh"

namespace {

constexpr std::uint32_t small_m_split_k_warps = mist::mma_chain_segment_count;
constexpr std::uint32_t small_m_threads = small_m_split_k_warps * mist::threads_per_warp;
constexpr std::uint32_t small_m_rows = mist::mma_activation_rows_per_fragment;
constexpr std::uint32_t small_m_cols = mist::mma_output_columns_per_warp;

struct FusedGateUpStaging {
    float gate_sums[small_m_split_k_warps][small_m_rows][small_m_cols];
    float up_sums[small_m_split_k_warps][small_m_rows][small_m_cols];
};

struct GateUpWeightOffsets {
    std::uint64_t gate_first_row;
    std::uint64_t up_first_row;
};

struct GateUpAccumulators {
    float gate[mist::mma_fragment_accumulators_per_lane];
    float up[mist::mma_fragment_accumulators_per_lane];
};

struct GateUpScales {
    float gate;
    float up;
};

__device__ inline mist::Nvfp4WeightLaneRows nvfp4_expert_weight_lane_rows_at(
    const mist::PackedWeightRows<const std::uint8_t> packed_weight_rows,
    const mist::BlockScaleRows<const std::uint8_t> weight_block_scale_rows,
    const mist::InputColumnCount input_column_count,
    const std::uint64_t first_weight_row)
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t quad = lane / mist::mma_lanes_per_quad;
    const std::uint64_t packed_row_bytes = input_column_count.value / mist::nvfp4_elements_per_packed_byte;
    const std::uint64_t block_scale_row_bytes = input_column_count.value / mist::nvfp4_elements_per_block;
    const std::uint32_t scale_col = mist::lane_scale_factor_output_column_in_tile();

    return mist::Nvfp4WeightLaneRows {
        packed_weight_rows.elements + ((first_weight_row + quad) * packed_row_bytes),
        packed_weight_rows.elements + ((first_weight_row + quad + mist::mma_quads_per_warp) * packed_row_bytes),
        weight_block_scale_rows.elements + ((first_weight_row + scale_col) * block_scale_row_bytes),
    };
}

__device__ inline void store_warp_gate_up_accumulators(
    FusedGateUpStaging& staging,
    const std::uint32_t warp,
    const GateUpAccumulators& acc)
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    const std::uint32_t quad = lane / mist::mma_lanes_per_quad;
    const std::uint32_t row0 = (lane % mist::mma_lanes_per_quad) * 2U;

    staging.gate_sums[warp][row0][quad] = acc.gate[0];
    staging.gate_sums[warp][row0 + 1U][quad] = acc.gate[1];
    staging.gate_sums[warp][row0][quad + mist::mma_quads_per_warp] = acc.gate[2];
    staging.gate_sums[warp][row0 + 1U][quad + mist::mma_quads_per_warp] = acc.gate[3];

    staging.up_sums[warp][row0][quad] = acc.up[0];
    staging.up_sums[warp][row0 + 1U][quad] = acc.up[1];
    staging.up_sums[warp][row0][quad + mist::mma_quads_per_warp] = acc.up[2];
    staging.up_sums[warp][row0 + 1U][quad + mist::mma_quads_per_warp] = acc.up[3];
}

__device__ inline void reduce_swiglu_and_quantize_row(
    const FusedGateUpStaging& staging,
    const std::uint32_t row_in_subtile,
    const mist::MmaChainSegmentation segments,
    const GateUpScales scales,
    const mist::Nvfp4InputGlobalScale input_global_scale,
    std::uint8_t* const packed_dst,
    __nv_fp8_e4m3& scale_dst)
{
    mist::Nvfp4BlockInputs swiglu_values;

#pragma unroll
    for (std::uint32_t col = 0U; col < small_m_cols; ++col) {
        float gate_sum = 0.0F;
        float up_sum = 0.0F;
#pragma unroll
        for (std::uint32_t warp = 0U; warp < small_m_split_k_warps; ++warp) {
            if (mist::chain_segment_is_nonempty(segments, warp)) {
                gate_sum = __fadd_rn(gate_sum, staging.gate_sums[warp][row_in_subtile][col]);
                up_sum = __fadd_rn(up_sum, staging.up_sums[warp][row_in_subtile][col]);
            }
        }
        const __nv_bfloat16 gate_bf16 = __float2bfloat16_rn(__fmul_rn(scales.gate, gate_sum));
        const __nv_bfloat16 up_bf16 = __float2bfloat16_rn(__fmul_rn(scales.up, up_sum));
        swiglu_values[col] = mist::swiglu(mist::SwigluInputs {gate_bf16, up_bf16});
    }

    mist::quantize_nvfp4_block_values(swiglu_values, input_global_scale, packed_dst, scale_dst);
}

}

extern "C" __global__ void __launch_bounds__(small_m_threads) nvfp4_expert_gate_up_swiglu_quantize_small_m(
    const mist::PackedInputRows<const std::uint8_t> packed_token_rows,
    const mist::InputBlockScaleRows<const std::uint8_t> token_block_scale_rows,
    const mist::GroupedRowTokenIndices<const std::uint32_t> grouped_row_token_indices,
    const mist::PackedWeightRows<const std::uint8_t> packed_weight_rows,
    const mist::BlockScaleRows<const std::uint8_t> weight_block_scale_rows,
    const mist::AccumulatorScale<const float> accumulator_scales,
    const mist::Nvfp4InputGlobalScale* const expert_down_input_global_scales,
    const mist::ExpertTileExperts<const std::uint32_t> tile_experts,
    const mist::ExpertTileFirstRows<const std::uint32_t> tile_first_rows,
    const mist::ExpertTileRowCounts<const std::uint32_t> tile_row_counts,
    const mist::ExpertTileCount<const std::uint32_t> tile_count,
    const mist::InputColumnCount input_column_count,
    const mist::OutputColumnCount intermediate_column_count,
    std::uint8_t* const quantized_packed_code_rows,
    __nv_fp8_e4m3* const quantized_block_scale_rows)
{
    __shared__ FusedGateUpStaging staging;

    const std::uint32_t block_col = blockIdx.y;
    const std::uint32_t first_column = block_col * small_m_cols;
    const std::uint32_t blocks_per_row = intermediate_column_count.value / mist::nvfp4_elements_per_block;

    cudaGridDependencySynchronize();

    if (blockIdx.x >= *tile_count.elements || first_column >= intermediate_column_count.value) {
        return;
    }

    const std::uint32_t expert = tile_experts.elements[blockIdx.x];
    const std::uint32_t first_row = tile_first_rows.elements[blockIdx.x];
    const std::uint32_t tile_row_count = tile_row_counts.elements[blockIdx.x];
    const std::uint32_t warp = threadIdx.x / mist::threads_per_warp;
    const std::uint32_t quad = (threadIdx.x % mist::threads_per_warp) / mist::mma_lanes_per_quad;
    const std::uint32_t total_k_groups = input_column_count.value / mist::nvfp4_k_group_input_columns;
    const std::uint32_t k_groups_per_warp = (total_k_groups + small_m_split_k_warps - 1U) / small_m_split_k_warps;
    const std::uint32_t first_k_group = mist::lesser(warp * k_groups_per_warp, total_k_groups);
    const std::uint32_t end_k_group = mist::lesser(first_k_group + k_groups_per_warp, total_k_groups);

    const std::uint64_t expert_weight_base =
        static_cast<std::uint64_t>(expert) * static_cast<std::uint64_t>(intermediate_column_count.value) * 2ULL;
    const GateUpWeightOffsets weight_offsets {
        expert_weight_base + first_column,
        expert_weight_base + intermediate_column_count.value + first_column,
    };
    const mist::Nvfp4WeightLaneRows gate_lane_rows = nvfp4_expert_weight_lane_rows_at(
        packed_weight_rows, weight_block_scale_rows, input_column_count, weight_offsets.gate_first_row);
    const mist::Nvfp4WeightLaneRows up_lane_rows = nvfp4_expert_weight_lane_rows_at(
        packed_weight_rows, weight_block_scale_rows, input_column_count, weight_offsets.up_first_row);
    const mist::Nvfp4RowOperands token_rows {packed_token_rows.elements, token_block_scale_rows.elements};
    const float gate_scale = accumulator_scales.elements[static_cast<std::uint64_t>(expert) * 2ULL];
    const float up_scale = accumulator_scales.elements[(static_cast<std::uint64_t>(expert) * 2ULL) + 1ULL];
    const mist::Nvfp4InputGlobalScale input_global_scale = expert_down_input_global_scales[expert];

    for (std::uint32_t row_base = 0U; row_base < tile_row_count; row_base += small_m_rows) {
        const std::uint32_t sub_rows = mist::lesser(small_m_rows, tile_row_count - row_base);
        const std::uint32_t lane_grouped_row = first_row + row_base + mist::lesser(quad, sub_rows - 1U);
        const std::uint32_t token_index = grouped_row_token_indices.elements[lane_grouped_row];
        const mist::Nvfp4RowOperands input_operands =
            mist::nvfp4_input_row_at(token_rows, input_column_count, token_index);

        GateUpAccumulators acc {};

        if (first_k_group < end_k_group) {
            mist::Nvfp4KGroupWeights next_gate_w = mist::loaded_nvfp4_k_group_weights(gate_lane_rows, first_k_group);
            mist::Nvfp4KGroupWeights next_up_w = mist::loaded_nvfp4_k_group_weights(up_lane_rows, first_k_group);
            mist::Nvfp4KGroupInputs next_in = mist::loaded_nvfp4_k_group_inputs(input_operands, first_k_group);

            for (std::uint32_t k_group = first_k_group; k_group < end_k_group; ++k_group) {
                const mist::Nvfp4KGroupWeights gate_w = next_gate_w;
                const mist::Nvfp4KGroupWeights up_w = next_up_w;
                const mist::Nvfp4KGroupInputs in_k = next_in;

                if (k_group + 1U < end_k_group) {
                    next_gate_w = mist::loaded_nvfp4_k_group_weights(gate_lane_rows, k_group + 1U);
                    next_up_w = mist::loaded_nvfp4_k_group_weights(up_lane_rows, k_group + 1U);
                    next_in = mist::loaded_nvfp4_k_group_inputs(input_operands, k_group + 1U);
                }

                mist::multiply_accumulate_nvfp4_k_group(gate_w, in_k, acc.gate);
                mist::multiply_accumulate_nvfp4_k_group(up_w, in_k, acc.up);
            }
        }

        store_warp_gate_up_accumulators(staging, warp, acc);
        __syncthreads();

        if (threadIdx.x < sub_rows) {
            const std::uint64_t global_row = static_cast<std::uint64_t>(first_row) + row_base + threadIdx.x;
            const std::uint64_t block_offset = (global_row * blocks_per_row) + block_col;
            reduce_swiglu_and_quantize_row(
                staging,
                threadIdx.x,
                mist::MmaChainSegmentation {total_k_groups, k_groups_per_warp},
                GateUpScales {gate_scale, up_scale},
                input_global_scale,
                quantized_packed_code_rows + (block_offset * sizeof(mist::Nvfp4PackedBlockCodes)),
                quantized_block_scale_rows[block_offset]);
        }

        if (row_base + small_m_rows < tile_row_count) {
            __syncthreads();
        }
    }
}
