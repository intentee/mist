#ifndef MIST_QWEN4_MOE_ARGUMENTS_CUH
#define MIST_QWEN4_MOE_ARGUMENTS_CUH

#include <cstdint>

#include <cuda_bf16.h>

#include "kernel_arguments.cuh"
#include "reductions.cuh"
#include "widening.cuh"

namespace mist {

constexpr std::uint32_t qwen4_moe_max_experts = 1024;
constexpr std::uint32_t qwen4_moe_max_experts_per_token = 16;
constexpr std::uint32_t qwen4_moe_route_slots_per_lane = qwen4_moe_max_experts / threads_per_warp;
constexpr std::uint32_t qwen4_moe_bf16_col_block = 8;

template <typename Element>
struct Qwen4RoutedOutputRows {
    Element* elements;
};

template <typename Element>
struct Qwen4SharedOutputRows {
    Element* elements;
};

template <typename Element>
struct Qwen4SharedGateScales {
    Element* elements;
};

template <typename Element>
struct Qwen4SharedGateWeightVector {
    Element* elements;
};

template <typename Element>
struct Qwen4RouterInputRows {
    Element* elements;
};

template <typename Element>
struct Qwen4CombinedOutputRows {
    Element* elements;
};

template <typename Element>
struct Qwen4Bf16ExpertInputRows {
    Element* elements;
};

template <typename Element>
struct Qwen4Bf16ExpertWeights {
    Element* elements;
};

struct Qwen4Bf16ExpertProjectionShape {
    std::uint32_t input_column_count;
    std::uint32_t output_column_count;
};

struct Qwen4Bf16ExpertTileHeader {
    std::uint32_t expert;
    std::uint32_t first_row;
    std::uint32_t row_count;
    std::uint32_t output_column;
};

template <typename InputRowPointerOf>
__device__ inline void run_qwen4_bf16_expert_tile(
    const InputRowPointerOf input_row_of,
    const __nv_bfloat16* const expert_weights,
    const Qwen4Bf16ExpertProjectionShape shape,
    const Qwen4Bf16ExpertTileHeader header,
    __nv_bfloat16* const output_rows)
{
    const std::uint32_t lane = threadIdx.x % threads_per_warp;
    const std::uint64_t weight_row_base =
        ((static_cast<std::uint64_t>(header.expert) * shape.output_column_count) + header.output_column) *
        shape.input_column_count;
    const __nv_bfloat16* const weight_row = expert_weights + weight_row_base;

    for (std::uint32_t local_row = 0U; local_row < header.row_count; ++local_row) {
        const std::uint32_t grouped_row = header.first_row + local_row;
        const __nv_bfloat16* const input_row = input_row_of(grouped_row);
        float partial_dot = 0.0F;

        for (std::uint32_t col = lane; col < shape.input_column_count; col += threads_per_warp) {
            partial_dot = __fmaf_rn(widened(input_row[col]), widened(weight_row[col]), partial_dot);
        }

        const float total_dot = warp_sum(partial_dot);

        if (lane == 0U) {
            const std::uint64_t output_offset =
                (static_cast<std::uint64_t>(grouped_row) * shape.output_column_count) + header.output_column;
            output_rows[output_offset] = __float2bfloat16_rn(total_dot);
        }
    }
}

}

#endif
