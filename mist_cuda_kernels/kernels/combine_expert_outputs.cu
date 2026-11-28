#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "kernel_arguments.cuh"

extern "C" __global__ void combine_expert_outputs(
    const mist::TokenExpertRoutingWeights<const float> token_expert_routing_weights,
    const mist::AssignmentGroupedRowIndices<const std::uint32_t> assignment_grouped_row_indices,
    const mist::ExpertOutputRows<const __nv_bfloat16> expert_output_rows,
    const mist::SharedExpertOutputRows<const __nv_bfloat16> shared_expert_output_rows,
    const mist::SharedExpertGateLogits<const float> shared_expert_gate_logits,
    const mist::SharedExpertGateLogitTokenRowColumnCount shared_expert_gate_logit_token_row_column_count,
    const mist::SharedExpertGateLogitColumn shared_expert_gate_logit_column,
    const mist::ExpertsPerToken experts_per_token,
    const mist::ColumnCount column_count,
    const mist::TokenCount token_count,
    __nv_bfloat16* const output_rows)
{
    cudaGridDependencySynchronize();

    const std::uint32_t token = blockIdx.x;

    if (token >= token_count.value) {
        return;
    }

    const float shared_expert_weight = mist::sigmoid(
        shared_expert_gate_logits.elements
            [(static_cast<std::uint64_t>(token) * shared_expert_gate_logit_token_row_column_count.value) +
             shared_expert_gate_logit_column.value]);
    const std::uint64_t first_assignment = static_cast<std::uint64_t>(token) * experts_per_token.value;
    const std::uint64_t token_row = static_cast<std::uint64_t>(token) * column_count.value;

    for (std::uint32_t column = threadIdx.x; column < column_count.value; column += blockDim.x) {
        float sum = 0.0F;

        for (std::uint32_t rank = 0; rank < experts_per_token.value; ++rank) {
            const std::uint64_t assignment = first_assignment + rank;
            const std::uint64_t expert_row = assignment_grouped_row_indices.elements[assignment];

            sum = __fmaf_rn(
                token_expert_routing_weights.elements[assignment],
                __bfloat162float(expert_output_rows.elements[(expert_row * column_count.value) + column]),
                sum);
        }

        output_rows[token_row + column] = __float2bfloat16_rn(
            __fmaf_rn(shared_expert_weight, __bfloat162float(shared_expert_output_rows.elements[token_row + column]), sum));
    }
}
