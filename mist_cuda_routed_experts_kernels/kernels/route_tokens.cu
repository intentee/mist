#include <cmath>
#include <cstdint>

#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "kernel_arguments.cuh"
#include "mixture_of_experts.cuh"
#include "reductions.cuh"

namespace {

struct ExpertCandidate {
    std::uint32_t expert;
    float logit;
};

__device__ bool ranks_before(const ExpertCandidate challenger, const ExpertCandidate incumbent)
{
    return incumbent.expert == mist::no_expert
        || (challenger.expert != mist::no_expert
            && (challenger.logit > incumbent.logit
                || (challenger.logit == incumbent.logit && challenger.expert < incumbent.expert)));
}

using LaneRouterLogits = float[mist::route_tokens_slots_per_lane];

__device__ void load_lane_router_logits(
    const float* const token_logits,
    const mist::ExpertCount expert_count,
    LaneRouterLogits& lane_logits)
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;

#pragma unroll
    for (std::uint32_t slot = 0; slot < mist::route_tokens_slots_per_lane; ++slot) {
        const std::uint32_t expert = lane + (slot * mist::threads_per_warp);

        lane_logits[slot] = expert < expert_count.value ? token_logits[expert] : 0.0F;
    }
}

__device__ ExpertCandidate best_unselected_expert(
    const LaneRouterLogits& lane_logits,
    const mist::ExpertCount expert_count,
    const std::uint32_t selected_slots)
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    ExpertCandidate best {mist::no_expert, 0.0F};

#pragma unroll
    for (std::uint32_t slot = 0; slot < mist::route_tokens_slots_per_lane; ++slot) {
        const std::uint32_t expert = lane + (slot * mist::threads_per_warp);

        if (expert < expert_count.value && ((selected_slots >> slot) & 1U) == 0U) {
            const ExpertCandidate candidate {expert, lane_logits[slot]};

            if (ranks_before(candidate, best)) {
                best = candidate;
            }
        }
    }

    for (unsigned int lane_mask = mist::threads_per_warp / 2; lane_mask > 0U; lane_mask /= 2) {
        const ExpertCandidate partner_best {
            __shfl_xor_sync(mist::full_warp_mask, best.expert, static_cast<int>(lane_mask)),
            __shfl_xor_sync(mist::full_warp_mask, best.logit, static_cast<int>(lane_mask)),
        };

        if (ranks_before(partner_best, best)) {
            best = partner_best;
        }
    }

    return best;
}

}

extern "C" __global__ void __launch_bounds__(mist::threads_per_warp) route_tokens(
    const mist::RouterLogits<const float> router_logits,
    const mist::RouterLogitTokenRowColumnCount router_logit_token_row_column_count,
    const mist::FirstRouterLogitColumn first_router_logit_column,
    const mist::SharedExpertGateLogits<const float> shared_expert_gate_logits,
    const mist::SharedExpertGateLogitTokenRowColumnCount shared_expert_gate_logit_token_row_column_count,
    const mist::SharedExpertGateLogitColumn shared_expert_gate_logit_column,
    const mist::ExpertCount expert_count,
    const mist::ExpertsPerToken experts_per_token,
    const mist::TokenCount token_count,
    const mist::TokenExperts<std::uint32_t> token_experts,
    const mist::TokenExpertRoutingWeights<float> token_expert_routing_weights)
{
    cudaGridDependencySynchronize();

    __shared__ ExpertCandidate selected[mist::max_experts_per_token];
    __shared__ ExpertCandidate ordered[mist::max_experts_per_token];
    const std::uint32_t lane = threadIdx.x;
    const std::uint32_t token = blockIdx.x;

    if (token >= token_count.value) {
        return;
    }

    const float* const token_logits = router_logits.elements +
                                      (static_cast<std::uint64_t>(token) * router_logit_token_row_column_count.value) +
                                      first_router_logit_column.value;
    LaneRouterLogits lane_logits;

    load_lane_router_logits(token_logits, expert_count, lane_logits);

    std::uint32_t selected_slots = 0;

    for (std::uint32_t rank = 0; rank < experts_per_token.value; ++rank) {
        const ExpertCandidate best = best_unselected_expert(lane_logits, expert_count, selected_slots);

        if (lane == best.expert % mist::threads_per_warp) {
            selected_slots |= 1U << (best.expert / mist::threads_per_warp);
        }

        if (lane == 0U) {
            selected[rank] = best;
        }
    }

    __syncwarp();

    if (lane < experts_per_token.value) {
        const ExpertCandidate candidate = selected[lane];
        std::uint32_t position = 0;

        for (std::uint32_t rank = 0; rank < experts_per_token.value; ++rank) {
            position += selected[rank].expert < candidate.expert ? 1U : 0U;
        }

        ordered[position] = ExpertCandidate {
            candidate.expert,
            expf(__fsub_rn(candidate.logit, selected[0].logit)),
        };
    }

    __syncwarp();

    const std::uint32_t assignments_per_token = experts_per_token.value + 1;
    const std::uint64_t first_output_index = static_cast<std::uint64_t>(token) * assignments_per_token;

    if (lane < experts_per_token.value) {
        float exponential_sum = 0.0F;

        for (std::uint32_t position = 0; position < experts_per_token.value; ++position) {
            exponential_sum = __fadd_rn(exponential_sum, ordered[position].logit);
        }

        token_experts.elements[first_output_index + lane] = ordered[lane].expert;
        token_expert_routing_weights.elements[first_output_index + lane] =
            __fdiv_rn(ordered[lane].logit, exponential_sum);
    }

    if (lane == experts_per_token.value) {
        token_experts.elements[first_output_index + lane] = expert_count.value;
        token_expert_routing_weights.elements[first_output_index + lane] = mist::sigmoid(
            shared_expert_gate_logits.elements
                [(static_cast<std::uint64_t>(token) * shared_expert_gate_logit_token_row_column_count.value) +
                 shared_expert_gate_logit_column.value]);
    }
}
