#include <cmath>
#include <cstdint>
#include <limits>

#include <cuda_device_runtime_api.h>

#include "activations.cuh"
#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_moe_arguments.cuh"
#include "reductions.cuh"

namespace {

constexpr std::uint32_t no_expert_sentinel = std::numeric_limits<std::uint32_t>::max();

struct Qwen4ExpertCandidate {
    std::uint32_t expert;
    float logit;
};

using LaneLogits = float[mist::qwen4_moe_route_slots_per_lane];

__device__ inline bool ranks_before(const Qwen4ExpertCandidate challenger, const Qwen4ExpertCandidate incumbent)
{
    return incumbent.expert == no_expert_sentinel ||
        (challenger.expert != no_expert_sentinel &&
         (challenger.logit > incumbent.logit ||
          (challenger.logit == incumbent.logit && challenger.expert < incumbent.expert)));
}

__device__ inline Qwen4ExpertCandidate select_next_best(
    const LaneLogits& lane_logits,
    const std::uint32_t expert_count,
    const std::uint32_t selected_mask)
{
    const std::uint32_t lane = threadIdx.x % mist::threads_per_warp;
    Qwen4ExpertCandidate best {no_expert_sentinel, 0.0F};

#pragma unroll
    for (std::uint32_t slot = 0U; slot < mist::qwen4_moe_route_slots_per_lane; ++slot) {
        const std::uint32_t expert = lane + (slot * mist::threads_per_warp);
        if (expert < expert_count && ((selected_mask >> slot) & 1U) == 0U) {
            const Qwen4ExpertCandidate candidate {expert, lane_logits[slot]};
            if (ranks_before(candidate, best)) {
                best = candidate;
            }
        }
    }

    for (unsigned int mask = mist::threads_per_warp / 2U; mask > 0U; mask /= 2U) {
        const Qwen4ExpertCandidate partner {
            __shfl_xor_sync(mist::full_warp_mask, best.expert, static_cast<int>(mask)),
            __shfl_xor_sync(mist::full_warp_mask, best.logit, static_cast<int>(mask)),
        };
        if (ranks_before(partner, best)) {
            best = partner;
        }
    }
    return best;
}

}

extern "C" __global__ void __launch_bounds__(mist::threads_per_warp) qwen4_route_tokens(
    const mist::RouterLogits<const float> router_logits,
    const mist::SharedExpertGateLogits<const float> shared_expert_gate_logits,
    const mist::ExpertCount expert_count,
    const mist::ExpertsPerToken experts_per_token,
    const mist::TokenCount token_count,
    const mist::TokenExperts<std::uint32_t> token_experts,
    const mist::TokenExpertRoutingWeights<float> token_expert_routing_weights,
    const mist::Qwen4SharedGateWeights<float> shared_expert_gate_weights,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    __shared__ Qwen4ExpertCandidate selected[mist::qwen4_moe_max_experts_per_token];
    __shared__ Qwen4ExpertCandidate ordered[mist::qwen4_moe_max_experts_per_token];

    const std::uint32_t lane = threadIdx.x;
    const std::uint32_t token = blockIdx.x;

    if (token >= token_count.value || expert_count.value == 0U || expert_count.value > mist::qwen4_moe_max_experts ||
        experts_per_token.value == 0U || experts_per_token.value > mist::qwen4_moe_max_experts_per_token ||
        experts_per_token.value > expert_count.value) {
        return;
    }

    const float* const token_logits =
        router_logits.elements + (static_cast<std::uint64_t>(token) * expert_count.value);
    LaneLogits lane_logits;

#pragma unroll
    for (std::uint32_t slot = 0U; slot < mist::qwen4_moe_route_slots_per_lane; ++slot) {
        const std::uint32_t expert = lane + (slot * mist::threads_per_warp);
        lane_logits[slot] = expert < expert_count.value ? token_logits[expert] : 0.0F;
    }

    std::uint32_t selected_mask = 0U;
    for (std::uint32_t rank = 0U; rank < experts_per_token.value; ++rank) {
        const Qwen4ExpertCandidate best = select_next_best(lane_logits, expert_count.value, selected_mask);
        if (lane == best.expert % mist::threads_per_warp) {
            selected_mask |= 1U << (best.expert / mist::threads_per_warp);
        }
        if (lane == 0U) {
            selected[rank] = best;
        }
    }
    __syncwarp();

    if (lane < experts_per_token.value) {
        const Qwen4ExpertCandidate candidate = selected[lane];
        std::uint32_t position = 0U;
        for (std::uint32_t rank = 0U; rank < experts_per_token.value; ++rank) {
            position += selected[rank].expert < candidate.expert ? 1U : 0U;
        }
        ordered[position] = Qwen4ExpertCandidate {
            candidate.expert,
            expf(__fsub_rn(candidate.logit, selected[0].logit)),
        };
    }
    __syncwarp();

    const std::uint64_t out_base = static_cast<std::uint64_t>(token) * experts_per_token.value;
    if (lane < experts_per_token.value) {
        float exp_sum = 0.0F;
        for (std::uint32_t position = 0U; position < experts_per_token.value; ++position) {
            exp_sum = __fadd_rn(exp_sum, ordered[position].logit);
        }
        token_experts.elements[out_base + lane] = ordered[lane].expert;
        token_expert_routing_weights.elements[out_base + lane] = __fdiv_rn(ordered[lane].logit, exp_sum);
    }

    if (lane == 0U) {
        shared_expert_gate_weights.elements[token] = mist::sigmoid(shared_expert_gate_logits.elements[token]);
    }
}
