#ifndef MIST_MIXTURE_OF_EXPERTS_CUH
#define MIST_MIXTURE_OF_EXPERTS_CUH

#include <cstdint>
#include <limits>

#include "reductions.cuh"

namespace mist {

constexpr std::uint32_t no_expert = std::numeric_limits<std::uint32_t>::max();
constexpr std::uint32_t max_expert_count = MIST_MAX_EXPERT_COUNT;
constexpr std::uint32_t max_experts_per_token = MIST_MAX_EXPERTS_PER_TOKEN;
constexpr std::uint32_t group_expert_assignments_threads = MIST_MAX_THREADS_PER_BLOCK;
constexpr std::uint32_t nvfp4_expert_tile_row_fragments = MIST_NVFP4_EXPERT_TILE_ROW_FRAGMENTS;
constexpr std::uint32_t nvfp4_expert_tile_rows = nvfp4_expert_tile_row_fragments * MIST_MMA_ACTIVATION_ROWS_PER_FRAGMENT;

constexpr std::uint32_t route_tokens_slots_per_lane = std::numeric_limits<std::uint32_t>::digits;

static_assert(max_expert_count <= threads_per_warp * route_tokens_slots_per_lane);
static_assert(max_experts_per_token <= threads_per_warp);
static_assert(group_expert_assignments_threads % threads_per_warp == 0);

}

#endif
