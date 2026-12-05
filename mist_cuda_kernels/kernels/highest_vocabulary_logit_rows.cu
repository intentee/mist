#include <cmath>
#include <cstdint>
#include <limits>

#include <cuda_device_runtime_api.h>

#include "reductions.cuh"

namespace {

/// The 32-bit words of one slice's record: the five fields of `RowRanking` below, stored in their order.
constexpr std::uint32_t highest_logit_word_count = 5;
constexpr std::uint32_t token_ids_per_bitmask_word = std::numeric_limits<std::uint32_t>::digits;

struct RowRanking {
    std::uint32_t has_non_finite_logit;
    std::uint32_t non_finite_token_id;
    std::uint32_t has_vocabulary_logit;
    std::uint32_t token_id;
    float logit;
};

__device__ RowRanking unranked_row()
{
    return RowRanking {0, 0, 0, 0, 0.0F};
}

__device__ RowRanking combined_ranking(const RowRanking left, const RowRanking right)
{
    RowRanking combined = left;

    if (right.has_non_finite_logit != 0 &&
        (left.has_non_finite_logit == 0 || right.non_finite_token_id < left.non_finite_token_id)) {
        combined.has_non_finite_logit = 1;
        combined.non_finite_token_id = right.non_finite_token_id;
    }

    if (right.has_vocabulary_logit != 0 &&
        (left.has_vocabulary_logit == 0 || right.logit > left.logit ||
         (right.logit == left.logit && right.token_id < left.token_id))) {
        combined.has_vocabulary_logit = 1;
        combined.token_id = right.token_id;
        combined.logit = right.logit;
    }

    return combined;
}

__device__ RowRanking token_ranked(
    const RowRanking ranking,
    const std::uint32_t token_id,
    const float logit,
    const bool in_vocabulary)
{
    const bool finite = isfinite(logit);
    const bool first_non_finite = !finite && ranking.has_non_finite_logit == 0;
    const bool new_highest =
        finite && in_vocabulary && (ranking.has_vocabulary_logit == 0 || logit > ranking.logit);

    return RowRanking {
        first_non_finite ? 1U : ranking.has_non_finite_logit,
        first_non_finite ? token_id : ranking.non_finite_token_id,
        new_highest ? 1U : ranking.has_vocabulary_logit,
        new_highest ? token_id : ranking.token_id,
        new_highest ? logit : ranking.logit,
    };
}

__device__ RowRanking lane_ranking(const RowRanking ranking, const int lane_offset)
{
    return RowRanking {
        __shfl_xor_sync(mist::full_warp_mask, ranking.has_non_finite_logit, lane_offset),
        __shfl_xor_sync(mist::full_warp_mask, ranking.non_finite_token_id, lane_offset),
        __shfl_xor_sync(mist::full_warp_mask, ranking.has_vocabulary_logit, lane_offset),
        __shfl_xor_sync(mist::full_warp_mask, ranking.token_id, lane_offset),
        __shfl_xor_sync(mist::full_warp_mask, ranking.logit, lane_offset),
    };
}

__device__ RowRanking warp_ranking(RowRanking ranking)
{
    for (int lane_offset = mist::first_butterfly_lane_mask; lane_offset > 0; lane_offset /= 2) {
        ranking = combined_ranking(ranking, lane_ranking(ranking, lane_offset));
    }

    return ranking;
}

}

extern "C" __global__ void highest_vocabulary_logit_rows(
    const float* const logit_rows,
    const std::uint32_t* const vocabulary_token_bits,
    const std::uint32_t logit_row_width,
    std::uint32_t* const highest_logits)
{
    cudaGridDependencySynchronize();

    __shared__ RowRanking warp_rankings[mist::threads_per_warp];

    const float* const logit_row = logit_rows + (static_cast<std::uint64_t>(blockIdx.x) * logit_row_width);
    const std::uint32_t slice_width = (logit_row_width + gridDim.y - 1) / gridDim.y;
    const std::uint32_t first_slice_token_id = blockIdx.y * slice_width;
    const std::uint32_t slice_end_token_id = min(first_slice_token_id + slice_width, logit_row_width);
    const unsigned int lane = threadIdx.x % mist::threads_per_warp;
    const unsigned int warp = threadIdx.x / mist::threads_per_warp;
    RowRanking ranking = unranked_row();

#pragma unroll 4
    for (std::uint32_t token_id = first_slice_token_id + threadIdx.x; token_id < slice_end_token_id;
         token_id += blockDim.x) {
        const float logit = logit_row[token_id];
        const bool in_vocabulary =
            ((vocabulary_token_bits[token_id / token_ids_per_bitmask_word] >> (token_id % token_ids_per_bitmask_word)) & 1U) != 0;

        ranking = token_ranked(ranking, token_id, logit, in_vocabulary);
    }

    ranking = warp_ranking(ranking);

    if (lane == 0) {
        warp_rankings[warp] = ranking;
    }

    __syncthreads();

    if (warp == 0) {
        ranking = warp_ranking(
            lane < blockDim.x / mist::threads_per_warp ? warp_rankings[lane] : unranked_row());

        if (lane == 0) {
            std::uint32_t* const highest_logit = highest_logits
                + (((static_cast<std::uint64_t>(blockIdx.x) * gridDim.y) + blockIdx.y) * highest_logit_word_count);

            highest_logit[0] = ranking.has_non_finite_logit;
            highest_logit[1] = ranking.non_finite_token_id;
            highest_logit[2] = ranking.has_vocabulary_logit;
            highest_logit[3] = ranking.token_id;
            highest_logit[4] = __float_as_uint(ranking.logit);
        }
    }
}
