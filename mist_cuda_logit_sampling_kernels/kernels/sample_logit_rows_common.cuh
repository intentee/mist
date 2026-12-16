#ifndef MIST_SAMPLE_LOGIT_ROWS_COMMON_CUH
#define MIST_SAMPLE_LOGIT_ROWS_COMMON_CUH

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include <cuda_device_runtime_api.h>
#include <device_atomic_functions.h>
#include <vector_types.h>

#include "reductions.cuh"

namespace mist::logit_sampling {

constexpr std::uint32_t sampling_block_threads = 256U;
constexpr std::uint32_t warps_per_block = sampling_block_threads / mist::threads_per_warp;
constexpr std::uint32_t token_ids_per_bitmask_word = std::numeric_limits<std::uint32_t>::digits;
constexpr std::uint32_t config_word_count = 12U;
constexpr std::uint32_t result_word_count = 4U;
constexpr std::uint32_t fast_top_k_capacity = mist::threads_per_warp;
constexpr std::uint32_t pass1_header_word_count = 6U;
constexpr std::uint32_t words_per_candidate = 2U;
constexpr std::uint32_t pass1_partial_word_count =
    pass1_header_word_count + (fast_top_k_capacity * words_per_candidate);
constexpr std::uint32_t floats_per_float4 = sizeof(float4) / sizeof(float);
constexpr std::uint32_t warp_vector_stride = mist::threads_per_warp * floats_per_float4;
constexpr std::uint32_t block_vector_stride = sampling_block_threads * floats_per_float4;
constexpr std::uint32_t block_warp_top_count = warps_per_block * fast_top_k_capacity;
constexpr std::uint32_t last_warp_lane = mist::threads_per_warp - 1U;
constexpr std::uint32_t two_half_merge_count = fast_top_k_capacity * 2U;

constexpr std::uint32_t flag_is_greedy = 1U << 0U;
constexpr std::uint32_t flag_has_allowed_bitmask = 1U << 1U;
constexpr std::uint32_t flag_speculative_verify = 1U << 2U;
constexpr std::uint32_t flag_exclude_token_id = 1U << 3U;

constexpr std::uint32_t status_sampled = 0U;
constexpr std::uint32_t status_non_finite = 1U;
constexpr std::uint32_t status_no_allowed_token = 2U;
constexpr std::uint32_t status_speculative_draft_accepted = 3U;

constexpr std::uint32_t smem_sort_capacity = 512U;
constexpr std::uint32_t smem_disallowed_capacity = 64U;
constexpr std::uint32_t disallowed_word_bitmap_words = 256U;
constexpr std::uint32_t radix_bin_count = 256U;
constexpr std::uint32_t radix_round_count = 4U;
constexpr std::uint32_t radix_bits_per_round = 8U;
constexpr std::uint32_t radix_byte_mask = 0xFFU;
constexpr std::uint32_t float_sign_mask = 0x80000000U;
constexpr std::uint32_t invalid_token_id = 0xFFFFFFFFU;
constexpr std::uint32_t u32_low_mask = 0xFFFFFFFFU;
constexpr std::uint32_t u32_bit_width = 32U;

constexpr std::uint32_t philox_round_count = 10U;
constexpr std::uint32_t philox_mult_a = 0xD2511F53U;
constexpr std::uint32_t philox_mult_b = 0xCD9E8D57U;
constexpr std::uint32_t philox_bump_a = 0x9E3779B9U;
constexpr std::uint32_t philox_bump_b = 0xBB67AE85U;
constexpr double u32_draw_divisor = 4294967296.0;
constexpr double fixed_mass_scale = 35184372088832.0;
constexpr double fixed_mass_inv_scale = 1.0 / fixed_mass_scale;
constexpr std::uint32_t radix_max_bin_index = radix_bin_count - 1U;

struct RowSamplingConfig {
    double temperature;
    double top_p;
    std::uint64_t seed;
    std::uint32_t top_k;
    std::uint32_t sequence_position;
    std::uint32_t flags;
    std::uint32_t disallowed_offset;
    std::uint32_t disallowed_count;
    std::uint32_t speculative_or_excluded_token_id;
};

struct Candidate {
    float logit;
    std::uint32_t token_id;
};

struct SampleOutcome {
    Candidate candidate;
    std::uint32_t status;
};

struct PhiloxBlock {
    std::uint32_t word0;
    std::uint32_t word1;
    std::uint32_t word2;
    std::uint32_t word3;
};

struct Pass1Accumulator {
    std::uint32_t has_non_finite;
    std::uint32_t non_finite_token_id;
    std::uint32_t allowed_count;
    Candidate best;
};

struct RowContext {
    const float* logit_row;
    const std::uint32_t* vocabulary_token_bits;
    const std::uint32_t* row_allowed_bitmask;
    const std::uint32_t* global_disallowed_ids;
    const std::uint32_t* smem_disallowed_ids;
    const std::uint32_t* disallowed_word_bitmap;
    std::uint32_t vocab_size;
    std::uint32_t disallowed_count;
    std::uint32_t excluded_token_id;
    bool has_allowed_bitmask;
};

struct TopKFilter {
    bool active;
    std::uint32_t cutoff_ordered;
    std::uint32_t max_token_id_at_cutoff;
};

struct TokenOrderMatchQuery {
    std::uint32_t target_ordered;
    std::uint32_t nth_zero_based;
};

struct SmallKSampleCounts {
    std::uint32_t allowed_count;
    std::uint32_t eff_k;
};

struct OutputWriteTarget {
    std::uint32_t row_index;
    std::uint32_t status;
};

struct TokenScanRange {
    std::uint32_t first_token;
    std::uint32_t end_token;
};

struct RadixCountResult {
    std::uint32_t cutoff_ordered;
    std::uint32_t strictly_above_count;
    std::uint32_t at_cutoff_count;
};

struct RadixMassResult {
    std::uint32_t cutoff_ordered;
    double strictly_above_mass;
    std::uint32_t at_cutoff_count;
};

struct MassThresholdQuery {
    double target_mass;
    double max_logit;
    double temperature;
    std::uint32_t min_ordered_exclusive;
    bool has_min_ordered;
    bool strict_greater;
};

struct RadixRoundWindow {
    std::uint32_t shift;
    std::uint32_t prefix;
    std::uint32_t prefix_mask;
};

struct SharedScratch {
    std::uint32_t disallowed_ids[smem_disallowed_capacity];
    std::uint32_t disallowed_word_bitmap[disallowed_word_bitmap_words];
    Candidate candidates[smem_sort_capacity];
    unsigned long long bin_mass_fixed[radix_bin_count];
    std::uint32_t bin_count[radix_bin_count];
    Pass1Accumulator warp_pass1[warps_per_block];
    double warp_f64[warps_per_block];
    std::uint32_t scalar_u32[4];
    double scalar_f64[2];
};

struct Pass1SharedScratch {
    std::uint32_t disallowed_ids[smem_disallowed_capacity];
    std::uint32_t disallowed_word_bitmap[disallowed_word_bitmap_words];
    Candidate candidates[block_warp_top_count];
    Pass1Accumulator warp_pass1[warps_per_block];
};

struct WarpTop32State {
    Candidate lane_top;
    Candidate threshold;
};

struct Pass1ScanOptions {
    bool collect_top_k;
};

struct PrecomputedTopKFlag {
    bool ready;
};

struct VocabularyTokenBitsPtr {
    const std::uint32_t* elements;
};

struct RowAllowedBitmasksPtr {
    const std::uint32_t* elements;
};

struct RowDisallowedTokenIdsPtr {
    const std::uint32_t* elements;
};

struct RowConfigWordsPtr {
    const std::uint32_t* elements;
};

struct Pass1PartialsPtr {
    std::uint32_t* elements;
};

struct ConstPass1PartialsPtr {
    const std::uint32_t* elements;
};

struct Pass1SplitCount {
    std::uint32_t value;
};

__device__ inline std::uint32_t initial_excluded_token_id(const RowSamplingConfig& config)
{
    return (config.flags & flag_exclude_token_id) != 0U ? config.speculative_or_excluded_token_id : invalid_token_id;
}

__device__ inline std::uint32_t float_to_ordered_u32(const float value)
{
    const std::uint32_t bits = __float_as_uint(value);
    return (bits & float_sign_mask) != 0U ? ~bits : (bits ^ float_sign_mask);
}

__device__ inline float ordered_u32_to_float(const std::uint32_t ordered)
{
    const std::uint32_t bits = (ordered & float_sign_mask) != 0U ? (ordered ^ float_sign_mask) : ~ordered;
    return __uint_as_float(bits);
}

__device__ inline bool candidate_outranks(const Candidate challenger, const Candidate incumbent)
{
    if (challenger.token_id == invalid_token_id) {
        return false;
    }
    if (incumbent.token_id == invalid_token_id) {
        return true;
    }
    const std::uint32_t challenger_ord = float_to_ordered_u32(challenger.logit);
    const std::uint32_t incumbent_ord = float_to_ordered_u32(incumbent.logit);
    return challenger_ord > incumbent_ord ||
        (challenger_ord == incumbent_ord && challenger.token_id < incumbent.token_id);
}

__device__ inline PhiloxBlock philox4x32_10_block(const RowSamplingConfig& config)
{
    auto key_low = static_cast<std::uint32_t>(config.seed & u32_low_mask);
    auto key_high = static_cast<std::uint32_t>(config.seed >> u32_bit_width);
    std::uint32_t ctr0 = config.sequence_position;
    std::uint32_t ctr1 = 0U;
    std::uint32_t ctr2 = 0U;
    std::uint32_t ctr3 = 0U;

#pragma unroll
    for (std::uint32_t round = 0U; round < philox_round_count; ++round) {
        const std::uint64_t prod_a = static_cast<std::uint64_t>(philox_mult_a) * static_cast<std::uint64_t>(ctr0);
        const std::uint64_t prod_b = static_cast<std::uint64_t>(philox_mult_b) * static_cast<std::uint64_t>(ctr2);
        const auto high_a = static_cast<std::uint32_t>(prod_a >> u32_bit_width);
        const auto low_a = static_cast<std::uint32_t>(prod_a & u32_low_mask);
        const auto high_b = static_cast<std::uint32_t>(prod_b >> u32_bit_width);
        const auto low_b = static_cast<std::uint32_t>(prod_b & u32_low_mask);

        ctr0 = high_b ^ ctr1 ^ key_low;
        ctr1 = low_b;
        ctr2 = high_a ^ ctr3 ^ key_high;
        ctr3 = low_a;
        key_low += philox_bump_a;
        key_high += philox_bump_b;
    }

    return PhiloxBlock {ctr0, ctr1, ctr2, ctr3};
}

__device__ inline double philox_word_to_unit_uniform(const std::uint32_t word)
{
    return static_cast<double>(word) / u32_draw_divisor;
}

template <typename Scratch>
__device__ inline void init_disallowed_cache(
    const std::uint32_t* const row_disallowed,
    const std::uint32_t disallowed_count,
    Scratch& scratch)
{
    if (disallowed_count == 0U) {
        return;
    }

    const std::uint32_t tid = threadIdx.x;
    scratch.disallowed_word_bitmap[tid] = 0U;
    __syncthreads();

    for (std::uint32_t idx = tid; idx < disallowed_count; idx += sampling_block_threads) {
        const std::uint32_t token_id = row_disallowed[idx];
        if (idx < smem_disallowed_capacity) {
            scratch.disallowed_ids[idx] = token_id;
        }
        const std::uint32_t word_idx = token_id / token_ids_per_bitmask_word;
        const std::uint32_t meta_word = word_idx / token_ids_per_bitmask_word;
        if (meta_word < disallowed_word_bitmap_words) {
            atomicOr(&scratch.disallowed_word_bitmap[meta_word], 1U << (word_idx % token_ids_per_bitmask_word));
        }
    }
    __syncthreads();
}

__device__ inline bool word_may_contain_disallowed(const RowContext& ctx, const std::uint32_t word_idx)
{
    if (ctx.disallowed_count == 0U) {
        return false;
    }
    const std::uint32_t meta_word = word_idx / token_ids_per_bitmask_word;
    if (meta_word >= disallowed_word_bitmap_words) {
        return true;
    }
    return (ctx.disallowed_word_bitmap[meta_word] & (1U << (word_idx % token_ids_per_bitmask_word))) != 0U;
}

__device__ inline bool is_token_disallowed_slow(const RowContext& ctx, const std::uint32_t token_id)
{
    if (ctx.disallowed_count <= smem_disallowed_capacity) {
        for (std::uint32_t idx = 0U; idx < ctx.disallowed_count; ++idx) {
            if (ctx.smem_disallowed_ids[idx] == token_id) {
                return true;
            }
        }
        return false;
    }
    std::uint32_t low = 0U;
    std::uint32_t high = ctx.disallowed_count;
    while (low < high) {
        const std::uint32_t mid = low + ((high - low) / 2U);
        const std::uint32_t probe = ctx.global_disallowed_ids[mid];
        if (probe == token_id) {
            return true;
        }
        if (probe < token_id) {
            low = mid + 1U;
        } else {
            high = mid;
        }
    }
    return false;
}

__device__ inline bool is_token_allowed(const RowContext& ctx, const std::uint32_t token_id)
{
    if (token_id == ctx.excluded_token_id) {
        return false;
    }
    const std::uint32_t word_idx = token_id / token_ids_per_bitmask_word;
    const std::uint32_t bit_mask = 1U << (token_id % token_ids_per_bitmask_word);
    if ((ctx.vocabulary_token_bits[word_idx] & bit_mask) == 0U) {
        return false;
    }
    if (ctx.has_allowed_bitmask && (ctx.row_allowed_bitmask[word_idx] & bit_mask) == 0U) {
        return false;
    }
    if (!word_may_contain_disallowed(ctx, word_idx)) {
        return true;
    }
    return !is_token_disallowed_slow(ctx, token_id);
}

__device__ inline bool passes_top_k_filter(
    const TopKFilter& filter,
    const std::uint32_t ordered,
    const std::uint32_t token_id)
{
    if (!filter.active) {
        return true;
    }
    return ordered > filter.cutoff_ordered ||
        (ordered == filter.cutoff_ordered && token_id <= filter.max_token_id_at_cutoff);
}

__device__ inline bool token_matches_order_and_filter(
    const RowContext& ctx,
    const TopKFilter& filter,
    const std::uint32_t target_ordered,
    const std::uint32_t token_id)
{
    if (!is_token_allowed(ctx, token_id)) {
        return false;
    }
    const std::uint32_t ordered = float_to_ordered_u32(ctx.logit_row[token_id]);
    return ordered == target_ordered && passes_top_k_filter(filter, ordered, token_id);
}

__device__ inline Pass1Accumulator empty_pass1()
{
    return Pass1Accumulator {0U, invalid_token_id, 0U, Candidate {0.0F, invalid_token_id}};
}

__device__ inline Pass1Accumulator combine_pass1(const Pass1Accumulator left, const Pass1Accumulator right)
{
    Pass1Accumulator out = left;
    if (right.has_non_finite != 0U &&
        (left.has_non_finite == 0U || right.non_finite_token_id < left.non_finite_token_id)) {
        out.has_non_finite = 1U;
        out.non_finite_token_id = right.non_finite_token_id;
    }
    out.allowed_count = left.allowed_count + right.allowed_count;
    if (candidate_outranks(right.best, left.best)) {
        out.best = right.best;
    }
    return out;
}

__device__ inline Pass1Accumulator warp_reduce_pass1(Pass1Accumulator acc)
{
    for (int offset = mist::first_butterfly_lane_mask; offset > 0; offset /= 2) {
        const Pass1Accumulator other {
            __shfl_xor_sync(mist::full_warp_mask, acc.has_non_finite, offset),
            __shfl_xor_sync(mist::full_warp_mask, acc.non_finite_token_id, offset),
            __shfl_xor_sync(mist::full_warp_mask, acc.allowed_count, offset),
            Candidate {
                __shfl_xor_sync(mist::full_warp_mask, acc.best.logit, offset),
                __shfl_xor_sync(mist::full_warp_mask, acc.best.token_id, offset),
            },
        };
        acc = combine_pass1(acc, other);
    }
    return acc;
}

__device__ inline bool should_collect_fast_top_k(const RowSamplingConfig& config)
{
    const bool is_greedy = (config.flags & flag_is_greedy) != 0U;
    return !is_greedy && config.top_k > 1U && config.top_k <= fast_top_k_capacity;
}

__device__ inline bool is_float4_aligned(const float* const pointer)
{
    std::uintptr_t address = 0U;
    std::memcpy(&address, static_cast<const void*>(&pointer), sizeof(address));
    return (address % sizeof(float4)) == 0U;
}

__device__ inline void warp_insert_top32(
    std::uint32_t qualifying_mask,
    const Candidate lane_candidate,
    const std::uint32_t lane,
    WarpTop32State& state)
{
    while (qualifying_mask != 0U) {
        const auto source_lane = static_cast<std::uint32_t>(__ffs(static_cast<int>(qualifying_mask)) - 1);
        qualifying_mask &= (qualifying_mask - 1U);
        const Candidate incoming {
            __shfl_sync(mist::full_warp_mask, lane_candidate.logit, static_cast<int>(source_lane)),
            __shfl_sync(mist::full_warp_mask, lane_candidate.token_id, static_cast<int>(source_lane)),
        };
        const bool better = candidate_outranks(incoming, state.lane_top);
        const std::uint32_t insert_mask = __ballot_sync(mist::full_warp_mask, better);
        if (insert_mask != 0U) {
            const auto insert_pos = static_cast<std::uint32_t>(__ffs(static_cast<int>(insert_mask)) - 1);
            const Candidate shifted {
                __shfl_up_sync(mist::full_warp_mask, state.lane_top.logit, 1U),
                __shfl_up_sync(mist::full_warp_mask, state.lane_top.token_id, 1U),
            };
            if (lane == insert_pos) {
                state.lane_top = incoming;
            } else if (lane > insert_pos) {
                state.lane_top = shifted;
            }
            state.threshold = Candidate {
                __shfl_sync(mist::full_warp_mask, state.lane_top.logit, static_cast<int>(last_warp_lane)),
                __shfl_sync(mist::full_warp_mask, state.lane_top.token_id, static_cast<int>(last_warp_lane)),
            };
        }
    }
}

template <std::size_t Capacity>
__device__ inline void bitonic_sort_candidates(
    Candidate (&items)[Capacity],
    const std::uint32_t padded_count)
{
    const std::uint32_t tid = threadIdx.x;

    for (std::uint32_t size = 2U; size <= padded_count; size <<= 1U) {
        for (std::uint32_t stride = size >> 1U; stride > 0U; stride >>= 1U) {
            for (std::uint32_t idx = tid; idx < padded_count; idx += sampling_block_threads) {
                const std::uint32_t partner = idx ^ stride;
                if (partner > idx) {
                    const bool ascending = (idx & size) == 0U;
                    const Candidate first = items[idx];
                    const Candidate second = items[partner];
                    const bool swap_needed =
                        ascending ? candidate_outranks(second, first) : candidate_outranks(first, second);
                    if (swap_needed) {
                        items[idx] = second;
                        items[partner] = first;
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <typename Scratch>
__device__ inline Pass1Accumulator pass1_scan_range(
    const RowContext& ctx,
    const TokenScanRange range,
    const Pass1ScanOptions options,
    Scratch& scratch)
{
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t warp = tid / mist::threads_per_warp;
    const std::uint32_t lane = tid % mist::threads_per_warp;
    const bool row_aligned = is_float4_aligned(ctx.logit_row) && ((range.first_token % floats_per_float4) == 0U);

    Pass1Accumulator acc = empty_pass1();
    WarpTop32State warp_top_state {
        Candidate {0.0F, invalid_token_id},
        Candidate {0.0F, invalid_token_id},
    };

    for (std::uint32_t warp_base = range.first_token + (warp * warp_vector_stride); warp_base < range.end_token;
         warp_base += block_vector_stride) {
        const std::uint32_t lane_base = warp_base + (lane * floats_per_float4);
        float logits[floats_per_float4] {};
        std::uint32_t allowed_bits = 0U;

        if (row_aligned && lane_base + floats_per_float4 <= range.end_token) {
            float4 packed {};
            std::memcpy(
                &packed, __builtin_assume_aligned(ctx.logit_row + lane_base, sizeof(float4)), sizeof(packed));
            logits[0] = packed.x;
            logits[1] = packed.y;
            logits[2] = packed.z;
            logits[3] = packed.w;

            const std::uint32_t word_idx = lane_base / token_ids_per_bitmask_word;
            const std::uint32_t nibble_shift = lane_base % token_ids_per_bitmask_word;
            std::uint32_t word_mask = ctx.vocabulary_token_bits[word_idx];
            if (ctx.has_allowed_bitmask) {
                word_mask &= ctx.row_allowed_bitmask[word_idx];
            }
            const bool check_disallowed = word_may_contain_disallowed(ctx, word_idx);
            const std::uint32_t raw_nibble = word_mask >> nibble_shift;

#pragma unroll
            for (std::uint32_t sub = 0U; sub < floats_per_float4; ++sub) {
                const std::uint32_t token_id = lane_base + sub;
                if (((raw_nibble >> sub) & 1U) != 0U && token_id != ctx.excluded_token_id &&
                    (!check_disallowed || !is_token_disallowed_slow(ctx, token_id))) {
                    allowed_bits |= (1U << sub);
                }
            }
        } else {
#pragma unroll
            for (std::uint32_t sub = 0U; sub < floats_per_float4; ++sub) {
                const std::uint32_t token_id = lane_base + sub;
                if (token_id < range.end_token) {
                    logits[sub] = ctx.logit_row[token_id];
                    if (is_token_allowed(ctx, token_id)) {
                        allowed_bits |= (1U << sub);
                    }
                }
            }
        }

#pragma unroll
        for (std::uint32_t sub = 0U; sub < floats_per_float4; ++sub) {
            const std::uint32_t token_id = lane_base + sub;
            const bool in_bounds = token_id < range.end_token;
            bool qualifies = false;
            Candidate cand {0.0F, invalid_token_id};

            if (in_bounds) {
                const float logit = logits[sub];
                if (!isfinite(logit)) {
                    if (acc.has_non_finite == 0U || token_id < acc.non_finite_token_id) {
                        acc.has_non_finite = 1U;
                        acc.non_finite_token_id = token_id;
                    }
                } else if (((allowed_bits >> sub) & 1U) != 0U) {
                    acc.allowed_count += 1U;
                    cand = Candidate {logit, token_id};
                    if (candidate_outranks(cand, acc.best)) {
                        acc.best = cand;
                    }
                    if (options.collect_top_k && candidate_outranks(cand, warp_top_state.threshold)) {
                        qualifies = true;
                    }
                }
            }

            if (options.collect_top_k) {
                const std::uint32_t qmask = __ballot_sync(mist::full_warp_mask, qualifies);
                if (qmask != 0U) {
                    warp_insert_top32(qmask, cand, lane, warp_top_state);
                }
            }
        }
    }

    if (options.collect_top_k) {
        scratch.candidates[(warp * fast_top_k_capacity) + lane] = warp_top_state.lane_top;
    }

    acc = warp_reduce_pass1(acc);
    if (lane == 0U) {
        scratch.warp_pass1[warp] = acc;
    }
    __syncthreads();

    if (warp == 0U) {
        Pass1Accumulator lane_val = lane < warps_per_block ? scratch.warp_pass1[lane] : empty_pass1();
        lane_val = warp_reduce_pass1(lane_val);
        if (lane == 0U) {
            scratch.warp_pass1[0] = lane_val;
        }
    }
    __syncthreads();

    if (options.collect_top_k) {
        bitonic_sort_candidates(scratch.candidates, block_warp_top_count);
    }

    return scratch.warp_pass1[0];
}

__device__ inline double block_sum_f64(double value, SharedScratch& scratch)
{
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t warp = tid / mist::threads_per_warp;
    const std::uint32_t lane = tid % mist::threads_per_warp;

    for (int offset = mist::first_butterfly_lane_mask; offset > 0; offset /= 2) {
        value += __shfl_xor_sync(mist::full_warp_mask, value, offset);
    }
    if (lane == 0U) {
        scratch.warp_f64[warp] = value;
    }
    __syncthreads();

    if (warp == 0U) {
        double warp_val = lane < warps_per_block ? scratch.warp_f64[lane] : 0.0;
        for (int offset = mist::first_butterfly_lane_mask; offset > 0; offset /= 2) {
            warp_val += __shfl_xor_sync(mist::full_warp_mask, warp_val, offset);
        }
        if (lane == 0U) {
            scratch.scalar_f64[0] = warp_val;
        }
    }
    __syncthreads();

    return scratch.scalar_f64[0];
}

__device__ inline std::uint32_t find_nth_matching_token_id(
    const RowContext& ctx,
    const TopKFilter& filter,
    const TokenOrderMatchQuery query,
    SharedScratch& scratch)
{
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t chunk_size = (ctx.vocab_size + sampling_block_threads - 1U) / sampling_block_threads;
    const std::uint32_t chunk_start = tid * chunk_size;
    const std::uint32_t chunk_end = min(chunk_start + chunk_size, ctx.vocab_size);

    std::uint32_t local_count = 0U;
    for (std::uint32_t token_id = chunk_start; token_id < chunk_end; ++token_id) {
        if (token_matches_order_and_filter(ctx, filter, query.target_ordered, token_id)) {
            local_count += 1U;
        }
    }

    scratch.bin_count[tid] = local_count;
    __syncthreads();

    if (tid == 0U) {
        std::uint32_t running = 0U;
        for (std::uint32_t& bin_entry : scratch.bin_count) {
            const std::uint32_t count = bin_entry;
            bin_entry = running;
            running += count;
        }
        scratch.scalar_u32[0] = invalid_token_id;
    }
    __syncthreads();

    const std::uint32_t prefix = scratch.bin_count[tid];
    if (query.nth_zero_based >= prefix && query.nth_zero_based < prefix + local_count) {
        std::uint32_t remaining = query.nth_zero_based - prefix;
        for (std::uint32_t token_id = chunk_start; token_id < chunk_end; ++token_id) {
            if (token_matches_order_and_filter(ctx, filter, query.target_ordered, token_id)) {
                if (remaining == 0U) {
                    scratch.scalar_u32[0] = token_id;
                    break;
                }
                remaining -= 1U;
            }
        }
    }
    __syncthreads();

    return scratch.scalar_u32[0];
}

__device__ inline RadixCountResult radix_select_kth_ordered(
    const RowContext& ctx,
    const std::uint32_t target_k,
    SharedScratch& scratch)
{
    const std::uint32_t tid = threadIdx.x;
    std::uint32_t prefix = 0U;
    std::uint32_t prefix_mask = 0U;
    std::uint32_t strictly_above = 0U;
    std::uint32_t at_cutoff = 0U;

    for (std::uint32_t round = 0U; round < radix_round_count; ++round) {
        const std::uint32_t shift = (radix_round_count - 1U - round) * radix_bits_per_round;
        scratch.bin_count[tid] = 0U;
        __syncthreads();

        for (std::uint32_t token_id = tid; token_id < ctx.vocab_size; token_id += sampling_block_threads) {
            if (is_token_allowed(ctx, token_id)) {
                const std::uint32_t ordered = float_to_ordered_u32(ctx.logit_row[token_id]);
                if ((ordered & prefix_mask) == prefix) {
                    const std::uint32_t bin = (ordered >> shift) & radix_byte_mask;
                    atomicAdd(&scratch.bin_count[bin], 1U);
                }
            }
        }
        __syncthreads();

        if (tid == 0U) {
            std::uint32_t running = strictly_above;
            std::uint32_t chosen_bin = 0U;
            std::uint32_t chosen_count = 0U;
            for (std::uint32_t rev = 0U; rev < radix_bin_count; ++rev) {
                const std::uint32_t bin = radix_max_bin_index - rev;
                const std::uint32_t count = scratch.bin_count[bin];
                if (running + count >= target_k) {
                    chosen_bin = bin;
                    chosen_count = count;
                    break;
                }
                running += count;
            }
            scratch.scalar_u32[0] = chosen_bin;
            scratch.scalar_u32[1] = running;
            scratch.scalar_u32[2] = chosen_count;
        }
        __syncthreads();

        prefix |= scratch.scalar_u32[0] << shift;
        prefix_mask |= radix_byte_mask << shift;
        strictly_above = scratch.scalar_u32[1];
        at_cutoff = scratch.scalar_u32[2];
    }

    return RadixCountResult {prefix, strictly_above, at_cutoff};
}

struct SmemNucleusSummary {
    Candidate highest_ranked;
    double max_logit;
    double nucleus_total;
    std::uint32_t nucleus_len;
};

__device__ inline SampleOutcome verify_sorted_smem_speculative(
    const RowSamplingConfig& config,
    const SmemNucleusSummary& nucleus,
    const PhiloxBlock rng,
    const SharedScratch& scratch)
{
    std::uint32_t draft_idx = nucleus.nucleus_len;
    double draft_weight = 0.0;
    for (std::uint32_t idx = 0U; idx < nucleus.nucleus_len; ++idx) {
        if (scratch.candidates[idx].token_id == config.speculative_or_excluded_token_id) {
            draft_idx = idx;
            draft_weight =
                exp((static_cast<double>(scratch.candidates[idx].logit) - nucleus.max_logit) / config.temperature);
            break;
        }
    }
    if (draft_weight > 0.0 && philox_word_to_unit_uniform(rng.word2) * nucleus.nucleus_total < draft_weight) {
        return SampleOutcome {scratch.candidates[draft_idx], status_speculative_draft_accepted};
    }

    const double residual_total = nucleus.nucleus_total - draft_weight;
    if (residual_total <= 0.0) {
        return SampleOutcome {nucleus.highest_ranked, status_sampled};
    }

    const double target = philox_word_to_unit_uniform(rng.word3) * residual_total;
    double cumulative = 0.0;
    Candidate last_non_draft = nucleus.highest_ranked;
    for (std::uint32_t idx = 0U; idx < nucleus.nucleus_len; ++idx) {
        if (idx == draft_idx) {
            continue;
        }
        last_non_draft = scratch.candidates[idx];
        cumulative +=
            exp((static_cast<double>(scratch.candidates[idx].logit) - nucleus.max_logit) / config.temperature);
        if (cumulative > target) {
            return SampleOutcome {scratch.candidates[idx], status_sampled};
        }
    }
    return SampleOutcome {last_non_draft, status_sampled};
}

__device__ inline SampleOutcome sample_from_sorted_smem(
    const RowSamplingConfig& config,
    const std::uint32_t eff_k,
    const SharedScratch& scratch)
{
    const Candidate highest_ranked = scratch.candidates[0];
    const auto max_logit = static_cast<double>(highest_ranked.logit);
    const double temperature = config.temperature;

    double total = 0.0;
    for (std::uint32_t idx = 0U; idx < eff_k; ++idx) {
        total += exp((static_cast<double>(scratch.candidates[idx].logit) - max_logit) / temperature);
    }

    const double nucleus_mass = config.top_p * total;
    double preceding = 0.0;
    double nucleus_total = 0.0;
    std::uint32_t nucleus_len = 0U;
    for (std::uint32_t idx = 0U; idx < eff_k && preceding < nucleus_mass; ++idx) {
        const double weight = exp((static_cast<double>(scratch.candidates[idx].logit) - max_logit) / temperature);
        preceding += weight;
        nucleus_total += weight;
        nucleus_len += 1U;
    }

    const PhiloxBlock rng = philox4x32_10_block(config);
    if ((config.flags & flag_speculative_verify) != 0U) {
        return verify_sorted_smem_speculative(
            config, SmemNucleusSummary {highest_ranked, max_logit, nucleus_total, nucleus_len}, rng, scratch);
    }

    const double target = philox_word_to_unit_uniform(rng.word0) * nucleus_total;
    double cumulative = 0.0;
    for (std::uint32_t idx = 0U; idx < nucleus_len; ++idx) {
        cumulative += exp((static_cast<double>(scratch.candidates[idx].logit) - max_logit) / temperature);
        if (cumulative > target) {
            return SampleOutcome {scratch.candidates[idx], status_sampled};
        }
    }

    return SampleOutcome {highest_ranked, status_sampled};
}

__device__ inline SampleOutcome sample_small_k(
    const RowContext& ctx,
    const RowSamplingConfig& config,
    const SmallKSampleCounts counts,
    SharedScratch& scratch)
{
    const std::uint32_t tid = threadIdx.x;
    TopKFilter filter {false, 0U, invalid_token_id};

    if (counts.allowed_count > smem_sort_capacity) {
        const RadixCountResult kth = radix_select_kth_ordered(ctx, counts.eff_k, scratch);
        const std::uint32_t ties_needed = counts.eff_k - kth.strictly_above_count;
        const std::uint32_t max_tie_token = find_nth_matching_token_id(
            ctx, filter, TokenOrderMatchQuery {kth.cutoff_ordered, ties_needed - 1U}, scratch);
        filter = TopKFilter {true, kth.cutoff_ordered, max_tie_token};
    }

    if (tid == 0U) {
        scratch.scalar_u32[0] = 0U;
    }
    __syncthreads();

    for (std::uint32_t token_id = tid; token_id < ctx.vocab_size; token_id += sampling_block_threads) {
        if (is_token_allowed(ctx, token_id)) {
            const float logit = ctx.logit_row[token_id];
            const std::uint32_t ordered = float_to_ordered_u32(logit);
            if (passes_top_k_filter(filter, ordered, token_id)) {
                const std::uint32_t slot = atomicAdd(&scratch.scalar_u32[0], 1U);
                if (slot < smem_sort_capacity) {
                    scratch.candidates[slot] = Candidate {logit, token_id};
                }
            }
        }
    }
    __syncthreads();

    const std::uint32_t gathered = min(scratch.scalar_u32[0], smem_sort_capacity);
    std::uint32_t padded_count = 1U;
    while (padded_count < gathered) {
        padded_count <<= 1U;
    }
    for (std::uint32_t idx = tid + gathered; idx < padded_count; idx += sampling_block_threads) {
        scratch.candidates[idx] = Candidate {0.0F, invalid_token_id};
    }
    __syncthreads();

    bitonic_sort_candidates(scratch.candidates, padded_count);

    if (tid == 0U) {
        const SampleOutcome outcome = sample_from_sorted_smem(config, counts.eff_k, scratch);
        scratch.candidates[0] = outcome.candidate;
        scratch.scalar_u32[0] = outcome.status;
    }
    __syncthreads();

    return SampleOutcome {scratch.candidates[0], scratch.scalar_u32[0]};
}

__device__ inline void accumulate_mass_radix_round(
    const RowContext& ctx,
    const TopKFilter& filter,
    const MassThresholdQuery& query,
    const RadixRoundWindow window,
    SharedScratch& scratch)
{
    const std::uint32_t tid = threadIdx.x;
    scratch.bin_mass_fixed[tid] = 0ULL;
    scratch.bin_count[tid] = 0U;
    __syncthreads();

    for (std::uint32_t token_id = tid; token_id < ctx.vocab_size; token_id += sampling_block_threads) {
        if (!is_token_allowed(ctx, token_id)) {
            continue;
        }
        const float logit = ctx.logit_row[token_id];
        const std::uint32_t ordered = float_to_ordered_u32(logit);
        const bool above_min = !query.has_min_ordered || ordered > query.min_ordered_exclusive;
        if (above_min && passes_top_k_filter(filter, ordered, token_id) &&
            (ordered & window.prefix_mask) == window.prefix) {
            const double weight = exp((static_cast<double>(logit) - query.max_logit) / query.temperature);
            const auto fixed_weight = static_cast<unsigned long long>(llrint(weight * fixed_mass_scale));
            const std::uint32_t bin = (ordered >> window.shift) & radix_byte_mask;
            atomicAdd(&scratch.bin_mass_fixed[bin], fixed_weight);
            atomicAdd(&scratch.bin_count[bin], 1U);
        }
    }
    __syncthreads();
}

struct MassBinSelectionState {
    double scaled_target;
    unsigned long long strictly_above_fixed;
};

__device__ inline void select_mass_radix_bin(
    const MassThresholdQuery& query,
    const MassBinSelectionState state,
    SharedScratch& scratch)
{
    unsigned long long running = state.strictly_above_fixed;
    std::uint32_t chosen_bin = 0U;
    std::uint32_t chosen_count = 0U;
    unsigned long long chosen_running = running;
    bool found = false;

    for (std::uint32_t rev = 0U; rev < radix_bin_count; ++rev) {
        const std::uint32_t bin = radix_max_bin_index - rev;
        const unsigned long long bin_mass = scratch.bin_mass_fixed[bin];
        const std::uint32_t count = scratch.bin_count[bin];
        if (count == 0U) {
            continue;
        }
        chosen_bin = bin;
        chosen_count = count;
        chosen_running = running;
        const auto next_running = static_cast<double>(running + bin_mass);
        const bool crossed =
            query.strict_greater ? (next_running > state.scaled_target) : (next_running >= state.scaled_target);
        if (crossed) {
            found = true;
            break;
        }
        running += bin_mass;
    }

    scratch.scalar_u32[0] = chosen_bin;
    scratch.scalar_u32[1] = chosen_count;
    scratch.bin_mass_fixed[0] = found ? running : chosen_running;
}

__device__ inline RadixMassResult radix_select_mass_threshold(
    const RowContext& ctx,
    const TopKFilter& filter,
    const MassThresholdQuery& query,
    SharedScratch& scratch)
{
    std::uint32_t prefix = 0U;
    std::uint32_t prefix_mask = 0U;
    unsigned long long strictly_above_fixed = 0ULL;
    std::uint32_t at_cutoff = 0U;
    const double scaled_target = query.target_mass * fixed_mass_scale;

    for (std::uint32_t round = 0U; round < radix_round_count; ++round) {
        const std::uint32_t shift = (radix_round_count - 1U - round) * radix_bits_per_round;
        accumulate_mass_radix_round(
            ctx, filter, query, RadixRoundWindow {shift, prefix, prefix_mask}, scratch);

        if (threadIdx.x == 0U) {
            select_mass_radix_bin(query, MassBinSelectionState {scaled_target, strictly_above_fixed}, scratch);
        }
        __syncthreads();

        prefix |= scratch.scalar_u32[0] << shift;
        prefix_mask |= radix_byte_mask << shift;
        strictly_above_fixed = scratch.bin_mass_fixed[0];
        at_cutoff = scratch.scalar_u32[1];
    }

    return RadixMassResult {prefix, static_cast<double>(strictly_above_fixed) * fixed_mass_inv_scale, at_cutoff};
}

struct LargeKNucleus {
    RadixMassResult cut;
    float cut_logit;
    double cut_weight;
    double max_logit;
    double nucleus_total;
    std::uint32_t ties_in_nucleus;
};

struct LargeKDrawPlan {
    RowContext ctx;
    double above_mass;
    double total_mass;
    double uniform_draw;
    std::uint32_t ties;
    bool accepted;
    Candidate accepted_candidate;
};

__device__ inline LargeKDrawPlan prepare_large_k_speculative_plan(
    const RowContext& ctx,
    const RowSamplingConfig& config,
    const TopKFilter& filter,
    const LargeKNucleus& nucleus,
    const PhiloxBlock rng,
    SharedScratch& scratch)
{
    LargeKDrawPlan plan {
        ctx,
        nucleus.cut.strictly_above_mass,
        nucleus.nucleus_total,
        philox_word_to_unit_uniform(rng.word3),
        nucleus.ties_in_nucleus,
        false,
        Candidate {0.0F, 0U},
    };
    const std::uint32_t draft_id = config.speculative_or_excluded_token_id;
    if (draft_id >= ctx.vocab_size || !is_token_allowed(ctx, draft_id)) {
        return plan;
    }

    const float draft_logit = ctx.logit_row[draft_id];
    const std::uint32_t draft_ord = float_to_ordered_u32(draft_logit);
    if (!passes_top_k_filter(filter, draft_ord, draft_id)) {
        return plan;
    }

    bool in_nucleus = draft_ord > nucleus.cut.cutoff_ordered;
    if (draft_ord == nucleus.cut.cutoff_ordered && nucleus.ties_in_nucleus > 0U) {
        const std::uint32_t max_tie = find_nth_matching_token_id(
            ctx, filter, TokenOrderMatchQuery {nucleus.cut.cutoff_ordered, nucleus.ties_in_nucleus - 1U}, scratch);
        in_nucleus = max_tie != invalid_token_id && draft_id <= max_tie;
    }
    if (!in_nucleus) {
        return plan;
    }

    const double draft_weight = exp((static_cast<double>(draft_logit) - nucleus.max_logit) / config.temperature);
    if (draft_weight > 0.0 && philox_word_to_unit_uniform(rng.word2) * nucleus.nucleus_total < draft_weight) {
        plan.accepted = true;
        plan.accepted_candidate = Candidate {draft_logit, draft_id};
        return plan;
    }

    if (nucleus.nucleus_total > draft_weight) {
        plan.ctx.excluded_token_id = draft_id;
        plan.total_mass = nucleus.nucleus_total - draft_weight;
        if (draft_ord > nucleus.cut.cutoff_ordered) {
            plan.above_mass = fmax(nucleus.cut.strictly_above_mass - draft_weight, 0.0);
        } else if (nucleus.ties_in_nucleus > 0U) {
            plan.ties = nucleus.ties_in_nucleus - 1U;
        }
    }
    return plan;
}

__device__ inline SampleOutcome draw_from_large_k_plan(
    const RowSamplingConfig& config,
    const TopKFilter& filter,
    const LargeKNucleus& nucleus,
    const LargeKDrawPlan& plan,
    const Candidate fallback,
    SharedScratch& scratch)
{
    const double target = plan.uniform_draw * plan.total_mass;

    if (target >= plan.above_mass && plan.ties > 0U) {
        const double delta = target - plan.above_mass;
        const std::uint32_t tie_index = nucleus.cut_weight > 0.0
            ? min(static_cast<std::uint32_t>(floor(delta / nucleus.cut_weight)), plan.ties - 1U)
            : 0U;
        const std::uint32_t chosen_token = find_nth_matching_token_id(
            plan.ctx, filter, TokenOrderMatchQuery {nucleus.cut.cutoff_ordered, tie_index}, scratch);
        return SampleOutcome {
            chosen_token == invalid_token_id ? fallback : Candidate {nucleus.cut_logit, chosen_token},
            status_sampled,
        };
    }

    const RadixMassResult draw_cut = radix_select_mass_threshold(
        plan.ctx,
        filter,
        MassThresholdQuery {target, nucleus.max_logit, config.temperature, nucleus.cut.cutoff_ordered, true, true},
        scratch);
    const float chosen_logit = ordered_u32_to_float(draw_cut.cutoff_ordered);
    const double chosen_weight = exp((static_cast<double>(chosen_logit) - nucleus.max_logit) / config.temperature);
    const double draw_delta = fmax(target - draw_cut.strictly_above_mass, 0.0);
    const std::uint32_t max_draw_tie = draw_cut.at_cutoff_count > 0U ? draw_cut.at_cutoff_count - 1U : 0U;
    const std::uint32_t draw_tie_index = chosen_weight > 0.0
        ? min(static_cast<std::uint32_t>(floor(draw_delta / chosen_weight)), max_draw_tie)
        : 0U;
    const std::uint32_t chosen_token = find_nth_matching_token_id(
        plan.ctx, filter, TokenOrderMatchQuery {draw_cut.cutoff_ordered, draw_tie_index}, scratch);
    return SampleOutcome {
        chosen_token == invalid_token_id ? fallback : Candidate {chosen_logit, chosen_token},
        status_sampled,
    };
}

__device__ inline SampleOutcome sample_large_k(
    const RowContext& ctx,
    const RowSamplingConfig& config,
    const Pass1Accumulator& pass1,
    const std::uint32_t eff_k,
    SharedScratch& scratch)
{
    const std::uint32_t tid = threadIdx.x;
    TopKFilter filter {false, 0U, invalid_token_id};

    if (eff_k < pass1.allowed_count) {
        const RadixCountResult kth = radix_select_kth_ordered(ctx, eff_k, scratch);
        const std::uint32_t ties_needed = eff_k - kth.strictly_above_count;
        const std::uint32_t max_tie_token = find_nth_matching_token_id(
            ctx, filter, TokenOrderMatchQuery {kth.cutoff_ordered, ties_needed - 1U}, scratch);
        filter = TopKFilter {true, kth.cutoff_ordered, max_tie_token};
    }

    const auto max_logit = static_cast<double>(pass1.best.logit);
    double local_total = 0.0;
    for (std::uint32_t token_id = tid; token_id < ctx.vocab_size; token_id += sampling_block_threads) {
        if (is_token_allowed(ctx, token_id)) {
            const float logit = ctx.logit_row[token_id];
            const std::uint32_t ordered = float_to_ordered_u32(logit);
            if (passes_top_k_filter(filter, ordered, token_id)) {
                local_total += exp((static_cast<double>(logit) - max_logit) / config.temperature);
            }
        }
    }
    const double total = block_sum_f64(local_total, scratch);
    const double nucleus_mass = config.top_p * total;

    const RadixMassResult nucleus_cut = radix_select_mass_threshold(
        ctx,
        filter,
        MassThresholdQuery {nucleus_mass, max_logit, config.temperature, 0U, false, false},
        scratch);

    const float cut_logit = ordered_u32_to_float(nucleus_cut.cutoff_ordered);
    const double cut_weight = exp((static_cast<double>(cut_logit) - max_logit) / config.temperature);
    const double remaining_for_nucleus = fmax(nucleus_mass - nucleus_cut.strictly_above_mass, 0.0);
    std::uint32_t ties_in_nucleus = 1U;
    if (cut_weight > 0.0 && nucleus_cut.at_cutoff_count > 1U) {
        const double raw_ties = ceil(remaining_for_nucleus / cut_weight);
        ties_in_nucleus = min(max(static_cast<std::uint32_t>(raw_ties), 1U), nucleus_cut.at_cutoff_count);
    }
    const double nucleus_total = nucleus_cut.strictly_above_mass + (static_cast<double>(ties_in_nucleus) * cut_weight);
    const LargeKNucleus nucleus {nucleus_cut, cut_logit, cut_weight, max_logit, nucleus_total, ties_in_nucleus};
    const PhiloxBlock rng = philox4x32_10_block(config);

    if ((config.flags & flag_speculative_verify) != 0U) {
        const LargeKDrawPlan plan = prepare_large_k_speculative_plan(ctx, config, filter, nucleus, rng, scratch);
        if (plan.accepted) {
            return SampleOutcome {plan.accepted_candidate, status_speculative_draft_accepted};
        }
        return draw_from_large_k_plan(config, filter, nucleus, plan, pass1.best, scratch);
    }

    const LargeKDrawPlan direct_plan {
        ctx,
        nucleus_cut.strictly_above_mass,
        nucleus_total,
        philox_word_to_unit_uniform(rng.word0),
        ties_in_nucleus,
        false,
        Candidate {0.0F, 0U},
    };
    return draw_from_large_k_plan(config, filter, nucleus, direct_plan, pass1.best, scratch);
}

__device__ inline void write_result_record(
    std::uint32_t* const sampled_records,
    const OutputWriteTarget target,
    const Candidate candidate)
{
    std::uint32_t* const out = sampled_records + (static_cast<std::uint64_t>(target.row_index) * result_word_count);
    out[0] = target.status;
    out[1] = candidate.token_id;
    const bool has_logit =
        target.status == status_sampled || target.status == status_speculative_draft_accepted;
    out[2] = has_logit ? __float_as_uint(candidate.logit) : 0U;
    out[3] = 0U;
}

__device__ inline void finish_sampling_from_pass1(
    const RowContext& ctx,
    const RowSamplingConfig& config,
    const Pass1Accumulator& pass1,
    const PrecomputedTopKFlag precomputed_top_k,
    const std::uint32_t row_index,
    SharedScratch& scratch,
    std::uint32_t* const sampled_records)
{
    const std::uint32_t tid = threadIdx.x;
    if (pass1.has_non_finite != 0U) {
        if (tid == 0U) {
            write_result_record(
                sampled_records,
                OutputWriteTarget {row_index, status_non_finite},
                Candidate {0.0F, pass1.non_finite_token_id});
        }
        return;
    }
    if (pass1.allowed_count == 0U) {
        if (tid == 0U) {
            write_result_record(
                sampled_records, OutputWriteTarget {row_index, status_no_allowed_token}, Candidate {0.0F, 0U});
        }
        return;
    }

    const bool is_greedy = (config.flags & flag_is_greedy) != 0U;
    const bool is_speculative_verify = (config.flags & flag_speculative_verify) != 0U;
    const std::uint32_t eff_k = min(config.top_k, pass1.allowed_count);
    if (is_greedy || eff_k <= 1U) {
        if (tid == 0U) {
            const std::uint32_t greedy_status =
                (is_speculative_verify && pass1.best.token_id == config.speculative_or_excluded_token_id)
                    ? status_speculative_draft_accepted
                    : status_sampled;
            write_result_record(sampled_records, OutputWriteTarget {row_index, greedy_status}, pass1.best);
        }
        return;
    }

    if (precomputed_top_k.ready) {
        if (tid == 0U) {
            const SampleOutcome outcome = sample_from_sorted_smem(config, eff_k, scratch);
            write_result_record(sampled_records, OutputWriteTarget {row_index, outcome.status}, outcome.candidate);
        }
        return;
    }

    const SampleOutcome outcome = eff_k <= smem_sort_capacity
        ? sample_small_k(ctx, config, SmallKSampleCounts {pass1.allowed_count, eff_k}, scratch)
        : sample_large_k(ctx, config, pass1, eff_k, scratch);

    if (tid == 0U) {
        write_result_record(sampled_records, OutputWriteTarget {row_index, outcome.status}, outcome.candidate);
    }
}

}

#endif
