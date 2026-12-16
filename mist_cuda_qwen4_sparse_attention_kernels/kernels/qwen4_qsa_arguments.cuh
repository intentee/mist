#ifndef MIST_QWEN4_QSA_ARGUMENTS_CUH
#define MIST_QWEN4_QSA_ARGUMENTS_CUH

#include <cmath>
#include <cstdint>

#include <cuda_bf16.h>

#include "widening.cuh"

namespace mist {

constexpr float qsa_unit_weight_offset = 1.0F;
constexpr std::uint32_t qsa_max_head_dim = 256;
constexpr std::uint32_t qsa_max_index_head_dim = 128;
constexpr std::uint32_t qsa_max_index_heads = 4;
constexpr std::uint32_t qsa_max_compress_ratio = 8;
constexpr std::uint32_t qsa_max_group_budget = 512;

struct QsaIndexHeadCount {
    std::uint32_t value;
};

struct QsaIndexHeadDim {
    std::uint32_t value;
};

struct QsaRotaryDim {
    std::uint32_t value;
};

struct QsaCompressRatio {
    std::uint32_t value;
};

struct QsaGroupsPerPage {
    std::uint32_t value;
};

struct QsaGroupBudget {
    std::uint32_t value;
};

struct QsaHeadDim {
    std::uint32_t value;
};

struct QsaPageStrideElements {
    std::uint32_t value;
};

struct QsaDeferTailUpdate {
    std::uint32_t value;
};

struct QsaKvPositionOffset {
    std::uint32_t value;
};

struct QsaKvRingCapacity {
    std::uint32_t value;
};

struct QsaKvRingEffectiveWindow {
    std::uint32_t value;
};

struct QsaLayerCount {
    std::uint32_t value;
};

struct QsaLayerStrideElements {
    std::uint64_t value;
};

struct QsaQkLayerStrideElements {
    std::uint64_t value;
};

template <typename Element>
struct QsaIndexQkRows {
    Element* elements;
};

template <typename Element>
struct QsaCompressionTailStates {
    Element* elements;
};

template <typename Element>
struct QsaCompressedKeyPages {
    Element* elements;
};

template <typename Element>
struct QsaPageTables {
    Element* elements;
};

template <typename Element>
struct QsaSequencePageTableOffsets {
    Element* elements;
};

template <typename Element>
struct QsaSequencePastLengths {
    Element* elements;
};

template <typename Element>
struct QsaIndexedQueries {
    Element* elements;
};

template <typename Element>
struct QsaSelectedGroupCounts {
    Element* elements;
};

template <typename Element>
struct QsaSelectedGroupIndices {
    Element* elements;
};

template <typename Element>
struct QsaQueryGateRows {
    Element* elements;
};

template <typename Element>
struct QsaRawKeys {
    Element* elements;
};

template <typename Element>
struct QsaRawValues {
    Element* elements;
};

template <typename Element>
struct QsaPreparedQueries {
    Element* elements;
};

template <typename Element>
struct QsaGateOutput {
    Element* elements;
};

template <typename Element>
struct QsaKeyPages {
    Element* elements;
};

template <typename Element>
struct QsaValuePages {
    Element* elements;
};

template <typename Element>
struct QsaKeyRing {
    Element* elements;
};

template <typename Element>
struct QsaValueRing {
    Element* elements;
};

template <typename Element>
struct QsaTokenSlots {
    Element* elements;
};

template <typename Element>
struct QsaSlotMinValidKvPositions {
    Element* elements;
};

template <typename Element>
struct QsaAttentionOutput {
    Element* elements;
};

struct PartialRopePosition {
    std::uint32_t position;
    std::uint32_t rotary_dim;
    std::uint32_t lane;
};

/// Applies half-split partial RoPE to one head stored in `head_buffer[0..head_dim)` in shared memory.
template <std::uint32_t Size>
__device__ inline void apply_partial_rope_in_shared(
    float (&head_buffer)[Size],
    const float* const rotary_inv_freq,
    const PartialRopePosition rope)
{
    const std::uint32_t half_rotary = rope.rotary_dim / 2U;

    if (rope.lane < half_rotary) {
        const auto angle = __fmul_rn(static_cast<float>(rope.position), rotary_inv_freq[rope.lane]);
        const float cosine = widened(__float2bfloat16_rn(cosf(angle)));
        const float sine = widened(__float2bfloat16_rn(sinf(angle)));
        const float first = head_buffer[rope.lane];
        const float second = head_buffer[rope.lane + half_rotary];

        head_buffer[rope.lane] = __fsub_rn(__fmul_rn(first, cosine), __fmul_rn(second, sine));
        head_buffer[rope.lane + half_rotary] = __fmaf_rn(second, cosine, __fmul_rn(first, sine));
    }
}

}

#endif
