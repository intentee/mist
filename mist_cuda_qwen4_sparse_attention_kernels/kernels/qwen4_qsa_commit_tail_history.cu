#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_qsa_arguments.cuh"

extern "C" __global__ void qwen4_qsa_commit_tail_history(
    const mist::QsaIndexQkRows<const __nv_bfloat16> saved_index_qk_rows,
    const mist::QsaCompressionTailStates<__nv_bfloat16> compression_tail_states,
    const mist::SequenceSlots<const std::uint32_t> sequence_slots,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> accepted_token_counts,
    const mist::QsaSequencePastLengths<const std::uint32_t> sequence_past_lengths,
    const mist::QsaIndexHeadCount index_n_heads,
    const mist::QsaIndexHeadDim index_head_dim,
    const mist::QsaCompressRatio compress_ratio,
    const mist::QsaQkLayerStrideElements qk_layer_stride_elements,
    const mist::QsaLayerStrideElements tail_layer_stride_elements,
    const mist::SequenceCount sequence_count,
    const mist::QsaLayerCount layer_count,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint32_t sequence = blockIdx.x;
    const std::uint32_t layer = blockIdx.y;
    const std::uint32_t col = threadIdx.x;

    if (sequence >= sequence_count.value || layer >= layer_count.value || col >= index_head_dim.value ||
        compress_ratio.value < 2U || compress_ratio.value > mist::qsa_max_compress_ratio) {
        return;
    }

    const std::uint32_t accepted = accepted_token_counts.elements[sequence];
    if (accepted == 0U) {
        return;
    }

    const std::uint32_t slot = sequence_slots.elements[sequence];
    const std::uint32_t token_start = sequence_token_starts.elements[sequence];
    const std::uint32_t past_length = sequence_past_lengths.elements[sequence];
    const std::uint32_t total_positions = past_length + accepted;
    const std::uint32_t completed_groups =
        (total_positions / compress_ratio.value) - (past_length / compress_ratio.value);
    const std::uint32_t tail_before = past_length % compress_ratio.value;
    const std::uint32_t tail_after = total_positions % compress_ratio.value;
    const std::uint32_t max_tail = compress_ratio.value - 1U;

    const std::uint64_t qk_stride = static_cast<std::uint64_t>(index_n_heads.value + 1U) * index_head_dim.value;
    const std::uint64_t k_col_offset = static_cast<std::uint64_t>(index_n_heads.value) * index_head_dim.value;
    const __nv_bfloat16* const layer_qk =
        saved_index_qk_rows.elements + (static_cast<std::uint64_t>(layer) * qk_layer_stride_elements.value);
    __nv_bfloat16* const layer_tail =
        compression_tail_states.elements + (static_cast<std::uint64_t>(layer) * tail_layer_stride_elements.value);
    const std::uint64_t tail_slot_base = static_cast<std::uint64_t>(slot) * max_tail * index_head_dim.value;

    __nv_bfloat16 old_tail[mist::qsa_max_compress_ratio] {};
    for (std::uint32_t idx = 0U; idx < tail_before; ++idx) {
        old_tail[idx] = layer_tail[tail_slot_base + (static_cast<std::uint64_t>(idx) * index_head_dim.value) + col];
    }

    const std::uint32_t new_tail_start_step = accepted - tail_after;
    for (std::uint32_t idx = 0U; idx < max_tail; ++idx) {
        __nv_bfloat16 value = __float2bfloat16_rn(0.0F);
        if (idx < tail_after) {
            if (completed_groups == 0U && idx < tail_before) {
                value = old_tail[idx];
            } else {
                const std::uint32_t step =
                    completed_groups == 0U ? (idx - tail_before) : (new_tail_start_step + idx);
                const std::uint64_t qk_offset =
                    (static_cast<std::uint64_t>(token_start + step) * qk_stride) + k_col_offset + col;
                value = layer_qk[qk_offset];
            }
        }
        layer_tail[tail_slot_base + (static_cast<std::uint64_t>(idx) * index_head_dim.value) + col] = value;
    }
}
