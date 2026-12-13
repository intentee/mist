#include <cstdint>

#include <cuda_device_runtime_api.h>

#include "dependent_launch.cuh"
#include "kernel_arguments.cuh"
#include "qwen4_mtp_chain_arguments.cuh"

extern "C" __global__ void __launch_bounds__(mist::mtp_chain::block_threads) qwen4_mtp_gather_slot_hyper_states(
    const mist::mtp_chain::SlotHyperStatesPtr slot_hyper_states,
    const mist::SequenceSlots<const std::uint32_t> sequence_slots,
    const mist::SequenceTokenStarts<const std::uint32_t> sequence_token_starts,
    const mist::SequenceTokenCounts<const std::uint32_t> sequence_token_counts,
    const mist::mtp_chain::OutputHyperStatesPtr output_hyper_states,
    const mist::SequenceCount sequence_count,
    const mist::mtp_chain::SlotCount slot_count,
    const mist::mtp_chain::DummySlot dummy_slot,
    const mist::mtp_chain::SlotStrideRows slot_stride_rows,
    const mist::mtp_chain::HyperRowWords hyper_row_words,
    const mist::mtp_chain::OutputHyperRowCount output_hyper_row_count,
    const mist::DependentLaunch dependent_launch)
{
    cudaGridDependencySynchronize();
    mist::allow_dependent_launch_if_after_dependency_sync(dependent_launch);

    const std::uint32_t seq = blockIdx.x;
    if (seq >= sequence_count.value) {
        return;
    }

    const std::uint32_t slot = sequence_slots.elements[seq];
    const std::uint32_t token_start = sequence_token_starts.elements[seq];
    const std::uint32_t token_count = sequence_token_counts.elements[seq];
    const bool is_real = slot != dummy_slot.value && slot < slot_count.value;
    const std::uint32_t row_words = hyper_row_words.value;

    for (std::uint32_t row = 0U; row < token_count; ++row) {
        const std::uint32_t dst_row = token_start + row;
        if (dst_row >= output_hyper_row_count.value) {
            break;
        }
        std::uint32_t* const dst = output_hyper_states.elements + (static_cast<std::uint64_t>(dst_row) * row_words);
        if (is_real && row < slot_stride_rows.value) {
            const std::uint64_t src_row = (static_cast<std::uint64_t>(slot) * slot_stride_rows.value) + row;
            const std::uint32_t* const src = slot_hyper_states.elements + (src_row * row_words);
            for (std::uint32_t word = threadIdx.x; word < row_words; word += blockDim.x) {
                dst[word] = src[word];
            }
        } else {
            for (std::uint32_t word = threadIdx.x; word < row_words; word += blockDim.x) {
                dst[word] = 0U;
            }
        }
    }
}
