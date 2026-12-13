use std::num::NonZeroU32;

use mist_cuda_dependent_launch::dependent_launch::DependentLaunch;
use mist_cuda_device_region::cuda_device_region::CudaDeviceRegion;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_stream::CudaStream;
use mist_cuda_qwen4_mtp_chain_kernels::advance_mtp_chain_step::AdvanceMtpChainStep;
use mist_cuda_qwen4_mtp_chain_kernels::gather_slot_hyper_states::GatherSlotHyperStates;
use mist_cuda_qwen4_mtp_chain_kernels::qwen4_mtp_chain_kernels::Qwen4MtpChainKernels;
use mist_cuda_qwen4_mtp_chain_kernels::qwen4_mtp_chain_kernels_error::Qwen4MtpChainKernelsError;

#[test]
fn qwen4_mtp_chain_kernels_reject_undersized_buffers() {
    let device = CudaDevice::open_only_visible().unwrap();
    let stream = CudaStream::new(&device).unwrap();
    let kernels = Qwen4MtpChainKernels::load(&device).unwrap();
    let tiny = CudaDeviceRegion {
        device_pointer: 4,
        byte_count: 1,
    };
    let one = NonZeroU32::MIN;

    let gather_err = kernels.enqueue_gather_slot_hyper_states_on_stream(
        &device,
        &stream,
        &GatherSlotHyperStates {
            slot_hyper_states: tiny,
            sequence_slots: tiny,
            sequence_token_starts: tiny,
            sequence_token_counts: tiny,
            output_hyper_states: tiny,
            sequence_count: one,
            slot_count: one,
            dummy_slot: 1,
            slot_stride_rows: one,
            hyper_row_u32_words: one,
            output_hyper_row_count: one,
        },
        DependentLaunch::AtCompletion,
    );
    assert!(matches!(
        gather_err,
        Err(Qwen4MtpChainKernelsError::BufferArgumentRejected(_))
    ));

    let advance_err = kernels.enqueue_advance_mtp_chain_step_on_stream(
        &device,
        &stream,
        &AdvanceMtpChainStep {
            sampled_logit_records: tiny,
            chain_sampled_records: tiny,
            input_hyper_states: tiny,
            output_hyper_states: tiny,
            committed_qsa_tail: tiny,
            scratch_qsa_tail: tiny,
            sequence_slots: tiny,
            sequence_page_table_offsets: tiny,
            sequence_token_starts: tiny,
            sequence_token_counts: tiny,
            sequence_past_lengths: tiny,
            token_ids: tiny,
            token_positions: tiny,
            token_page_table_offsets: tiny,
            readout_row_indices: tiny,
            single_use_token_ids: tiny,
            sampling_row_configs: tiny,
            bucket_sequence_count: one,
            slot_count: one,
            dummy_slot: 1,
            vocabulary_size: one,
            hyper_row_u32_words: one,
            input_hyper_row_count: one,
            qsa_tail_slot_u32_words: one,
            step_index: 0,
            advance_for_next_step: true,
            copy_qsa_tail_from_committed: true,
        },
        DependentLaunch::AtCompletion,
    );
    assert!(matches!(
        advance_err,
        Err(Qwen4MtpChainKernelsError::BufferArgumentRejected(_))
    ));

    kernels.unload(&device).unwrap();
    stream.destroy(&device).unwrap();
    device.close().unwrap();
    CudaDevice::verify_only_visible_released().unwrap();
}
