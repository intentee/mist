use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernel_families_tests::delta_rule_input_case::DeltaRuleInputCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn delta_rule_input_derivation_whose_query_and_key_channels_of_a_head_exceed_its_channel_threads_is_rejected()
 {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let mut uploaded = DeltaRuleInputCase {
        sequences: vec![DeltaRuleCaseSequence {
            first_position: 9,
            token_start: 0,
            token_count: 1,
            sequence_slot: 0,
        }],
        sequence_slot_count: NonZeroU32::MIN,
        query_key_head_count: NonZeroU32::MIN,
        value_head_count: NonZeroU32::MIN,
        key_dimension: NonZeroU32::new(32).unwrap(),
        value_dimension: NonZeroU32::new(32).unwrap(),
        convolution_kernel_size: NonZeroU32::new(4).unwrap(),
        seed: 37,
    }
    .uploaded(KernelCaseDeviceMemory {
        device: kernels.device(),
    })
    .unwrap();
    let key_dimension = NonZeroU32::new(160).unwrap();
    let channel_count = NonZeroU32::new(352).unwrap();

    uploaded
        .arguments
        .head_normalization_and_chunk_coefficients
        .states
        .key_dimension = key_dimension;
    uploaded
        .arguments
        .head_normalization_and_chunk_coefficients
        .first_key_column = key_dimension.get();
    uploaded
        .arguments
        .head_normalization_and_chunk_coefficients
        .query_columns
        .row_column_count = channel_count;
    uploaded
        .arguments
        .convolution_and_token_gates
        .convolution
        .states
        .channel_count = channel_count;

    assert!(matches!(
        kernels.gated_delta_rule().derive_delta_rule_inputs_of_one_new_token_per_sequence(kernels.device(), &uploaded.arguments),
        Err(
            GatedDeltaRuleKernelsError::DeriveDeltaRuleInputsQueryAndKeyChannelsOfHeadPastChannelThreadCount {
                key_dimension: rejected_key_dimension,
                channel_thread_count: 256,
            }
        ) if rejected_key_dimension == key_dimension
    ));
}
