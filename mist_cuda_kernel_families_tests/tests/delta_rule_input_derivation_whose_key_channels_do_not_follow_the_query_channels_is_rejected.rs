use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernel_families_tests::delta_rule_input_case::DeltaRuleInputCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn delta_rule_input_derivation_whose_key_channels_do_not_follow_the_query_channels_is_rejected() {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let sequences = vec![DeltaRuleCaseSequence {
        first_position: 9,
        token_start: 0,
        token_count: 1,
        sequence_slot: 0,
    }];
    let mut uploaded = DeltaRuleInputCase {
        sequences,
        sequence_slot_count: NonZeroU32::MIN,
        query_key_head_count: NonZeroU32::MIN,
        value_head_count: NonZeroU32::MIN,
        key_dimension: NonZeroU32::new(32).unwrap(),
        value_dimension: NonZeroU32::new(32).unwrap(),
        convolution_kernel_size: NonZeroU32::new(4).unwrap(),
        seed: 31,
    }
    .uploaded(case_device_memory)
    .unwrap();
    uploaded
        .arguments
        .head_normalization_and_chunk_coefficients
        .first_key_column = 0;

    assert!(matches!(
        kernels
            .gated_delta_rule()
            .derive_delta_rule_inputs_of_one_new_token_per_sequence(
                kernels.device(),
                &uploaded.arguments
            ),
        Err(
            GatedDeltaRuleKernelsError::DeriveDeltaRuleInputsQueryAndKeyChannelsNotFirst {
                first_query_column: 0,
                first_key_column: 0,
                query_key_width: 32,
                ..
            }
        )
    ));
}
