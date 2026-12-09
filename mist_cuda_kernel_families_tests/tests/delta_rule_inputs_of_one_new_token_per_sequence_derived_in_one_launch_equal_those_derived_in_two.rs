use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernel_families_tests::delta_rule_input_case::DeltaRuleInputCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn delta_rule_inputs_of_one_new_token_per_sequence_derived_in_one_launch_equal_those_derived_in_two()
 {
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let case = DeltaRuleInputCase {
        sequences: [16, 27, 39, 5]
            .into_iter()
            .zip(0..)
            .map(|(first_position, sequence)| DeltaRuleCaseSequence {
                first_position,
                token_start: sequence,
                token_count: 1,
                sequence_slot: 3 - sequence,
            })
            .collect(),
        sequence_slot_count: NonZeroU32::new(4).unwrap(),
        query_key_head_count: NonZeroU32::new(2).unwrap(),
        value_head_count: NonZeroU32::new(6).unwrap(),
        key_dimension: NonZeroU32::new(32).unwrap(),
        value_dimension: NonZeroU32::new(48).unwrap(),
        convolution_kernel_size: NonZeroU32::new(4).unwrap(),
        seed: 7,
    };
    let in_one_launch = case.uploaded(case_device_memory).unwrap();
    let in_two_launches = case.uploaded(case_device_memory).unwrap();

    kernels
        .gated_delta_rule()
        .derive_delta_rule_inputs_of_one_new_token_per_sequence(
            kernels.device(),
            &in_one_launch.arguments,
        )
        .unwrap();
    kernels
        .gated_delta_rule()
        .convolve_channels_and_derive_token_gates(
            kernels.device(),
            &in_two_launches.arguments.convolution_and_token_gates,
        )
        .unwrap();
    kernels
        .gated_delta_rule()
        .normalize_delta_rule_heads_and_derive_chunk_coefficients(
            kernels.device(),
            &in_two_launches
                .arguments
                .head_normalization_and_chunk_coefficients,
        )
        .unwrap();

    assert_eq!(
        in_one_launch.compared_bytes(case_device_memory).unwrap(),
        in_two_launches.compared_bytes(case_device_memory).unwrap()
    );
}
