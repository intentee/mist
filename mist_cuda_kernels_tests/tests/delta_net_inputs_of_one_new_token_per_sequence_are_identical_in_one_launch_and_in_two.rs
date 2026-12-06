use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels_tests::delta_net_input_case::DeltaNetInputCase;
use mist_cuda_kernels_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn delta_net_inputs_of_one_new_token_per_sequence_are_identical_in_one_launch_and_in_two() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let case = DeltaNetInputCase {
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
        kernel_size: NonZeroU32::new(4).unwrap(),
        seed: 7,
    };
    let in_one_launch = case.uploaded(case_device_memory).unwrap();
    let in_two_launches = case.uploaded(case_device_memory).unwrap();

    kernels
        .convolve_delta_net_inputs_and_derive_chunk_coefficients_of_one_new_token_per_sequence(
            &in_one_launch.arguments,
        )
        .unwrap();
    kernels
        .convolve_channels_and_derive_token_gates(
            &in_two_launches.arguments.convolution_and_token_gates,
        )
        .unwrap();
    kernels
        .normalize_delta_rule_heads_and_derive_chunk_coefficients(
            &in_two_launches.arguments.chunk_coefficients,
        )
        .unwrap();

    assert_eq!(
        in_one_launch.observed_bytes(case_device_memory).unwrap(),
        in_two_launches.observed_bytes(case_device_memory).unwrap()
    );
}
