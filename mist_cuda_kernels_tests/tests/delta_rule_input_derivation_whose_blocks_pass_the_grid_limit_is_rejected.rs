use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernels_tests::delta_rule_input_case::DeltaRuleInputCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn delta_rule_input_derivation_whose_blocks_pass_the_grid_limit_is_rejected() {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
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
        seed: 41,
    }
    .uploaded(KernelCaseDeviceMemory {
        device: kernels.device(),
    })
    .unwrap();
    let query_key_head_count = NonZeroU32::new(65_536).unwrap();
    let channel_count = NonZeroU32::new(4_194_336).unwrap();

    uploaded
        .arguments
        .head_normalization_and_chunk_coefficients
        .states
        .query_key_head_count = query_key_head_count;
    uploaded
        .arguments
        .head_normalization_and_chunk_coefficients
        .first_key_column = 2_097_152;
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
        kernels.derive_delta_rule_inputs_of_one_new_token_per_sequence(&uploaded.arguments),
        Err(CudaKernelsError::DeriveDeltaRuleInputsBlocksPastGridLimit {
            block_count_y: 65_537,
            max_grid_block_count_y: 65_535,
        })
    ));
}
