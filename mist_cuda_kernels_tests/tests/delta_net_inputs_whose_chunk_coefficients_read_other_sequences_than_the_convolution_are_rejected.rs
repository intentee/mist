use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels_tests::delta_net_input_case::DeltaNetInputCase;
use mist_cuda_kernels_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn delta_net_inputs_whose_chunk_coefficients_read_other_sequences_than_the_convolution_are_rejected()
 {
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let sequences = vec![DeltaRuleCaseSequence {
        first_position: 9,
        token_start: 0,
        token_count: 1,
        sequence_slot: 0,
    }];
    let mut uploaded = DeltaNetInputCase {
        sequences: sequences.clone(),
        sequence_slot_count: NonZeroU32::MIN,
        query_key_head_count: NonZeroU32::MIN,
        value_head_count: NonZeroU32::MIN,
        key_dimension: NonZeroU32::new(32).unwrap(),
        value_dimension: NonZeroU32::new(32).unwrap(),
        kernel_size: NonZeroU32::new(4).unwrap(),
        seed: 13,
    }
    .uploaded(case_device_memory)
    .unwrap();
    let other_sequences = case_device_memory
        .uploaded_slotted_sequences(&sequences)
        .unwrap();

    uploaded.arguments.chunk_coefficients.sequences = other_sequences;

    assert!(matches!(
        kernels
            .convolve_delta_net_inputs_and_derive_chunk_coefficients_of_one_new_token_per_sequence(
                &uploaded.arguments,
            ),
        Err(
            CudaKernelsError::ConvolveDeltaNetInputsAndDeriveChunkCoefficientsSequenceTokenStartsNotConvolutionTokenStarts {
                coefficient_token_starts,
                ..
            }
        ) if coefficient_token_starts == other_sequences.token_starts
    ));
}
