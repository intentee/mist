use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels_tests::convolution_case::ConvolutionCase;
use mist_cuda_kernels_tests::cuda_kernels_tests_error::CudaKernelsTestsError;
use mist_cuda_kernels_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn convolution_reading_more_history_than_a_token_chunk_holds_is_rejected() {
    let case = ConvolutionCase {
        inputs: vec![0.0; 2],
        channel_kernels: vec![0.0; 66],
        sequences: vec![DeltaRuleCaseSequence {
            first_position: 0,
            token_start: 0,
            token_count: 2,
            sequence_slot: 0,
        }],
        token_count: NonZeroU32::new(2).unwrap(),
        sequence_slot_count: NonZeroU32::MIN,
        channel_count: NonZeroU32::MIN,
        kernel_size: NonZeroU32::new(66).unwrap(),
    };
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let states = case.zeroed_states(case_device_memory).unwrap();

    assert!(matches!(
        case.kernel_outputs(case_device_memory, &kernels, &states),
        Err(CudaKernelsTestsError::KernelNotRun(
            CudaKernelsError::CausalConvolveChannelsHistoryLongerThanTokenChunk {
                kernel_size: 66,
                history_token_count: 65,
                token_chunk_tokens: 64,
            }
        ))
    ));
}
