use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_gated_delta_rule_kernels::gated_delta_rule_kernels_error::GatedDeltaRuleKernelsError;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::convolution_case::ConvolutionCase;
use mist_cuda_kernel_families_tests::delta_rule_case_sequence::DeltaRuleCaseSequence;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;

#[test]
fn convolution_kernel_longer_than_its_maximum_is_rejected() {
    let case = ConvolutionCase {
        inputs: vec![0.0; 2],
        channel_kernels: vec![0.0; 5],
        sequences: vec![DeltaRuleCaseSequence {
            first_position: 0,
            token_start: 0,
            token_count: 2,
            sequence_slot: 0,
        }],
        token_count: NonZeroU32::new(2).unwrap(),
        sequence_slot_count: NonZeroU32::MIN,
        channel_count: NonZeroU32::MIN,
        kernel_size: NonZeroU32::new(5).unwrap(),
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let states = case.zeroed_states(case_device_memory).unwrap();

    assert!(matches!(
        case.kernel_outputs(case_device_memory, &kernels, &states),
        Err(KernelFamiliesTestsError::GatedDeltaRuleKernelNotRun(
            GatedDeltaRuleKernelsError::CausalConvolveChannelsKernelLongerThanItsMaximum {
                kernel_size: 5,
                max_kernel_size: 4,
            }
        ))
    ));
}
