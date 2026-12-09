use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::expert_routing_case::ExpertRoutingCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_cuda_routed_experts_kernels::routed_experts_kernels_error::RoutedExpertsKernelsError;

#[test]
fn expert_routing_past_the_kernel_limits_is_rejected() {
    let case = ExpertRoutingCase::seeded(
        NonZeroU32::MIN,
        ExpertRouting {
            expert_count: NonZeroU32::new(64).unwrap(),
            experts_per_token: NonZeroU32::new(33).unwrap(),
        },
    )
    .unwrap();
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();

    assert!(matches!(
        case.kernel_routed_tokens(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels
        ),
        Err(KernelFamiliesTestsError::RoutedExpertsKernelNotRun(
            RoutedExpertsKernelsError::ExpertRoutingPastKernelLimits {
                expert_count: 64,
                experts_per_token: 33,
                max_expert_count: 1_024,
                max_experts_per_token: 32,
            }
        ))
    ));
}
