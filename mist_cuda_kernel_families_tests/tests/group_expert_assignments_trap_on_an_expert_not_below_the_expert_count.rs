use std::num::NonZeroU32;

use mist_cuda_cubin_kernel_launcher::loaded_cuda_kernel_family_error::LoadedCudaKernelFamilyError;
use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::expert_assignments_case::ExpertAssignmentsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_kernel_families_tests::kernel_families_tests_error::KernelFamiliesTestsError;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;
use mist_cuda_routed_experts_kernels::routed_experts_kernel::RoutedExpertsKernel;
use mist_cuda_routed_experts_kernels::routed_experts_kernels_error::RoutedExpertsKernelsError;

#[test]
fn group_expert_assignments_trap_on_an_expert_not_below_the_expert_count() {
    let case = ExpertAssignmentsCase {
        token_count: NonZeroU32::new(2).unwrap(),
        routing: ExpertRouting {
            expert_count: NonZeroU32::new(4).unwrap(),
            experts_per_token: NonZeroU32::new(2).unwrap(),
        },
        token_experts: vec![0, 3, 1, 4],
    };
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };

    assert!(matches!(
        case.kernel_grouped_assignments(case_device_memory, &kernels),
        Err(KernelFamiliesTestsError::RoutedExpertsKernelNotRun(
            RoutedExpertsKernelsError::KernelNotRun(
                LoadedCudaKernelFamilyError::KernelNotCompleted {
                    kernel: RoutedExpertsKernel::GroupExpertAssignments,
                    source: CudaDriverError::ContextNotSynchronized(CudaStatus { code: 719 }),
                }
            )
        ))
    ));
}
