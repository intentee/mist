use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_driver_api::cuda_driver_error::CudaDriverError;
use mist_cuda_driver_api::cuda_status::CudaStatus;
use mist_cuda_kernels::cuda_kernel::CudaKernel;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::cuda_kernels_error::CudaKernelsError;
use mist_cuda_kernels::expert_routing::ExpertRouting;
use mist_cuda_kernels_tests::cuda_kernels_tests_error::CudaKernelsTestsError;
use mist_cuda_kernels_tests::expert_assignments_case::ExpertAssignmentsCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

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
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };

    assert!(matches!(
        case.kernel_grouped_assignments(case_device_memory, &kernels),
        Err(CudaKernelsTestsError::KernelNotRun(
            CudaKernelsError::KernelNotCompleted {
                kernel: CudaKernel::GroupExpertAssignments,
                source: CudaDriverError::ContextNotSynchronized(CudaStatus { code: 719 }),
            }
        ))
    ));
}
