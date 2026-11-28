use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::expert_routing::ExpertRouting;
use mist_cuda_kernels_tests::expert_assignments_case::ExpertAssignmentsCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn group_expert_assignments_list_each_expert_s_assignments_in_token_order() {
    let case = ExpertAssignmentsCase::cycling(
        NonZeroU32::new(41).unwrap(),
        ExpertRouting {
            expert_count: NonZeroU32::new(7).unwrap(),
            experts_per_token: NonZeroU32::new(3).unwrap(),
        },
    );
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let grouped = case
        .kernel_grouped_assignments(case_device_memory, &kernels)
        .unwrap();

    assert_eq!(
        [
            case_device_memory
                .downloaded_u32s(&grouped.assignment_tokens)
                .unwrap(),
            case_device_memory
                .downloaded_u32s(&grouped.assignment_rows)
                .unwrap(),
        ],
        [
            case.reference_assignment_tokens(),
            case.reference_assignment_rows()
        ]
    );
}
