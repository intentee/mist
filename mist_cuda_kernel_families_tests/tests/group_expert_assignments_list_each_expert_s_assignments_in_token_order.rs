use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernel_families::kernel_families::KernelFamilies;
use mist_cuda_kernel_families_tests::expert_assignments_case::ExpertAssignmentsCase;
use mist_cuda_kernel_families_tests::kernel_case_device_memory::KernelCaseDeviceMemory;
use mist_cuda_routed_experts_kernels::expert_routing::ExpertRouting;

#[test]
fn group_expert_assignments_list_each_expert_s_assignments_in_token_order() {
    let case = ExpertAssignmentsCase::cycling(
        NonZeroU32::new(41).unwrap(),
        ExpertRouting {
            expert_count: NonZeroU32::new(7).unwrap(),
            experts_per_token: NonZeroU32::new(3).unwrap(),
        },
    );
    let kernels = KernelFamilies::load(CudaDevice::open(0).unwrap()).unwrap();
    let case_device_memory = KernelCaseDeviceMemory {
        device: kernels.device(),
    };
    let grouped = case
        .kernel_grouped_assignments(case_device_memory, &kernels)
        .unwrap();

    assert_eq!(
        [
            case_device_memory
                .downloaded_u32s(&grouped.grouped_row_token_indices)
                .unwrap(),
            case_device_memory
                .downloaded_u32s(&grouped.assignment_grouped_row_indices)
                .unwrap(),
        ],
        [
            case.reference_grouped_row_token_indices(),
            case.reference_assignment_grouped_row_indices()
        ]
    );
}
