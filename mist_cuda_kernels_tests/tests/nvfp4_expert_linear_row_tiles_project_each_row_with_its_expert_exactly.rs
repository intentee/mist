use std::num::NonZeroU32;

use mist_cuda_driver_api::cuda_device::CudaDevice;
use mist_cuda_kernels::cuda_kernels::CudaKernels;
use mist_cuda_kernels::expert_routing::ExpertRouting;
use mist_cuda_kernels_tests::expert_assignments_case::ExpertAssignmentsCase;
use mist_cuda_kernels_tests::kernel_case_device_memory::KernelCaseDeviceMemory;

#[test]
fn nvfp4_expert_linear_row_tiles_project_each_row_with_its_expert_exactly() {
    let case = ExpertAssignmentsCase::cycling(
        NonZeroU32::new(13).unwrap(),
        ExpertRouting {
            expert_count: NonZeroU32::new(3).unwrap(),
            experts_per_token: NonZeroU32::new(2).unwrap(),
        },
    );
    let kernels = CudaKernels::load(CudaDevice::open(0).unwrap()).unwrap();
    let [kernel_rows, expected_rows] = case
        .expert_projection_output_rows(
            KernelCaseDeviceMemory {
                device: kernels.device(),
            },
            &kernels,
            NonZeroU32::new(256).unwrap(),
            NonZeroU32::new(256).unwrap(),
            NonZeroU32::new(128).unwrap(),
        )
        .unwrap();

    assert_eq!(
        kernel_rows
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>(),
        expected_rows
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<u64>>()
    );
}
